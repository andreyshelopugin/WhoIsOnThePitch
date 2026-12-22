import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, log_loss
from torch import nn

from config import config
from network.late_fusion_actor_net import LateFusionActorNet
from utils.functions import save_feather


class LateFusionNet(object):
    """The network of the paper: the data, the off-camera players, the training, the metrics.

    Input: TrackingHistory (the last 2 s of the 22 players before every decision), the context of intentions_sb and the
    player descriptors. The rows are the 54 games of split_games.csv without is_video_missing / is_blind_frame /
    is_frame_broken. The intention head is trained and scored without the restarts that are always a pass
    (is_masked_restart), the other heads on every row with a target. No ball in the input: its coordinates leak the action.
    The names, the blocks of descriptors left in the heads (routes, Table 3 of the paper):
        final                       all of them
        base                        none, the network without the players
        no_style, no_air, no_epv    the ablations, one block out
    The variants, where the players off camera are:
        causal_v  where the camera last saw them, in the window or before it (TrackingHistory prior_xy), with the velocity
                  they had then as an input (prior_v); one never sighted in the period is masked. Last seen in the paper
        visible   masked: zeros and the flag
        point     at PFF's estimate until the first sighting in the window: the leak, an estimate is anchored on the NEXT
                  sighting, so a receiver off camera is already pulled to where he gets the ball
    fold: the 44 games of train and eval are shuffled once, the k-th in fold k % 5, the model is trained on the other
    folds; the split 'test' is the 10 games of the test.
    Example: LateFusionNet('final', seed=1, fold=0).fit() -> saved_models/pff/final_causal_v_fold0_seed1.pt and the
    predictions of the fold in data/pff/experiments/.
    """

    def __init__(self, name: str = 'final', variant: str = 'causal_v', seed: int = 1, fold: int = 0,
                 games_number: int | None = None):

        if variant not in ('visible', 'point', 'causal_v'):
            raise ValueError(f"variant must be 'visible', 'point' or 'causal_v', got {variant!r}")

        self.name = name
        self.variant = variant
        self.seed = seed
        self.fold = fold
        self.folds_number = 5

        # the first games of each split only: a smoke run
        self.games_number = games_number

        self.intentions = ['PASS', 'CARRY', 'SHOT', 'CLEARANCE']

        # every second frame: half of the PFF frames are exact copies of the previous one
        self.frame_step = 2
        self.fps = 29.97

        self.slots_per_team = 11

        # pitch half sizes + a margin, the bounds of a position
        self.half_range = [52.5 + 5.0, 34.0 + 5.0]

        self.relative_scale = 20.0
        self.velocity_scale = 10.0
        self.delta_scale = 10.0
        # the polar carry head reads shorter carries as this, metres
        self.min_carry_length = 0.1
        self.max_speed = 10.0

        # a carried-on velocity moves the player for this long, then he stands
        self.max_carry_seconds = 1.0

        # the time since the last sighting is capped here, seconds; never sighted in the period = the cap
        self.max_since = 10.0

        self.feature_names = ['relative_x', 'relative_y', 'x', 'y', 'v_x', 'v_y', 'is_observed', 'is_active', 'is_teammate',
                              'is_opponent', 'is_actor', 'since_sighting']
        if variant == 'causal_v':
            self.feature_names += ['prior_v_x', 'prior_v_y', 'is_prior_v_known']
        self.feature_names += ['is_goalkeeper']
        self.relation_names = ['relative_x', 'relative_y', 'is_observed', 'is_teammate', 'is_opponent', 'is_actor']

        # the restart, the incoming pass of StatsBomb (its height, a header), where the ball was at the previous event
        self.context_columns = ['players_number_difference', 'is_open_play', 'is_prev_same_team', 'is_prev_same_player',
                                'prev_action_time', 'is_corner', 'is_free_kick', 'is_kickoff', 'is_goal_kick', 'is_throw_in',
                                'is_incoming', 'in_ground', 'in_low', 'in_high', 'in_head',
                                'prev_ball_dx', 'prev_ball_dy', 'is_prev_ball_known']
        self.context_scales = {'prev_action_time': 5.0, 'prev_ball_dx': 20.0, 'prev_ball_dy': 20.0}
        # the possession of the acting team (StatsBombDecisions.possession), for the intention head only: in all heads it
        # helps the intention and costs the receiver, one number for every candidate cancels in the softmax
        self.possession_columns = ['possession_seconds', 'subpossession_seconds', 'possession_start_x', 'start_turnover',
                                   'start_restart', 'start_keeper']

        # a miscontrol, a failed recovery, a dispossession: he chose to take the ball (the intention stays CARRY), where
        # to is unknown, the carry point is out of the loss and of the metrics
        self.carry_unknown_events = ['Miscontrol', 'FailedRecovery', 'Dispossessed']

        self.columns = ['intention_id', 'game_id', 'event_time', 'actor_id_raw', 'is_target_broken', 'event', 'intention',
                        'is_pass_target_censored', 'is_carry_target_censored', 'pass_target_delta_x', 'pass_target_delta_y',
                        'carry_target_delta_x', 'carry_target_delta_y', 'is_masked_restart', 'is_carry_target_lower',
                        'sb_receiver_id', 'sb_event', 'sb_id'] + self.context_columns

        # the descriptors by block and the heads that read them, of the player on the ball and of the candidates
        self.blocks = {'style': ['eb_dribble', 'carry_share', 'pass_loss_per_pass'],
                       'air': ['aerial_rating', 'height', 'eb_off_aerial_duels'],
                       'epv': ['eb_pass_reward', 'eb_carry_reward']}
        self.player_columns = [column for block in self.blocks.values() for column in block]
        routes = {'intention': {'actor': ['eb_dribble', 'carry_share', 'pass_loss_per_pass']},
                  'receiver': {'actor': ['eb_pass_reward', 'pass_loss_per_pass'],
                               'candidate': ['aerial_rating', 'height', 'eb_off_aerial_duels', 'eb_pass_reward',
                                             'eb_carry_reward']},
                  'height': {'actor': ['eb_pass_reward', 'pass_loss_per_pass'],
                             'candidate': ['aerial_rating', 'height', 'eb_off_aerial_duels']},
                  'pass': {'actor': ['eb_pass_reward', 'pass_loss_per_pass']},
                  'carry': {'actor': ['eb_carry_reward', 'eb_dribble', 'carry_share']}}
        self.names = {'final': [], 'base': list(self.blocks), 'no_style': ['style'], 'no_air': ['air'], 'no_epv': ['epv']}
        dropped = {column for block in self.names[name] for column in self.blocks[block]}
        self.routes = {head: {who: [self.player_columns.index(column) for column in columns if column not in dropped]
                              for who, columns in route.items()} for head, route in routes.items()}
        self.players_table = self._players_table()

        self.hidden = 128
        self.batch_size = 256
        self.learning_rate = 1e-3
        self.weight_decay = 1e-4
        # no early stopping, nothing is looked at while training: a fixed number of epochs on the cosine schedule of
        # schedule_epochs, the weights are the mean of the last averaged_epochs
        self.epochs = int(os.environ.get('EPOCHS', 15))
        self.schedule_epochs = 20
        self.averaged_epochs = 3
        # the log likelihoods of the heads in the loss
        self.head_weights = {'intention': 1.0, 'receiver': 1.0, 'height': 0.5, 'pass': 1.0, 'carry': 0.5}

        self.device = torch.device(os.environ.get('DEVICE') or ('mps' if torch.backends.mps.is_available() else
                                                                'cuda' if torch.cuda.is_available() else 'cpu'))

        self.history_folder = Path(config.data['pff']['tracking_history'] + '_sb')
        self.intentions_path = 'data/pff/intentions_sb.feather'
        self.possession_path = 'data/pff/sb_possession.feather'
        self.relabels_path = 'data/pff/pff_sb_relabels.feather'
        self.passes_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'

        stem = f'{name}_{variant}_fold{fold}_seed{seed}'
        self.model_path = Path(config.saved_models['networks']) / f'{stem}.pt'
        self.predictions_path = Path(config.data['pff']['experiments']) / f'{stem}.feather'

    def _players_table(self) -> pd.DataFrame:
        """One row per player_id: the standardised descriptors and is_goalkeeper (not standardised)."""
        info_path = config.data['players_info']
        # the table is not distributed: the network without the players needs only the keepers, the rosters have them
        if self.name == 'base' and not os.path.exists(info_path):
            rosters = pd.read_feather(config.data['pff']['rosters'], columns=['player_id', 'position'])
            is_goalkeeper = (rosters['position'] == 'GK').groupby(rosters['player_id'].astype('int64')).max()

            return pd.DataFrame(0.0, index=is_goalkeeper.index, columns=self.player_columns).assign(is_goalkeeper=is_goalkeeper)

        info = pd.read_feather(info_path, columns=['player_id', 'position1', 'eb_dribble', 'eb_pass_loss', 'eb_pass']
                                                  + self.blocks['air'] + self.blocks['epv'])
        info = info.dropna(subset=['player_id']).drop_duplicates(subset='player_id')

        style = pd.read_feather(config.data['metrics']['player_style'], columns=['pff_player_id', 'dev_carry_share'])
        info['carry_share'] = info['player_id'].astype('float64').map(style.groupby('pff_player_id')['dev_carry_share'].mean())
        info['pass_loss_per_pass'] = info['eb_pass_loss'] / info['eb_pass'].where(info['eb_pass'] > 0)

        # the gaps are filled within the position, not with the mean of all: a missing quality metric is taken a bit below
        # the middle (the 30th percentile where more is better, the 70th where less is), a style rate at the median. A
        # position with no value: the percentile of all
        quantiles = {'aerial_rating': 0.3, 'eb_pass_reward': 0.3, 'eb_carry_reward': 0.3, 'pass_loss_per_pass': 0.7}
        position = info['position1'].fillna('unknown')
        for column in self.player_columns:
            q = quantiles.get(column, 0.5)
            fill = info.groupby(position)[column].transform(lambda x: x.quantile(q))
            info[column] = info[column].fillna(fill).fillna(info[column].quantile(q))

        values = info[self.player_columns].astype('float64')
        table = ((values - values.mean()) / values.std()).assign(is_goalkeeper=info['position1'] == 'GK')

        return table.set_index(info['player_id'].astype('int64').to_numpy())

    def _games(self, index: pd.DataFrame, split: str) -> np.ndarray:
        """The games of 'train', 'eval' (the fold) or 'test'."""
        if split == 'test':
            return index.loc[index['split'] == 'test', 'game_id'].unique()
        games = np.array(sorted(index.loc[index['split'] != 'test', 'game_id'].unique()))
        games = games[np.random.default_rng(0).permutation(len(games))]
        fold_games = games[self.fold::self.folds_number]

        return fold_games if split == 'eval' else np.setdiff1d(games, fold_games)

    def _history(self, index: pd.DataFrame, game_ids: list[int]) -> dict:
        """The tracks of the decisions, every frame_step-th frame, the last one is the decision."""
        names = ['intention_id', 'actor_slot', 'is_slot_active', 'slot_player_id', 'prior_xy', 'prior_age', 'prior_v']
        parts = {name: [] for name in names + ['xy', 'is_visible', 'is_known', 'game_id']}
        for game_id in game_ids:
            history = np.load(self.history_folder / f'{game_id}.npz')
            is_kept = np.isin(history['intention_id'], index['intention_id'].to_numpy()) & (history['actor_slot'] >= 0)

            for name in names:
                parts[name].append(history[name][is_kept])
            for name in ('xy', 'is_visible', 'is_known'):
                parts[name].append(history[name][is_kept][:, :, (self.frame_step - 1)::self.frame_step])
            parts['game_id'].append(np.full(int(is_kept.sum()), game_id, dtype='int64'))

        data = {name: np.concatenate(values) for name, values in parts.items()}

        # an unknown frame takes the nearest known one of the track (a hidden track has its last frame only)
        xy, is_known = data['xy'], data.pop('is_known')
        length = xy.shape[2]
        for t, source in [(t, t - 1) for t in range(1, length)] + [(t, t + 1) for t in range(length - 2, -1, -1)]:
            is_gap = ~is_known[:, :, t] & is_known[:, :, source]
            xy[:, :, t][is_gap] = xy[:, :, source][is_gap]
            is_known[:, :, t] |= is_gap
        data['xy'] = np.nan_to_num(xy, nan=0.0)

        return data

    def _context(self, rows: pd.DataFrame) -> np.ndarray:
        """The context of the decisions and the possession of the acting team, 0 without a StatsBomb event."""
        context = rows[self.context_columns].astype('float32').fillna(0.0)
        for column, scale in self.context_scales.items():
            context[column] = (context[column] / scale).clip(-3, 3)

        possession = rows[['game_id', 'sb_id']].merge(pd.read_feather(self.possession_path), on=['game_id', 'sb_id'], how='left',
                                                      validate='many_to_one')
        for column in ('possession_seconds', 'subpossession_seconds'):
            possession[column] = (possession[column] / 30.0).clip(0.0, 1.0)
        possession['possession_start_x'] = possession['possession_start_x'].fillna(0.5)

        return np.concatenate([context.to_numpy(), possession[self.possession_columns].fillna(0.0).to_numpy(dtype='float32')],
                              axis=1)

    def _receivers(self, rows: pd.DataFrame) -> np.ndarray:
        """The player_id of the receiver: StatsBomb's, PFF's target with its relabels where StatsBomb has none, else nan."""
        key = ['game_id', 'event_time', 'actor_id_raw']
        targets = (pd.read_feather(config.data['pff']['preprocessed_events'],
                                   columns=['game_id', 'event_time', 'player_id', 'target_player_id'])
                   .dropna(subset=['target_player_id'])
                   .rename(columns={'player_id': 'actor_id_raw'})
                   .drop_duplicates(key))
        relabels = pd.read_feather(self.relabels_path)
        relabels = relabels.loc[(relabels['kind'] == 'target') & (relabels['fix'] != 'flag'),
        ['game_id', 'event_time', 'old_id', 'new_id']].drop_duplicates(['game_id', 'event_time'])
        passes = (rows[key].merge(targets, how='left', on=key, validate='many_to_one')
                  .merge(relabels, how='left', on=['game_id', 'event_time'], validate='many_to_one'))

        pff = np.where(passes['target_player_id'] == passes['old_id'], passes['new_id'], passes['target_player_id']).astype('float64')
        # a row of StatsBomb alone (event SB_*) is a copy of a neighbour: PFF's receiver by its event_time is the neighbour's
        pff = np.where(rows['event'].astype(str).str.startswith('SB_'), np.nan, pff)
        sb = rows['sb_receiver_id'].to_numpy(dtype='float64')

        return np.where(np.isfinite(sb), sb, pff)

    def _heights(self, rows: pd.DataFrame) -> pd.Series:
        """The height of the pass by StatsBomb: High Pass against Ground and Low Pass, nan without a StatsBomb match. PFF's
        peak is high for every header: Mbappe's header down to Thuram in the final is ABOVE_HEAD by PFF, a Low Pass by
        StatsBomb."""
        key = ['game_id', 'event_time', 'actor_id_raw']
        passes = (pd.read_csv(self.passes_path, usecols=['game_id', 'event_time', 'player_id', 'sb_height'])
                  .rename(columns={'player_id': 'actor_id_raw'}).dropna(subset=['sb_height']).drop_duplicates(key))
        height = rows[key].merge(passes, how='left', on=key, validate='many_to_one')['sb_height']

        return height.where(~rows['event'].astype(str).str.startswith('SB_').to_numpy())

    def load(self, split: str) -> dict:
        """The tensors of 'train', 'eval' or 'test', on the CPU."""
        index = pd.read_feather(self.history_folder / 'index.feather')
        index = index[index['game_id'].isin(self._games(index, split))]
        index = index[~(index['is_video_missing'] | index['is_blind_frame'] | index['is_frame_broken'])]
        game_ids = sorted(index['game_id'].unique())[:self.games_number]

        data = self._history(index, game_ids)
        rows = (pd.read_feather(self.intentions_path, columns=self.columns)
                .set_index('intention_id').loc[data['intention_id']].reset_index())

        data['context'] = self._context(rows)
        data['intention'] = rows['intention'].map({name: i for i, name in enumerate(self.intentions)}).to_numpy(dtype='int64')
        data['is_intention'] = ~rows['is_masked_restart'].astype(bool).to_numpy()

        for name in ('pass', 'carry'):
            delta = rows[[f'{name}_target_delta_x', f'{name}_target_delta_y']].to_numpy(dtype='float32')
            data[f'{name}_delta'] = np.nan_to_num(delta, nan=0.0) / self.delta_scale
            data[f'is_{name}_target'] = ((rows['intention'] == name.upper()).to_numpy() & np.isfinite(delta).all(axis=1)
                                         & ~rows[f'is_{name}_target_censored'].astype(bool).to_numpy())
        # a failed dribble, the carry point is a lower bound: out of is_carry_target (the metrics stay on the exact points),
        # in the loss
        is_known = ~rows['sb_event'].isin(self.carry_unknown_events).to_numpy()
        is_lower = rows['is_carry_target_lower'].fillna(False).astype(bool).to_numpy()
        data['is_carry_target'] = data['is_carry_target'] & ~is_lower & is_known
        data['is_carry_lower'] = (is_lower & is_known & (rows['intention'] == 'CARRY').to_numpy()
                                  & np.isfinite(rows[['carry_target_delta_x', 'carry_target_delta_y']].to_numpy(dtype='float32')).all(axis=1))

        slot_player_id = data['slot_player_id']
        slots = np.arange(slot_player_id.shape[1])[None, :]
        is_candidate = data['is_slot_active'] & (slots < self.slots_per_team) & (slots != data['actor_slot'][:, None])
        is_receiver = is_candidate & (slot_player_id == np.nan_to_num(self._receivers(rows), nan=-2.0)[:, None])
        is_pass = ((rows['intention'] == 'PASS') & ~rows['is_pass_target_censored'] & ~rows['is_target_broken']).to_numpy()
        data['is_candidate'] = is_candidate
        data['receiver_slot'] = is_receiver.argmax(axis=1).astype('int64')
        data['is_receiver_target'] = is_pass & is_receiver.any(axis=1)

        height = self._heights(rows)
        data['is_high'] = (height == 'High Pass').to_numpy(dtype='float32')
        data['is_height_target'] = data['is_receiver_target'] & height.notna().to_numpy()

        data['players'] = (self.players_table.reindex(slot_player_id.reshape(-1)).fillna(0.0).to_numpy(dtype='float32')
                           .reshape(*slot_player_id.shape, -1))

        print(f"{split}: {len(rows):,} rows of {len(game_ids)} games, intention {data['is_intention'].sum():,}, "
              f"receiver {data['is_receiver_target'].sum():,}, height {data['is_height_target'].sum():,}, "
              f"pass point {data['is_pass_target'].sum():,}, carry point {data['is_carry_target'].sum():,}", flush=True)

        return {name: torch.from_numpy(np.array(values)) for name, values in data.items()}

    def _batch(self, data: dict, rows: torch.Tensor) -> dict:
        batch = {name: values[rows].to(self.device) for name, values in data.items() if name != 'intention_id'}
        batch['xy'] = batch['xy'].float()
        for name in ('actor_slot', 'intention', 'receiver_slot'):
            batch[name] = batch[name].long()

        return batch

    def _base(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The causal scene: the last sighting carried on with its velocity; the time since the sighting, seconds;
        is_placed, the frames where the player has been sighted, in the window or before it.

        Before the first sighting of the window the player stands where the camera last saw him before the window
        (prior_xy, prior_age). In the variant 'point' he stands at PFF's estimate instead. A player never sighted keeps the
        position of xy, is_placed False.
        """
        xy, is_observed = batch['xy'], batch['is_visible']
        dt = self.frame_step / self.fps

        has_prior = torch.isfinite(batch['prior_age'])
        prior_xy = torch.nan_to_num(batch['prior_xy'], nan=0.0)

        observed = is_observed[:, :, 0]
        is_seen = observed | has_prior
        gap = torch.where(observed, torch.zeros_like(batch['prior_age']),
                          torch.nan_to_num(batch['prior_age'], nan=self.max_since))
        position = torch.where((has_prior & ~observed)[..., None], prior_xy, xy[:, :, 0])
        velocity = torch.zeros_like(position)

        base = xy.clone()
        since = torch.zeros_like(xy[..., 0])
        is_placed = is_observed.clone()

        for t in range(xy.shape[2]):
            observed = is_observed[:, :, t]

            if t:
                gap = torch.where(observed, torch.zeros_like(gap), gap + dt)

                # two sightings in a row give a velocity, smoothed
                is_pair = observed & is_observed[:, :, t - 1]
                step = (xy[:, :, t] - xy[:, :, t - 1]) / dt
                speed = step.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                step = step * (speed.clamp(max=self.max_speed) / speed)
                velocity = torch.where(is_pair[..., None], 0.5 * velocity + 0.5 * step, velocity)

                position = torch.where(observed[..., None], xy[:, :, t], position)
                is_seen = is_seen | observed

            carried = position + velocity * gap.clamp(max=self.max_carry_seconds)[..., None]
            is_carried = is_seen & ~observed
            if self.variant == 'point':
                # PFF's estimate until the first sighting inside the window
                is_carried = is_carried & is_observed[:, :, :t].any(dim=-1)

            base[:, :, t] = torch.where(is_carried[..., None], carried, xy[:, :, t])
            since[:, :, t] = torch.where(is_seen, gap, torch.full_like(gap, self.max_since)).clamp(max=self.max_since)
            is_placed[:, :, t] = is_seen

        half_range = torch.tensor(self.half_range, device=xy.device)

        return torch.minimum(torch.maximum(base, -half_range * 0.99), half_range * 0.99), since, is_placed

    def _features(self, batch: dict) -> torch.Tensor:
        """The player features [B, P, T, F] of the scene: self.feature_names."""
        is_observed, is_active, actor_slot = batch['is_visible'], batch['is_slot_active'], batch['actor_slot']
        xy, since, is_placed = self._base(batch)
        batch_size, players, length, _ = xy.shape
        dt = self.frame_step / self.fps

        # the actor at the decision frame as the dataset has him (the origin of the target deltas), not his place in the scene
        reference = batch['xy'][torch.arange(batch_size, device=self.device), actor_slot, -1]
        relative = (xy - reference[:, None, None, :]) / self.relative_scale
        position = xy / torch.tensor(self.half_range, device=xy.device)
        velocity = torch.zeros_like(xy)
        velocity[:, :, 1:] = (xy[:, :, 1:] - xy[:, :, :-1]) / dt / self.velocity_scale

        # the frames whose position the network may read: the seen ones, the placed ones, all of them (PFF's estimates in)
        if self.variant != 'point':
            mask = (is_observed if self.variant == 'visible' else is_placed)[..., None].to(xy.dtype)
            pair = torch.zeros_like(mask)
            pair[:, :, 1:] = mask[:, :, 1:] * mask[:, :, :-1]
            relative, position, velocity = relative * mask, position * mask, velocity * pair

        def by_frame(values: torch.Tensor) -> torch.Tensor:
            return values[:, :, None].expand(batch_size, players, length)

        slots = torch.arange(players, device=xy.device)[None, :].expand(batch_size, players)
        is_teammate, active = by_frame(slots < self.slots_per_team), by_frame(is_active)
        flags = torch.stack([is_observed, active, is_teammate, ~is_teammate, by_frame(slots == actor_slot[:, None])], dim=-1)
        staleness = torch.log1p(since) / math.log1p(self.max_since)

        parts = [relative, position, velocity, flags.to(xy.dtype), staleness[..., None]]
        if self.variant == 'causal_v':
            # the velocity at the last sighting before the window, on the frames where he still stands there
            is_prior_frame = is_placed & ~(is_observed.to(torch.float32).cumsum(dim=-1) > 0)
            is_known = by_frame(torch.isfinite(batch['prior_v']).all(dim=-1)) & is_prior_frame
            known = is_known[..., None].to(xy.dtype)
            parts += [torch.nan_to_num(batch['prior_v'], nan=0.0)[:, :, None, :] / self.velocity_scale * known, known]
        features = torch.cat(parts, dim=-1) * active[..., None].to(xy.dtype)

        return torch.cat([features, by_frame(batch['players'][..., -1])[..., None].to(xy.dtype)], dim=-1)

    @staticmethod
    def _gaussian_log_prob(parameters: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Log density of a bivariate Gaussian: mean (2), log scales (2), correlation (1)."""
        mean, log_scale = parameters[..., :2], parameters[..., 2:4].clamp(-5.0, 3.0)
        correlation = 0.95 * torch.tanh(parameters[..., 4])

        z = (delta - mean) / torch.exp(log_scale)
        one = 1 - correlation ** 2

        return (-(z[..., 0] ** 2 - 2 * correlation * z[..., 0] * z[..., 1] + z[..., 1] ** 2) / (2 * one)
                - log_scale.sum(dim=-1) - 0.5 * torch.log(one) - math.log(2 * math.pi))

    def _carry_log_prob(self, parameters: torch.Tensor, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The polar carry: log length mean (1), log scale (1), direction (2, cos and sin unnormalised), log concentration at
        the mean length (1), its slope by the standardised log length (1).

        The log density in (dx, dy) = log p(log L) + log p(theta | L) - 2 log L, the same units as a Gaussian; and for a
        failed dribble, where the opponent took the ball and he wanted at least as far, log P(L >= l) (a probability, no
        Jacobian) + log p(theta | l).
        """
        min_length = self.min_carry_length / self.delta_scale
        mean, log_scale = parameters[..., 0], parameters[..., 1].clamp(-5.0, 3.0)
        direction = torch.atan2(parameters[..., 3], parameters[..., 2])

        # the floor: a carry of zero length has no direction, and -2 log L would blow up
        log_length = torch.log(delta.norm(dim=-1).clamp(min=min_length))
        angle = torch.atan2(delta[..., 1], delta[..., 0])
        z = (log_length - mean) / torch.exp(log_scale)

        concentration = torch.exp((parameters[..., 4] + parameters[..., 5] * z).clamp(-5.0, 5.0))
        # log I0(k) = log i0e(k) + k
        angle_log_prob = (concentration * (torch.cos(angle - direction) - 1) - torch.log(torch.special.i0e(concentration))
                          - math.log(2 * math.pi))
        # a carry of no length (12% of StatsBomb's: the next event at the same point) has no direction, atan2(0, 0) = 0
        # would teach 'forward': its angle term out
        angle_log_prob = angle_log_prob * (delta.norm(dim=-1) >= min_length)

        length_log_prob = -0.5 * z ** 2 - log_scale - 0.5 * math.log(2 * math.pi)
        # log P(Z >= z) = log(erfc(z / sqrt 2) / 2): log_ndtr has no MPS kernel; z capped, the tail far past 8 sd is flat
        survival = torch.log(torch.erfc(z.clamp(-8.0, 8.0) / math.sqrt(2.0)).clamp(min=1e-30)) - math.log(2.0)

        return length_log_prob + angle_log_prob - 2 * log_length, survival + angle_log_prob

    def _forward(self, batch: dict) -> dict:
        """The log likelihoods of the heads by row (parts) and the predictions of the batch."""
        features = self._features(batch)
        output = self.net(features, batch['is_slot_active'], batch['actor_slot'], batch['context'], batch['is_candidate'],
                          batch['players'][..., :-1])

        receiver = batch['receiver_slot'][:, None]
        height = output['height'].gather(1, receiver).squeeze(-1)

        # the pass point: the candidate relative to the actor at the decision (relative_x, relative_y), in delta_scale units,
        # + the offset; the scale floor of 1 m, an over-sure Gaussian blows up the tail
        anchor = features[:, :, -1, 0:2] * (self.relative_scale / self.delta_scale)
        log_scale = output['pass'][..., 2:4].clamp(min=math.log(1.0 / self.delta_scale))
        pass_by = torch.cat([output['pass'][..., :2] + anchor, log_scale, output['pass'][..., 4:]], dim=-1)
        log_by = self._gaussian_log_prob(pass_by, batch['pass_delta'][:, None, :])
        # log p(point | intended receiver), so receiver + pass = log p(receiver, point); a pass without a receiver label
        # takes the mixture sum_r p(r) p(point | r)
        marginal = torch.logsumexp(output['receiver'] + log_by, dim=1)
        conditional = log_by.gather(1, receiver).squeeze(-1)

        carry, carry_lower = self._carry_log_prob(output['carry'], batch['carry_delta'])

        parts = {'intention': output['intention'].gather(1, batch['intention'][:, None]).squeeze(-1) * batch['is_intention'],
                 'receiver': output['receiver'].gather(1, receiver).squeeze(-1) * batch['is_receiver_target'],
                 'height': -nn.functional.binary_cross_entropy_with_logits(height, batch['is_high'], reduction='none')
                           * batch['is_height_target'],
                 'pass': torch.where(batch['is_receiver_target'], conditional, marginal) * batch['is_pass_target'],
                 'carry': carry * batch['is_carry_target'] + carry_lower * batch['is_carry_lower']}

        # the points: that of the most likely receiver; the median length along the mean direction
        top = output['receiver'].argmax(dim=1)
        pass_point = pass_by[torch.arange(len(top), device=self.device), top, :2]
        direction = torch.atan2(output['carry'][:, 3], output['carry'][:, 2])
        carry_point = torch.exp(output['carry'][:, :1]) * torch.stack([torch.cos(direction), torch.sin(direction)], dim=-1)

        return {'parts': parts, 'intention': output['intention'].exp(), 'receiver': output['receiver'].exp(),
                'high': torch.sigmoid(height), 'pass_point': pass_point, 'carry_point': carry_point}

    def _loss(self, parts: dict) -> torch.Tensor:
        return -sum(weight * parts[head] for head, weight in self.head_weights.items()).mean()

    def evaluate(self, data: dict) -> tuple[dict, pd.DataFrame]:
        """The metrics and the predictions by row: the probabilities, the losses of the heads off their targets are NaN."""
        self.net.eval()
        outputs = []
        with torch.no_grad():
            for rows in torch.arange(len(data['intention'])).split(self.batch_size):
                output = self._forward(self._batch(data, rows))
                output |= {f'{name}_nll': -output['parts'][name] for name in ('pass', 'carry')}
                outputs.append({name: values.cpu() for name, values in output.items() if name != 'parts'})
        output = {name: torch.cat([part[name] for part in outputs]).numpy() for name in outputs[0]}
        data = {name: values.numpy() for name, values in data.items()}

        probabilities = output['intention'].astype('float64')
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        # the masked restarts (throw-ins, corners, goal kicks, kickoffs) are never trained and always a pass
        probabilities[~data['is_intention']] = np.eye(len(self.intentions))[self.intentions.index('PASS')]

        rows = np.arange(len(probabilities))
        is_target, slot = data['is_receiver_target'], data['receiver_slot']
        predictions = pd.DataFrame({'intention_id': data['intention_id'], 'game_id': data['game_id']}
                                   | {f'p_{name.lower()}': probabilities[:, i] for i, name in enumerate(self.intentions)})
        predictions['p_receiver'] = np.where(is_target, output['receiver'][rows, slot], np.nan)
        predictions['is_receiver_top1'] = is_target & (output['receiver'].argmax(axis=1) == slot)
        predictions['top_receiver_id'] = data['slot_player_id'][rows, output['receiver'].argmax(axis=1)]
        high, is_high = np.clip(output['high'].astype('float64'), 1e-6, 1 - 1e-6), data['is_high']
        predictions['height_nll'] = np.where(data['is_height_target'],
                                             -(is_high * np.log(high) + (1 - is_high) * np.log(1 - high)), np.nan)
        for name in ('pass', 'carry'):
            is_target = data[f'is_{name}_target']
            miss = np.linalg.norm(output[f'{name}_point'] - data[f'{name}_delta'], axis=-1) * self.delta_scale
            predictions[f'{name}_point_error_m'] = np.where(is_target, miss, np.nan)
            predictions[f'{name}_point_nll'] = np.where(is_target, output[f'{name}_nll'], np.nan)
        predictions['is_intention'] = data['is_intention']

        truth, probabilities = data['intention'][data['is_intention']], probabilities[data['is_intention']]
        metrics = {'intention_logloss': log_loss(truth, probabilities, labels=range(len(self.intentions))),
                   'accuracy': (probabilities.argmax(axis=1) == truth).mean(),
                   'macro_f1': f1_score(truth, probabilities.argmax(axis=1), average='macro'),
                   'receiver_logloss': -np.log(np.clip(predictions['p_receiver'], 1e-12, None)).mean(),
                   'receiver_top1': predictions.loc[data['is_receiver_target'], 'is_receiver_top1'].mean(),
                   'height_logloss': predictions['height_nll'].mean()}
        metrics |= {column: predictions[column].mean() for column in ('pass_point_error_m', 'pass_point_nll',
                                                                      'carry_point_error_m', 'carry_point_nll')}

        return metrics, predictions

    def _build(self) -> None:
        """The network with fresh weights."""
        context_number = len(self.context_columns) + len(self.possession_columns)
        self.net = LateFusionActorNet(len(self.feature_names), [self.feature_names.index(name) for name in self.relation_names],
                                      context_number, list(range(len(self.context_columns), context_number)), self.routes,
                                      self.hidden).to(self.device)

    def load_saved(self) -> None:
        """The weights of the trained model of the fold; ready for evaluate."""
        self._build()
        self.net.load_state_dict(torch.load(self.model_path, map_location=self.device))

    def _train(self, train: dict) -> None:
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.schedule_epochs)
        generator = torch.Generator().manual_seed(self.seed)

        states = []
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            start, losses = time.time(), []
            for rows in torch.randperm(len(train['intention']), generator=generator).split(self.batch_size):
                loss = self._loss(self._forward(self._batch(train, rows))['parts'])

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                optimizer.step()

                losses.append(loss.item())
            scheduler.step()
            print(f'epoch {epoch}: train loss {np.mean(losses):.4f}, {time.time() - start:.0f} s', flush=True)

            states.append({name: values.detach().cpu().clone() for name, values in self.net.state_dict().items()})
            states = states[-self.averaged_epochs:]

        self.net.load_state_dict({name: torch.stack([state[name] for state in states]).mean(dim=0) for name in states[0]})

    def fit(self) -> dict:
        """Train on the other folds, print the metrics of the fold, save the model and the predictions."""
        torch.manual_seed(self.seed)
        print(f'\n{self.model_path.stem}, device: {self.device}')

        train, evaluation = self.load('train'), self.load('eval')
        self._build()
        self._train(train)
        metrics, predictions = self.evaluate(evaluation)
        print(', '.join(f'{name} {value:.4f}' for name, value in metrics.items()), flush=True)

        os.makedirs(self.model_path.parent, exist_ok=True)
        torch.save(self.net.state_dict(), self.model_path)
        save_feather(predictions, self.predictions_path)

        return metrics
