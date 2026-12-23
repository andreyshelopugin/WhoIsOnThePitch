from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import config
from utils.functions import save_feather


class StatsBombLabels(object):
    """The targets of the network by StatsBomb: the labels and the context of every row, then the pass point.

    relabel
        Our intention rows paired with the StatsBomb decisions: the StatsBomb label, frame and fixes on them.

        The network keeps the rows of intentions (the context, the receiver,
        the pass and carry points are built there), and what PFF gets wrong is taken from StatsBomb.
            the pair       the same game, period and actor (PFF player_id), the nearest StatsBomb decision within match_seconds
                           seconds of the PFF mark, one to one
            the label      the StatsBomb intention (StatsBombDecisions.decisions; on the 54 games it differs from ours on ~10% of
                           the keep-or-release decisions)
            the frame      the StatsBomb frame (LEAD before the StatsBomb mark), the end of the tracking window
            the actor      StatsBombTracks.actor_360: pff, 360 (the 360 actor point, PFF lost him) or drop
        A row with no pair, or with the actor dropped, is out (is_kept False). The track swaps (data/pff/sb_track_swaps.feather)
        are read by TrackingHistory itself.
            the new rows   the lost first touch: StatsBomb "received and carried" where PFF has the release only (the pair of
                           our pass is StatsBomb's release after the carry, their first touch stays alone, ~5% of their
                           decisions). A copy of our release row of the same spell (the context, the player lists the slots
                           are matched by), intention CARRY, the window ending at the StatsBomb frame of the receipt, the carry
                           target from the StatsBomb receipt point to the release point, no pass target
        Out: data/pff/intentions_sb.feather (intentions of the kept rows with the StatsBomb label, plus the new rows; window_frame_id, actor_source,
        actor_x, actor_y on every row) for TrackingHistory and the network.

    pass_target
        The pass point on the StatsBomb base (StatsBomb is the truth, the receiver too).

        The pass point of IntentionPreprocessor._pass_targets is built at PFF's target. Here it is built again at the receiver
        of the network (StatsBomb's recipient, PFF's target where StatsBomb has none), from the
        tracking the network reads (tracking_history_sb: the window ending at the StatsBomb frame, the swaps undone):
            the base       the receiver at the last frame + his velocity (the last 0.2 s of his track) x the flight,
                           the flight = the distance / the ball speed of the StatsBomb height, at most max_flight s
            the lead       PassLead again: LightGBM (Huber) on the gap reception - base, out of fold by game (folds_number), learned
                           on the clean receptions: a pass with a StatsBomb recipient whose next on-ball event is his, within
                           reception_seconds seconds; the reception is the StatsBomb point of that event (the ball as he takes it)
            the point      base + lead, as a delta from the actor at the last frame (the reference of the network)
        A pass with no receiver in the slots of his team, or no track for him or the actor, is censored.
        In: data/pff/intentions_sb.feather (StatsBombLabels.relabel), data/pff/tracking_history_sb, data/pff/sb_decisions.feather,
        data/pff/sb_decisions_tracks.feather (fa, fb), the StatsBomb events. Out: intentions_sb.feather with
        pass_target_delta_x, pass_target_delta_y, is_pass_target_censored rewritten on the passes, pass_lead_sb.feather.
    """

    def __init__(self):

        self.sb_events_path = 'preprocessing/statsbomb/data/preprocessed_events.feather'
        self.split_path = 'config/split_games.csv'
        self.names_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'
        self.decisions_path = 'data/pff/sb_decisions.feather'
        self.tracks_path = 'data/pff/sb_decisions_tracks.feather'
        self.actor_path = 'data/pff/sb_actor_fix.feather'
        self.players_number_path = 'data/pff/sb_players_number.feather'
        self.history_folder = Path(config.data['pff']['tracking_history'] + '_sb')

        self.intentions_path = 'data/pff/intentions_sb.feather'
        self.pass_lead_path = 'data/pff/pass_lead_sb.feather'

        # relabel: seconds between our row and its StatsBomb decision, between a new row and the one it copies
        self.match_seconds = 1.5
        self.copy_seconds = 10.0
        self.kickoff_lead = 9  # frames, 0.3 s
        self.restart_events = {'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff'}
        self.incoming_columns = ['is_incoming', 'in_ground', 'in_low', 'in_high', 'in_head', 'in_deflected']

        # pass_target
        self.fps = 29.97
        self.velocity_frames = 6
        # the ball speed by the StatsBomb height (1 ground, 2 low, 3 high), m/s: PassLead's of PFF (standard 18, floated 13)
        self.ball_speed = {1: 18.0, 2: 17.0, 3: 14.0}
        self.max_flight = 1.5
        self.reception_seconds = 3.0
        self.folds_number = 8
        self.slots_per_team = 11
        self.on_ball = {'Receipt', 'Carry', 'StayCarry', 'WalkCarry', 'HandCarry', 'DribbleCarry', 'Dribble', 'Pass', 'RecoveryPass',
                        'InterceptionPass', 'Shot', 'Clearance', 'Miscontrol', 'Dispossessed', 'BallRecovery', 'ControlRecovery',
                        'FailedRecovery', 'Shield', 'GoalkeeperBallCollected', 'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff'}

        self.params = {
            'objective': 'huber',
            'n_estimators': 3000,
            'learning_rate': 0.03,
            'num_leaves': 31,
            'min_child_samples': 50,
            'reg_lambda': 10.0,
            'colsample_bytree': 0.8,
            'subsample': 0.8,
            'subsample_freq': 1,
            'max_bin': 63,
            'verbose': -1,
            # the same trees on every run: the threads do not change the order of the sums
            'deterministic': True,
            'force_row_wise': True,
        }
        self.features = ['release', 'release_angle', 'release_dx', 'release_dy', 'flight', 'target_x', 'target_y', 'target_v_x',
                         'target_v_y', 'target_speed', 'run_vs_pass', 'is_target_visible', 'sb_height', 'is_head']

    def _pair(self, ours: pd.DataFrame, theirs: pd.DataFrame) -> pd.Series:
        """intention_id -> the index of the StatsBomb decision, the nearest in time, one to one."""
        candidates = ours.reset_index().merge(theirs.reset_index().rename(columns={'index': 'sb_index'}),
                                              on=['game_id', 'period', 'player_id'], suffixes=('', '_sb'), validate='many_to_many')
        candidates['gap'] = (candidates['event_time'] - candidates['video_time']).abs()
        candidates = candidates[candidates['gap'] <= self.match_seconds].sort_values('gap')

        used_ours, used_theirs, out = set(), set(), {}
        for row in candidates.itertuples():
            if row.intention_id in used_ours or row.sb_index in used_theirs:
                continue
            used_ours.add(row.intention_id)
            used_theirs.add(row.sb_index)
            out[row.intention_id] = row.sb_index

        return pd.Series(out, dtype='int64')

    def relabel(self) -> None:
        """The rows of the network with the StatsBomb labels; data/pff/intentions_sb.feather."""
        games = pd.read_csv(self.split_path)['game_id']
        ours = pd.read_feather(config.data['pff']['intentions'],
                               columns=['intention_id', 'game_id', 'period', 'event_time', 'player_id', 'intention', 'event',
                                        'frame_id', 'actor_x', 'actor_y'])
        ours = ours[ours['game_id'].isin(games)].dropna(subset=['player_id']).astype({'player_id': 'int64'})

        theirs = pd.read_feather(self.decisions_path).dropna(subset=['player_id', 'frame_id', 'video_time'])
        theirs = theirs.astype({'player_id': 'int64'})
        actor = pd.read_feather(self.actor_path)
        theirs = theirs.merge(actor, on=['game_id', 'sb_id'], how='left', validate='one_to_one')

        pairs = self._pair(ours.set_index('intention_id')[['game_id', 'period', 'event_time', 'player_id']].rename_axis('intention_id'),
                           theirs[['game_id', 'period', 'video_time', 'player_id']])

        out = ours[['intention_id', 'game_id', 'intention', 'event']].copy()
        matched = theirs.loc[pairs.to_numpy()].set_index(pairs.index)
        for column, name in (('sb_id', 'sb_id'), ('intention', 'sb_intention'), ('frame_id', 'window_frame_id'),
                             ('actor_source', 'actor_source'), ('actor_x', 'actor_x'), ('actor_y', 'actor_y')):
            out[name] = out['intention_id'].map(matched[column])

        out['is_paired'] = out['sb_id'].notna()
        out['is_kept'] = out['is_paired'] & (out['actor_source'] != 'drop')
        # a kickoff of PFF with no StatsBomb pair is kept as it is (StatsBomb's kickoff at the start of a
        # period has no PFF frame yet, 116 of 266; PFF does not mislabel a kickoff): a pass, its own actor point, the window
        # ending kickoff_lead frames before PFF's mark (PFF marks 150-300 ms after the kick, the data audit)
        # (only those PFF has a frame for: 27 of 181 have none, no video)
        has_frame = out['intention_id'].map(ours.set_index('intention_id')['frame_id']).notna()
        is_kickoff = ~out['is_paired'] & (out['event'] == 'KICKOFF') & has_frame
        kickoffs = ours.set_index('intention_id').loc[out.loc[is_kickoff, 'intention_id']]
        out.loc[is_kickoff, 'sb_intention'] = 'PASS'
        out.loc[is_kickoff, 'window_frame_id'] = (kickoffs['frame_id'] - self.kickoff_lead).to_numpy()
        out.loc[is_kickoff, 'actor_source'] = 'pff'
        out.loc[is_kickoff, 'actor_x'] = kickoffs['actor_x'].to_numpy()
        out.loc[is_kickoff, 'actor_y'] = kickoffs['actor_y'].to_numpy()
        out.loc[is_kickoff, 'is_kept'] = True
        print(f'kickoffs of PFF with no StatsBomb pair kept: {int(is_kickoff.sum()):,}')
        out['is_relabelled'] = out['is_kept'] & (out['sb_intention'] != out['intention'])

        print(f"{len(out):,} rows of {out['game_id'].nunique()} games: paired {out['is_paired'].mean():.1%}, "
              f"kept {out['is_kept'].mean():.1%}, relabelled {out['is_relabelled'].mean():.1%} of all, "
              f"the actor by 360 {(out['actor_source'] == '360').mean():.1%}; "
              f"StatsBomb decisions with no row of ours {1 - len(pairs) / len(theirs):.1%}")
        kept = out[out['is_kept']]
        print(pd.crosstab(kept['intention'], kept['sb_intention']).to_string())

        # the new rows (every carry of a spell is a decision): a StatsBomb carry with no row of ours (the
        # lost first touch, a carry after a carry), a copy of the nearest row of ours of the same player paired within
        # copy_seconds seconds (the context, the player lists the slots are matched by), the window at the StatsBomb frame
        flips = pd.read_feather(self.tracks_path, columns=['game_id', 'sb_id', 'fa', 'fb'])
        theirs = theirs.merge(flips, on=['game_id', 'sb_id'], how='left', validate='one_to_one')
        # an open-play pass, clearance or shot PFF missed is a new row too; the
        # restarts are not (their flags and the mask go by PFF's event)
        is_open = (theirs['intention'] == 'CARRY') | ~theirs['sb_event'].isin(self.restart_events)
        lost = theirs[is_open & ~theirs.index.isin(pairs.to_numpy()) & (theirs['actor_source'] != 'drop')]
        paired = theirs.loc[pairs.to_numpy(), ['game_id', 'period', 'player_id', 'video_time']].assign(intention_id=pairs.index)
        candidates = lost[['game_id', 'period', 'player_id', 'video_time']].reset_index().merge(
            paired, on=['game_id', 'period', 'player_id'], suffixes=('', '_ours'), validate='many_to_many')
        candidates['gap'] = (candidates['video_time'] - candidates['video_time_ours']).abs()
        candidates = candidates[candidates['gap'] <= self.copy_seconds].sort_values('gap').drop_duplicates('index')
        lost = lost.loc[candidates['index'].to_numpy()]
        copy_of = candidates['intention_id'].astype('int64')

        full = pd.read_feather(config.data['pff']['intentions'])
        full = full[full['game_id'].isin(games)].set_index('intention_id')
        new = full.loc[copy_of.to_numpy()].reset_index()
        start = int(full.index.max()) + 1
        new['intention_id'] = np.arange(start, start + len(new))
        new['intention'] = lost['intention'].to_numpy()
        new['event'] = np.where(lost['intention'].to_numpy() != 'CARRY', 'SB_' + lost['intention'].to_numpy(),
                                np.where(lost['is_after_carry'].to_numpy(), 'SB_CARRY', 'SB_FIRST_TOUCH'))
        new['is_open_play'] = True
        new['is_pass_target_censored'] = True
        new[['pass_target_delta_x', 'pass_target_delta_y']] = np.nan
        new['window_frame_id'] = lost['frame_id'].to_numpy()
        new['actor_source'] = lost['actor_source'].to_numpy()
        new['actor_x'], new['actor_y'] = lost['actor_x'].to_numpy(), lost['actor_y'].to_numpy()
        new['sb_id'] = lost['sb_id'].to_numpy()

        kept = full.loc[out.loc[out['is_kept'], 'intention_id'].to_numpy()].reset_index()
        fix = out.set_index('intention_id').loc[kept['intention_id']]
        kept['intention'] = fix['sb_intention'].to_numpy()
        for column in ('window_frame_id', 'actor_source', 'actor_x', 'actor_y', 'sb_id'):
            kept[column] = fix[column].to_numpy()
        # the carry point is StatsBomb's on every carry (StatsBombDecisions.decisions carry_dx, carry_dy: to the
        # next on-ball event), the PFF ball is noisy. In the metres of PFF along the attack: fa, fb the pitch flips
        # the StatsBomb recipient -> the PFF player: the StatsBomb id -> the name (the events), the name -> the PFF id of
        # the game (names_path)
        sb_names = (pd.read_feather(self.sb_events_path, columns=['match_id', 'player_id', 'player']).dropna()
                    .drop_duplicates(['match_id', 'player_id']).rename(columns={'player_id': 'recipient_id', 'player': 'sb_player_r'})
                    .astype({'recipient_id': 'float64'}))
        names = (pd.read_csv(self.names_path, usecols=['game_id', 'player_id', 'sb_player'])
                 .dropna().drop_duplicates(['game_id', 'sb_player'])
                 .rename(columns={'player_id': 'receiver_pff_id', 'sb_player': 'sb_player_r'}))
        theirs['recipient_id'] = theirs['recipient_id'].astype('float64')
        theirs = (theirs.merge(sb_names, on=['match_id', 'recipient_id'], how='left', validate='many_to_one')
                  .merge(names, on=['game_id', 'sb_player_r'], how='left', validate='many_to_one'))
        print(f"the StatsBomb recipient mapped to PFF {theirs['receiver_pff_id'].notna().sum() / theirs['recipient_id'].notna().sum():.1%}")
        by_id = theirs.set_index(['game_id', 'sb_id'])
        players_number = pd.read_feather(self.players_number_path)
        match_of = theirs.groupby('game_id')['match_id'].first()
        for frame in (kept, new):
            key = pd.MultiIndex.from_arrays([frame['game_id'], frame['sb_id']])
            sb = by_id.reindex(key)
            is_carry = (frame['intention'] == 'CARRY').to_numpy()
            sign = frame['attack_sign'].to_numpy()
            dx = sb['carry_dx'].to_numpy() * sb['fa'].to_numpy() * sign
            dy = sb['carry_dy'].to_numpy() * sb['fb'].to_numpy() * sign
            frame.loc[is_carry, 'carry_target_delta_x'] = dx[is_carry]
            frame.loc[is_carry, 'carry_target_delta_y'] = dy[is_carry]
            is_lost = sb['is_lost'].fillna(False).astype(bool).to_numpy()
            # a carry whose spell ends in his own throw-in or corner (the ball knocked out): the end is where the play
            # stopped, not where he wanted. A free kick he won ends at the foul (StatsBombDecisions.decisions), kept
            is_lost = is_lost | sb['sb_release'].isin({'Throw-in', 'Corner'}).to_numpy()
            frame.loc[is_carry, 'is_carry_target_censored'] = (is_lost | ~np.isfinite(dx) | ~np.isfinite(dy))[is_carry]
            # a failed dribble: where the opponent took the ball, at least as far as he wanted
            frame['is_carry_target_lower'] = sb['is_carry_lower'].fillna(False).astype(bool).to_numpy() & is_carry
            # the incoming pass, StatsBomb's (StatsBombDecisions.decisions): its height in three, a header, a deflection
            for column in self.incoming_columns:
                frame[column] = sb[column].fillna(0.0).astype('float32').to_numpy()
            # the receiver by StatsBomb first (sb_receiver_id, the PFF player_id of the StatsBomb
            # recipient), PFF second (LateFusionNet), neither -> censored
            frame['sb_receiver_id'] = sb['receiver_pff_id'].to_numpy(dtype='float64')
            # the previous action by StatsBomb, in place of PFF's
            for column in ('prev_action_time', 'is_prev_same_team', 'is_prev_same_player'):
                values = sb['sb_' + column].to_numpy()
                frame[column] = np.where(np.isfinite(values), values, frame[column].to_numpy())
            # the restart by StatsBomb (its event of the decision), PFF's for a row with no pair (its kickoffs)
            frame['sb_event'] = sb['sb_event'].to_numpy()
            # the players on the pitch by StatsBomb (StatsBombDecisions.players_number: red cards, a man off for an
            # injury until he is back), own minus the opponent's; PFF's count stuck on a PLAYER_OFF with no PLAYER_ON. The
            # clock: StatsBomb's of the decision, else the row's minute and second (both of the period)
            clock = np.where(np.isfinite(sb['sb_t'].to_numpy(dtype='float64')), sb['sb_t'].to_numpy(dtype='float64'),
                             frame['minute'].to_numpy() * 60.0 + frame['second'].to_numpy())
            at = pd.DataFrame({'match_id': frame['game_id'].map(match_of).to_numpy(), 'period': frame['period'].to_numpy(),
                               't': clock, 'order': np.arange(len(frame))}).sort_values('t')
            at = pd.merge_asof(at, players_number.sort_values('t'), on='t', by=['match_id', 'period'], direction='backward')
            at = at.sort_values('order')
            home, away = at['home_players'].fillna(11).to_numpy(), at['away_players'].fillna(11).to_numpy()
            is_home = frame['is_home'].astype(bool).to_numpy()
            frame['players_number_difference'] = np.where(is_home, home - away, away - home).astype('float32')
            # where the ball was at the previous on-ball event, metres from the ball now, along the attack
            # (as the carry point); none (the first event of a period): 0 and is_prev_ball_known 0
            prev_dx = sb['sb_prev_dx'].to_numpy() * sb['fa'].to_numpy() * sign
            prev_dy = sb['sb_prev_dy'].to_numpy() * sb['fb'].to_numpy() * sign
            is_known = np.isfinite(prev_dx) & np.isfinite(prev_dy)
            frame['is_prev_ball_known'] = is_known.astype('float32')
            frame['prev_ball_dx'] = np.where(is_known, prev_dx, 0.0).astype('float32')
            frame['prev_ball_dy'] = np.where(is_known, prev_dy, 0.0).astype('float32')

        # which restart, for the context of the network; the new rows are open play. By StatsBomb's
        # event of the decision (PFF agreed on 99% of its restarts, StatsBomb is the truth), PFF's event for a row with no
        # StatsBomb pair (the kickoffs of PFF); is_open_play: no restart. is_masked_restart: the restarts that are always a
        # pass (a throw-in, a corner, a goal kick, a kickoff; not a corner shot), the mask of the intention in LateFusionNet
        by_sb = {'is_corner': {'Corner', 'CornerShot'}, 'is_free_kick': {'FreeKick', 'FreeKickShot'}, 'is_kickoff': {'KickOff'},
                 'is_goal_kick': {'GoalKick'}, 'is_throw_in': {'Throw-in'}}
        by_pff = {'is_corner': 'CORNER', 'is_free_kick': 'FREE_KICK', 'is_kickoff': 'KICKOFF', 'is_goal_kick': 'GOAL_KICK',
                  'is_throw_in': 'THROW_IN'}
        masked = {'Throw-in', 'Corner', 'GoalKick', 'KickOff'}
        for frame in (kept, new):
            is_paired = frame['sb_event'].notna().to_numpy()
            for column, events in by_sb.items():
                from_pff = frame['event'].astype(str).str.startswith(by_pff[column]).to_numpy()
                frame[column] = np.where(is_paired, frame['sb_event'].isin(events).to_numpy(), from_pff).astype('float32')
            frame['is_open_play'] = frame[list(by_sb)].sum(axis=1).to_numpy() == 0
            from_pff = frame['event'].isin(['THROW_IN', 'CORNER_CROSS', 'CORNER_PASS', 'GOAL_KICK', 'KICKOFF']).to_numpy()
            frame['is_masked_restart'] = np.where(is_paired, frame['sb_event'].isin(masked).to_numpy(), from_pff)
        print(f"restarts by StatsBomb: masked {int(kept['is_masked_restart'].sum() + new['is_masked_restart'].sum()):,}, "
              f"free kicks {int(kept['is_free_kick'].sum() + new['is_free_kick'].sum()):,}")
        intentions = pd.concat([kept, new], ignore_index=True).sort_values(['game_id', 'period', 'event_time']).reset_index(drop=True)
        save_feather(intentions, self.intentions_path)
        print(f"new rows (the lost first touch, CARRY) {len(new):,}; {self.intentions_path}: {len(intentions):,} rows, "
              f"{intentions['intention'].value_counts(normalize=True).round(3).to_dict()}")

    @staticmethod
    def _receivers(passes: pd.DataFrame) -> pd.Series:
        """The receiver of the network: StatsBomb's, PFF's target where StatsBomb has none."""
        key = ['game_id', 'event_time', 'actor_id_raw']
        targets = (pd.read_feather(config.data['pff']['preprocessed_events'], columns=['game_id', 'event_time', 'player_id', 'target_player_id'])
                   .dropna(subset=['target_player_id']).rename(columns={'player_id': 'actor_id_raw'}).drop_duplicates(key))
        pff = passes[key].merge(targets, how='left', on=key, validate='many_to_one')['target_player_id'].to_numpy(dtype='float64')
        # a row of StatsBomb alone is a copy of a neighbour: PFF's target by its event_time is the neighbour's
        pff = np.where(passes['event'].astype(str).str.startswith('SB_').to_numpy(), np.nan, pff)
        sb = passes['sb_receiver_id'].to_numpy(dtype='float64')

        return pd.Series(np.where(np.isfinite(sb), sb, pff), index=passes.index)

    def _scene(self, passes: pd.DataFrame, receiver: pd.Series) -> pd.DataFrame:
        """The actor and the receiver at the last frame of the window, the receiver's velocity, in the attack's metres."""
        out = pd.DataFrame(np.nan, index=passes.index, columns=['ref_x', 'ref_y', 'target_x', 'target_y', 'target_v_x',
                                                                'target_v_y', 'is_target_visible'])
        by_id = pd.Series(passes.index, index=passes['intention_id'].to_numpy())
        dt = self.velocity_frames / self.fps

        for game_id in passes['game_id'].unique():
            path = self.history_folder / f'{game_id}.npz'
            if not path.exists():
                continue
            # every array once: an npz unpacks it again at every access
            history = dict(np.load(path))
            ids = history['intention_id']
            is_ours = np.isin(ids, by_id.index)
            for i in np.flatnonzero(is_ours):
                row = by_id[ids[i]]
                actor = int(history['actor_slot'][i])
                if actor < 0:
                    continue
                xy, known = history['xy'][i], history['is_known'][i]
                if known[actor, -1]:
                    out.loc[row, ['ref_x', 'ref_y']] = xy[actor, -1]
                slots = np.flatnonzero((history['slot_player_id'][i, :self.slots_per_team] == receiver[row])
                                       & history['is_slot_active'][i, :self.slots_per_team])
                slots = slots[slots != actor]
                if not len(slots) or not known[slots[0], -1]:
                    continue
                k = slots[0]
                out.loc[row, ['target_x', 'target_y']] = xy[k, -1]
                out.loc[row, 'is_target_visible'] = float(history['is_visible'][i, k, -1])
                # no track behind the last point (a hidden player at PFF's point): no run
                velocity = (xy[k, -1] - xy[k, -1 - self.velocity_frames]) / dt if known[k, -1 - self.velocity_frames] else np.zeros(2)
                out.loc[row, ['target_v_x', 'target_v_y']] = velocity

        return out

    def _receptions(self, passes: pd.DataFrame) -> pd.DataFrame:
        """The StatsBomb point where the recipient takes the ball, in the attack's metres; NaN off the clean receptions."""
        decisions = pd.read_feather(self.decisions_path, columns=['game_id', 'match_id', 'sb_id', 'recipient_id'])
        flips = pd.read_feather(self.tracks_path, columns=['game_id', 'sb_id', 'fa', 'fb'])
        events = pd.read_feather(self.sb_events_path, columns=['match_id', 'index', 'id', 'period', 'minute', 'second', 'player_id',
                                                               'event', 'ball_x', 'ball_y', 'pass_height', 'body_part'])
        events = events.sort_values(['match_id', 'index']).reset_index(drop=True)
        on_ball = events[events['event'].isin(self.on_ball)].copy()
        seconds = on_ball['minute'] * 60 + on_ball['second']
        is_same = (on_ball['match_id'].shift(-1) == on_ball['match_id']) & (on_ball['period'].shift(-1) == on_ball['period'])
        on_ball['next_player_id'] = on_ball['player_id'].shift(-1).where(is_same)
        on_ball['next_x'], on_ball['next_y'] = on_ball['ball_x'].shift(-1), on_ball['ball_y'].shift(-1)
        on_ball['next_gap'] = (seconds.shift(-1) - seconds).where(is_same)

        decisions['sb_id'] = decisions['sb_id'].astype('float64')
        flips['sb_id'] = flips['sb_id'].astype('float64')
        events['id'] = events['id'].astype('float64')

        passes = passes.assign(sb_id=passes['sb_id'].astype('float64'))

        out = (passes[['game_id', 'sb_id', 'attack_sign']].reset_index()
               .merge(decisions, on=['game_id', 'sb_id'], how='left', validate='many_to_one')
               .merge(flips, on=['game_id', 'sb_id'], how='left', validate='many_to_one')
               .merge(on_ball.rename(columns={'id': 'sb_id'})[['match_id', 'sb_id', 'next_player_id', 'next_x', 'next_y',
                                                               'next_gap', 'pass_height', 'body_part']],
                      on=['match_id', 'sb_id'], how='left', validate='many_to_one')
               .set_index('index'))

        is_clean = ((out['next_player_id'] == out['recipient_id'])
                    & out['recipient_id'].notna()
                    & (out['next_gap'] <= self.reception_seconds))

        sign = out['attack_sign']

        out['reception_x'] = ((out['next_x'] - 52.5) * out['fa'] * sign).where(is_clean)
        out['reception_y'] = ((out['next_y'] - 34.0) * out['fb'] * sign).where(is_clean)
        out['sb_height'] = out['pass_height'].where(out['pass_height'].isin([1, 2, 3]))
        out['is_head'] = (out['body_part'] == 'Head').astype('float64')

        return out[['reception_x', 'reception_y', 'sb_height', 'is_head']]

    def pass_target(self) -> None:
        """The pass point of intentions_sb.feather at the receiver of the network; data/pff/pass_lead_sb.feather."""
        intentions = pd.read_feather(self.intentions_path)
        is_pass = (intentions['intention'] == 'PASS').to_numpy()
        passes = intentions[is_pass].copy()

        receiver = self._receivers(passes)
        passes = passes.join(self._scene(passes, receiver)).join(self._receptions(passes))

        passes['release_dx'] = passes['target_x'] - passes['ref_x']
        passes['release_dy'] = passes['target_y'] - passes['ref_y']
        passes['release'] = np.hypot(passes['release_dx'], passes['release_dy'])
        passes['release_angle'] = np.arctan2(passes['release_dy'], passes['release_dx'])
        passes['target_speed'] = np.hypot(passes['target_v_x'], passes['target_v_y'])
        passes['run_vs_pass'] = np.cos(np.arctan2(passes['target_v_y'], passes['target_v_x']) - passes['release_angle'])
        speed = passes['sb_height'].map(self.ball_speed).fillna(self.ball_speed[1])
        passes['flight'] = np.clip(passes['release'] / speed, 0, self.max_flight)
        passes['base_x'] = passes['target_x'] + passes['target_v_x'] * passes['flight']
        passes['base_y'] = passes['target_y'] + passes['target_v_y'] * passes['flight']
        passes['residual_x'] = passes['reception_x'] - passes['base_x']
        passes['residual_y'] = passes['reception_y'] - passes['base_y']

        is_usable = passes[['ref_x', 'ref_y', 'base_x', 'base_y']].notna().all(axis=1).to_numpy()
        is_clean = is_usable & passes[['residual_x', 'residual_y']].notna().all(axis=1).to_numpy()
        print(f"{len(passes):,} passes: the receiver known {receiver.notna().mean():.1%}, in the slots with a track "
              f"{is_usable.mean():.1%}, clean receptions {is_clean.sum():,}")

        callbacks = [lgb.early_stopping(200, verbose=False)]
        correction = {axis: np.zeros(len(passes)) for axis in ('x', 'y')}
        folds = GroupKFold(n_splits=self.folds_number).split(passes, groups=passes['game_id'])
        for fold, (train_index, test_index) in enumerate(folds):
            train = passes.iloc[train_index[is_clean[train_index]]]
            test = passes.iloc[test_index]

            # early stopping on one game fold of the training part
            fit_index, valid_index = next(GroupKFold(n_splits=self.folds_number - 1).split(train, groups=train['game_id']))
            train, valid = train.iloc[fit_index], train.iloc[valid_index]

            for axis in ('x', 'y'):
                x_train, y_train = train[self.features], train[f'residual_{axis}']
                x_valid, y_valid = valid[self.features], valid[f'residual_{axis}']

                model = lgb.LGBMRegressor(**self.params)
                model.fit(x_train, y_train, eval_X=x_valid, eval_y=y_valid, callbacks=callbacks)
                correction[axis][test_index] = model.predict(test[self.features], num_iteration=model.best_iteration_)

            print(f'fold {fold}: {model.best_iteration_} trees', flush=True)

        passes['pass_lead_x'], passes['pass_lead_y'] = correction['x'], correction['y']
        miss_base = np.hypot(passes['residual_x'], passes['residual_y'])[is_clean]
        miss_lead = np.hypot(passes['residual_x'] - passes['pass_lead_x'], passes['residual_y'] - passes['pass_lead_y'])[is_clean]
        print(f"the clean receptions, the miss: base {miss_base.median():.2f} m median / {miss_base.mean():.2f} mean, "
              f"with the lead {miss_lead.median():.2f} / {miss_lead.mean():.2f}")

        # the old point (PFF's target) against the new one, on the passes both have
        old_x, old_y = passes['pass_target_delta_x'].copy(), passes['pass_target_delta_y'].copy()
        new_x = np.where(is_usable, passes['base_x'] + passes['pass_lead_x'] - passes['ref_x'], np.nan)
        new_y = np.where(is_usable, passes['base_y'] + passes['pass_lead_y'] - passes['ref_y'], np.nan)
        both = np.isfinite(old_x) & np.isfinite(new_x)
        print(f"against the PFF point on {both.sum():,} passes: median gap {np.hypot(old_x - new_x, old_y - new_y)[both].median():.2f} m, "
              f"corr x {np.corrcoef(old_x[both], new_x[both])[0, 1]:.3f}")

        # a point off any pitch (3 passes, dy 78-97 m, a broken track of the receiver or the actor): censored
        is_off = ~(np.abs(new_y) <= 75.0) | ~(np.hypot(new_x, new_y) <= 90.0)
        print(f"the pass point off the pitch, censored: {(is_usable & is_off).sum():,}")
        is_usable = is_usable & ~is_off
        new_x, new_y = np.where(is_usable, new_x, np.nan), np.where(is_usable, new_y, np.nan)
        intentions.loc[is_pass, 'pass_target_delta_x'] = new_x
        intentions.loc[is_pass, 'pass_target_delta_y'] = new_y
        intentions.loc[is_pass, 'is_pass_target_censored'] = ~is_usable
        save_feather(intentions, self.intentions_path)
        save_feather(passes[['intention_id', 'pass_lead_x', 'pass_lead_y']], self.pass_lead_path)
        print(f"{self.intentions_path}: the pass point of {is_usable.sum():,} passes, censored {(~is_usable).sum():,}")
