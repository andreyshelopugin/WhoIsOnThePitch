import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
from matplotlib.path import Path as Polygon

from config import config
from utils.functions import save_feather

pd.set_option('display.width', 2000)


class PffStatsBombPositions(object):
    """The player locations of PFF against StatsBomb and its 360 frames. Read by StatsBomb360Fix.

    passes_check     the actor of every pass against the start of the StatsBomb pass
    actions_check    the same for the carries, shots and clearances
    opponents_check  the opponents StatsBomb names at an event (pressure, tackle, aerial): are they near the actor in PFF
    keepers_check    the goalkeepers PFF did not see against the goalkeepers of the 360 frame
    Only the games with consistent tracking (TrackingConsistency).
    """

    def __init__(self):

        self.sb_data_dir = Path('preprocessing/statsbomb') / 'data'
        self.matched_passes_path = 'data/pff_statsbomb_passes_wc2022.csv'

        self.passes_check_path = 'experiments/results/call_pff_sb_360_check_54.csv'
        self.actions_check_path = 'experiments/results/call_pff_sb_actions_check.csv'
        self.opponents_check_path = 'experiments/results/call_sb_opponents_check.csv'
        self.keepers_check_path = 'experiments/results/call_sb_keepers_check.csv'
        self.swaps_path = 'data/pff/pff_sb_opponent_swaps.feather'
        self.moves_path = 'data/pff/pff_sb_keeper_moves.feather'

        self.keys = ['game_id', 'event_time', 'player_id']

        self.sb_passes = ['Pass', 'RecoveryPass', 'InterceptionPass', 'DuelRecoveryPass', 'DuelInterceptionPass',
                          'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff', 'ThrowInFailed']
        self.sb_actions = {'CARRY': ['Carry', 'StayCarry', 'WalkCarry', 'Dribble'], 'SHOT': ['Shot'],
                           'CLEARANCE': ['Clearance']}

        self.period_start_minute = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}
        self.sign_options = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        self.max_time_gap = 1.5
        self.frame_max_distance = 5.0

        # opponents_check
        self.far_distance, self.near_distance, self.opponents_max_time_gap = 10.0, 5.0, 1.5
        self.swap_radius = 3.0
        self.opponent_columns = {'pressure_player_id1': 'pressure', 'pressure_player_id2': 'pressure',
                                 'pressure_player_id3': 'pressure', 'tackle_player_id': 'tackle',
                                 'dribble_past_player_id': 'dribbled past', '50_50_player_id': '50/50',
                                 'aerial_lost_player_id': 'aerial', 'foul_player_id': 'foul'}
        self.period_start_seconds = {1: 0.0, 2: 45 * 60.0, 3: 90 * 60.0, 4: 105 * 60.0}

        # keepers_check
        self.keeper_max_distance = 5.0

    @staticmethod
    def _to_absolute(x, y, signs):
        """From the frame of the actor (the centre is 0) to the StatsBomb metres (0..105 x 0..68)."""
        return 52.5 + signs[0] * np.asarray(x), 34 + signs[1] * np.asarray(y)

    @staticmethod
    def _min_distances(points: np.ndarray, others: np.ndarray) -> np.ndarray:
        """The distance from every point to the nearest of the others; NaN if there are none."""
        if not len(others) or not len(points):
            return np.full(len(points), np.nan)
        return np.hypot(*(points[:, None, :] - others[None, :, :]).transpose(2, 0, 1)).min(axis=1)

    @staticmethod
    def _consistent_games() -> set:
        consistency = pd.read_feather(config.data['pff']['tracking_consistency'], columns=['game_id', 'is_broken'])
        return set(consistency.loc[~consistency['is_broken'], 'game_id'])

    def _frames_360(self, sb: pd.DataFrame, columns: list[str]) -> tuple[dict, dict]:
        """The visible area and the players of the 360 frames, by the StatsBomb event id."""
        coords = feather.read_table(self.sb_data_dir / 'preprocessed_coords.feather', columns=columns)
        coords = coords.filter(pc.is_in(coords['id'], value_set=pa.array(sb['id'].unique()))).to_pandas()
        areas = {i: Polygon(np.array(list(v), dtype=float)) for i, v in coords.drop_duplicates('id')[['id', 'visible_area']].itertuples(index=False)}
        frames = {i: part for i, part in coords.drop(columns='visible_area').groupby('id')}
        return areas, frames

    def _axis_signs(self, pairs: list) -> dict:
        """The signs of x and y for each team that bring the PFF actors nearest to the StatsBomb ball."""
        fit = pd.DataFrame([{'team': pff_row.team, 'k': k,
                             'd': np.hypot(
                                 *np.subtract(self._to_absolute(pff_row.actor_x_frame, pff_row.actor_y_frame, s), (sb_row.ball_x, sb_row.ball_y)))}
                            for pff_row, sb_row in pairs for k, s in enumerate(self.sign_options)])
        return fit.groupby(['team', 'k'])['d'].median().groupby('team').idxmin().map(lambda i: self.sign_options[i[1]]).to_dict()

    def _frame_features(self, pff_row, sign, frame, polygon, start: np.ndarray) -> dict:
        """How well the PFF frame matches StatsBomb.

        start_id, start_gap, start_visible: the teammate nearest to the StatsBomb point of the action.
        frame_n, frame_ok: the seen players inside the 360 area and the share of them with a 360 player nearby.
        """
        row = {}
        columns = ['player_id', 'x', 'y', 'is_visible']
        mates = pd.DataFrame([r for r in pff_row.frame_offensive_players if r['x'] is not None], columns=columns)
        opponents = pd.DataFrame([r for r in pff_row.frame_defensive_players if r['x'] is not None], columns=columns)
        if len(mates):
            xy = np.column_stack(self._to_absolute(mates['x'], mates['y'], sign))
            gaps = np.hypot(*(xy - start).T)
            k = int(np.argmin(gaps))
            row.update(start_id=mates['player_id'].iloc[k], start_gap=float(gaps[k]),
                       start_visible=bool(mates['is_visible'].iloc[k]))
        if frame is not None:
            match = []
            for players, is_mate in ((mates, True), (opponents, False)):
                players = players.loc[players['is_visible'] == True]
                if not len(players):
                    continue
                xy = np.column_stack(self._to_absolute(players['x'], players['y'], sign))
                seen = np.array([polygon.contains_point(point) for point in xy])
                own = frame.loc[frame['is_teammate'] == is_mate, ['coord_x', 'coord_y']].to_numpy()
                if seen.any():
                    match.append(self._min_distances(xy[seen], own))
            if match:
                match = np.concatenate(match)
                row.update(frame_n=len(match), frame_ok=float((match <= self.frame_max_distance).mean()))
        return row

    def passes_check(self) -> pd.DataFrame:
        """The passes; experiments/results/call_pff_sb_360_check_54.csv. d_actor: the actor to the start of the pass, m."""
        keys = self.keys
        consistent = self._consistent_games()

        matched = pd.read_csv(self.matched_passes_path, usecols=keys + ['period', 't', 'team', 'sb_match_id', 'sb_player'])
        matched = matched.loc[matched['sb_match_id'].notna() & matched['sb_player'].notna() & matched['game_id'].isin(consistent)]

        pff = pd.read_feather(config.data['pff']['intentions'],
                              columns=keys + ['actor_x_frame', 'actor_y_frame', 'frame_offensive_players',
                                              'frame_defensive_players']).drop_duplicates(keys)

        sb = pd.read_feather(self.sb_data_dir / 'preprocessed_events.feather',
                             columns=['match_id', 'id', 'period', 't', 'player', 'event', 'ball_x', 'ball_y', 'pass_end_x',
                                      'pass_end_y', 'pass_outcome'])
        sb = sb.loc[sb['event'].isin(self.sb_passes) & sb['match_id'].isin(set(matched['sb_match_id'].astype(int)))]
        sb['sb_t'] = sb['t'] / 1000 - sb['period'].map(self.period_start_minute) * 60
        areas, frames = self._frames_360(sb, ['id', 'visible_area', 'is_teammate', 'coord_x', 'coord_y'])

        rows = []
        games = matched['game_id'].nunique()
        for number, (game_id, part) in enumerate(matched.groupby('game_id')):
            events = sb.loc[sb['match_id'] == int(part['sb_match_id'].iloc[0])]
            part = part.merge(pff, on=keys, how='inner', validate='1:1')
            pairs = []
            for pff_row in part.itertuples():
                same = events.loc[(events['period'] == pff_row.period) & (events['player'] == pff_row.sb_player)]
                if not len(same):
                    continue
                gaps = np.abs(same['sb_t'].to_numpy() - pff_row.t)
                k = int(np.argmin(gaps))
                if gaps[k] <= self.max_time_gap:
                    pairs.append((pff_row, same.iloc[k]))
            if not pairs:
                continue
            team_signs = self._axis_signs(pairs)
            for pff_row, sb_row in pairs:
                sign = team_signs[pff_row.team]
                start = np.array([sb_row.ball_x, sb_row.ball_y])
                frame, polygon = frames.get(sb_row.id), areas.get(sb_row.id)
                end = np.array([sb_row.pass_end_x, sb_row.pass_end_y])
                row = {'game_id': game_id, 'event_time': pff_row.event_time, 'player_id': pff_row.player_id, 'period': pff_row.period,
                       'is_complete': pd.isna(sb_row.pass_outcome), 'has_360': frame is not None,
                       'is_visible': bool(polygon.contains_point(end)) if polygon is not None and np.isfinite(end).all() else np.nan,
                       'sign_x': sign[0], 'sign_y': sign[1], 'sb_x': sb_row.ball_x, 'sb_y': sb_row.ball_y,
                       'end_x': sb_row.pass_end_x, 'end_y': sb_row.pass_end_y, 'sb_id': sb_row.id}
                if np.isfinite(pff_row.actor_x_frame):
                    row['d_actor'] = float(np.hypot(*np.subtract(self._to_absolute(pff_row.actor_x_frame, pff_row.actor_y_frame, sign), start)))
                row.update(self._frame_features(pff_row, sign, frame, polygon, start))
                rows.append(row)
            print(f'game {game_id} ({number + 1} / {games}): {len(pairs):,} of {len(part):,} passes, signs {team_signs}', flush=True)

        table = pd.DataFrame(rows)
        table.to_csv(self.passes_check_path, index=False)
        print(f'{len(table):,} passes -> {self.passes_check_path}')

        return table

    def actions_check(self) -> pd.DataFrame:
        """The carries, shots and clearances; experiments/results/call_pff_sb_actions_check.csv."""
        keys = self.keys
        matched = pd.read_csv(self.matched_passes_path,
                              usecols=keys + ['period', 't', 'sb_match_id', 'sb_player', 'receiver_player_id', 'sb_recipient'])
        matched = matched.loc[matched['sb_match_id'].notna()]
        names = pd.concat([matched[['player_id', 'sb_player']].set_axis(['player_id', 'name'], axis=1),
                           matched[['receiver_player_id', 'sb_recipient']].set_axis(['player_id', 'name'], axis=1)]).dropna()
        names = names.groupby('player_id')['name'].agg(lambda s: s.mode().iloc[0]).to_dict()
        shift = (matched['event_time'] - matched['t']).groupby([matched['game_id'], matched['period']]).median().to_dict()
        match_ids = matched.groupby('game_id')['sb_match_id'].first().astype(int).to_dict()

        consistent = self._consistent_games()
        pff = feather.read_table(config.data['pff']['intentions'],
                                 columns=keys + ['period', 'team', 'intention', 'actor_x_frame', 'actor_y_frame', 'is_video_missing',
                                                 'is_blind_frame', 'frame_offensive_players', 'frame_defensive_players'])
        pff = pff.filter(pc.is_in(pff['intention'], value_set=pa.array(list(self.sb_actions)))).to_pandas()
        pff = pff.loc[pff['game_id'].isin(consistent)
                      & ~(pff['is_video_missing'].fillna(False).astype(bool) | pff['is_blind_frame'].fillna(False).astype(bool))]
        pff = pff.drop_duplicates(keys)
        pff['sb_name'] = pff['player_id'].map(names)

        sb = pd.read_feather(self.sb_data_dir / 'preprocessed_events.feather',
                             columns=['match_id', 'id', 'period', 't', 'player', 'team', 'event', 'ball_x', 'ball_y'])
        sb = sb.loc[sb['event'].isin(sum(self.sb_actions.values(), [])) & sb['ball_x'].notna() & sb['match_id'].isin(set(match_ids.values()))]
        sb['sb_t'] = sb['t'] / 1000 - sb['period'].map(self.period_start_minute) * 60
        areas, frames = self._frames_360(sb, ['id', 'visible_area', 'is_teammate', 'is_actor', 'coord_x', 'coord_y'])
        print(f'{len(pff):,} PFF actions, {len(sb):,} StatsBomb events, {len(frames):,} 360 frames', flush=True)

        rows = []
        for game_id, part in pff.groupby('game_id'):
            if game_id not in match_ids:
                continue
            events = sb.loc[sb['match_id'] == match_ids[game_id]]
            pairs = []
            for pff_row in part.itertuples():
                same = events.loc[(events['period'] == pff_row.period) & (events['player'] == pff_row.sb_name)
                                  & events['event'].isin(self.sb_actions[pff_row.intention])]
                if not len(same) or (game_id, pff_row.period) not in shift:
                    continue
                gaps = np.abs(same['sb_t'].to_numpy() + shift[(game_id, pff_row.period)] - pff_row.event_time)
                k = int(np.argmin(gaps))
                if gaps[k] <= self.max_time_gap:
                    pairs.append((pff_row, same.iloc[k]))
            if not pairs:
                continue
            team_signs = self._axis_signs(pairs)
            for pff_row, sb_row in pairs:
                sign = team_signs[pff_row.team]
                start = np.array([sb_row.ball_x, sb_row.ball_y])
                row = {'game_id': game_id, 'event_time': pff_row.event_time, 'player_id': pff_row.player_id, 'intention': pff_row.intention,
                       'sb_event': sb_row.event, 'sb_x': sb_row.ball_x, 'sb_y': sb_row.ball_y, 'sign_x': sign[0], 'sign_y': sign[1],
                       'sb_id': sb_row.id,
                       'd_actor': float(np.hypot(*np.subtract(self._to_absolute(pff_row.actor_x_frame, pff_row.actor_y_frame, sign), start)))}
                frame, polygon = frames.get(sb_row.id), areas.get(sb_row.id)
                row.update(self._frame_features(pff_row, sign, frame, polygon, start))
                rows.append(row)
            print(f'game {game_id}: {len(pairs):,} of {len(part):,} matched, signs {team_signs}', flush=True)

        table = pd.DataFrame(rows)
        table.to_csv(self.actions_check_path, index=False)
        print(self.actions_check_path)

        return table

    def opponents_check(self, is_write_swaps: bool = False) -> pd.DataFrame:
        """The opponents named by StatsBomb who stand far from the actor in PFF while one other opponent is next to him.

        Their ids are mixed up; with is_write_swaps they go to data/pff/pff_sb_opponent_swaps.feather.
        Run on the frames before these swaps, after them there is nothing to find.
        """
        names = pd.read_csv(self.matched_passes_path,
                            usecols=['game_id', 'sb_match_id', 'period', 'event_time', 't', 'player_id', 'sb_player',
                                     'target_player_id', 'sb_recipient'])
        games = names[['game_id', 'sb_match_id']].dropna().drop_duplicates().astype('int64')
        period_start = (names['event_time'] - names['t']).groupby([names['game_id'], names['period']]).median()
        pairs = pd.concat([names[['game_id', 'player_id', 'sb_player']],
                           names[['game_id', 'target_player_id', 'sb_recipient']].set_axis(
                               ['game_id', 'player_id', 'sb_player'], axis=1)]).dropna()
        pairs = (pairs.groupby(['game_id', 'player_id', 'sb_player']).size().rename('n').reset_index()
                 .sort_values('n', ascending=False).drop_duplicates(['game_id', 'player_id']))
        pff_id = {(g, name): int(p) for g, p, name in pairs[['game_id', 'player_id', 'sb_player']].to_numpy()}

        sb = pd.read_feather(self.sb_data_dir / 'preprocessed_events.feather',
                             columns=['match_id', 'period', 't', 'event', 'player', 'player_id'] + list(self.opponent_columns))
        sb_name = sb.drop_duplicates('player_id').set_index('player_id')['player'].to_dict()
        sb = sb.loc[sb[list(self.opponent_columns)].notna().any(axis=1)]

        consistency = pd.read_feather(config.data['pff']['tracking_consistency'], columns=['game_id', 'is_broken'])
        broken = set(consistency.loc[consistency['is_broken'], 'game_id'])
        events = pd.read_feather(config.data['pff']['intentions'],
                                 columns=['intention_id', 'game_id', 'period', 'event_time', 'player_id', 'intention',
                                          'actor_fix', 'is_frame_broken', 'is_blind_frame', 'frame_offensive_players',
                                          'frame_defensive_players'])
        events = events.loc[~events['is_frame_broken'] & ~events['is_blind_frame'] & ~events['game_id'].isin(broken)]

        rows, no_event = [], 0
        for game_id, match_id in games.to_numpy():
            game_events = events.loc[events['game_id'] == game_id]
            for sb_row in sb.loc[sb['match_id'] == match_id].itertuples(index=False):
                actor = pff_id.get((game_id, sb_row.player))
                start = period_start.get((game_id, sb_row.period), np.nan)
                same = game_events.loc[(game_events['period'] == sb_row.period) & (game_events['player_id'] == actor)]
                gap = (same['event_time'] - start - (sb_row.t / 1000 - self.period_start_seconds.get(sb_row.period, np.nan))).abs()
                if not len(same) or not gap.min() <= self.opponents_max_time_gap:
                    no_event += 1
                    continue
                event = same.loc[gap.idxmin()]
                mates = pd.DataFrame(list(event['frame_offensive_players']))
                opponents = pd.DataFrame(list(event['frame_defensive_players']))
                actor_row = mates.loc[mates['player_id'] == event['player_id']]
                if not len(actor_row) or not len(opponents):
                    continue
                distances = np.hypot(opponents['x'] - float(actor_row['x'].iloc[0]), opponents['y'] - float(actor_row['y'].iloc[0]))
                seen = distances.where(opponents['is_visible'].astype(bool))
                named = [(column, getattr(sb_row, column) if column[0] != '5' else sb_row[list(sb.columns).index(column)])
                         for column in self.opponent_columns]
                named = [(self.opponent_columns[c], pff_id.get((game_id, sb_name.get(v)))) for c, v in named if pd.notna(v)]
                ids = {p for _, p in named if p is not None}
                for anchor, player_id in named:
                    opponent = opponents.loc[opponents['player_id'] == player_id]
                    if player_id is None or not len(opponent):
                        continue
                    # the rank among the opponents, without the other named ones
                    others = distances.loc[~opponents['player_id'].isin(ids - {player_id})]
                    rows.append({'game_id': game_id, 'intention_id': event['intention_id'], 'intention': event['intention'],
                                 'actor_fix': event['actor_fix'], 'sb_event': sb_row.event, 'anchor': anchor,
                                 'n_named': len(ids), 'opponent_id': player_id,
                                 'is_visible': bool(opponent['is_visible'].iloc[0]), 'd': float(distances.loc[opponent.index[0]]),
                                 'rank': int((others < distances.loc[opponent.index[0]]).sum()) + 1,
                                 'd_nearest': float(seen.min()) if seen.notna().any() else np.nan,
                                 'nearest_id': int(opponents.loc[seen.idxmin(), 'player_id']) if seen.notna().any() else -1,
                                 'n_within': int((seen <= self.swap_radius).sum()),
                                 'is_nearest_named': bool(seen.notna().any()
                                                          and opponents.loc[seen.idxmin(), 'player_id'] in ids)})

        table = pd.DataFrame(rows)
        table['is_far'] = table['d'] > self.far_distance
        table['is_swap'] = table['is_far'] & (table['d_nearest'] <= self.near_distance) & ~table['nearest_id'].isin([-1])
        os.makedirs(os.path.dirname(self.opponents_check_path), exist_ok=True)
        table.to_csv(self.opponents_check_path, index=False)
        print(f'{len(table):,} named opponents at {table["intention_id"].nunique():,} intentions of the 54 games '
              f'({no_event:,} StatsBomb events without a PFF intention within {self.opponents_max_time_gap} s); seen {table["is_visible"].mean():.1%}')
        seen = table.loc[table['is_visible']]

        certain = seen.loc[seen['is_far'] & (seen['intention'] != 'CARRY') & (seen['actor_fix'] != 'moved')
                           & (seen['d_nearest'] <= self.swap_radius) & (seen['n_within'] == 1) & ~seen['is_nearest_named']]
        certain = certain.drop_duplicates('intention_id')[['intention_id', 'game_id', 'intention', 'anchor', 'opponent_id',
                                                           'nearest_id', 'd', 'd_nearest']]
        print(f'the certain swaps: {len(certain):,} intentions, {certain["intention"].value_counts().to_dict()}, '
              f'by the anchor {certain["anchor"].value_counts().to_dict()}')
        if is_write_swaps:
            save_feather(certain, self.swaps_path)
            print(f'written {self.swaps_path}')

        return certain

    def keepers_check(self, is_write_moves: bool = False) -> pd.DataFrame:
        """The unseen PFF goalkeepers who stand far from the 360 goalkeeper of the same side.

        With is_write_moves they go to data/pff/pff_sb_keeper_moves.feather.
        """
        keys = self.keys
        columns = keys + ['sb_id', 'sign_x', 'sign_y']
        checks = pd.concat([pd.read_csv(self.passes_check_path, usecols=columns),
                            pd.read_csv(self.actions_check_path, usecols=columns)])
        checks = checks.dropna(subset=['sb_id']).drop_duplicates(keys)
        checks['sb_id'] = checks['sb_id'].astype('int64')

        coords = pd.read_feather(self.sb_data_dir / 'preprocessed_coords.feather',
                                 columns=['id', 'is_teammate', 'is_gk', 'coord_x', 'coord_y'])
        coords = coords.loc[coords['is_gk'] & coords['id'].isin(set(checks['sb_id']))]
        print(f'{coords["id"].nunique():,} matched actions have a keeper in the 360 '
              f'({coords.duplicated(["id", "is_teammate"]).sum()} twice on a side, dropped)')
        coords = coords.drop_duplicates(['id', 'is_teammate'], keep=False)

        keepers = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'player_id', 'position'])
        keepers = set(map(tuple, keepers.loc[keepers['position'] == 'GK', ['game_id', 'player_id']].astype('int64').to_numpy()))

        events = pd.read_feather(config.data['pff']['intentions'],
                                 columns=['intention_id'] + keys + ['intention', 'state', 'actor_fix', 'is_frame_broken',
                                                                    'frame_offensive_players', 'frame_defensive_players'])

        events = (events
                  .loc[~events['is_frame_broken']]
                  .merge(checks, on=keys, validate='m:1')
                  .merge(coords.rename(columns={'id': 'sb_id'}), on='sb_id', validate='m:m'))

        rows = []
        for event in events.itertuples(index=False):
            side = event.frame_offensive_players if event.is_teammate else event.frame_defensive_players
            keeper = [p for p in side if (int(event.game_id), int(p['player_id'])) in keepers]
            if len(keeper) != 1:
                continue
            keeper = keeper[0]
            # to the StatsBomb metres, as in _to_absolute
            x, y = 52.5 + event.sign_x * keeper['x'], 34 + event.sign_y * keeper['y']
            rows.append({'intention_id': event.intention_id, 'game_id': event.game_id, 'intention': event.intention, 'state': event.state,
                         'actor_fix': event.actor_fix, 'player_id': int(keeper['player_id']), 'is_own_keeper': event.is_teammate,
                         'is_actor': int(keeper['player_id']) == int(event.player_id), 'is_visible': bool(keeper['is_visible']),
                         'd': float(np.hypot(x - event.coord_x, y - event.coord_y)),
                         'point_x': event.sign_x * (event.coord_x - 52.5), 'point_y': event.sign_y * (event.coord_y - 34.0),
                         'pff_goal_m': float(52.5 - abs(keeper['x'])), 'sb_goal_m': float(52.5 - abs(event.coord_x - 52.5))})

        table = pd.DataFrame(rows)
        os.makedirs(os.path.dirname(self.keepers_check_path), exist_ok=True)
        table.to_csv(self.keepers_check_path, index=False)

        print(f'{len(table):,} keepers at {table["intention_id"].nunique():,} intentions; PFF sees him in '
              f'{table["is_visible"].mean():.1%}')

        estimated = table.loc[~table['is_visible'] & ~table['is_actor']]

        # a 360 goalkeeper on the wrong half is a wrong label
        is_own_half = np.where(estimated['is_own_keeper'], estimated['point_x'] < 0, estimated['point_x'] > 0)

        moves = estimated.loc[(estimated['d'] > self.keeper_max_distance) & is_own_half,
        ['intention_id', 'game_id', 'player_id', 'is_own_keeper', 'point_x', 'point_y', 'd']]

        print(f'estimated by PFF, in the 360: {len(estimated):,}; > {self.keeper_max_distance:.0f} m off: {len(moves):,}')
        if is_write_moves:
            save_feather(moves, self.moves_path)
            print(f'written {self.moves_path}')

        return moves
