from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from config import config
from utils.functions import save_feather


class PffStatsBombPositions(object):
    """The player locations of PFF against StatsBomb and its 360 frames. Read by StatsBomb360Fix.

    passes_check     the actor of every pass against the start of the StatsBomb pass
    actions_check    the same for the carries, shots and clearances
    opponents_check  the opponents StatsBomb names at an event (pressure, tackle, aerial): are they near the actor in PFF
    keepers_check    the goalkeepers PFF did not see against the goalkeepers of the 360 frame

    Only the games with consistent tracking (TrackingConsistency). PFF: metres from the centre, the actor attacks to the
    right. StatsBomb: 0..105 x 0..68. sign_x, sign_y turn one into the other.
    """

    def __init__(self):

        self.sb_events_path = 'preprocessing/statsbomb/data/preprocessed_events.feather'
        self.sb_coords_path = 'preprocessing/statsbomb/data/preprocessed_coords.feather'
        self.matched_passes_path = 'data/pff_statsbomb_passes_wc2022.csv'

        self.passes_check_path = 'experiments/results/call_pff_sb_360_check_54.csv'
        self.actions_check_path = 'experiments/results/call_pff_sb_actions_check.csv'
        self.swaps_path = 'data/pff/pff_sb_opponent_swaps.feather'
        self.moves_path = 'data/pff/pff_sb_keeper_moves.feather'

        self.keys = ['game_id', 'event_time', 'player_id']

        self.sb_passes = ['Pass', 'RecoveryPass', 'InterceptionPass', 'DuelRecoveryPass', 'DuelInterceptionPass',
                          'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff', 'ThrowInFailed']

        # the StatsBomb event -> the intention of PFF
        self.sb_actions = {'Carry': 'CARRY', 'StayCarry': 'CARRY', 'WalkCarry': 'CARRY', 'Dribble': 'CARRY',
                           'Shot': 'SHOT', 'Clearance': 'CLEARANCE'}

        self.period_start_seconds = {1: 0, 2: 2700, 3: 5400, 4: 6300, 5: 7200}
        self.sign_options = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

        # the same action in the two sources, seconds
        self.max_time_gap = 1.5

        # a PFF player has a 360 player nearby, metres
        self.frame_max_distance = 5.0

        # opponents_check: the named opponent is farther than far_distance, another one is within swap_radius
        self.far_distance, self.swap_radius = 10.0, 3.0

        self.opponent_columns = {'pressure_player_id1': 'pressure', 'pressure_player_id2': 'pressure',
                                 'pressure_player_id3': 'pressure', 'tackle_player_id': 'tackle',
                                 'dribble_past_player_id': 'dribbled past', '50_50_player_id': '50/50',
                                 'aerial_lost_player_id': 'aerial', 'foul_player_id': 'foul'}

        # keepers_check
        self.keeper_max_distance = 5.0

        self.pair_columns = self.keys + ['sb_id', 'sb_x', 'sb_y', 'sign_x', 'sign_y', 'd_actor', 'start_id', 'start_gap',
                                         'start_visible', 'frame_n', 'frame_ok']

    @staticmethod
    def _consistent_games() -> pd.Series:
        consistency = pd.read_feather(config.data['pff']['tracking_consistency'], columns=['game_id', 'is_broken'])

        return consistency.loc[~consistency['is_broken'], 'game_id']

    def _read_matched(self) -> pd.DataFrame:
        """The passes of PFF with the names of StatsBomb."""
        columns = self.keys + ['period', 't', 'team', 'sb_match_id', 'sb_player', 'target_player_id', 'receiver_player_id',
                               'sb_recipient']

        matched = pd.read_csv(self.matched_passes_path, usecols=columns)

        return matched.dropna(subset=['sb_match_id']).astype({'sb_match_id': 'int64'})

    def _read_sb_events(self, columns: list[str]) -> pd.DataFrame:
        """The StatsBomb events; sb_t: the seconds of the period, as t of PFF."""
        sb = pd.read_feather(self.sb_events_path, columns=['match_id', 'period', 't', 'event', 'player'] + columns)

        return sb.assign(sb_t=sb['t'] / 1000 - sb['period'].map(self.period_start_seconds))

    @staticmethod
    def _period_starts(matched: pd.DataFrame) -> pd.DataFrame:
        """event_time of PFF at the start of every period: game_id, period, period_start."""
        starts = matched['event_time'] - matched['t']

        return starts.groupby([matched['game_id'], matched['period']]).median().rename('period_start').reset_index()

    @staticmethod
    def _to_sb(x, y, sign_x, sign_y) -> tuple:
        """From the PFF metres to the StatsBomb ones."""
        return 52.5 + sign_x * x, 34 + sign_y * y

    def _nearest_events(self, actions: pd.DataFrame, events: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        """Every PFF action with the nearest in time StatsBomb event of the same player.

        actions and events are of one game, sb_t is the time of both. Only the pairs within max_time_gap.
        """
        events = events.reset_index(drop=True)
        candidates = {key: part['sb_t'] for key, part in events.groupby(by)}

        nearest = []

        for key, t in zip(actions[by].itertuples(index=False, name=None), actions['sb_t']):
            gaps = (candidates[key] - t).abs() if key in candidates else pd.Series(dtype='float64')
            is_paired = gaps.min() <= self.max_time_gap

            nearest.append(gaps.idxmin() if is_paired else -1)

        nearest = np.array(nearest)
        is_paired = nearest >= 0

        events = events.drop(columns=by + ['sb_t']).iloc[nearest[is_paired]].reset_index(drop=True)

        return actions.loc[is_paired].reset_index(drop=True).join(events)

    def _add_signs(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """The signs of x and y for each team that bring the PFF actors nearest to the StatsBomb ball."""
        distances = {}

        for signs in self.sign_options:
            x, y = self._to_sb(pairs['actor_x_frame'], pairs['actor_y_frame'], *signs)
            distances[signs] = np.hypot(x - pairs['sb_x'], y - pairs['sb_y'])

        medians = pd.DataFrame(distances).groupby(pairs['team']).median()
        medians.columns = range(len(self.sign_options))

        signs = pairs['team'].map(medians.idxmin(axis=1))
        sign_x, sign_y = np.array(self.sign_options)[signs].T

        return pairs.assign(sign_x=sign_x, sign_y=sign_y)

    def _read_frames(self, sb_ids: pd.Series) -> dict:
        """The 360 frames by the StatsBomb event: the visible area, the points of the teammates and of the opponents."""
        coords = pd.read_feather(self.sb_coords_path, columns=['id', 'visible_area', 'is_teammate', 'coord_x', 'coord_y'])
        coords = coords.loc[coords['id'].isin(sb_ids)]

        frames = {}

        for sb_id, frame in coords.groupby('id'):
            area = np.array(list(frame['visible_area'].iloc[0]), dtype=float)
            points, is_teammate = frame[['coord_x', 'coord_y']].to_numpy(), frame['is_teammate'].to_numpy(dtype=bool)

            frames[sb_id] = {'area': Polygon(area), 'teammates': points[is_teammate], 'opponents': points[~is_teammate]}

        return frames

    def _players(self, players: list[dict], sign_x: int, sign_y: int) -> tuple[list, np.ndarray, np.ndarray]:
        """The players of a PFF frame: the ids, the StatsBomb metres [players, 2], who is seen."""
        players = [player for player in players if player['x'] is not None]

        ids = [player['player_id'] for player in players]
        points = [self._to_sb(player['x'], player['y'], sign_x, sign_y) for player in players]
        is_visible = [player['is_visible'] == True for player in players]

        return ids, np.array(points).reshape(-1, 2), np.array(is_visible, dtype=bool)

    @staticmethod
    def _min_distances(points: np.ndarray, others: np.ndarray) -> np.ndarray:
        """The distance from every point to the nearest of the others; NaN if there are none."""
        if not len(others):
            return np.full(len(points), np.nan)

        return np.hypot(*(points[:, None] - others[None]).T).min(axis=0)

    def _frame_features(self, pair, frame: dict | None) -> dict:
        """How well the PFF frame matches StatsBomb.

        start_id, start_gap, start_visible: the teammate nearest to the StatsBomb point of the action.
        frame_n, frame_ok: the seen players inside the 360 area and the share of them with a 360 player nearby.
        """
        features = {}

        ids, teammates, is_teammate_seen = self._players(pair.frame_offensive_players, pair.sign_x, pair.sign_y)
        _, opponents, is_opponent_seen = self._players(pair.frame_defensive_players, pair.sign_x, pair.sign_y)

        if ids:
            gaps = np.hypot(teammates[:, 0] - pair.sb_x, teammates[:, 1] - pair.sb_y)
            nearest = gaps.argmin()

            features |= {'start_id': ids[nearest], 'start_gap': gaps[nearest], 'start_visible': is_teammate_seen[nearest]}

        if frame is None:
            return features

        distances = []

        for points, side in ((teammates[is_teammate_seen], 'teammates'), (opponents[is_opponent_seen], 'opponents')):
            if len(points):
                inside = points[frame['area'].contains_points(points)]
                distances += self._min_distances(inside, frame[side]).tolist()

        if distances:
            is_near = np.array(distances) <= self.frame_max_distance
            features |= {'frame_n': len(distances), 'frame_ok': is_near.mean()}

        return features

    def _check_pairs(self, pairs: pd.DataFrame, frames: dict) -> pd.DataFrame:
        """The pairs of one game with the signs, the distance of the actor and the features of the frame."""
        pairs = self._add_signs(pairs)

        x, y = self._to_sb(pairs['actor_x_frame'], pairs['actor_y_frame'], pairs['sign_x'], pairs['sign_y'])
        pairs['d_actor'] = np.hypot(x - pairs['sb_x'], y - pairs['sb_y'])

        features = [self._frame_features(pair, frames.get(pair.sb_id)) for pair in pairs.itertuples()]

        return pairs.join(pd.DataFrame(features))

    def _check_games(self, actions: pd.DataFrame, events: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        """The PFF actions against the StatsBomb events of the same match, game by game."""
        frames = self._read_frames(events['sb_id'])
        tables = []

        for (game_id, match_id), game in actions.groupby(['game_id', 'match_id']):
            pairs = self._nearest_events(game, events.loc[events['match_id'] == match_id].drop(columns='match_id'), by)

            if len(pairs):
                tables.append(self._check_pairs(pairs, frames))

        table = pd.concat(tables, ignore_index=True)

        print(f"{len(table):,} of {len(actions):,} actions in StatsBomb, {table['game_id'].nunique()} games, "
              f"the actor {table['d_actor'].median():.1f} m from the ball")

        return table

    def passes_check(self) -> pd.DataFrame:
        """The passes; experiments/results/call_pff_sb_360_check_54.csv. d_actor: the actor to the start of the pass, m."""
        matched = self._read_matched().dropna(subset=['sb_player'])
        matched = matched.loc[matched['game_id'].isin(self._consistent_games())]

        frames = pd.read_feather(config.data['pff']['intentions'],
                                 columns=self.keys + ['actor_x_frame', 'actor_y_frame', 'frame_offensive_players',
                                                      'frame_defensive_players'])

        passes = (matched[self.keys + ['period', 't', 'team', 'sb_match_id', 'sb_player']]
                  .rename(columns={'sb_match_id': 'match_id', 'sb_player': 'player', 't': 'sb_t'})
                  .merge(frames.drop_duplicates(self.keys), on=self.keys, how='inner', validate='1:1'))

        events = self._read_sb_events(['id', 'ball_x', 'ball_y', 'pass_end_x', 'pass_end_y'])

        events = (events
                  .loc[events['event'].isin(self.sb_passes) & events['match_id'].isin(passes['match_id'])]
                  .drop(columns=['t', 'event'])
                  .rename(columns={'id': 'sb_id', 'ball_x': 'sb_x', 'ball_y': 'sb_y', 'pass_end_x': 'end_x', 'pass_end_y': 'end_y'}))

        table = self._check_games(passes, events, by=['period', 'player'])
        table = table[self.pair_columns + ['period', 'end_x', 'end_y']]

        table.to_csv(self.passes_check_path, index=False)

        return table

    def actions_check(self) -> pd.DataFrame:
        """The carries, shots and clearances; experiments/results/call_pff_sb_actions_check.csv."""
        matched = self._read_matched()

        # the most frequent name of the player in StatsBomb
        passers = matched[['player_id', 'sb_player']].set_axis(['player_id', 'player'], axis=1)
        receivers = matched[['receiver_player_id', 'sb_recipient']].set_axis(['player_id', 'player'], axis=1)

        names = pd.concat([passers, receivers]).dropna()
        names = names.groupby('player_id')['player'].agg(lambda names: names.mode().iloc[0])

        match_ids = matched.drop_duplicates('game_id').set_index('game_id')['sb_match_id']

        actions = pd.read_feather(config.data['pff']['intentions'],
                                  columns=self.keys + ['period', 'team', 'intention', 'actor_x_frame', 'actor_y_frame',
                                                       'is_video_missing', 'is_blind_frame', 'frame_offensive_players',
                                                       'frame_defensive_players'])

        is_unseen = (actions['is_video_missing'] == True) | (actions['is_blind_frame'] == True)
        is_action = actions['intention'].isin(self.sb_actions.values())

        actions = (actions
                   .loc[is_action & ~is_unseen & actions['game_id'].isin(self._consistent_games())]
                   .drop_duplicates(self.keys)
                   .merge(self._period_starts(matched), on=['game_id', 'period'], validate='m:1'))

        actions['sb_t'] = actions['event_time'] - actions['period_start']
        actions['match_id'] = actions['game_id'].map(match_ids)
        actions['player'] = actions['player_id'].map(names)

        events = self._read_sb_events(['id', 'ball_x', 'ball_y'])
        events['intention'] = events['event'].map(self.sb_actions)

        is_same_action = events['intention'].notna() & events['ball_x'].notna() & events['match_id'].isin(actions['match_id'])

        events = (events
                  .loc[is_same_action]
                  .drop(columns='t')
                  .rename(columns={'id': 'sb_id', 'event': 'sb_event', 'ball_x': 'sb_x', 'ball_y': 'sb_y'}))

        table = self._check_games(actions, events, by=['period', 'player', 'intention'])
        table = table[self.pair_columns + ['intention', 'sb_event']]

        table.to_csv(self.actions_check_path, index=False)

        return table

    @staticmethod
    def _pff_ids(matched: pd.DataFrame) -> dict:
        """(match_id, StatsBomb name) -> PFF player_id, by the most frequent name in the passes of the game."""
        columns = ['match_id', 'player_id', 'name']

        passers = matched[['sb_match_id', 'player_id', 'sb_player']].set_axis(columns, axis=1)
        receivers = matched[['sb_match_id', 'target_player_id', 'sb_recipient']].set_axis(columns, axis=1)

        names = (pd.concat([passers, receivers])
                 .dropna()
                 .groupby(columns)
                 .size()
                 .rename('n')
                 .reset_index()
                 .sort_values('n', ascending=False)
                 .drop_duplicates(['match_id', 'player_id']))

        return {(match_id, name): int(player_id)
                for match_id, player_id, name in names[columns].itertuples(index=False)}

    def _opponent_swap(self, event) -> dict | None:
        """The named opponent far from the actor while exactly one other opponent, not a named one, is next to him.

        event.named: [(what StatsBomb names him for, PFF player_id)]. None: no such opponent.
        """
        actor = next((player for player in event.frame_offensive_players if player['player_id'] == event.player_id), None)

        if actor is None:
            return None

        distances = {player['player_id']: np.hypot(player['x'] - actor['x'], player['y'] - actor['y'])
                     for player in event.frame_defensive_players if player['is_visible']}

        named_ids = {player_id for _, player_id in event.named}
        near = [player_id for player_id, distance in distances.items() if distance <= self.swap_radius]

        if len(near) != 1 or near[0] in named_ids:
            return None

        for anchor, player_id in event.named:
            if distances.get(player_id, 0.0) > self.far_distance:
                return {'intention_id': event.intention_id, 'game_id': event.game_id, 'intention': event.intention,
                        'anchor': anchor, 'opponent_id': player_id, 'nearest_id': near[0], 'd': distances[player_id],
                        'd_nearest': distances[near[0]]}

        return None

    def opponents_check(self) -> pd.DataFrame:
        """The opponents whose ids PFF mixed up; data/pff/pff_sb_opponent_swaps.feather.

        Run on the frames before these swaps, after them there is nothing to find.
        """
        matched = self._read_matched()
        pff_ids = self._pff_ids(matched)

        intentions = pd.read_feather(config.data['pff']['intentions'],
                                     columns=['intention_id', 'game_id', 'period', 'event_time', 'player_id', 'intention',
                                              'actor_fix', 'is_frame_broken', 'is_blind_frame', 'frame_offensive_players',
                                              'frame_defensive_players'])

        is_seen = ~intentions['is_frame_broken'] & ~intentions['is_blind_frame']

        games = matched[['game_id', 'sb_match_id']].drop_duplicates().rename(columns={'sb_match_id': 'match_id'})

        intentions = (intentions
                      .loc[is_seen & intentions['game_id'].isin(self._consistent_games())]
                      .merge(games, on='game_id', validate='m:1')
                      .merge(self._period_starts(matched), on=['game_id', 'period'], validate='m:1'))

        intentions['sb_t'] = intentions['event_time'] - intentions['period_start']

        sb = self._read_sb_events(['player_id'] + list(self.opponent_columns))
        sb_names = sb.drop_duplicates('player_id').set_index('player_id')['player'].to_dict()

        sb['player_id'] = [pff_ids.get(key) for key in zip(sb['match_id'], sb['player'])]
        sb = sb.loc[sb[list(self.opponent_columns)].notna().any(axis=1) & sb['player_id'].notna()]

        sb['named'] = [[(anchor, pff_ids.get((event['match_id'], sb_names.get(event[column]))))
                        for column, anchor in self.opponent_columns.items() if pd.notna(event[column])]
                       for event in sb.to_dict('records')]

        sb = sb[['match_id', 'period', 'player_id', 'sb_t', 'named']].astype({'player_id': intentions['player_id'].dtype})

        swaps = []

        for match_id, events in sb.groupby('match_id'):
            game = intentions.loc[intentions['match_id'] == match_id].drop(columns='match_id')
            pairs = self._nearest_events(events, game, by=['period', 'player_id'])

            # a carry has no single moment, a moved actor is not at his own point
            pairs = pairs.loc[(pairs['intention'] != 'CARRY') & (pairs['actor_fix'] != 'moved')]

            swaps += [self._opponent_swap(event) for event in pairs.itertuples()]

        swaps = pd.DataFrame([swap for swap in swaps if swap is not None]).drop_duplicates('intention_id')

        save_feather(swaps, self.swaps_path)

        print(f"the opponents with mixed up ids: {len(swaps):,} -> {self.swaps_path}")

        return swaps

    def _sb_keepers(self, sb_ids: pd.Series) -> pd.DataFrame:
        """The goalkeepers of the 360 frames, two on one side are out."""
        coords = pd.read_feather(self.sb_coords_path, columns=['id', 'is_teammate', 'is_gk', 'coord_x', 'coord_y'])

        return (coords
                .loc[coords['is_gk'] & coords['id'].isin(sb_ids), ['id', 'is_teammate', 'coord_x', 'coord_y']]
                .drop_duplicates(['id', 'is_teammate'], keep=False)
                .rename(columns={'id': 'sb_id', 'is_teammate': 'is_own_keeper'}))

    def keepers_check(self) -> pd.DataFrame:
        """The unseen PFF goalkeepers who stand far from the 360 ones; data/pff/pff_sb_keeper_moves.feather."""
        columns = self.keys + ['sb_id', 'sign_x', 'sign_y']

        checks = pd.concat([pd.read_csv(path, usecols=columns) for path in (self.passes_check_path, self.actions_check_path)])
        checks = checks.drop_duplicates(self.keys)

        events = pd.read_feather(config.data['pff']['intentions'],
                                 columns=['intention_id'] + self.keys + ['is_frame_broken', 'frame_offensive_players',
                                                                         'frame_defensive_players'])

        events = (events
                  .loc[~events['is_frame_broken']]
                  .merge(checks, on=self.keys, validate='m:1')
                  .merge(self._sb_keepers(checks['sb_id']), on='sb_id', validate='m:m'))

        rosters = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'player_id', 'position'])
        rosters = rosters.loc[rosters['position'] == 'GK'].astype({'player_id': 'int64'})
        keeper_ids = set(zip(rosters['game_id'], rosters['player_id']))

        moves = []

        for event in events.itertuples():
            side = event.frame_offensive_players if event.is_own_keeper else event.frame_defensive_players
            keepers = [player for player in side if (event.game_id, player['player_id']) in keeper_ids]

            if len(keepers) != 1 or keepers[0]['is_visible'] or keepers[0]['player_id'] == event.player_id:
                continue

            keeper = keepers[0]
            x, y = self._to_sb(keeper['x'], keeper['y'], event.sign_x, event.sign_y)

            moves.append({'intention_id': event.intention_id, 'game_id': event.game_id, 'player_id': int(keeper['player_id']),
                          'is_own_keeper': event.is_own_keeper,
                          'point_x': event.sign_x * (event.coord_x - 52.5),
                          'point_y': event.sign_y * (event.coord_y - 34),
                          'd': np.hypot(x - event.coord_x, y - event.coord_y)})

        moves = pd.DataFrame(moves)

        # a 360 goalkeeper on the wrong half is a wrong label
        is_own_half = (moves['point_x'] < 0) == moves['is_own_keeper']
        is_far = moves['d'] > self.keeper_max_distance

        print(f"the unseen goalkeepers: {len(moves):,}, farther than {self.keeper_max_distance:.0f} m "
              f"{(is_far & is_own_half).sum():,} -> {self.moves_path}")

        moves = moves.loc[is_far & is_own_half]

        save_feather(moves, self.moves_path)

        return moves
