import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import config
from utils.functions import save_feather


class GameTracks(object):
    """One game: whose track is whose, by the StatsBomb points of the decisions.

    The point of StatsBomb is the ball, about 2.6 m from the player. mark_frame is the frame of the StatsBomb mark.
    fa, fb: the flip of the StatsBomb pitch for the team and the period, in x and in y.
    """

    def __init__(self, game_id: int, decisions: pd.DataFrame, events: pd.DataFrame, frames: pd.DataFrame,
                 rosters: pd.DataFrame, names: pd.DataFrame, offs: pd.DataFrame):

        self.game_id = game_id
        self.players_path = config.data['pff']['preprocessed_players'] + '/{}.feather'

        # the anchors within this many seconds of a decision vote for it
        self.window = 90.0

        # metres: a track is at the point when it is within near and the next one is margin farther
        self.near, self.margin = 2.5, 1.5
        self.freeze_near = 3.5

        # the own track of the actor within own_near: no swap; beyond own_far: a teammate may vote
        self.own_near, self.own_far = 3.0, 5.0

        # the weights of the votes: his own track a hair ahead, a player of a shot freeze frame
        self.prior, self.freeze_weight = 1.0, 3.0

        # a swap stays when it brings the players this much closer to their points
        self.accept = 0.7

        rosters = rosters.loc[rosters['game_id'] == game_id]
        names = names.loc[names['game_id'] == game_id]

        home_team = names['home'].iloc[0]
        self.roster = (rosters
                       .assign(is_home=rosters['team'] == home_team)
                       .set_index('player_id')
                       .loc[:, ['jersey', 'is_home']])

        # StatsBomb name -> PFF player_id
        self.player_ids = names.dropna(subset=['sb_player']).drop_duplicates('sb_player').set_index('sb_player')['player_id']

        self.rows = self._rows(decisions, events, frames)

        players = self._players(offs)

        self.locations = players.set_index(['frame_id', 'is_home_team', 'jersey'])[['x', 'y']]

        self.teams = {key: (team['jersey'].to_numpy(), team['x'].to_numpy(), team['y'].to_numpy())
                      for key, team in players.groupby(['frame_id', 'is_home_team'])}

    def _rows(self, decisions: pd.DataFrame, events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """The decisions with a frame: the jersey of the actor, the StatsBomb point from the centre, the mark frame."""
        rows = decisions.loc[(decisions['game_id'] == self.game_id) & decisions['frame_id'].notna()]
        events = events.rename(columns={'id': 'sb_id'})

        rows = (rows
                .merge(events, on=['match_id', 'sb_id'], how='left', validate='m:1')
                .join(self.roster, on='player_id')
                .dropna(subset=['jersey'])
                .astype({'jersey': int})
                .reset_index(drop=True))

        frames = frames.loc[frames['game_id'] == self.game_id].sort_values('video_time_ms')
        times = frames['video_time_ms'].to_numpy() / 1000

        index = np.searchsorted(times, rows['video_time'])
        index = np.clip(index, 0, len(times) - 1)

        rows['mark_frame'] = frames['frame_id'].to_numpy()[index]

        rows['sx'] = rows['ball_x'] - 52.5
        rows['sy'] = rows['ball_y'] - 34

        return rows

    def _players(self, offs: pd.DataFrame) -> pd.DataFrame:
        """The tracks at the marks. PFF keeps the track of a man sent off, he is out by StatsBomb."""
        players = pd.read_feather(self.players_path.format(self.game_id),
                                  columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y'])

        players = players.loc[players['frame_id'].isin(self.rows['mark_frame'])].astype({'jersey': int})

        moments = list(zip(self.rows['period'], self.rows['sb_t']))
        offs = offs.loc[offs['match_id'].isin(self.rows['match_id'])]

        for off in offs.itertuples():
            player_id = self.player_ids.get(off.player)

            if player_id not in self.roster.index:
                continue

            jersey, is_home = self.roster.loc[player_id]
            start, end = (off.period_from, off.t_from), (off.period_to, off.t_to)

            is_off = [start <= moment < end for moment in moments]
            off_frames = self.rows.loc[is_off, 'mark_frame']

            is_his_track = (players['is_home_team'] == is_home) & (players['jersey'] == jersey)

            players = players.loc[~(is_his_track & players['frame_id'].isin(off_frames))]

        return players

    def _distances(self, rows: pd.DataFrame, jerseys: pd.Series, fa, fb) -> np.ndarray:
        """From the track of the jersey to the StatsBomb point of every row, metres; NaN if there is no track."""
        index = pd.MultiIndex.from_arrays([rows['mark_frame'], rows['is_home'].astype(bool), jerseys])
        location = self.locations.reindex(index).to_numpy()

        # in the float32 of the tracks
        point = np.column_stack([rows['sx'] * fa, rows['sy'] * fb]).astype(location.dtype)

        return np.hypot(*(location - point).T)

    def _own_distances(self, rows: pd.DataFrame, jerseys: pd.Series) -> np.ndarray:
        """The same on the flip found by _add_flip."""
        return self._distances(rows, jerseys, rows['fa'], rows['fb'])

    def _add_flip(self):
        """StatsBomb attacks left to right: the flip of every period and team that puts the actors on their points."""
        flips = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

        for _, part in self.rows.groupby(['period', 'team']):
            medians = [np.nanmedian(self._distances(part, part['jersey'], fa, fb)) for fa, fb in flips]

            self.rows.loc[part.index, ['fa', 'fb']] = flips[np.argmin(medians)]

        self.rows = self.rows.astype({'fa': int, 'fb': int})

    def _track_at_point(self, frame_id: int, is_home: bool, x: float, y: float, near: float) -> int | None:
        """The one track of the team clearly at the point, None when unclear."""
        jerseys, team_x, team_y = self.teams.get((frame_id, is_home), ([], [], []))

        if len(jerseys) < 2:
            return None

        distances = np.hypot(team_x - x, team_y - y)
        first, second = np.argsort(distances)[:2]

        is_near = distances[first] <= near
        is_clear = distances[second] - distances[first] >= self.margin

        return int(jerseys[first]) if is_near and is_clear else None

    def _actor_anchors(self) -> list[dict]:
        """The actor of every decision and the track at its point."""
        anchors = []
        own_distances = self._own_distances(self.rows, self.rows['jersey'])

        for row, own_distance in zip(self.rows.itertuples(), own_distances):
            track = None

            if own_distance <= self.own_near:
                track = row.jersey

            elif own_distance > self.own_far:
                track = self._track_at_point(row.mark_frame, bool(row.is_home), row.sx * row.fa, row.sy * row.fb, self.near)

            if track is not None:
                anchors.append({'period': row.period, 'is_home': bool(row.is_home), 'clock': row.video_time,
                                'jersey': row.jersey, 'track': track, 'weight': 1.0})

        return anchors

    def _freeze_anchors(self) -> list[dict]:
        """The players StatsBomb names in the freeze frames of the shots and the tracks at their points."""
        anchors = []
        shots = self.rows.loc[self.rows['shot_freeze_frame'].notna()]

        for row in shots.itertuples():
            for player in row.shot_freeze_frame:
                player_id = self.player_ids.get(player['player'])

                if player_id not in self.roster.index:
                    continue

                jersey, is_home = self.roster.loc[player_id]
                x, y = (player['x'] - 52.5) * row.fa, (player['y'] - 34) * row.fb

                track = self._track_at_point(row.mark_frame, bool(is_home), x, y, self.freeze_near)

                if track is not None:
                    anchors.append({'period': row.period, 'is_home': bool(is_home), 'clock': row.video_time,
                                    'jersey': int(jersey), 'track': track, 'weight': self.freeze_weight})

        return anchors

    def _permutations(self, anchors: pd.DataFrame) -> pd.Series:
        """The swaps jersey -> track at every decision, by the votes of the anchors around it.

        The assignment of the votes is Hungarian. Example: {13: 3, 3: 13}, an empty dict: no swaps.
        """
        permutations = {}

        for (period, is_home), part in self.rows.groupby(['period', 'is_home']):
            is_team = self.locations.index.get_level_values('is_home_team') == is_home
            jerseys = self.locations.index[is_team].get_level_values('jersey').unique().sort_values()

            is_voter = ((anchors['period'] == period)
                        & (anchors['is_home'] == is_home)
                        & anchors['jersey'].isin(jerseys)
                        & anchors['track'].isin(jerseys))

            voters = anchors.loc[is_voter]

            clocks, weights = voters['clock'].to_numpy(), voters['weight'].to_numpy()
            players, tracks = jerseys.get_indexer(voters['jersey']), jerseys.get_indexer(voters['track'])

            for index, clock in part['video_time'].items():
                is_near = np.abs(clocks - clock) <= self.window

                votes = np.eye(len(jerseys)) * self.prior
                np.add.at(votes, (players[is_near], tracks[is_near]), weights[is_near])

                pairs = zip(*linear_sum_assignment(-votes))
                permutations[index] = {int(jerseys[p]): int(jerseys[t]) for p, t in pairs if p != t}

        return pd.Series(permutations)

    def _accepted(self, permutations: pd.Series) -> pd.Series:
        """The swaps that bring the players closer to their points, at the decisions of the team within window."""
        own_distances = pd.Series(self._own_distances(self.rows, self.rows['jersey']), index=self.rows.index)

        accepted = permutations.copy()

        for index in permutations.index[permutations.astype(bool)]:
            permutation, row = permutations[index], self.rows.loc[index]

            is_near = ((self.rows['period'] == row['period'])
                       & (self.rows['is_home'] == row['is_home'])
                       & ((self.rows['video_time'] - row['video_time']).abs() <= self.window)
                       & self.rows['jersey'].isin(permutation))

            near = self.rows.loc[is_near]
            swapped_distances = pd.Series(self._own_distances(near, near['jersey'].map(permutation)))

            before = own_distances[is_near].median()
            after = swapped_distances.median()

            if not after <= self.accept * before:
                accepted[index] = {}

        return accepted

    def _segments(self) -> pd.DataFrame:
        """The swaps by frames: jersey reads track from frame_from to frame_to, a border halfway between two decisions."""
        swap = ['period', 'is_home', 'jersey', 'track']
        segments = []

        for (period, is_home), part in self.rows.sort_values('video_time').groupby(['period', 'is_home']):
            frame_ids = part['mark_frame'].to_numpy()

            middles = (frame_ids[1:] + frame_ids[:-1]) // 2
            borders = np.r_[frame_ids[0], middles, frame_ids[-1]]

            for frame_from, frame_to, permutation in zip(borders, borders[1:], part['permutation']):
                for jersey, track in permutation.items():
                    segments.append({'game_id': self.game_id, 'period': period, 'is_home': bool(is_home), 'jersey': jersey,
                                     'track': track, 'frame_from': frame_from, 'frame_to': frame_to})

        if not segments:
            return pd.DataFrame()

        # the same swap goes on: one segment
        segments = pd.DataFrame(segments).sort_values(swap + ['frame_from'])

        is_other_swap = (segments[swap] != segments[swap].shift()).any(axis=1)
        is_gap = segments['frame_from'] > segments['frame_to'].shift()

        segments['block'] = (is_other_swap | is_gap).cumsum()

        return (segments
                .groupby('block')
                .agg({'game_id': 'first', 'period': 'first', 'is_home': 'first', 'jersey': 'first', 'track': 'first',
                      'frame_from': 'min', 'frame_to': 'max'})
                .reset_index(drop=True))

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The segments of the swaps and the decisions with the track of the actor, before and after."""
        self._add_flip()

        anchors = pd.DataFrame(self._actor_anchors() + self._freeze_anchors())
        permutations = self._permutations(anchors)

        self.rows['permutation'] = self._accepted(permutations)

        self.rows['track'] = [permutation.get(jersey, jersey)
                              for permutation, jersey in zip(self.rows['permutation'], self.rows['jersey'])]

        self.rows['distance_before'] = self._own_distances(self.rows, self.rows['jersey']).astype('float64')
        self.rows['distance_after'] = self._own_distances(self.rows, self.rows['track']).astype('float64')

        columns = ['game_id', 'sb_id', 'period', 'video_time', 'frame_id', 'mark_frame', 'player_id', 'jersey', 'is_home',
                   'track', 'distance_before', 'distance_after', 'fa', 'fb']

        return self._segments(), self.rows[columns]


class StatsBombTracks(object):
    """The PFF tracks against the StatsBomb points.

    swaps       PFF mixes the ids of teammates for minutes at a time: whose track is whose.
                sb_track_swaps.feather: read the track `track` as the player `jersey` on these frames;
                sb_decisions_tracks.feather: the decisions with the right track of the actor.
    actor_360   where the man on the ball is when PFF lost him; sb_actor_fix.feather.

    Example: the final, the first half, Romero, Tagliafico and Di Maria in a ring: the track of "Romero" is 35-47 m from
    his own events.
    """

    def __init__(self):

        self.sb_events_path = 'preprocessing/statsbomb/data/preprocessed_events.feather'
        self.sb_coords_path = 'preprocessing/statsbomb/data/preprocessed_coords.feather'
        self.names_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'
        self.frames_path = config.data['pff']['frames']
        self.players_path = config.data['pff']['preprocessed_players'] + '/{}.feather'
        self.rosters_path = config.data['pff']['rosters']
        self.decisions_path = 'data/pff/sb_decisions.feather'
        self.players_off_path = 'data/pff/sb_players_off.feather'

        self.swaps_path = 'data/pff/sb_track_swaps.feather'
        self.tracks_path = 'data/pff/sb_decisions_tracks.feather'
        self.actor_path = 'data/pff/sb_actor_fix.feather'

        # a track farther from the StatsBomb point is not his, metres
        self.far = 10.0

    def _print_swaps(self, name: str, rows: pd.DataFrame):
        is_changed = rows['jersey'] != rows['track']
        changed = rows.loc[is_changed, ['distance_before', 'distance_after']].median()

        far_before = (rows['distance_before'] > self.far).mean()
        far_after = (rows['distance_after'] > self.far).mean()

        print(f"{name}: {len(rows):,} decisions, actor track changed {is_changed.mean():.1%}, "
              f"there {changed['distance_before']:.1f} -> {changed['distance_after']:.1f} m, "
              f"beyond {self.far:.0f} m {far_before:.1%} -> {far_after:.1%}", flush=True)

    def swaps(self):
        """The swaps of the 54 games."""
        decisions = pd.read_feather(self.decisions_path)
        events = pd.read_feather(self.sb_events_path, columns=['match_id', 'id', 'ball_x', 'ball_y', 'shot_freeze_frame'])
        frames = pd.read_feather(self.frames_path, columns=['game_id', 'frame_id', 'video_time_ms'])
        rosters = pd.read_feather(self.rosters_path)
        names = pd.read_csv(self.names_path, usecols=['game_id', 'player_id', 'sb_player', 'home'])
        offs = pd.read_feather(self.players_off_path)

        segments, rows = [], []

        for game_id in sorted(decisions['game_id'].unique()):
            game = GameTracks(game_id, decisions, events, frames, rosters, names, offs)
            game_segments, game_rows = game.run()

            segments.append(game_segments)
            rows.append(game_rows)

            self._print_swaps(game_id, game_rows)

        segments = pd.concat(segments, ignore_index=True)
        rows = pd.concat(rows, ignore_index=True)

        save_feather(segments, self.swaps_path)
        save_feather(rows, self.tracks_path)

        self._print_swaps('all', rows)
        print(self.swaps_path, self.tracks_path)

    def _track_locations(self, game_id: int, rows: pd.DataFrame) -> np.ndarray:
        """Where the track of the actor is at the StatsBomb mark: [rows, 2]."""
        players = pd.read_feather(self.players_path.format(game_id),
                                  columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y'])

        locations = (players
                     .loc[players['frame_id'].isin(rows['mark_frame'])]
                     .astype({'jersey': int})
                     .set_index(['frame_id', 'is_home_team', 'jersey'])
                     .loc[:, ['x', 'y']])

        index = pd.MultiIndex.from_arrays([rows['mark_frame'], rows['is_home'].astype(bool), rows['track']])

        return locations.reindex(index).to_numpy(dtype='float64')

    def _game_actors(self, game_id: int, rows: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
        """The actors of one game; points: the actors of the 360 frames, by the id of the event."""
        is_pff = (rows['distance_after'] <= self.far).to_numpy()
        is_360 = ~is_pff & rows['sb_id'].isin(points.index).to_numpy()

        track_x, track_y = self._track_locations(game_id, rows).T
        points = points.reindex(rows['sb_id'])

        point_x = (points['coord_x'].to_numpy() - 52.5) * rows['fa'].to_numpy()
        point_y = (points['coord_y'].to_numpy() - 34) * rows['fb'].to_numpy()

        masks = [is_pff, is_360]

        return pd.DataFrame({'game_id': game_id,
                             'sb_id': rows['sb_id'].to_numpy(),
                             'actor_source': np.select(masks, ['pff', '360'], default='drop'),
                             'actor_x': np.select(masks, [track_x, point_x], default=np.nan),
                             'actor_y': np.select(masks, [track_y, point_y], default=np.nan)})

    @staticmethod
    def _print_sources(name: str, actors: pd.DataFrame):
        share = actors['actor_source'].value_counts(normalize=True)

        print(f"{name}: {len(actors):,} decisions, pff {share.get('pff', 0):.1%}, 360 {share.get('360', 0):.1%}, "
              f"drop {share.get('drop', 0):.1%}", flush=True)

    def actor_360(self):
        """The location of every actor and where it is from.

        pff: his track is within far of the StatsBomb point.
        360: it is not, he is at the actor point of the StatsBomb 360 frame.
        drop: no 360 frame either.
        """
        rows = pd.read_feather(self.tracks_path)
        coords = pd.read_feather(self.sb_coords_path, columns=['id', 'is_actor', 'coord_x', 'coord_y'])

        points = coords.loc[coords['is_actor'] & coords['id'].isin(rows['sb_id'])].drop_duplicates('id').set_index('id')

        actors = []

        for game_id, game_rows in rows.groupby('game_id'):
            game_actors = self._game_actors(game_id, game_rows, points)
            actors.append(game_actors)

            self._print_sources(game_id, game_actors)

        actors = pd.concat(actors, ignore_index=True)

        save_feather(actors, self.actor_path)

        self._print_sources('all', actors)
        print(self.actor_path)
