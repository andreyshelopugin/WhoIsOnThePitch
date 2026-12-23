import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import config
from utils.functions import save_feather


class TrackingHistory(object):
    """The input of the network: the last 2 s of the tracks of the 22 players before every decision.

    Slots: 0-10 the team on the ball, 11-21 the opponents, in the order of the frame lists of intentions_sb. A slot is
    empty when the team is a man short. The coordinates are in the attacking direction of the actor, the raw x and y of
    PFF: x_smoothed sees the future. The window ends 0.2 s before the StatsBomb mark (window_frame_id).

    Out, data/pff/tracking_history_sb: {game_id}.npz, a row a decision, and index.feather with the split.
        xy, is_known, is_visible     [rows, slots, frames]: where he is, is there a track, does the camera see him
        prior_xy, prior_age, prior_v where the camera last saw him before the window, how long ago (seconds), his velocity
        track_source                 where the track of the slot is from:
            own           his own track
            swap          the track of a teammate, PFF exchanged the two ids
            hidden        no track of his team is there: only the point of the list, at the last frame
            sb360         the actor PFF lost: only the point of the StatsBomb 360 frame, at the last frame
            sb360_track   the same, with the one track of his team clearly at this point
    """

    def __init__(self, frames_number: int = 60):

        self.intentions_path = 'data/pff/intentions_sb.feather'
        self.swaps_path = 'data/pff/sb_track_swaps.feather'
        self.offs_path = 'data/pff/sb_players_off.feather'
        self.decisions_path = 'data/pff/sb_decisions.feather'
        self.names_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'
        self.split_path = 'config/split_games.csv'
        self.folder = Path(config.data['pff']['tracking_history'] + '_sb')

        # 2 s, half of the frames are exact copies of the previous one
        self.frames_number = frames_number
        self.fps = 29.97

        self.slots_per_team = 11
        self.slots_number = 2 * self.slots_per_team

        # the clock of a window may not be longer than its frames by more, seconds
        self.max_clock_slack = 0.5

        # a track is the player of the list, metres
        self.match_tolerance = 0.01

        self.own, self.swap, self.hidden, self.sb360, self.sb360_track = 0, 1, 2, 3, 4

        # nobody runs faster: a jump of the track, m/s and metres
        self.max_speed, self.jump_slack = 12.0, 0.02

        # a gap up to 0.5 s is filled; a gap open at the end of the window may close this many frames after it
        self.gap_frames, self.ahead_frames = 15, 3

        # a track is at the 360 point of the actor when it is this close and the next one is margin farther, metres
        self.actor_near, self.actor_margin = 2.0, 1.5

        self.index_columns = ['intention_id', 'game_id', 'period', 'event_time', 'frame_id', 'player_id', 'intention',
                              'actor_fix', 'is_video_missing', 'is_blind_frame', 'is_frame_broken']

        self.columns = self.index_columns + ['is_home', 'attack_sign', 'minute', 'second', 'window_frame_id',
                                             'actor_source', 'actor_x', 'actor_y',
                                             'frame_offensive_players', 'frame_defensive_players']

    def _read_swaps(self) -> dict:
        """The swapped tracks: (game_id, is_home, jersey) -> [(frame_from, frame_to, track)]."""
        swaps = {}

        for swap in pd.read_feather(self.swaps_path).itertuples():
            key = (swap.game_id, swap.is_home, swap.jersey)
            swaps.setdefault(key, []).append((swap.frame_from, swap.frame_to, swap.track))

        return swaps

    def _read_offs(self) -> dict:
        """Who is off the pitch: (game_id, player_id) -> [(start, end)], a moment is (period, seconds of the period)."""
        games = pd.read_feather(self.decisions_path, columns=['game_id', 'match_id']).drop_duplicates()

        names = (pd.read_csv(self.names_path, usecols=['game_id', 'player_id', 'sb_player'])
                 .dropna()
                 .drop_duplicates(['game_id', 'sb_player'])
                 .rename(columns={'sb_player': 'player'}))

        spells = (pd.read_feather(self.offs_path)
                  .merge(games, on='match_id', validate='m:1')
                  .merge(names, on=['game_id', 'player'], validate='m:1'))

        offs = {}

        for spell in spells.itertuples():
            start, end = (spell.period_from, spell.t_from), (spell.period_to, spell.t_to)
            offs.setdefault((spell.game_id, int(spell.player_id)), []).append((start, end))

        return offs

    def _jumps(self, xy: np.ndarray, time: np.ndarray) -> np.ndarray:
        """The points of a track reached faster than a man runs: [frames], xy [frames, 2].

        When PFF finds a player in the picture again, it carries his estimated point over to the seen one at ~4 m a frame
        and calls these frames visible. A repeat of such a point (PFF repeats every other one) goes with it.
        """
        is_jump = np.zeros(len(xy), dtype=bool)
        known = np.flatnonzero(np.isfinite(xy).all(axis=1))

        if len(known) < 2:
            return is_jump

        points = xy[known]

        is_new = np.ones(len(known), dtype=bool)
        is_new[1:] = (points[1:] != points[:-1]).any(axis=1)

        new = known[is_new]
        step = np.hypot(*np.diff(xy[new], axis=0).T)
        elapsed = np.diff(time[new])

        is_new_jump = np.zeros(len(new), dtype=bool)
        is_new_jump[1:] = step > self.max_speed * elapsed + self.jump_slack

        # a repeat takes the flag of the point it repeats
        is_jump[known] = is_new_jump[np.cumsum(is_new) - 1]

        return is_jump

    def _tracks(self, game_id: int, rosters: pd.DataFrame, home_team_id: int) -> dict:
        """The tracks of one game: xy and v [frames, players, 2], is_visible and last_seen [frames, players]."""
        players = pd.read_feather(f"{config.data['pff']['preprocessed_players']}/{game_id}.feather",
                                  columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y', 'vx', 'vy', 'is_visible'])

        frames = pd.read_feather(f"{config.data['pff']['tracking']}/frames/{game_id}.feather",
                                 columns=['frame_id', 'period', 'video_time_ms'])

        frames = frames.drop_duplicates('frame_id').sort_values('frame_id')

        roster = rosters.loc[rosters['game_id'] == game_id].drop_duplicates('player_id')
        roster = (roster
                  .assign(is_home_team=roster['team_id'] == home_team_id)
                  .sort_values(['is_home_team', 'jersey'])
                  .reset_index(drop=True))

        # a player is a column of the arrays
        roster['column'] = roster.index
        jerseys = list(zip(roster['is_home_team'], roster['jersey']))

        players = (players
                   .astype({'jersey': 'int64'})
                   .merge(roster[['is_home_team', 'jersey', 'column']], on=['is_home_team', 'jersey'], validate='m:1'))

        frame_ids = frames['frame_id'].to_numpy()
        time = frames['video_time_ms'].to_numpy() / 1000

        row, column = np.searchsorted(frame_ids, players['frame_id']), players['column'].to_numpy()

        xy = np.full((len(frames), len(roster), 2), np.nan, dtype='float32')
        v = np.full((len(frames), len(roster), 2), np.nan, dtype='float32')
        is_visible = np.zeros((len(frames), len(roster)), dtype=bool)

        xy[row, column] = players[['x', 'y']].to_numpy()
        v[row, column] = players[['vx', 'vy']].to_numpy()
        is_visible[row, column] = players['is_visible'].to_numpy()

        is_jump = np.column_stack([self._jumps(xy[:, k], time) for k in range(len(roster))])
        is_visible = is_visible & ~is_jump

        # the last frame at or before this one where the camera saw the player, -1: none yet
        last_seen = np.where(is_visible, np.arange(len(frames), dtype='int32')[:, None], -1)
        last_seen = np.maximum.accumulate(last_seen, axis=0)

        return {'frame_ids': frame_ids, 'time': time, 'period': frames['period'].to_numpy().astype('int64'),
                'xy': xy, 'v': v, 'is_visible': is_visible, 'last_seen': last_seen,
                'is_home': roster['is_home_team'].to_numpy(),
                'jerseys': jerseys,
                'column_by_jersey': {jersey: k for k, jersey in enumerate(jerseys)},
                'column_by_player': dict(zip(roster['player_id'], roster['column']))}

    def _empty_history(self, rows_number: int) -> dict:
        """The arrays of one game, filled by _add_decision."""
        slots = (rows_number, self.slots_number)
        frames = (*slots, self.frames_number)

        return {'xy': np.full((*frames, 2), np.nan, dtype='float32'),
                'is_visible': np.zeros(frames, dtype=bool),
                'is_known': np.zeros(frames, dtype=bool),
                'slot_player_id': np.full(slots, -1, dtype='int64'),
                'is_slot_active': np.zeros(slots, dtype=bool),
                'track_source': np.full(slots, -1, dtype='int8'),
                'actor_slot': np.full(rows_number, -1, dtype='int8'),
                'prior_xy': np.full((*slots, 2), np.nan, dtype='float32'),
                'prior_age': np.full(slots, np.nan, dtype='float32'),
                'prior_v': np.full((*slots, 2), np.nan, dtype='float32')}

    @staticmethod
    def _frame_index(tracks: dict, frame_id: float) -> int | None:
        """The place of the frame in the tracks, None if it is not there."""
        if np.isnan(frame_id):
            return None

        index = np.searchsorted(tracks['frame_ids'], int(frame_id))
        is_found = index < len(tracks['frame_ids']) and tracks['frame_ids'][index] == frame_id

        return int(index) if is_found else None

    def _window(self, tracks: dict, last: int) -> tuple[np.ndarray, np.ndarray]:
        """The frames of the window and which of them are good: the same period, no jump of the video clock."""
        window = np.arange(last - self.frames_number + 1, last + 1)

        is_inside = window >= 0
        window = np.clip(window, 0, None)

        max_span = (self.frames_number - 1) / self.fps + self.max_clock_slack

        is_same_period = tracks['period'][window] == tracks['period'][last]
        is_no_clock_jump = tracks['time'][last] - tracks['time'][window] <= max_span

        return window, is_inside & is_same_period & is_no_clock_jump

    def _find_track(self, tracks: dict, team: np.ndarray, team_xy: np.ndarray, player_id: int, point: np.ndarray) -> tuple:
        """The track that stands where the list has the player: his own one, else of a teammate.

        Example: Amrabat, 3837 at 2251.2 s: his track is filed under the id of a teammate -> swap.
        """
        gaps = np.abs(team_xy - point).max(axis=1)
        gaps = np.where(np.isfinite(gaps), gaps, np.inf)

        column = tracks['column_by_player'].get(player_id)

        if (gaps[team == column] <= self.match_tolerance).any():
            return self.own, column

        nearest = np.argmin(gaps)

        if gaps[nearest] <= self.match_tolerance:
            return self.swap, team[nearest]

        return self.hidden, None

    @staticmethod
    def _swapped(swaps: dict, tracks: dict, game_id: int, column: int, frame_id: float) -> int:
        """The track this player was swapped with at the frame, his own one else."""
        is_home, jersey = tracks['jerseys'][column]

        for frame_from, frame_to, track in swaps.get((game_id, is_home, jersey), []):
            if frame_from <= frame_id <= frame_to:
                return tracks['column_by_jersey'].get((is_home, track), column)

        return column

    def _actor_track(self, tracks: dict, team: np.ndarray, team_xy: np.ndarray, last: int, point: np.ndarray) -> tuple:
        """The actor PFF lost: the one track of his team clearly at his 360 point and seen there, else the point alone.

        Example: the final, 0:39, Romero is on the track of "Tagliafico".
        """
        distances = np.hypot(team_xy[:, 0] - point[0], team_xy[:, 1] - point[1])
        distances = np.where(np.isfinite(distances), distances, np.inf)

        if len(distances) < 2:
            return self.sb360, None

        first, second = np.argsort(distances)[:2]

        is_near = distances[first] <= self.actor_near
        is_clear = is_near and distances[second] - distances[first] >= self.actor_margin

        if is_clear and tracks['is_visible'][last, team[first]]:
            return self.sb360_track, team[first]

        return self.sb360, None

    @staticmethod
    def _curve(before: np.ndarray, after: np.ndarray, v_before: np.ndarray, v_after: np.ndarray, frames_number: int,
               duration: float) -> np.ndarray:
        """The cubic Hermite curve between two points with the velocities there; the straight line where one is unknown."""
        line = (after - before) / duration

        if not np.isfinite(v_before).all():
            v_before = line

        if not np.isfinite(v_after).all():
            v_after = line

        share = (np.arange(1, frames_number + 1) / (frames_number + 1))[:, None]

        return ((2 * share ** 3 - 3 * share ** 2 + 1) * before
                + (share ** 3 - 2 * share ** 2 + share) * duration * v_before
                + (-2 * share ** 3 + 3 * share ** 2) * after
                + (share ** 3 - share ** 2) * duration * v_after)

    def _fill_gaps(self, xy: np.ndarray, v: np.ndarray, is_visible: np.ndarray, is_known: np.ndarray):
        """The short gaps between two sightings of a player, in place: he runs along the curve, seen."""
        change = np.diff(np.r_[1, is_visible.astype('int8'), 1])

        # end: the first frame where he is seen again
        starts, ends = np.flatnonzero(change == -1), np.flatnonzero(change == 1)

        for start, end in zip(starts, ends):
            frames_number = end - start

            is_closed = start > 0 and end < len(is_visible)

            if not is_closed or frames_number > self.gap_frames:
                continue

            before, after = xy[start - 1], xy[end]
            duration = (frames_number + 1) / self.fps

            # too far for a man to run: a jump, not a gap
            if np.hypot(*(after - before)) > self.max_speed * duration:
                continue

            xy[start:end] = self._curve(before, after, v[start - 1], v[end], frames_number, duration)
            is_visible[start:end] = True
            is_known[start:end] = True

    def _slot_track(self, tracks: dict, column: int, sign: float, window: np.ndarray, is_frame: np.ndarray) -> tuple:
        """The track of a player in the window with its short gaps filled: xy, is_visible, is_known."""
        length, last = self.frames_number, window[-1]

        # the frames after the window are still before the kick
        ahead = np.arange(last + 1, min(last + 1 + self.ahead_frames, len(tracks['frame_ids'])))
        ahead = ahead[tracks['period'][ahead] == tracks['period'][last]]

        frames = np.concatenate([window, ahead])

        xy = tracks['xy'][frames, column] * sign
        v = tracks['v'][frames, column] * sign

        is_known = np.isfinite(xy).all(axis=1)
        is_known[:length] &= is_frame

        is_visible = is_known & tracks['is_visible'][frames, column]

        xy[~is_known] = np.nan

        is_any_gap = is_visible[:length].any() and not is_visible[:length].all()

        if is_any_gap:
            self._fill_gaps(xy, v, is_visible, is_known)

        return xy[:length], is_visible[:length], is_known[:length]

    def _prior(self, tracks: dict, column: int, sign: float, last: int) -> tuple | None:
        """The last sighting before the window, in the same period: xy, seconds before the window, the velocity."""
        first = last - self.frames_number + 1

        if first < 1:
            return None

        seen = tracks['last_seen'][first - 1, column]

        if seen < 0 or tracks['period'][seen] != tracks['period'][last]:
            return None

        return (tracks['xy'][seen, column] * sign,
                tracks['time'][first] - tracks['time'][seen],
                tracks['v'][seen, column] * sign)

    def _add_decision(self, history: dict, i: int, row, tracks: dict, swaps: dict, offs: dict):
        """The slots of the decision i. No frame, no slots."""
        # the slots are matched at the frame of the lists, the window ends at its own frame
        list_frame = self._frame_index(tracks, row.frame_id)
        last = self._frame_index(tracks, row.window_frame_id)

        if list_frame is None or last is None:
            return

        window, is_frame = self._window(tracks, last)

        sign = row.attack_sign
        now = (row.period, row.minute * 60 + row.second)

        for side, players in enumerate((row.frame_offensive_players, row.frame_defensive_players)):
            is_home = row.is_home if side == 0 else not row.is_home

            team = np.flatnonzero(tracks['is_home'] == is_home)
            team_xy = tracks['xy'][list_frame, team] * sign
            team_last_xy = tracks['xy'][last, team] * sign

            for k, player in enumerate(players[:self.slots_per_team]):
                slot = i, side * self.slots_per_team + k
                player_id = int(player['player_id'])

                # PFF keeps a man sent off in its lists
                if any(start <= now < end for start, end in offs.get((row.game_id, player_id), [])):
                    continue

                is_actor = side == 0 and player_id == row.player_id
                is_visible = bool(player['is_visible'])

                point = np.array([player['x'], player['y']], dtype='float32')
                source, column = self._find_track(tracks, team, team_xy, player_id, point)

                if source != self.hidden:
                    column = self._swapped(swaps, tracks, row.game_id, column, row.window_frame_id)

                if is_actor:
                    history['actor_slot'][i] = slot[1]

                if is_actor and row.actor_source == '360':
                    point = np.array([row.actor_x, row.actor_y], dtype='float32') * sign
                    source, column = self._actor_track(tracks, team, team_last_xy, last, point)
                    is_visible = True

                history['slot_player_id'][slot] = player_id
                history['is_slot_active'][slot] = True
                history['track_source'][slot] = source

                if source in (self.hidden, self.sb360):
                    is_known = np.isfinite(point).all()

                    history['xy'][slot][-1] = point
                    history['is_known'][slot][-1] = is_known
                    history['is_visible'][slot][-1] = is_known and is_visible
                    continue

                xy, is_visible, is_known = self._slot_track(tracks, column, sign, window, is_frame)

                history['xy'][slot] = xy
                history['is_visible'][slot] = is_visible
                history['is_known'][slot] = is_known

                prior = self._prior(tracks, column, sign, last)

                if prior is not None:
                    history['prior_xy'][slot], history['prior_age'][slot], history['prior_v'][slot] = prior

    def _print_game(self, game_id: int, history: dict):
        is_active = history['is_slot_active']
        source = history['track_source'][is_active]

        counts = {name: int((source == getattr(self, name)).sum()) for name in ('swap', 'hidden', 'sb360', 'sb360_track')}

        print(f"{game_id}: {len(is_active):,} intentions, "
              f"known {history['is_known'][is_active].mean():.1%}, "
              f"visible {history['is_visible'][is_active].mean():.1%}, "
              f"prior {np.isfinite(history['prior_age'][is_active]).mean():.1%}, "
              f"no actor slot {(history['actor_slot'] < 0).sum()}, slots by source {counts}", flush=True)

    def transform(self, game_ids: set[int] | None = None, is_overwrite: bool = True):
        """The games of split_games.csv: {game_id}.npz and index.feather."""
        os.makedirs(self.folder, exist_ok=True)

        split_games = pd.read_csv(self.split_path)

        intentions = pd.read_feather(self.intentions_path, columns=self.columns + ['team_id'])
        home_team_ids = intentions.loc[intentions['is_home']].groupby('game_id')['team_id'].first().astype('int64')

        intentions = intentions.loc[intentions['game_id'].isin(split_games['game_id'])]
        intentions = intentions.sort_values('intention_id').reset_index(drop=True)

        rosters = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'team_id', 'player_id', 'jersey'])
        rosters = rosters.dropna(subset=['player_id', 'jersey']).astype('int64')

        swaps, offs = self._read_swaps(), self._read_offs()

        for game_id, game_intentions in intentions.groupby('game_id'):
            path = self.folder / f'{game_id}.npz'

            is_skipped = game_ids is not None and game_id not in game_ids
            is_ready = path.exists() and not is_overwrite

            if is_skipped or is_ready:
                continue

            tracks = self._tracks(game_id, rosters, home_team_ids[game_id])
            history = self._empty_history(len(game_intentions))

            for i, row in enumerate(game_intentions.itertuples(index=False)):
                self._add_decision(history, i, row, tracks, swaps, offs)

            np.savez_compressed(path, intention_id=game_intentions['intention_id'].to_numpy(), **history)

            self._print_game(game_id, history)

        index = intentions[self.index_columns].merge(split_games, on='game_id', how='left', validate='m:1')

        save_feather(index, self.folder / 'index.feather')

        print(f"\ntracking history: {len(index):,} intentions of {index['game_id'].nunique()} games, "
              f"{self.frames_number} frames x {self.slots_number} slots")
        print(index['split'].value_counts().to_string())
