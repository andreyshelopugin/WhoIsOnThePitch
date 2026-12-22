import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import config
from utils.functions import save_feather

SPLIT_GAMES_PATH = 'config/split_games.csv'


class TrackingHistory(object):
    """The tracking history of every intention: the last frames_number frames of the 22 players up to the decision.

    The input of the network. intentions has one frame per decision (frame_offensive_players /
    frame_defensive_players); the per-player GRU reads the track before it. The rows are those of intentions after StatsBomb360Fix, the games are the 54 of
    split_games.csv, so every variant of the network is scored on the same rows.
    Slots: 0-10 the team on the ball, 11-21 the opponents, in the order of the frame lists; a list shorter than
    11 (a red card) leaves the last slots inactive.
    Coordinates in the attacking frame of the actor (x * attack_sign), like the lists. Raw x / y of PFF only:
    x_smoothed sees the future. The window ends at frame_id, the frame of the lists; nothing after it is read.
    The fixes of StatsBomb360Fix were made for one frame, so every slot is checked against the tracking at frame_id:
        own      the player's own track stands where the list has him (0.01 m): his track
        swap     it does not, a track of the same team does: that track (the two ids were exchanged)
        hidden   nobody of his team stands there (moved, set_piece: the actor at the StatsBomb point): the whole
                 window unknown, the last frame only takes the list position
    prior_xy / prior_age: where the camera last saw the player BEFORE the window, in the same period, and how
    many seconds before the first frame of the window (NaN: not seen yet in this period); prior_v, his velocity at
    that sighting (the causal vx / vy of the tracking tables). The causal stand-in for
    PFF's estimate of an off-camera player, which is anchored on his next sighting (the network with PFF's estimates
    beat the masked one by 0.16 receiver logloss, the one without them by 0.004).
    A frame is unknown (NaN, is_known False) when the tracking has no row for it, it is in another period or the
    video clock jumped (frame_id runs through the dropouts, the clock does not).
    Output, data/pff/tracking_history: {game_id}.npz, one row per intention, and index.feather with the split and
    the flags the network filters by (is_video_missing, is_blind_frame, is_frame_broken); no row is dropped here.
    Example: Amrabat, 3837 at 2251.2 s (swap) -> his slot reads the track PFF filed under the teammate's id.
    """

    def __init__(self, frames_number: int = 60):

        # 60 frames at 29.97 Hz: 2 s, half of them exact copies of the previous one
        self.frames_number = frames_number
        self.fps = 29.97

        self.slots_per_team = 11

        # the clock between the first and the last frame of a window may not exceed the nominal span by more
        self.max_clock_slack_s = 0.5

        self.match_tolerance_m = 0.01

        self.own, self.swap, self.hidden = 0, 1, 2

        self.columns = ['intention_id', 'game_id', 'period', 'event_time', 'frame_id', 'player_id', 'is_home',
                        'attack_sign', 'intention', 'actor_fix',
                        'is_video_missing', 'is_blind_frame', 'is_frame_broken',
                        'frame_offensive_players', 'frame_defensive_players']

        self.index_columns = ['intention_id', 'game_id', 'period', 'event_time', 'frame_id', 'player_id', 'intention',
                              'actor_fix', 'is_video_missing', 'is_blind_frame', 'is_frame_broken']

        # the rows of StatsBombLabels.relabel (intentions_sb.feather). The slots are still
        # matched by the player lists at frame_id, the window ends at window_frame_id (0.2 s before the StatsBomb mark);
        # a slot whose jersey has a swap segment there (sb_track_swaps.feather) reads the track it was swapped with;
        # the actor PFF lost (actor_source 360) is a hidden slot at the 360 point. Out: tracking_history_sb
        # the jump rule of the tracks (see _tracks), and its count
        self.max_speed_ms, self.jump_slack_m = 12.0, 0.02
        self.jumps_hidden, self.points_seen = 0, 0
        # the closed gaps up to 0.5 s are filled with a curve (see _fill_gaps)
        self.gap_frames, self.gaps_filled = 15, 0
        # a gap open at the end of the window, closed this many frames after it (0.1 s)
        self.ahead_frames = 3
        # the actor of the 360 point gets the history of the one track of his team clearly at that point at
        # the end of the window (within actor_near_m, the next actor_margin_m further, seen there): PFF had him under another
        # number (the final 0:39, Romero on the track of "Tagliafico"); else the 360 point alone
        self.actor_near_m, self.actor_margin_m = 2.0, 1.5
        self.sb360_track, self.actor_tracks, self.actors_360 = 4, 0, 0
        self.slots_off = 0
        self.sb360 = 3
        self.folder = Path(config.data['pff']['tracking_history'] + '_sb')
        self.intentions_path = 'data/pff/intentions_sb.feather'
        self.columns = self.columns + ['window_frame_id', 'actor_source', 'actor_x', 'actor_y']
        swaps = pd.read_feather('data/pff/sb_track_swaps.feather')
        self.swaps_by_game = {}
        for swap in swaps.itertuples():
            game = self.swaps_by_game.setdefault(int(swap.game_id), {})
            game.setdefault((bool(swap.is_home), int(swap.jersey)), []).append(
                (int(swap.frame_from), int(swap.frame_to), int(swap.track)))
        # who is off the pitch and when, by StatsBomb (StatsBombDecisions.players_number): PFF keeps a man
        # sent off in its player lists (Hennessey at (-32, 3) after his red card); his slot stays empty
        self.columns = self.columns + ['minute', 'second']
        offs = pd.read_feather('data/pff/sb_players_off.feather')
        games = pd.read_feather('data/pff/sb_decisions.feather', columns=['game_id', 'match_id']).drop_duplicates()
        names = (pd.read_csv('data/pff_statsbomb_passes_wc2022_names_fixed.csv', usecols=['game_id', 'player_id', 'sb_player'])
                 .dropna().drop_duplicates(['game_id', 'sb_player']))
        offs = (offs
                .merge(games, on='match_id', validate='many_to_one')
                .merge(names.rename(columns={'sb_player': 'player'}), on=['game_id', 'player'], validate='many_to_one'))
        self.offs_by_game = {}
        for spell in offs.itertuples():
            self.offs_by_game.setdefault(int(spell.game_id), {}).setdefault(int(spell.player_id), []).append(
                ((int(spell.period_from), float(spell.t_from)), (int(spell.period_to), float(spell.t_to))))

    def _tracks(self, game_id: int, rosters: pd.DataFrame, home_team_id: int) -> dict:
        """Dense tracks of one game: xy [frames, players, 2], is_visible, the clock and the period by frame."""
        players = pd.read_feather(f"{config.data['pff']['preprocessed_players']}/{game_id}.feather",
                                  columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y', 'vx', 'vy', 'is_visible'])
        frames = pd.read_feather(f"{config.data['pff']['tracking']}/frames/{game_id}.feather",
                                 columns=['frame_id', 'period', 'video_time_ms']).drop_duplicates(subset='frame_id')

        roster = rosters[rosters['game_id'] == game_id].drop_duplicates(subset='player_id').copy()
        roster['is_home_team'] = (roster['team_id'] == home_team_id)
        roster = roster.sort_values(['is_home_team', 'jersey']).reset_index(drop=True)
        roster['column'] = np.arange(len(roster))
        jersey_column = {(bool(home), int(jersey)): int(column)
                         for home, jersey, column in roster[['is_home_team', 'jersey', 'column']].itertuples(index=False)}

        players['jersey'] = players['jersey'].astype('int64')
        players = players.merge(roster[['is_home_team', 'jersey', 'column']], on=['is_home_team', 'jersey'],
                                how='inner', validate='many_to_one')

        frame_ids = np.sort(frames['frame_id'].to_numpy())
        row = np.searchsorted(frame_ids, players['frame_id'].to_numpy())
        column = players['column'].to_numpy()

        xy = np.full((len(frame_ids), len(roster), 2), np.nan, dtype='float32')
        xy[row, column, 0] = players['x'].to_numpy()
        xy[row, column, 1] = players['y'].to_numpy()

        is_visible = np.zeros((len(frame_ids), len(roster)), dtype=bool)
        is_visible[row, column] = players['is_visible'].to_numpy()

        # the causal velocities of CoordinatesPreprocessing, NaN where the fit is not trusted
        v = np.full((len(frame_ids), len(roster), 2), np.nan, dtype='float32')
        v[row, column, 0] = players['vx'].to_numpy()
        v[row, column, 1] = players['vy'].to_numpy()

        frames = frames.set_index('frame_id').loc[frame_ids]

        # when PFF finds an off-camera player in the picture again, it carries his estimated point over to the seen one at ~4 m a frame and calls these frames
        # visible. A point reached faster than max_speed_ms from the last new point of the track (PFF repeats every
        # other point; the rule of preprocessing/pff/tracking.py, 12 m/s + 2 cm) is not seen: the model places the
        # player itself there, as off the camera. The repeats of such a point go with it
        time = frames['video_time_ms'].to_numpy() / 1000
        is_jump = np.zeros_like(is_visible)
        for column_ in range(xy.shape[1]):
            track = xy[:, column_]
            at = np.flatnonzero(np.isfinite(track).all(axis=1))
            if len(at) < 2:
                continue
            points = track[at]
            is_new = np.ones(len(at), dtype=bool)
            is_new[1:] = (points[1:] != points[:-1]).any(axis=1)
            new_at = at[is_new]
            step = np.hypot(*np.diff(track[new_at], axis=0).T)
            elapsed = np.diff(time[new_at])
            jump = np.zeros(len(new_at), dtype=bool)
            jump[1:] = step > self.max_speed_ms * elapsed + self.jump_slack_m
            # a repeat takes the flag of the new point it repeats
            is_jump[at, column_] = jump[np.cumsum(is_new) - 1]
        self.jumps_hidden += int((is_jump & is_visible).sum())
        self.points_seen += int(is_visible.sum())
        is_visible = is_visible & ~is_jump

        # the last frame at or before each frame where the camera saw the player, -1: none yet
        last_seen = np.where(is_visible, np.arange(len(frame_ids), dtype='int32')[:, None], -1)
        last_seen = np.maximum.accumulate(last_seen, axis=0)

        return {'frame_ids': frame_ids, 'xy': xy, 'v': v, 'is_visible': is_visible, 'last_seen': last_seen,
                'time': frames['video_time_ms'].to_numpy() / 1000, 'period': frames['period'].to_numpy().astype('int64'),
                'column': dict(zip(roster['player_id'].astype('int64'), roster['column'])),
                'is_home_column': roster['is_home_team'].to_numpy(), 'jersey_column': jersey_column,
                'column_jersey': {column: key for key, column in jersey_column.items()}}

    def _fill_gaps(self, xy: np.ndarray, is_visible: np.ndarray, is_known: np.ndarray, v: np.ndarray) -> None:
        """The closed gaps of one player's frames, in place: xy and v (m/s, NaN: not trusted) [T, 2], is_visible
        and is_known [T]. The cubic Hermite curve between the two sightings with the velocities there, the straight line where a velocity is not trusted."""
        if is_visible.all() or not is_visible.any():
            return
        change = np.diff(np.r_[1, is_visible.astype('int8'), 1])
        for start, end in zip(np.flatnonzero(change == -1), np.flatnonzero(change == 1)):
            # end is the first frame seen again; start - 1 the last one seen before
            if start == 0 or end >= len(is_visible) or end - start > self.gap_frames:
                continue
            before, after = xy[start - 1], xy[end]
            duration = (end - start + 1) / self.fps
            # the two sightings too far apart for a man to run between: a jump, not a gap (left hidden)
            if np.hypot(*(after - before)) > self.max_speed_ms * duration:
                continue
            line = (after - before) / duration
            v_before = v[start - 1] if np.isfinite(v[start - 1]).all() else line
            v_after = v[end] if np.isfinite(v[end]).all() else line
            share = ((np.arange(start, end) - (start - 1)) / (end - (start - 1)))[:, None]
            xy[start:end] = ((2 * share ** 3 - 3 * share ** 2 + 1) * before + (share ** 3 - 2 * share ** 2 + share) * duration * v_before
                             + (-2 * share ** 3 + 3 * share ** 2) * after + (share ** 3 - share ** 2) * duration * v_after)
            is_visible[start:end] = True
            is_known[start:end] = True
            self.gaps_filled += 1

    @staticmethod
    def _swapped(game_swaps: dict, tracks: dict, column: int, frame_id: int) -> int:
        """The column of the track this player's jersey was swapped with at frame_id, his own one else."""
        key = tracks['column_jersey'].get(column)
        for frame_from, frame_to, track in game_swaps.get(key, ()):
            if frame_from <= frame_id <= frame_to:
                return tracks['jersey_column'].get((key[0], track), column)
        return column

    def _game(self, intentions: pd.DataFrame, tracks: dict) -> dict:
        """The windows of one game."""
        n, slots, length = len(intentions), 2 * self.slots_per_team, self.frames_number

        xy = np.full((n, slots, length, 2), np.nan, dtype='float32')
        is_visible = np.zeros((n, slots, length), dtype=bool)
        is_known = np.zeros((n, slots, length), dtype=bool)
        slot_player_id = np.full((n, slots), -1, dtype='int64')
        is_slot_active = np.zeros((n, slots), dtype=bool)
        track_source = np.full((n, slots), -1, dtype='int8')
        actor_slot = np.full(n, -1, dtype='int8')
        prior_xy = np.full((n, slots, 2), np.nan, dtype='float32')
        prior_age = np.full((n, slots), np.nan, dtype='float32')
        prior_v = np.full((n, slots, 2), np.nan, dtype='float32')

        max_span = (length - 1) / self.fps + self.max_clock_slack_s

        for i, row in enumerate(intentions.itertuples(index=False)):
            if np.isnan(row.frame_id):
                continue

            last = np.searchsorted(tracks['frame_ids'], int(row.frame_id))
            if last >= len(tracks['frame_ids']) or tracks['frame_ids'][last] != int(row.frame_id):
                continue
            # the frame the slots are matched at (the player lists); the window ends elsewhere
            match_last = last
            if np.isnan(row.window_frame_id):
                continue
            last = np.searchsorted(tracks['frame_ids'], int(row.window_frame_id))
            if last >= len(tracks['frame_ids']) or tracks['frame_ids'][last] != int(row.window_frame_id):
                continue
            game_swaps = self.swaps_by_game.get(int(row.game_id), {})
            game_offs = self.offs_by_game.get(int(row.game_id), {})
            now = (int(row.period), float(row.minute) * 60 + float(row.second))

            window = np.arange(last - length + 1, last + 1)
            is_frame = ((window >= 0)
                        & (tracks['period'][np.clip(window, 0, None)] == tracks['period'][last])
                        & (tracks['time'][last] - tracks['time'][np.clip(window, 0, None)] <= max_span))
            window = np.clip(window, 0, None)

            sign = row.attack_sign

            for team, players in enumerate((row.frame_offensive_players, row.frame_defensive_players)):
                is_home = row.is_home if team == 0 else not row.is_home
                team_columns = np.flatnonzero(tracks['is_home_column'] == is_home)
                team_xy = tracks['xy'][match_last, team_columns] * sign

                for k, player in enumerate(players[:self.slots_per_team]):
                    slot = team * self.slots_per_team + k
                    player_id = int(player['player_id'])

                    if any(start <= now < end for start, end in game_offs.get(player_id, ())):
                        self.slots_off += 1
                        continue

                    slot_player_id[i, slot] = player_id
                    is_slot_active[i, slot] = True
                    if team == 0 and player_id == int(row.player_id):
                        actor_slot[i] = slot

                    point = np.array([player['x'], player['y']], dtype='float32')
                    gap = np.abs(team_xy - point).max(axis=1)

                    column = tracks['column'].get(player_id)
                    own = np.flatnonzero(team_columns == column)

                    if len(own) and gap[own[0]] <= self.match_tolerance_m:
                        source = self.own
                    elif np.nanmin(gap) <= self.match_tolerance_m if np.isfinite(gap).any() else False:
                        source, column = self.swap, team_columns[np.nanargmin(gap)]
                    else:
                        source = self.hidden

                    if source != self.hidden:
                        column = self._swapped(game_swaps, tracks, column, int(row.window_frame_id))
                    if team == 0 and player_id == int(row.player_id) and row.actor_source == '360':
                        source = self.sb360
                        point = np.array([row.actor_x, row.actor_y], dtype='float32') * sign
                        self.actors_360 += 1
                        end_xy = tracks['xy'][last, team_columns] * sign
                        distance = np.hypot(end_xy[:, 0] - point[0], end_xy[:, 1] - point[1])
                        distance = np.where(np.isfinite(distance), distance, np.inf)
                        order = np.argsort(distance)
                        if (len(order) >= 2 and distance[order[0]] <= self.actor_near_m
                                and distance[order[1]] - distance[order[0]] >= self.actor_margin_m
                                and tracks['is_visible'][last, team_columns[order[0]]]):
                            source, column = self.sb360_track, team_columns[order[0]]
                            self.actor_tracks += 1

                    track_source[i, slot] = source

                    if source in (self.hidden, self.sb360):
                        xy[i, slot, -1] = point
                        is_known[i, slot, -1] = np.isfinite(point).all()
                        is_visible[i, slot, -1] = (bool(player['is_visible']) or source == self.sb360) and is_known[i, slot, -1]
                        continue

                    # the last sighting before the window, the same period
                    first = last - length + 1
                    seen = tracks['last_seen'][first - 1, column] if first >= 1 else -1
                    if seen >= 0 and tracks['period'][seen] == tracks['period'][last]:
                        prior_xy[i, slot] = tracks['xy'][seen, column] * sign
                        prior_age[i, slot] = tracks['time'][first] - tracks['time'][seen]
                        # how he was moving when the camera lost him, NaN: no trusted velocity
                        prior_v[i, slot] = tracks['v'][seen, column] * sign

                    track = tracks['xy'][window, column] * sign
                    known = is_frame & np.isfinite(track).all(axis=1)

                    xy[i, slot] = np.where(known[:, None], track, np.nan)
                    is_known[i, slot] = known
                    is_visible[i, slot] = known & tracks['is_visible'][window, column]
                    # a short gap closed inside the window (seen, lost for at most gap_frames, seen again,
                    # all before the decision): the curve of _fill_gaps between the two sightings, seen. A gap still open at
                    # the decision is left to the model (no frame after the decision is read)
                    # (the same: a gap open at the end of the window closed within ahead_frames after it; the window
                    # ends 0.2 s before the StatsBomb mark, so these frames are still before the kick)
                    ahead = np.arange(last + 1, min(last + 1 + self.ahead_frames, len(tracks['frame_ids'])))
                    ahead = ahead[tracks['period'][ahead] == tracks['period'][last]]
                    ahead_xy = tracks['xy'][ahead, column] * sign
                    ahead_seen = tracks['is_visible'][ahead, column] & np.isfinite(ahead_xy).all(axis=1)
                    all_xy = np.concatenate([xy[i, slot], ahead_xy])
                    all_seen = np.concatenate([is_visible[i, slot], ahead_seen])
                    all_known = np.concatenate([is_known[i, slot], ahead_seen])
                    all_v = np.concatenate([tracks['v'][window, column], tracks['v'][ahead, column]]) * sign
                    self._fill_gaps(all_xy, all_seen, all_known, all_v)
                    xy[i, slot], is_visible[i, slot], is_known[i, slot] = all_xy[:length], all_seen[:length], all_known[:length]

        return {'intention_id': intentions['intention_id'].to_numpy(), 'xy': xy, 'is_visible': is_visible,
                'is_known': is_known, 'slot_player_id': slot_player_id, 'is_slot_active': is_slot_active,
                'track_source': track_source, 'actor_slot': actor_slot, 'prior_xy': prior_xy, 'prior_age': prior_age,
                'prior_v': prior_v}

    def transform(self, game_ids: set[int] | None = None, is_overwrite: bool = True) -> None:
        """Write {game_id}.npz for the games of split_games.csv and index.feather."""
        os.makedirs(self.folder, exist_ok=True)

        split_games = pd.read_csv(SPLIT_GAMES_PATH)

        intentions = pd.read_feather(self.intentions_path, columns=self.columns)
        intentions = intentions[intentions['game_id'].isin(split_games['game_id'])]
        intentions = intentions.sort_values('intention_id').reset_index(drop=True)

        rosters = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'team_id', 'player_id', 'jersey'])
        rosters = rosters.dropna(subset=['player_id', 'jersey']).astype({'player_id': 'int64', 'jersey': 'int64', 'team_id': 'int64'})

        team_ids = pd.read_feather(self.intentions_path, columns=['game_id', 'team_id', 'is_home'])
        home_team_ids = team_ids[team_ids['is_home']].groupby('game_id')['team_id'].first().astype('int64')

        for game_id, part in intentions.groupby('game_id'):
            if game_ids and game_id not in game_ids:
                continue

            path = self.folder / f'{game_id}.npz'
            if not is_overwrite and path.exists():
                continue

            tracks = self._tracks(game_id, rosters, home_team_ids[game_id])
            history = self._game(part, tracks)

            np.savez_compressed(path, **history)

            source = history['track_source'][history['is_slot_active']]
            print(f"{game_id}: {len(part):,} intentions, known {history['is_known'][history['is_slot_active']].mean():.1%}, "
                  f"visible {history['is_visible'][history['is_slot_active']].mean():.1%}, "
                  f"swap {int((source == self.swap).sum())}, hidden {int((source == self.hidden).sum())}, sb360 {int((source == self.sb360).sum())}, "
                  f"prior {np.isfinite(history['prior_age'][history['is_slot_active']]).mean():.1%}, "
                  f"no actor slot {int((history['actor_slot'] < 0).sum())}, "
                  f"jumps hidden so far {self.jumps_hidden / max(self.points_seen, 1):.2%} of the seen points, "
                  f"gaps filled so far {self.gaps_filled:,}, the 360 actors with a track {self.actor_tracks:,} of "
                  f"{self.actors_360:,}, slots off the pitch {self.slots_off:,}", flush=True)

        index = intentions[self.index_columns].merge(split_games, on='game_id', how='left', validate='many_to_one')

        save_feather(index, self.folder / 'index.feather')

        print(f"\ntracking history: {len(index):,} intentions of {index['game_id'].nunique()} games, "
              f"{self.frames_number} frames x {2 * self.slots_per_team} slots")
        print(index['split'].value_counts().to_string())
