import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import config
from utils.functions import save_feather


class GameTracks(object):
    """One game: the decisions with their StatsBomb point, the team tracks at the marks."""

    def __init__(self, game_id: int, decisions: pd.DataFrame, events: pd.DataFrame, frames: pd.DataFrame,
                 rosters: pd.DataFrame, names: pd.DataFrame, offs: pd.DataFrame):
        self.game_id = game_id
        self.players_path = config.data['pff']['preprocessed_players'] + '/{}.feather'

        # seconds of the votes around a decision; metres of a track at the point and of the next one further; the weight
        # of the identity and of a player of a shot freeze frame
        self.window = 90.0
        self.near, self.margin = 2.5, 1.5
        self.prior, self.freeze_weight = 1.0, 3.0
        # a permutation stays only when on the decisions of its window its players come this much closer to their points
        self.accept = 0.7
        # the own track of the actor: at the point within own_near votes for no swap, beyond own_far lets a teammate vote
        self.own_near, self.own_far = 3.0, 5.0

        roster = rosters[rosters['game_id'] == game_id].copy()
        home = names.loc[names['game_id'] == game_id, 'home'].iloc[0]
        roster['is_home'] = roster['team'] == home
        self.roster = roster.set_index('player_id')[['jersey', 'is_home']]
        self.by_name = (names[names['game_id'] == game_id].dropna(subset=['sb_player'])
                        .drop_duplicates('sb_player').set_index('sb_player')['player_id'])

        rows = decisions[(decisions['game_id'] == game_id) & decisions['frame_id'].notna()].copy()
        rows = rows.merge(events.rename(columns={'id': 'sb_id'}), on=['match_id', 'sb_id'], how='left', validate='many_to_one')
        rows = rows.join(self.roster, on='player_id').dropna(subset=['jersey'])
        rows['jersey'] = rows['jersey'].astype(int)

        game_frames = frames[frames['game_id'] == game_id].sort_values('video_time_ms')
        times = game_frames['video_time_ms'].to_numpy() / 1000
        index = np.clip(np.searchsorted(times, rows['video_time'].to_numpy()), 0, len(times) - 1)
        rows['mark_frame'] = game_frames['frame_id'].to_numpy()[index]
        rows['sx'], rows['sy'] = rows['ball_x'] - 52.5, rows['ball_y'] - 34
        self.rows = rows.reset_index(drop=True)

        players = pd.read_feather(self.players_path.format(game_id), columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y'])
        players = players[players['frame_id'].isin(set(rows['mark_frame']))]
        players['jersey'] = players['jersey'].astype(int)
        # a man off the pitch by StatsBomb (sent off, off for an injury: StatsBombDecisions.players_number) is no
        # candidate at the decisions of his spell; PFF keeps his track (Hennessey after his red card)
        spells = offs[offs['match_id'] == rows['match_id'].iloc[0]] if len(rows) else offs.iloc[:0]
        gone = set()
        for spell in spells.itertuples():
            player_id = self.by_name.get(spell.player)
            if player_id is None or player_id not in self.roster.index:
                continue
            jersey, is_home = self.roster.loc[player_id]
            start, end = (spell.period_from, spell.t_from), (spell.period_to, spell.t_to)
            for row in rows.itertuples():
                if start <= (row.period, row.sb_t) < end:
                    gone.add((int(row.mark_frame), bool(is_home), int(jersey)))
        if gone:
            key = list(zip(players['frame_id'], players['is_home_team'].astype(bool), players['jersey']))
            players = players[[k not in gone for k in key]]
        self.tracks = {key: (part['jersey'].to_numpy(), part['x'].to_numpy(), part['y'].to_numpy())
                       for key, part in players.groupby(['frame_id', 'is_home_team'])}

    def team_at(self, frame_id: int, is_home: bool) -> tuple:
        return self.tracks.get((frame_id, bool(is_home)), (np.array([], int), np.array([]), np.array([])))

    def own_distance(self, row, jersey: int, a: int, b: int) -> float:
        jerseys, x, y = self.team_at(row.mark_frame, row.is_home)
        k = np.flatnonzero(jerseys == jersey)
        return np.hypot(x[k[0]] - row.sx * a, y[k[0]] - row.sy * b) if len(k) else np.nan

    def flip(self) -> None:
        """StatsBomb attacks left to right: the flip of each period and team that puts the actors on their points."""
        self.rows['fa'], self.rows['fb'] = 1, 1
        for _, part in self.rows.groupby(['period', 'team']):
            best = min(((a, b) for a in (1, -1) for b in (1, -1)),
                       key=lambda ab: np.nanmedian([self.own_distance(row, row.jersey, *ab) for row in part.itertuples()]))
            self.rows.loc[part.index, ['fa', 'fb']] = best
        self.rows['px'], self.rows['py'] = self.rows['sx'] * self.rows['fa'], self.rows['sy'] * self.rows['fb']

    def at_point(self, frame_id: int, is_home: bool, px: float, py: float, near: float):
        """The one track of the team clearly at the point, None when unclear."""
        jerseys, x, y = self.team_at(frame_id, is_home)
        if len(jerseys) < 2:
            return None
        distance = np.hypot(x - px, y - py)
        order = np.argsort(distance)
        if distance[order[0]] <= near and distance[order[1]] - distance[order[0]] >= self.margin:
            return int(jerseys[order[0]])
        return None

    def anchors(self) -> pd.DataFrame:
        # the ball is ~2.6 m from the actor: a teammate at the point is a swap only when the actor's own track is far
        found = []
        for row in self.rows.itertuples():
            own = self.own_distance(row, row.jersey, row.fa, row.fb)
            if own <= self.own_near:
                track = row.jersey
            elif own > self.own_far:
                track = self.at_point(row.mark_frame, row.is_home, row.px, row.py, self.near)
            else:
                track = None
            if track is not None:
                found.append({'period': row.period, 'is_home': bool(row.is_home), 'clock': row.video_time,
                              'jersey': row.jersey, 'track': int(track), 'weight': 1.0})

        for row in self.rows[self.rows['shot_freeze_frame'].notna()].itertuples():
            for player in row.shot_freeze_frame:
                player_id = self.by_name.get(player['player'])
                if player_id is None or player_id not in self.roster.index:
                    continue
                jersey, is_home = self.roster.loc[player_id]
                px, py = (player['x'] - 52.5) * row.fa, (player['y'] - 34) * row.fb
                track = self.at_point(row.mark_frame, is_home, px, py, self.near + 1.0)
                if track is not None:
                    found.append({'period': row.period, 'is_home': bool(is_home), 'clock': row.video_time,
                                  'jersey': int(jersey), 'track': track, 'weight': self.freeze_weight})

        return pd.DataFrame(found)

    def permutations(self, anchors: pd.DataFrame) -> pd.Series:
        """The jersey -> track permutation at every decision, by the votes of the anchors around it."""
        out = {}
        for (period, is_home), part in self.rows.groupby(['period', 'is_home']):
            jerseys = sorted({int(j) for key, (team, _, _) in self.tracks.items() if key[1] == bool(is_home) for j in team})
            index = {jersey: n for n, jersey in enumerate(jerseys)}
            votes_from = anchors[(anchors['period'] == period) & (anchors['is_home'] == bool(is_home))]

            for row in part.itertuples():
                near = votes_from[(votes_from['clock'] - row.video_time).abs() <= self.window]
                votes = np.eye(len(jerseys)) * self.prior
                for anchor in near.itertuples():
                    if anchor.jersey in index and anchor.track in index:
                        votes[index[anchor.jersey], index[anchor.track]] += anchor.weight
                players, tracks = linear_sum_assignment(-votes)
                out[row.Index] = tuple((jerseys[p], jerseys[t]) for p, t in zip(players, tracks) if p != t)

        return pd.Series(out)

    def accepted(self) -> pd.Series:
        """The check: a permutation of a decision stays when, on the decisions of its team within window whose actor
        it moves, the median distance to the point drops below accept of what it was; else no swap."""
        own = np.array([self.own_distance(row, row.jersey, row.fa, row.fb) for row in self.rows.itertuples()])
        out = self.rows['permutation'].copy()
        for index, row in self.rows.iterrows():
            if not row.permutation:
                continue
            moved = dict(row.permutation)
            near = self.rows[(self.rows['period'] == row.period) & (self.rows['is_home'] == row.is_home)
                             & ((self.rows['video_time'] - row.video_time).abs() <= self.window) & self.rows['jersey'].isin(moved)]
            before = np.nanmedian(own[near.index]) if len(near) else np.nan
            after = np.nanmedian([self.own_distance(q, moved[q.jersey], q.fa, q.fb) for q in near.itertuples()]) if len(near) else np.nan
            if not after <= self.accept * before:
                out[index] = ()
        return out

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        self.flip()
        self.rows['permutation'] = self.permutations(self.anchors())
        self.rows['permutation'] = self.accepted()
        self.rows['track'] = [dict(p).get(j, j) for p, j in zip(self.rows['permutation'], self.rows['jersey'])]
        self.rows['distance_before'] = [self.own_distance(row, row.jersey, row.fa, row.fb) for row in self.rows.itertuples()]
        self.rows['distance_after'] = [self.own_distance(row, row.track, row.fa, row.fb) for row in self.rows.itertuples()]

        segments = []
        for (period, is_home), part in self.rows.sort_values('video_time').groupby(['period', 'is_home']):
            frame_ids = part['mark_frame'].to_numpy()
            borders = np.r_[frame_ids[0], (frame_ids[1:] + frame_ids[:-1]) // 2, frame_ids[-1]]
            for n, permutation in enumerate(part['permutation']):
                for jersey, track in permutation:
                    segments.append({'game_id': self.game_id, 'period': period, 'is_home': bool(is_home),
                                     'frame_from': borders[n], 'frame_to': borders[n + 1], 'jersey': jersey, 'track': track})
        segments = pd.DataFrame(segments)
        if len(segments):
            # neighbours with the same swap join into one segment
            segments = segments.sort_values(['period', 'is_home', 'jersey', 'track', 'frame_from'])
            is_new = ((segments[['period', 'is_home', 'jersey', 'track']] != segments[['period', 'is_home', 'jersey', 'track']].shift()).any(axis=1)
                      | (segments['frame_from'] > segments['frame_to'].shift()))
            segments = (segments.assign(block=is_new.cumsum())
                        .groupby('block').agg({'game_id': 'first', 'period': 'first', 'is_home': 'first', 'jersey': 'first',
                                               'track': 'first', 'frame_from': 'min', 'frame_to': 'max'}).reset_index(drop=True))

        # fa, fb: the flip of the StatsBomb pitch (x, y) of the period and team, StatsBombTracks.actor_360 reads the 360 with it
        columns = ['game_id', 'sb_id', 'period', 'video_time', 'frame_id', 'mark_frame', 'player_id', 'jersey', 'is_home',
                   'track', 'distance_before', 'distance_after', 'fa', 'fb']
        return segments, self.rows[columns]


class StatsBombTracks(object):
    """The PFF tracks against the StatsBomb points: whose track is whose, where the man on the ball is when PFF lost him.

    swaps
        The PFF tracks swapped within a team, found and undone by the StatsBomb anchors.

        PFF mixes the ids of teammates for minutes at a time (the final, Argentina's left in the first half: Romero,
        Tagliafico, Di Maria in a ring, the track of "Romero" 35-47 m from his own events at 15-25'). StatsBomb is the
        truth of who did what; its point is the ball, ~2.6 m from the actor on the median.
            the anchors   a decision of data/pff/sb_decisions.feather (StatsBombDecisions.decisions): the one track of the actor's
                          team clearly at the point at the StatsBomb mark (within near, the next one margin further),
                          weight 1; a shot: every player StatsBomb names in the freeze frame, weight freeze_weight
            the votes     at every decision the anchors of the team within window seconds vote player -> track; the
                          permutation of the jerseys is the assignment of the votes (Hungarian), the identity a hair ahead
                          (prior) so nothing moves without a reason; a teammate votes only when the actor's own track is beyond
                          own_far of the point, the own track within own_near votes for no swap (without it the swaps went
                          wrong in most games, the ball ~2.6 m from the actor puts a teammate at the point often)
            the check     a permutation stays when the players it moves come closer to their points on its window
                          (median after <= accept x before), else no swap
            the segments  the decisions in a row with the same permutation; a border halfway between two decisions
        The final: the actor track changed on 5.9% of the decisions, there 11.8 m -> 3.4 m from the point, the teleports
        of the actor track between decisions under 3 s apart 4 -> 2. The freeze frames agree with PFF on 167 of 170.
        The StatsBomb pitch: preprocessed coordinates 0..105 x 0..68, the flip per period and team by the actors.
        Out: data/pff/sb_track_swaps.feather (game_id, period, is_home, frame_from, frame_to, jersey, track: read the track
        `track` as the player `jersey` on these frames) and data/pff/sb_decisions_tracks.feather (the decisions with the
        corrected actor track and the distances before / after).

    actor_360
        The StatsBomb 360 frames where the PFF tracking lost the man on the ball.

        In the decisions where the actor's PFF track is far from the StatsBomb point (StatsBombTracks.swaps, distance_after
        beyond far), the 360 frame agrees with the PFF cloud as well as in the clean rows (3826, 10514: 3.3-3.4 m against
        3.0-3.2 m, the nearest PFF track of the team to a 360 point): the clock and the pitch are fine, PFF lost the actor
        (his track ~15 m away, no PFF track at all at his 360 point in 70-80% of these rows).
            the actor      PFF when his track is within far of the StatsBomb point; else the 360 actor point
                           (actor_source = '360', his velocity unknown); else the row is dropped (no 360 frame)
        The 360 points are StatsBomb's own coordinates (0..105 x 0..68 after sb_preprocessor.py) at the event, the flip of the
        period and team (fa, fb) from StatsBombTracks.swaps. The PFF tracks are those at the StatsBomb mark (mark_frame).
        Out: data/pff/sb_actor_fix.feather (game_id, sb_id, actor_source: pff / 360 / drop, actor_x, actor_y).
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

        # actor_360: metres from the StatsBomb point to a track that is still his
        self.far = 10.0

    def swaps(self) -> None:
        """The swaps of the 54 games; data/pff/sb_track_swaps.feather, sb_decisions_tracks.feather."""
        decisions = pd.read_feather(self.decisions_path)
        games = sorted(decisions['game_id'].unique())

        events = pd.read_feather(self.sb_events_path, columns=['match_id', 'id', 'ball_x', 'ball_y', 'shot_freeze_frame'])
        frames = pd.read_feather(self.frames_path, columns=['game_id', 'frame_id', 'video_time_ms'])
        rosters = pd.read_feather(self.rosters_path)
        names = pd.read_csv(self.names_path, usecols=['game_id', 'player_id', 'sb_player', 'home'])
        offs = pd.read_feather(self.players_off_path)

        all_segments, all_rows = [], []
        for game_id in games:
            segments, rows = GameTracks(game_id, decisions, events, frames, rosters, names, offs).run()
            all_segments.append(segments)
            all_rows.append(rows)
            changed = rows['jersey'] != rows['track']
            print(f"{game_id}: {len(rows):,} decisions, actor track changed {changed.mean():.1%}, "
                  f"there {rows.loc[changed, 'distance_before'].median():.1f} -> {rows.loc[changed, 'distance_after'].median():.1f} m, "
                  f"beyond 10 m {(rows['distance_before'] > 10).mean():.1%} -> {(rows['distance_after'] > 10).mean():.1%}", flush=True)

        save_feather(pd.concat(all_segments, ignore_index=True), self.swaps_path)
        rows = pd.concat(all_rows, ignore_index=True)
        save_feather(rows, self.tracks_path)
        changed = rows['jersey'] != rows['track']
        print(f'all: actor track changed {changed.mean():.1%}, beyond 10 m {(rows["distance_before"] > 10).mean():.1%} -> '
              f'{(rows["distance_after"] > 10).mean():.1%}')
        print(self.swaps_path, self.tracks_path)

    def _game_actors(self, game_id: int, rows: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
        players = pd.read_feather(self.players_path.format(game_id), columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y'])
        players = players[players['frame_id'].isin(set(rows['mark_frame']))]
        own = players.set_index(['frame_id', 'is_home_team', 'jersey'])[['x', 'y']]

        frames = {sb_id: part for sb_id, part in coords[coords['match_id'] == rows['match_id'].iloc[0]].groupby('id')}

        actor = []
        for row in rows.itertuples():
            frame = frames.get(row.sb_id)
            key = (row.mark_frame, bool(row.is_home), int(row.track))

            if row.distance_after <= self.far and key in own.index:
                x, y = own.loc[key]
                source = 'pff'
            elif frame is not None and frame['is_actor'].any():
                point = frame[frame['is_actor']].iloc[0]
                x, y = (point['coord_x'] - 52.5) * row.fa, (point['coord_y'] - 34) * row.fb
                source = '360'
            else:
                x, y, source = np.nan, np.nan, 'drop'
            actor.append({'game_id': game_id, 'sb_id': row.sb_id, 'actor_source': source, 'actor_x': x, 'actor_y': y})

        return pd.DataFrame(actor)

    def actor_360(self) -> None:
        """The source of every actor; data/pff/sb_actor_fix.feather."""
        rows = pd.read_feather(self.tracks_path)
        decisions = pd.read_feather(self.decisions_path, columns=['game_id', 'sb_id', 'match_id'])
        rows = rows.merge(decisions, on=['game_id', 'sb_id'], how='left', validate='one_to_one')
        games = sorted(rows['game_id'].unique())

        coords = pd.read_feather(self.sb_coords_path, columns=['match_id', 'id', 'is_teammate', 'is_actor', 'coord_x', 'coord_y'])
        coords = coords[coords['match_id'].isin(set(rows['match_id']))]

        all_actor = []
        for game_id in games:
            actor = self._game_actors(game_id, rows[rows['game_id'] == game_id], coords)
            all_actor.append(actor)
            share = actor['actor_source'].value_counts(normalize=True)
            print(f"{game_id}: {len(actor):,} decisions, pff {share.get('pff', 0):.1%}, 360 {share.get('360', 0):.1%}, "
                  f"drop {share.get('drop', 0):.1%}", flush=True)

        actor = pd.concat(all_actor, ignore_index=True)
        save_feather(actor, self.actor_path)
        share = actor['actor_source'].value_counts(normalize=True)
        print(f"all: pff {share.get('pff', 0):.1%}, 360 {share.get('360', 0):.1%}, drop {share.get('drop', 0):.1%}")
        print(self.actor_path)
