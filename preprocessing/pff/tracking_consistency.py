import numpy as np
import pandas as pd

from config import config
from preprocessing.pff.events import EventsPreprocessing
from utils.functions import save_feather


class TrackingConsistency(object):
    """Does the PFF tracking agree with the PFF events of the same game: the reason to drop a game.

    Every PFF event stores a snapshot of all 22 players (home_players / away_players: player_id, x, y) at its frame.
    In a consistent game the tracking frame holds the same points: 54 of 64 games, 100% within 0.5 m.
    In 10 games 30-58% only, and the gap is not ours, not time and not swapped shirts:
    the raw tracking (data/pff/tracking/players) shows it too, the ball agrees within 0.2 m, a lag of +-5 s
    does not help, without labels 22% of the visible players have no tracked point within 2 m.
    Example: Morocco - Portugal, 2nd half, Pepe 1.8 m from the ball in the event, his track 10-20 m away.

    Per game and period, sampled every sample_step-th pass:
    label_match: the track with his shirt within match_radius of his snapshot position;
    free_match_visible / free_match_estimated: any tracked point within match_radius, VISIBLE / ESTIMATED players;
    ball_gap: event ball vs tracked ball; actor_ball_event / actor_ball_tracking: passer to ball in each source.
    A game is broken when label_match < broken_threshold in any period (the shares are 1.0 or below 0.6).
    """

    def __init__(self, sample_step: int = 5):

        self.sample_step = sample_step
        self.match_radius = 0.5
        self.broken_threshold = 0.9

        self.events_columns = ['game_id', 'period', 'event', 'frame_id', 'team_id', 'is_home', 'player_id',
                               'actor_x', 'actor_y', 'ball_x', 'ball_y', 'home_players', 'away_players']

        self.players_columns = ['frame_id', 'is_home_team', 'jersey', 'x', 'y']

    def _game(self, game_id: int, events: pd.DataFrame, key: pd.DataFrame, frames: pd.DataFrame) -> list[dict]:
        """One row per period."""
        passes = (events
                  .loc[(events['event'] == 'PASS') & events['frame_id'].notna() & events['home_players'].notna()]
                  .iloc[::self.sample_step])

        players = pd.read_feather(f"{config.data['pff']['players']}/{game_id}.feather",
                                  columns=self.players_columns)
        players['jersey'] = players['jersey'].astype('Int16')

        shirts = key.loc[key['game_id'] == game_id]
        shirt_to_player = {(side, int(jersey)): player
                           for side, jersey, player in zip(shirts['is_home_team'], shirts['jersey'], shirts['player_id'])}

        by_frame = {frame_id: part for frame_id, part in players.groupby('frame_id')}
        ball = frames.loc[frames['game_id'] == game_id].set_index('frame_id')[['ball_x', 'ball_y']]

        rows = []
        for period, part in passes.groupby('period'):
            label, free_visible, free_estimated = [], [], []
            ball_gap, actor_ball_event, actor_ball_tracking = [], [], []

            for event in part.itertuples():
                frame = by_frame.get(event.frame_id)
                if frame is None:
                    continue

                points = frame[['x', 'y']].to_numpy(dtype='float64')
                labels = np.array([shirt_to_player.get((side, int(jersey)))
                                   for side, jersey in zip(frame['is_home_team'], frame['jersey'])], dtype=object)

                for snapshot in list(event.home_players) + list(event.away_players):
                    distance = np.hypot(points[:, 0] - snapshot['x'], points[:, 1] - snapshot['y'])
                    is_free = distance.min() < self.match_radius

                    if snapshot['visibility'] == 'VISIBLE':
                        free_visible.append(is_free)
                    else:
                        free_estimated.append(is_free)

                    own = labels == snapshot['player_id']
                    label.append(bool(own.any() and distance[own].min() < self.match_radius))

                if event.frame_id in ball.index:
                    tracked_ball = ball.loc[event.frame_id]
                    ball_gap.append(np.hypot(tracked_ball['ball_x'] - event.ball_x, tracked_ball['ball_y'] - event.ball_y))
                    actor_ball_event.append(np.hypot(event.actor_x - event.ball_x, event.actor_y - event.ball_y))

                    own = labels == event.player_id
                    if own.any():
                        actor = points[own][0]
                        actor_ball_tracking.append(np.hypot(actor[0] - tracked_ball['ball_x'],
                                                            actor[1] - tracked_ball['ball_y']))

            rows.append({'game_id': game_id, 'period': period, 'passes': len(part), 'snapshot_players': len(label),
                         'label_match': np.mean(label),
                         'free_match_visible': np.mean(free_visible),
                         'free_match_estimated': np.mean(free_estimated) if free_estimated else np.nan,
                         'ball_gap': np.nanmedian(ball_gap),
                         'actor_ball_event': np.nanmedian(actor_ball_event),
                         'actor_ball_tracking': np.nanmedian(actor_ball_tracking)})

        return rows

    def transform(self, game_ids: list[int] | None = None) -> pd.DataFrame:
        """Per game and period shares, is_broken per game; data/pff/tracking_consistency.feather."""
        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.events_columns)

        rosters = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'team_id', 'player_id', 'jersey'])
        key = EventsPreprocessing.build_roster_key(events, rosters)

        frames = pd.read_feather(config.data['pff']['frames'], columns=['game_id', 'frame_id', 'ball_x', 'ball_y'])

        game_ids = game_ids or sorted(events['game_id'].unique())

        rows = []
        for game_id in game_ids:
            rows += self._game(game_id, events.loc[events['game_id'] == game_id], key, frames)
            print(game_id, f"label match {pd.DataFrame(rows[-2:])['label_match'].round(3).tolist()}", flush=True)

        consistency = pd.DataFrame(rows)
        consistency['is_broken'] = (consistency
                                    .groupby('game_id')['label_match']
                                    .transform(lambda share: share.min() < self.broken_threshold))

        save_feather(consistency, config.data['pff']['tracking_consistency'])

        by_game = consistency.groupby('game_id').agg(is_broken=('is_broken', 'first'),
                                                     label_match=('label_match', 'mean'),
                                                     free_match_visible=('free_match_visible', 'mean'),
                                                     free_match_estimated=('free_match_estimated', 'mean'),
                                                     ball_gap=('ball_gap', 'median'),
                                                     actor_ball_event=('actor_ball_event', 'median'),
                                                     actor_ball_tracking=('actor_ball_tracking', 'median'))

        print('\nconsistent vs broken games (means of the per game values):')
        print(by_game.groupby('is_broken').agg(['mean', 'min', 'max']).round(3).T.to_string())
        print(f"\nbroken: {by_game.index[by_game['is_broken']].tolist()}")

        return consistency
