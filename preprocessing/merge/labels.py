import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import config
from preprocessing.pff.events import EventsPreprocessing
from utils.functions import save_feather


class PffStatsBombLabels(object):
    """The PFF labels checked against StatsBomb. Every method writes its own table, the inputs of the PFF pipeline.

    actor_vote         who touched the ball, when PFF and StatsBomb name different players: a clearly nearer teammate
                       replaces the PFF actor, the unclear cases are marked as disputed
    clearances         the PFF passes that StatsBomb calls clearances, headers and contested balls only
    event_flags        miscontrols, injury kick-outs and deflections among the PFF events
    receiver_relabels  the complete passes where PFF names a wrong receiver
    """

    def __init__(self, statsbomb_dir: str = 'preprocessing/statsbomb'):

        self.statsbomb_dir = Path(os.path.expanduser(statsbomb_dir))
        self.matched_passes_path = Path('data') / 'pff_statsbomb_passes_wc2022.csv'
        self.passes_check_path = 'experiments/results/call_pff_sb_360_check_54.csv'
        self.relabels_path = 'data/pff/pff_sb_relabels.feather'

        self.max_time_gap = 1.5
        self.window_minutes = 5
        self.offset_grid = np.arange(-15, 15.001, 0.05)
        self.offset_radius = 0.3

        self.ball_margin = 2.0

        self.period_start_minute = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}

        self.sb_passes = ['Pass', 'RecoveryPass', 'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff',
                          'DuelRecoveryPass', 'InterceptionPass', 'DuelInterceptionPass', 'ThrowInFailed']
        self.sb_on_ball = self.sb_passes + ['Carry', 'StayCarry', 'WalkCarry', 'DribbleCarry', 'Clearance', 'Shot',
                                            'PenaltyShot', 'FreeKickShot', 'CornerShot', 'Dribble', 'Miscontrol',
                                            'Dispossessed', 'Receipt', 'Block', 'Interception', 'Shield',
                                            'InjuryClearance', '50/50', 'ControlRecovery', 'FailedRecovery']

        self.sb_opponents = ['pressure_player_id1', 'pressure_player_id2', 'pressure_player_id3', 'tackle_player_id',
                             'dribble_past_player_id', '50_50_player_id', 'aerial_lost_player_id', 'foul_player_id']

        preprocessing = EventsPreprocessing()
        self.action_events = preprocessing.action_events
        self.passes = preprocessing.passes
        self.carries = preprocessing.carries
        self.clearance_events = preprocessing.clearances

        self.events_columns = ['game_id', 'event_id', 'period', 'minute', 'second', 'ms', 'event_time', 'frame_id',
                               'team_id', 'is_home', 'player_id', 'event', 'target_player_id', 'receiver_player_id',
                               'pass_outcome']

        self.keys = ['game_id', 'event_id']

        # clearances
        self.offset_max_time_gap = 5.0
        self.clearance_columns = ['game_id', 'event_id', 'period', 'minute', 'second', 'ms', 'player_id', 'event',
                                  'body_part', 'pass_type']

        # event_flags
        self.flag_keys = ['game_id', 'period', 'event_time', 'event', 'player_id']
        self.sb_deflections = ['Interception', 'Miscontrol', 'Block', 'FailedRecovery', 'Dispossessed', '50/50']
        # with one of these nearby it is a decision, not a deflection
        self.sb_decisions = self.sb_passes + ['Carry', 'StayCarry', 'WalkCarry', 'DribbleCarry', 'HandCarry', 'Dribble', 'Clearance',
                                              'Shot', 'PenaltyShot', 'FreeKickShot', 'CornerShot', 'InjuryClearance']

        # receiver_relabels
        self.relabel_max_distance = 15.0
        self.relabel_window = 8.0

    def _sb_on_ball_events(self) -> pd.DataFrame:
        """The StatsBomb events with the ball, t in seconds."""
        columns = ['match_id', 'period', 't', 'player', 'player_id', 'event', 'recipient_id', 'old_id'] + self.sb_opponents

        sb = pd.read_feather(self.statsbomb_dir / 'data' / 'preprocessed_events.feather', columns=columns)
        sb = sb.loc[sb['event'].isin(self.sb_on_ball)].copy()
        sb['t'] = sb['t'] / 1000

        return sb

    def _players_mapping(self, sb: pd.DataFrame) -> pd.DataFrame:
        """PFF player_id -> StatsBomb player_id per game, by the most frequent name among the matched passes."""
        matched = pd.read_csv(self.matched_passes_path, usecols=['game_id', 'sb_match_id', 'player_id', 'sb_player',
                                                                 'target_player_id', 'sb_recipient'])

        games = (matched[['game_id', 'sb_match_id']]
                 .dropna()
                 .drop_duplicates()
                 .astype('int64')
                 .rename(columns={'sb_match_id': 'match_id'}))

        pairs = pd.concat([
            matched[['game_id', 'player_id', 'sb_player']],
            matched[['game_id', 'target_player_id', 'sb_recipient']].set_axis(['game_id', 'player_id', 'sb_player'],
                                                                              axis=1)
        ]).dropna()

        pairs = (pairs
                 .groupby(['game_id', 'player_id', 'sb_player'])
                 .size()
                 .rename('n')
                 .reset_index()
                 .sort_values('n', ascending=False)
                 .drop_duplicates(['game_id', 'player_id']))

        names = (sb[['match_id', 'player', 'player_id']]
                 .drop_duplicates(['match_id', 'player'])
                 .rename(columns={'player': 'sb_player', 'player_id': 'sb_player_id'}))

        players = (pairs
                   .merge(games, on='game_id', validate='m:1')
                   .merge(names, on=['match_id', 'sb_player'], how='inner', validate='m:1'))

        return players[['game_id', 'player_id', 'match_id', 'sb_player_id']].astype('int64')

    def _add_sb_clock(self, events: pd.DataFrame, sb: pd.DataFrame) -> pd.DataFrame:
        """Adds t, the PFF time on the StatsBomb clock. The shift is fitted on the pass times in windows of 5 minutes."""
        period_start = events['period'].map(self.period_start_minute) * 60
        events['pff_t'] = period_start + events['minute'] * 60 + events['second'] + events['ms'] / 1000
        events['window'] = events['minute'] // self.window_minutes

        sb_times = {key: np.sort(part['t'].to_numpy())
                    for key, part in sb.loc[sb['event'].isin(self.sb_passes)].groupby(['match_id', 'period'])}

        offsets = []
        passes = events.loc[events['event'].isin(self.passes)]

        for (game_id, match_id, period, window), part in passes.groupby(['game_id', 'match_id', 'period', 'window']):
            times = sb_times.get((match_id, period))
            if times is None or len(times) < 2:
                continue

            shifted = part['pff_t'].to_numpy()[:, None] + self.offset_grid[None, :]
            idx = np.clip(np.searchsorted(times, shifted), 1, len(times) - 1)
            gap = np.minimum(np.abs(times[idx] - shifted), np.abs(times[idx - 1] - shifted))

            offsets.append((game_id, period, window, self.offset_grid[(gap < self.offset_radius).sum(axis=0).argmax()]))

        offsets = pd.DataFrame(offsets, columns=['game_id', 'period', 'window', 'offset'])

        events = events.merge(offsets, on=['game_id', 'period', 'window'], how='left', validate='m:1')
        events['t'] = events['pff_t'] + events['offset'].fillna(0)

        return events

    def _nearest_sb_event(self, events: pd.DataFrame, sb: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        """The StatsBomb event nearest in time to every PFF event, within max_time_gap; NaN if none."""
        sb = sb.copy()
        sb['sb_t'] = sb['t']

        return pd.merge_asof(events.sort_values('t'), sb.sort_values('t'), on='t', by=by,
                             direction='nearest', tolerance=self.max_time_gap)

    @staticmethod
    def _ball_distances(candidates: pd.DataFrame, roster_key: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """The distances of the PFF actor and the StatsBomb actor to the ball: d_<actor>_<moment>.

        The moment is the time of the event in PFF or in StatsBomb. opponents_for_sb: the share of the StatsBomb opponents
        of the event who stand nearer to the StatsBomb actor.
        """
        rows = []

        for game_id, part in candidates.groupby('game_id'):
            game_frames = frames.loc[frames['game_id'] == game_id].sort_values('video_time_ms')
            video_time = game_frames['video_time_ms'].to_numpy()

            players = pd.read_feather(f"{config.data['pff']['preprocessed_players']}/{game_id}.feather",
                                      columns=['game_id', 'frame_id', 'is_home_team', 'jersey', 'x', 'y'])
            players = players.merge(roster_key, on=['game_id', 'is_home_team', 'jersey'], how='inner', validate='m:1')
            players = players.set_index(['frame_id', 'player_id'])[['x', 'y']].sort_index()

            def location(frame_id, player_id):
                if pd.isna(player_id) or (frame_id, player_id) not in players.index:
                    return None
                return players.loc[(frame_id, player_id)].to_numpy(dtype='float64').ravel()[:2]

            for event in part.itertuples():
                row = {'game_id': game_id, 'event_id': event.event_id}

                for moment, shift in [('pff', 0.0), ('sb', event.sb_t - event.t)]:
                    i = min(np.searchsorted(video_time, event.event_time * 1000 + shift * 1000), len(video_time) - 1)
                    frame = game_frames.iloc[i]
                    ball = np.array([frame['ball_x'], frame['ball_y']], dtype='float64')

                    for who, player_id in [('pff', event.player_id), ('sb', event.sb_actor_id)]:
                        point = location(frame['frame_id'], player_id)
                        row[f'd_{who}_{moment}'] = np.hypot(*(point - ball)) if point is not None else np.nan

                    if moment == 'sb':
                        pff_point = location(frame['frame_id'], event.player_id)
                        sb_point = location(frame['frame_id'], event.sb_actor_id)
                        votes = []

                        for opponent in event.opponents:
                            point = location(frame['frame_id'], opponent)
                            if point is None or pff_point is None or sb_point is None:
                                continue
                            votes.append(np.hypot(*(point - sb_point)) < np.hypot(*(point - pff_point)))

                        row['opponents_for_sb'] = np.mean(votes) if votes else np.nan

                rows.append(row)

        return pd.DataFrame(rows)

    @staticmethod
    def _broken_game_ids() -> np.ndarray:
        consistency = pd.read_feather(config.data['pff']['tracking_consistency'])
        return consistency.loc[consistency['is_broken'], 'game_id'].unique()

    def actor_vote(self, game_ids: list[int] | None = None) -> pd.DataFrame:
        """The disputed actors and targets; data/pff/sb_actor_vote.feather.

        Example: Perisic in PFF, Kramaric in StatsBomb; Kramaric is 1.2 m from the ball, Perisic 12.9 m -> Kramaric.
        """
        sb = self._sb_on_ball_events()
        players = self._players_mapping(sb)
        sb_to_pff = {(g, s): p for g, p, s in zip(players['game_id'], players['player_id'], players['sb_player_id'])}

        broken_game_ids = self._broken_game_ids()

        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.events_columns)
        events = events.drop_duplicates(self.keys)
        events = events.loc[events['event'].isin(self.action_events) & events['player_id'].notna()
                            & ~events['game_id'].isin(broken_game_ids)]
        if game_ids is not None:
            events = events.loc[events['game_id'].isin(game_ids)]

        events = events.merge(players, on=['game_id', 'player_id'], how='inner', validate='m:1')
        events = self._add_sb_clock(events, sb)

        sb = sb.rename(columns={'player_id': 'sb_player_id'})

        # 1. the same player on the StatsBomb side
        same = self._nearest_sb_event(events, sb[['match_id', 'period', 'sb_player_id', 't', 'event']]
                                      .rename(columns={'event': 'sb_event'}), by=['match_id', 'period', 'sb_player_id'])
        missing = same.loc[same['sb_event'].isna()].drop(columns=['sb_event', 'sb_t'])

        # 2. another StatsBomb player at that moment
        other = self._nearest_sb_event(missing.drop(columns=['sb_player_id']),
                                       sb.rename(columns={'sb_player_id': 'sb_other_id', 'event': 'sb_event'})
                                       [['match_id', 'period', 't', 'sb_other_id', 'sb_event'] + self.sb_opponents],
                                       by=['match_id', 'period'])
        other = other.loc[other['sb_event'].notna()].copy()

        other['sb_actor_id'] = [sb_to_pff.get((g, s)) for g, s in zip(other['game_id'], other['sb_other_id'])]
        other['opponents'] = [[sb_to_pff.get((g, s)) for s in row if pd.notna(s) and (g, s) in sb_to_pff]
                              for g, row in zip(other['game_id'], other[self.sb_opponents].to_numpy())]

        # PFF has its own event of that player at the moment: not the same touch
        pff_times = events[['game_id', 'period', 'player_id', 't']].rename(columns={'player_id': 'sb_actor_id'})
        pff_times['pff_other_t'] = pff_times['t']
        other = pd.merge_asof(other.dropna(subset=['sb_actor_id']).astype({'sb_actor_id': 'int64'}).sort_values('t'),
                              pff_times.astype({'sb_actor_id': 'int64'}).sort_values('t'), on='t',
                              by=['game_id', 'period', 'sb_actor_id'], direction='nearest', tolerance=self.max_time_gap)
        other = other.loc[other['pff_other_t'].isna()]

        rosters = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'team_id', 'player_id', 'jersey'])
        roster_key = EventsPreprocessing.build_roster_key(
            pd.read_feather(config.data['pff']['preprocessed_events'], columns=['game_id', 'team_id', 'is_home']),
            rosters)

        teams = rosters.drop_duplicates(['game_id', 'player_id']).astype({'team_id': 'int64'})
        team_of = dict(zip(zip(teams['game_id'], teams['player_id']), teams['team_id']))
        other['is_teammate'] = [team_of.get((g, a)) == team_of.get((g, b))
                                for g, a, b in zip(other['game_id'], other['player_id'], other['sb_actor_id'])]

        frames = pd.read_feather(config.data['pff']['frames'], columns=['game_id', 'frame_id', 'video_time_ms',
                                                                         'ball_x', 'ball_y'])
        other = other.merge(self._ball_distances(other, roster_key, frames), on=self.keys, how='left', validate='1:1')

        is_for_sb = (((other['d_pff_pff'] - other['d_sb_pff']) > self.ball_margin)
                     & ((other['d_pff_sb'] - other['d_sb_sb']) > self.ball_margin))
        is_for_pff = (((other['d_sb_pff'] - other['d_pff_pff']) > self.ball_margin)
                      & ((other['d_sb_sb'] - other['d_pff_sb']) > self.ball_margin))

        other['is_replaced'] = is_for_sb & other['is_teammate']
        other['is_actor_disputed'] = ~other['is_replaced'] & ~is_for_pff

        # 3. the PFF target against the StatsBomb recipient
        sb_passes = sb.loc[sb['event'].isin(self.sb_passes), ['match_id', 'period', 'sb_player_id', 't', 'recipient_id']]
        passes = self._nearest_sb_event(events.loc[events['event'].isin(self.passes)], sb_passes,
                                        by=['match_id', 'period', 'sb_player_id']).dropna(subset=['recipient_id'])

        passes['sb_recipient'] = [sb_to_pff.get((g, s)) for g, s in zip(passes['game_id'], passes['recipient_id'])]
        is_other_recipient = passes['sb_recipient'].notna() & passes['target_player_id'].notna() & (
                passes['sb_recipient'] != passes['target_player_id'])
        is_complete = passes['pass_outcome'] == 'COMPLETE'

        passes['is_target_disputed'] = is_other_recipient & (~is_complete
                                                             | (passes['receiver_player_id'] == passes['target_player_id']))

        vote = (events[self.keys]
                .merge(other.loc[other['is_replaced'], self.keys + ['sb_actor_id']], on=self.keys, how='left', validate='1:1')
                .merge(other.loc[other['is_actor_disputed'], self.keys].assign(is_actor_disputed=True),
                       on=self.keys, how='left', validate='1:1')
                .merge(passes.loc[passes['is_target_disputed'], self.keys].assign(is_target_disputed=True),
                       on=self.keys, how='left', validate='1:1'))

        vote['is_actor_disputed'] = vote['is_actor_disputed'] == True
        vote['is_target_disputed'] = vote['is_target_disputed'] == True
        vote = vote.loc[vote['sb_actor_id'].notna() | vote['is_actor_disputed'] | vote['is_target_disputed']]

        save_feather(vote, config.data['pff']['sb_actor_vote'])

        print(f"actions {len(events):,} in {events['game_id'].nunique()} games, another StatsBomb actor {len(other):,}: "
              f"replaced {int(other['is_replaced'].sum()):,}, kept {int(is_for_pff.sum()):,}, "
              f"disputed {int(other['is_actor_disputed'].sum()):,}; "
              f"opponents for StatsBomb where replaced {other.loc[other['is_replaced'], 'opponents_for_sb'].mean():.2f}, "
              f"where kept {other.loc[is_for_pff, 'opponents_for_sb'].mean():.2f}")
        print(f"passes with a StatsBomb recipient {len(passes):,}: target disputed "
              f"{int(passes['is_target_disputed'].sum()):,} (failed {int((passes['is_target_disputed'] & ~is_complete).sum()):,})")

        return vote

    def _sb_passes_and_clearances(self) -> pd.DataFrame:
        """The StatsBomb passes (for the clock) and clearances, t in seconds."""
        columns = ['match_id', 'period', 't', 'player', 'player_id', 'event']

        sb = pd.read_feather(self.statsbomb_dir / 'data' / 'preprocessed_events.feather', columns=columns)
        sb = sb.loc[sb['event'].isin(self.sb_passes + ['Clearance'])].copy()

        sb['t'] = sb['t'] / 1000

        return sb

    def clearances(self) -> pd.DataFrame:
        """is_sb_clearance for the PFF passes; data/pff/sb_clearances.feather.

        Example: a centre back heads a cross out to the touchline, a pass in PFF -> a clearance.
        """
        sb = self._sb_passes_and_clearances()
        players = self._players_mapping(sb)
        sb = sb.rename(columns={'player_id': 'sb_player_id'})

        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.clearance_columns)
        events = events.drop_duplicates(self.keys)
        events = events.loc[events['event'].isin(self.passes) & events['player_id'].notna()].copy()

        events = events.merge(players, on=['game_id', 'player_id'], how='inner', validate='m:1')

        period_start = events['period'].map(self.period_start_minute) * 60
        events['t'] = period_start + events['minute'] * 60 + events['second'] + events['ms'] / 1000

        # the clock offset by game and period: the median over the passes of the same player
        pairs = events[['game_id', 'match_id', 'period', 'sb_player_id', 't']].merge(
            sb.loc[sb['event'] != 'Clearance', ['match_id', 'period', 'sb_player_id', 't']],
            on=['match_id', 'period', 'sb_player_id'], suffixes=('', '_sb'), validate='m:m')

        pairs['dt'] = pairs['t_sb'] - pairs['t']
        pairs = pairs.loc[pairs['dt'].abs() < self.offset_max_time_gap]

        offsets = pairs.groupby(['game_id', 'period'])['dt'].median().rename('offset').reset_index()

        events = events.merge(offsets, on=['game_id', 'period'], how='left', validate='m:1')
        events['t'] = events['t'] + events['offset'].fillna(0)

        matched = self._nearest_sb_event(events, sb[['match_id', 'period', 'sb_player_id', 't', 'event']]
                                         .rename(columns={'event': 'sb_event'}), by=['match_id', 'period', 'sb_player_id'])

        is_header = matched['body_part'].astype(str).str.contains('HEAD')
        is_contest = matched['pass_type'] == 'CREATES_CONTEST'

        matched['is_sb_clearance'] = (matched['sb_event'] == 'Clearance') & (is_header | is_contest)

        clearances = matched[self.keys + ['is_sb_clearance']]

        save_feather(clearances, config.data['pff']['sb_clearances'])

        print(f"StatsBomb clearance on a PFF pass: {int((matched['sb_event'] == 'Clearance').sum()):,}, "
              f"voted (header or contest): {int(clearances['is_sb_clearance'].sum()):,} "
              f"of {len(clearances):,} matched passes")

        return clearances

    def event_flags(self, game_ids: list[int] | None = None) -> pd.DataFrame:
        """The PFF events StatsBomb sees differently; data/pff/sb_event_flags.feather.

        is_sb_miscontrol: the ball bounced off the player, the end of his carry is censored.
        is_sb_injury_kickout: the ball kicked out for an injury, not a decision.
        is_sb_deflection: the ball only hit the player, not a decision.
        """
        sb = self._sb_on_ball_events()
        players = self._players_mapping(sb)

        broken_game_ids = self._broken_game_ids()

        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.events_columns)
        events = events.loc[events['event'].isin(self.action_events) & events['player_id'].notna()
                            & ~events['game_id'].isin(broken_game_ids)]
        events = events.drop_duplicates(self.flag_keys)

        if game_ids is not None:
            events = events.loc[events['game_id'].isin(game_ids)]

        events = events.merge(players, on=['game_id', 'player_id'], how='inner', validate='m:1')
        events = self._add_sb_clock(events, sb)

        sb = sb.rename(columns={'player_id': 'sb_player_id'})

        flags = []
        for flag, sb_event, pff_events in [('is_sb_miscontrol', 'Miscontrol', self.carries),
                                           ('is_sb_injury_kickout', 'InjuryClearance', self.passes + self.clearance_events)]:
            marks = sb.loc[sb['event'] == sb_event, ['match_id', 'period', 'sb_player_id', 't']].assign(**{flag: True})

            matched = self._nearest_sb_event(events.loc[events['event'].isin(pff_events)], marks,
                                             by=['match_id', 'period', 'sb_player_id'])

            flags.append(matched.loc[matched[flag] == True, self.flag_keys + [flag]])

            print(f"{flag}: {int((matched[flag] == True).sum()):,} PFF {'carries' if flag == 'is_sb_miscontrol' else 'passes'} "
                  f"of {int((sb['event'] == sb_event).sum()):,} StatsBomb {sb_event}")

        flags.append(self._deflections(events, sb))

        result = (flags[0]
                  .merge(flags[1], on=self.flag_keys, how='outer', validate='1:1')
                  .merge(flags[2], on=self.flag_keys, how='outer', validate='1:1')
                  .reset_index(drop=True))

        result['is_sb_miscontrol'] = result['is_sb_miscontrol'] == True
        result['is_sb_injury_kickout'] = result['is_sb_injury_kickout'] == True
        result['is_sb_deflection'] = result['is_sb_deflection'] == True

        save_feather(result, config.data['pff']['sb_event_flags'])

        return result

    def _deflections(self, events: pd.DataFrame, sb: pd.DataFrame) -> pd.DataFrame:
        """The PFF passes where StatsBomb has a deflection of the player and no decision of his."""
        passes = events.loc[events['event'].isin(self.passes), self.flag_keys + ['match_id', 'sb_player_id', 't']]

        near = passes.merge(sb[['match_id', 'period', 'sb_player_id', 't', 'event']]
                            .rename(columns={'t': 'sb_t', 'event': 'sb_event'}),
                            on=['match_id', 'period', 'sb_player_id'], validate='m:m')
        near = near.loc[(near['sb_t'] - near['t']).abs() <= self.max_time_gap]

        near['is_deflection'] = near['sb_event'].isin(self.sb_deflections)
        near['is_decision'] = near['sb_event'].isin(self.sb_decisions)

        by_pass = near.groupby(self.flag_keys)[['is_deflection', 'is_decision']].any().reset_index()
        deflections = by_pass.loc[by_pass['is_deflection'] & ~by_pass['is_decision'], self.flag_keys]

        print(f"is_sb_deflection: {len(deflections):,} PFF passes of {len(passes):,} "
              f"({len(deflections) / len(passes):.2%}): StatsBomb has a deflection of the player and no decision")

        return deflections.assign(is_sb_deflection=True)

    @staticmethod
    def _player_location(row, player_id) -> tuple:
        """The location of the player in the StatsBomb metres; NaN if he is not in the frame."""
        for p in row.frame_offensive_players:
            if p['player_id'] == player_id and p['x'] is not None:
                return 52.5 + row.sign_x * p['x'], 34 + row.sign_y * p['y']
        return np.nan, np.nan

    def receiver_relabels(self) -> pd.DataFrame:
        """The wrong PFF receivers and how to fix them; data/pff/pff_sb_relabels.feather.

        By who stands nearer to the end of the pass in the PFF frame:
        relabel: the StatsBomb recipient, only the name in the PFF event is wrong.
        swap: the PFF receiver, the ids of the two are mixed up in the tracking too.
        flag: neither is close, the receiver is unknown.
        The next events of the wrong receiver get the same fix.
        """
        keys = ['game_id', 'event_time', 'player_id']
        raw_path = str(config.data['pff']['intentions']).replace('.feather', '_raw.feather')

        matched = pd.read_csv(self.matched_passes_path)
        matched = matched.loc[matched['sb_match_id'].notna() & matched['sb_player'].notna()]
        names = pd.concat([matched[['player_id', 'sb_player']].set_axis(['pid', 'name'], axis=1),
                           matched[['receiver_player_id', 'sb_recipient']].set_axis(['pid', 'name'], axis=1)]).dropna()
        names = names.groupby('pid')['name'].agg(lambda s: s.mode().iloc[0])
        ids = names.reset_index().drop_duplicates('name').set_index('name')['pid']

        passes = matched.loc[(matched['pass_outcome'] == 'COMPLETE') & (matched['sb_outcome'] == 'Complete')].copy()
        passes['pff_name'] = passes['receiver_player_id'].map(names)
        passes = passes.loc[passes['sb_recipient'].notna() & passes['pff_name'].notna() & (passes['pff_name'] != passes['sb_recipient'])]
        passes['sb_id'] = passes['sb_recipient'].map(ids)
        check = pd.read_csv(self.passes_check_path, usecols=keys + ['sign_x', 'sign_y', 'end_x', 'end_y'])
        passes = passes.merge(check, on=keys, validate='1:1')
        raw = pd.read_feather(raw_path, columns=keys + ['frame_offensive_players']).drop_duplicates(keys)
        passes = passes.merge(raw, on=keys, validate='1:1')

        gaps = []
        for row in passes.itertuples():
            pff, sb = self._player_location(row, row.receiver_player_id), self._player_location(row, row.sb_id)
            gaps.append((np.hypot(pff[0] - row.end_x, pff[1] - row.end_y), np.hypot(sb[0] - row.end_x, sb[1] - row.end_y)))
        passes[['pff_gap', 'sb_gap']] = gaps
        passes['fix'] = np.select([passes[['pff_gap', 'sb_gap']].isna().any(axis=1) | (passes[['pff_gap', 'sb_gap']].min(axis=1) > self.relabel_max_distance),
                                   passes['sb_gap'] < passes['pff_gap']], ['flag', 'relabel'], default='swap')
        print(f"{len(passes):,} passes with another receiver: {passes['fix'].value_counts().to_dict()}")

        events = pd.read_feather(raw_path, columns=keys).drop_duplicates(keys)
        events = events.sort_values(['game_id', 'event_time'])
        rows = [passes[['game_id', 'event_time', 'receiver_player_id', 'sb_id', 'fix']]
                .set_axis(['game_id', 'event_time', 'old_id', 'new_id', 'fix'], axis=1).assign(kind='target')]
        for row in passes.loc[passes['fix'] != 'flag'].itertuples():
            after = events.loc[(events['game_id'] == row.game_id) & (events['event_time'] > row.event_time + 0.01)
                               & (events['event_time'] <= row.event_time + self.relabel_window)]
            by_him = after['player_id'].to_numpy() == row.receiver_player_id
            n = len(by_him) if by_him.all() else int(np.argmin(by_him))
            if n:
                rows.append(pd.DataFrame({'game_id': row.game_id, 'event_time': after['event_time'].to_numpy()[:n],
                                          'old_id': row.receiver_player_id, 'new_id': row.sb_id, 'fix': row.fix, 'kind': 'actor'}))
        table = pd.concat(rows, ignore_index=True)
        save_feather(table, self.relabels_path)
        print(table.groupby(['kind', 'fix']).size().to_string())
        print(self.relabels_path)

        return table
