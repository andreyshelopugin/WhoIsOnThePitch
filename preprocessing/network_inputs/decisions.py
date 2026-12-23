import json
import os
import urllib.request
from itertools import groupby

import numpy as np
import pandas as pd

from config import config
from utils.functions import save_feather


class StatsBombDecisions(object):
    """What the StatsBomb events say of the ball. StatsBomb is the truth of who did what, PFF gives the frame.

    decisions        what the player on the ball decides: a pass, a carry, a shot, a clearance; sb_decisions.feather
    players_number   how many players each team has on the pitch; sb_players_number.feather, sb_players_off.feather
    possession       how long the team has had the ball at every decision; sb_possession.feather

    A spell is the on-ball events of one player in a row. It gives a CARRY for every carry in it and a row for the release:
    a pass, a shot or a clearance. The extra time (periods 3 and 4) has no clock and no frame.
    """

    def __init__(self):

        self.sb_events_path = 'preprocessing/statsbomb/data/preprocessed_events.feather'
        self.open_path = 'preprocessing/statsbomb/raw_data/events'
        self.open_url = 'https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{}.json'
        self.split_path = 'config/split_games.csv'
        self.names_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'
        self.clock_path = 'data/sb_pff_clock_offsets.csv'
        self.frames_path = config.data['pff']['frames']

        self.decisions_path = 'data/pff/sb_decisions.feather'
        self.players_number_path = 'data/pff/sb_players_number.feather'
        self.players_off_path = 'data/pff/sb_players_off.feather'
        self.possession_path = 'data/pff/sb_possession.feather'

        # the frame of a decision is this many seconds before the StatsBomb mark: the marks are late
        self.lead = 0.2

        # an incoming pass is at most this many seconds before the spell
        self.incoming_seconds = 15

        # a failed dribble: an opponent who takes the ball farther away (metres) took a loose ball
        self.tackle_m = 3.0

        # two carries closer in time are one, seconds
        self.same_moment = 0.1

        # fouled sooner after the start of a stay carry: he did not even touch the ball, seconds
        self.fouled_at_once = 1.0

        self.carries = {'Carry', 'StayCarry', 'WalkCarry', 'HandCarry', 'DribbleCarry', 'Dribble', 'GoalkeeperBallCollected'}

        # he held the ball 0.5 s or more before the release, else sb_preprocessor.py drops the touch
        self.held = {'Receipt', 'BallRecovery', 'FailedRecovery', 'ControlRecovery'}

        # he wanted to keep the ball and lost it: a CARRY with a censored point
        self.lost = {'Dispossessed', 'Miscontrol', 'FailedRecovery'}

        # no row of their own
        self.skipped = {'Block', 'GoalkeeperSweeper', '50/50', 'Interception'}

        # not a decision or not a controlled reception: the whole spell is out
        self.dropped = {'InjuryClearance', 'ThrowInFailed', 'DuelRecoveryPass', 'DuelInterceptionPass'}

        # no row; the point of the foul is the end of the carry
        self.fouled = {'FoulWon', 'PenaltyShot'}

        self.passes = {'Pass', 'RecoveryPass', 'InterceptionPass', 'DuelRecoveryPass', 'DuelInterceptionPass'}
        self.restarts = {'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff'}
        self.shots = {'Shot', 'FreeKickShot', 'CornerShot'}
        self.clearances = {'Clearance', 'GoalkeeperPunch'}
        self.touches = {'Receipt', 'ControlRecovery', 'FailedRecovery', 'BallRecovery', 'Shield', 'Miscontrol', 'Dispossessed'}

        self.release = {**{name: 'PASS' for name in self.passes | self.restarts},
                        **{name: 'SHOT' for name in self.shots},
                        **{name: 'CLEARANCE' for name in self.clearances}}

        self.on_ball = (self.carries | self.touches | set(self.release) | self.dropped | self.skipped | self.fouled)

        # the names of the open events
        self.sent_off = {'Red Card', 'Second Yellow'}
        self.raw_restarts = {'Corner', 'Free Kick', 'Throw-in', 'Goal Kick', 'Kick Off'}
        self.keeper_types = {'Collected', 'Keeper Sweeper', 'Smother'}
        self.keeper_outcomes = {None, 'Success', 'Claim', 'Collected Twice', 'Success In Play', 'In Play Safe'}

        self.output_columns = ['game_id', 'match_id', 'sb_id', 'period', 'sb_t', 'video_time', 'frame_id', 'player_id',
                               'sb_player', 'team', 'sb_event', 'sb_release', 'intention', 'is_restart', 'is_after_carry',
                               'is_lost', 'body_part', 'recipient_id', 'carry_dx', 'carry_dy', 'is_carry_lower',
                               'is_incoming', 'in_ground', 'in_low', 'in_high', 'in_head', 'in_deflected',
                               'sb_prev_action_time', 'sb_is_prev_same_team', 'sb_is_prev_same_player',
                               'sb_prev_dx', 'sb_prev_dy']

    def _names(self) -> pd.DataFrame:
        """The names of the players in PFF and in StatsBomb, the games of the split."""
        games = pd.read_csv(self.split_path)['game_id']
        names = pd.read_csv(self.names_path, usecols=['game_id', 'player_id', 'sb_player', 'sb_match_id'])

        return names.loc[names['game_id'].isin(games)]

    def _read_events(self, names: pd.DataFrame) -> pd.DataFrame:
        """The on-ball events of StatsBomb in their order, with the game_id of PFF."""
        columns = ['match_id', 'index', 'id', 'period', 'minute', 'second', 't', 'event', 'player', 'team', 'body_part',
                   'recipient_id', 'ball_x', 'ball_y', 'is_aerial_won', 'pass_height', 'is_pass_deflected', 'player_id',
                   'foul_player_id', 'aerial_lost_player_id']

        games = (names
                 .loc[:, ['game_id', 'sb_match_id']]
                 .dropna()
                 .drop_duplicates('game_id')
                 .rename(columns={'sb_match_id': 'match_id'})
                 .astype('int64'))

        events = pd.read_feather(self.sb_events_path, columns=columns)

        events = events.loc[events['period'].between(1, 4) & events['event'].isin(self.on_ball)]
        events = events.merge(games, on='match_id', how='inner', validate='m:1')

        return events.sort_values(['match_id', 'index']).reset_index(drop=True)

    def _fix_passes(self, events: pd.DataFrame) -> pd.DataFrame:
        """The open-play passes of StatsBomb that are not passes.

        A pass with no recipient where an opponent lost an aerial duel is a touch in this duel.
        A recovery pass with no recipient is a clearance.
        So is a pass when the passer fouls or is fouled within 3 s.
        """
        is_same_period = ((events['match_id'].shift(-1) == events['match_id'])
                          & (events['period'].shift(-1) == events['period']))

        is_open_pass = events['event'].isin(self.passes)
        is_no_recipient = events['recipient_id'].isna()

        is_aerial_touch = is_open_pass & is_no_recipient & events['aerial_lost_player_id'].notna()
        is_recovery_clearance = (events['event'] == 'RecoveryPass') & is_no_recipient

        is_foul_by_passer = events['player_id'] == events['foul_player_id']

        is_foul_on_passer = (is_same_period
                             & (events['event'].shift(-1) == 'FoulWon')
                             & (events['player_id'].shift(-1) == events['player_id'])
                             & (events['t'].shift(-1) - events['t'] < 3_000))

        is_passer_foul = is_open_pass & (is_foul_by_passer | is_foul_on_passer)

        events['is_aerial_won'] = events['is_aerial_won'].where(~is_aerial_touch, True)
        events['event'] = events['event'].where(~(is_recovery_clearance | is_passer_foul), 'Clearance')

        print(f'passes: an aerial touch {is_aerial_touch.sum():,} out, a recovery pass with no recipient '
              f'{is_recovery_clearance.sum():,} and a passer foul {is_passer_foul.sum():,} to clearances')

        return events

    @staticmethod
    def _add_neighbours(events: pd.DataFrame) -> pd.DataFrame:
        """The spells, the next on-ball event and the previous one, within the period."""
        is_same_as_prev = ((events['match_id'].shift() == events['match_id'])
                           & (events['period'].shift() == events['period']))

        is_same_as_next = is_same_as_prev.shift(-1, fill_value=False)

        is_prev_player = is_same_as_prev & (events['player'] == events['player'].shift())
        is_prev_team = is_same_as_prev & (events['team'] == events['team'].shift())

        events['spell'] = (~is_prev_player).cumsum()

        events['next_x'] = events['ball_x'].shift(-1).where(is_same_as_next)
        events['next_y'] = events['ball_y'].shift(-1).where(is_same_as_next)
        events['next_event'] = events['event'].shift(-1).where(is_same_as_next)
        events['next_team'] = events['team'].shift(-1).where(is_same_as_next)

        events['clock'] = events['minute'] * 60 + events['second'] + (events['t'] % 1000) / 1000

        events['sb_prev_action_time'] = events['clock'].diff().where(is_same_as_prev)
        events['sb_is_prev_same_team'] = is_prev_team.astype('float32')
        events['sb_is_prev_same_player'] = is_prev_player.astype('float32')

        # from the ball now to the ball then
        events['sb_prev_dx'] = (events['ball_x'].shift() - events['ball_x']).where(is_same_as_prev)
        events['sb_prev_dy'] = (events['ball_y'].shift() - events['ball_y']).where(is_same_as_prev)

        return events

    def _incoming_passes(self, events: pd.DataFrame) -> pd.DataFrame:
        """The pass that brought the ball to every spell, known before the decision: its height, a header, a deflection.

        The last pass or restart before the spell, of the same team, within incoming_seconds. No such pass, no row.
        """
        block = [events['match_id'], events['period']]

        is_pass = events['event'].isin(self.passes | self.restarts)
        pass_index = events.index.to_series().where(is_pass)

        last_pass = pass_index.groupby(block).ffill()
        last_pass = last_pass.groupby(block).shift()

        starts = (events
                  .assign(last_pass=last_pass)
                  .drop_duplicates('spell')
                  .dropna(subset=['last_pass']))

        passes = events.loc[starts['last_pass'].astype('int64')].set_axis(starts['spell'])
        starts = starts.set_index('spell')

        seconds = (starts['minute'] - passes['minute']) * 60 + starts['second'] - passes['second']
        is_incoming = (passes['team'] == starts['team']) & (seconds <= self.incoming_seconds)

        passes = passes.loc[is_incoming]

        incoming = pd.DataFrame({'is_incoming': True,
                                 'in_ground': passes['pass_height'] == 1,
                                 'in_low': passes['pass_height'] == 2,
                                 'in_high': passes['pass_height'] == 3,
                                 'in_head': passes['body_part'] == 'Head',
                                 'in_deflected': passes['is_pass_deflected'] == True})

        return incoming.astype('float64')

    def _carry_starts(self, kinds: list[str], clocks: list[float], release: int | None) -> list[int]:
        """The events of a spell where its carries start. The first one is the first touch, the decision to keep the ball.

        A dribble he goes on from is a won one: it repeats the next carry, no decision of its own.
        Two carries at the same moment open the spell (a catch of a keeper and his hand carry): it starts at the second.
        """
        first = 0

        if len(kinds) > 1 and kinds[0] in self.carries and kinds[1] in self.carries:
            is_same_moment = clocks[1] - clocks[0] < self.same_moment
            first = int(kinds[0] == 'Dribble' or is_same_moment)

        starts = [first]

        for i, kind in enumerate(kinds[:release]):
            is_won_dribble = kind == 'Dribble' and i + 1 < len(kinds)

            if i > first and kind in self.carries and not is_won_dribble:
                starts.append(i)

        return starts

    def _is_loose_ball(self, event: dict, end_x: float, end_y: float) -> bool:
        """The ball of a failed dribble ran away: its end is where it bounced, not what he wanted.

        Example: the opponent takes the ball on the spot -> False; a throw-in, a recovery 6 m away -> True.
        """
        is_taken_by_opponent = event['next_event'] in self.carries and event['next_team'] != event['team']
        is_far = np.hypot(end_x - event['ball_x'], end_y - event['ball_y']) > self.tackle_m

        return not is_taken_by_opponent or is_far

    def _carry_rows(self, spell: list[dict], release: int | None, foul: dict | None, is_lost: bool) -> list[dict]:
        """The carries of a spell. StatsBomb has no end of a carry: it is where the next on-ball event is.

        A failed dribble ends where the opponent took the ball, a lower bound of what he wanted (is_carry_lower).
        """
        kinds = [event['event'] for event in spell]
        clocks = [event['clock'] for event in spell]

        starts = self._carry_starts(kinds, clocks, release)
        ends = starts[1:] + [release]

        rows = []

        for start, end in zip(starts, ends):
            event = spell[start]
            is_last = start == starts[-1]

            if is_last and foul is not None:
                is_no_touch = set(kinds[start:end]) <= {'StayCarry'} | self.held

                if is_no_touch and foul['clock'] - event['clock'] < self.fouled_at_once:
                    continue

                end_x, end_y = foul['ball_x'], foul['ball_y']

            elif end is not None:
                end_x, end_y = spell[end]['ball_x'], spell[end]['ball_y']

            else:
                end_x, end_y = spell[-1]['next_x'], spell[-1]['next_y']

            is_failed_dribble = kinds[start] == 'Dribble' and start == len(spell) - 1
            is_loose = is_failed_dribble and self._is_loose_ball(event, end_x, end_y)

            rows.append(event | {'intention': 'CARRY',
                                 'sb_release': kinds[release] if release is not None else None,
                                 'is_restart': False,
                                 'is_after_carry': start > starts[0],
                                 'is_lost': is_loose or (is_last and is_lost and not is_failed_dribble),
                                 'carry_dx': end_x - event['ball_x'],
                                 'carry_dy': end_y - event['ball_y'],
                                 'is_carry_lower': is_failed_dribble and not is_loose})

        return rows

    def _release_row(self, spell: list[dict], release: int, is_after_carry: bool) -> dict:
        """The pass, the shot or the clearance that ends a spell."""
        event = spell[release]
        kind = event['event']

        return event | {'intention': self.release[kind],
                        'sb_release': kind,
                        'is_restart': release == 0 and kind in self.restarts,
                        'is_after_carry': is_after_carry,
                        'is_lost': False,
                        'carry_dx': np.nan,
                        'carry_dy': np.nan,
                        'is_carry_lower': False}

    def _spell_rows(self, spell: list[dict]) -> list[dict]:
        """The decisions of a spell: its carries, then the release.

        Example: Receipt, Carry, Pass -> CARRY, PASS; Receipt of 0.3 s, Pass -> PASS.
        """
        foul = next((event for event in spell if event['event'] == 'FoulWon'), None)

        spell = [event for event in spell if event['event'] not in self.skipped | self.fouled]

        # after a won aerial duel it is a contest, not a controlled reception
        is_out = any(event['event'] in self.dropped or event['is_aerial_won'] == True for event in spell)

        if not spell or is_out:
            return []

        release = next((i for i, event in enumerate(spell) if event['event'] in self.release), None)
        before = {event['event'] for event in spell[:release]}

        is_lost = release is None and bool(before & self.lost)
        is_held = release is not None and bool(before & self.held)
        is_carry = bool(before & self.carries) or is_held or is_lost

        rows = []

        if is_carry:
            rows += self._carry_rows(spell, release, foul, is_lost)

        if release is not None:
            rows.append(self._release_row(spell, release, is_after_carry=is_carry))

        return rows

    def _decisions(self, events: pd.DataFrame) -> pd.DataFrame:
        """One row a decision, with the incoming pass of its spell."""
        events = self._fix_passes(events)
        events = self._add_neighbours(events)

        incoming = self._incoming_passes(events)

        records = events.to_dict('records')

        rows = []
        for _, spell in groupby(records, key=lambda event: event['spell']):
            rows += self._spell_rows(list(spell))

        rows = pd.DataFrame(rows)

        rows = rows.merge(incoming, left_on='spell', right_index=True, how='left', validate='m:1')
        rows[incoming.columns] = rows[incoming.columns].fillna(0.0)

        return rows

    def _add_frames(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The last PFF frame lead seconds before the StatsBomb mark, on the clock of the game and period."""
        clock = pd.read_csv(self.clock_path, usecols=['game_id', 'period', 'video_minus_t', 'dt_intercept', 'dt_slope'])
        frames = pd.read_feather(self.frames_path, columns=['game_id', 'frame_id', 'period', 'video_time_ms'])

        frames = frames.sort_values(['game_id', 'video_time_ms'])
        frames_by_period = dict(list(frames.groupby(['game_id', 'period'])))

        period_start = rows['period'].map({1: 0, 2: 2700, 3: 5400, 4: 6300})
        rows['sb_t'] = rows['minute'] * 60 + rows['second'] + (rows['t'] % 1000) / 1000 - period_start

        rows = rows.merge(clock, on=['game_id', 'period'], how='left', validate='m:1')

        clock_drift = rows['dt_intercept'] + rows['dt_slope'] * rows['sb_t']
        rows['video_time'] = rows['sb_t'] + rows['video_minus_t'] - clock_drift

        # no clock, no frame
        rows['frame_id'] = np.nan
        timed = rows.loc[rows['video_time'].notna()]

        for key, part in timed.groupby(['game_id', 'period']):
            frame_ids = frames_by_period[key]['frame_id'].to_numpy()
            frame_times = frames_by_period[key]['video_time_ms'].to_numpy() / 1000

            index = np.searchsorted(frame_times, part['video_time'] - self.lead, side='right') - 1
            is_inside = (index >= 0) & (index < len(frame_times) - 1)

            rows.loc[part.index[is_inside], 'frame_id'] = frame_ids[index[is_inside]]

        return rows

    def decisions(self):
        """The decisions of the 54 games with their PFF frame; data/pff/sb_decisions.feather."""
        names = self._names()
        events = self._read_events(names)

        rows = self._decisions(events)

        players = (names
                   .loc[:, ['game_id', 'sb_player', 'player_id']]
                   .dropna(subset=['sb_player'])
                   .drop_duplicates(['game_id', 'sb_player']))

        rows = (rows
                .drop(columns='player_id')
                .rename(columns={'id': 'sb_id', 'event': 'sb_event', 'player': 'sb_player'})
                .merge(players, on=['game_id', 'sb_player'], how='left', validate='m:1'))

        rows = self._add_frames(rows)
        rows = rows.loc[:, self.output_columns]

        save_feather(rows, self.decisions_path)

        print(f'{len(rows):,} decisions in {rows["game_id"].nunique()} games, '
              f'actor mapped {rows["player_id"].notna().mean():.1%}, frame found {rows["frame_id"].notna().mean():.1%}')

        print(rows['intention'].value_counts(normalize=True).round(3).to_dict())
        print(self.decisions_path)

    def _open_events(self, match_id: int) -> list[dict]:
        """The raw events of a match, downloaded from the StatsBomb open data when missing."""
        path = os.path.join(self.open_path, f'{match_id}.json')

        if not os.path.exists(path):
            os.makedirs(self.open_path, exist_ok=True)
            urllib.request.urlretrieve(self.open_url.format(match_id), path)

        with open(path) as file:
            return json.load(file)

    @staticmethod
    def _seconds(timestamp: str) -> float:
        """Example: 00:01:30.500 -> 90.5."""
        hours, minutes, seconds = timestamp.split(':')

        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    @staticmethod
    def _nested_name(event: dict, *keys: str) -> str | None:
        """Example: event, 'pass', 'type' -> event['pass']['type']['name'], None if something is missing."""
        for key in keys:
            event = event.get(key, {})

        return event.get('name')

    def _match_players(self, match_id: int, home_team: str) -> tuple[list[dict], list[dict]]:
        """The number of players after every change and at the start of every period; who is off and when.

        A red card: a man short to the end. A man off with an injury: until he is back or replaced.
        """
        events = self._open_events(match_id)
        events = sorted(events, key=lambda event: (event['period'], self._seconds(event['timestamp'])))

        number = {'home': 11, 'away': 11}
        off_since = {}

        steps, offs = [], []

        for event in events:
            kind = event['type']['name']
            period, t = event['period'], self._seconds(event['timestamp'])

            side = 'home' if event['team']['name'] == home_team else 'away'
            player = self._nested_name(event, 'player')

            card = self._nested_name(event, 'foul_committed', 'card') or self._nested_name(event, 'bad_behaviour', 'card')

            is_red_card = card in self.sent_off
            is_back = kind in ('Player On', 'Substitution') and player in off_since
            is_change = False

            if is_red_card or is_back:
                # sent off while he is off with an injury: already counted
                is_change = is_back or player not in off_since

                period_from, t_from = off_since.pop(player, (period, t))
                period_to, t_to = (9, 0.0) if is_red_card else (period, t)

                offs.append({'match_id': match_id, 'player': player, 'period_from': period_from, 't_from': t_from,
                             'period_to': period_to, 't_to': t_to})

            elif kind == 'Player Off':
                off_since[player] = (period, t)
                is_change = True

            if is_change:
                number[side] += 1 if is_back else -1

            if is_change or (kind == 'Half Start' and side == 'home'):
                steps.append({'match_id': match_id, 'period': period, 't': t,
                              'home_players': number['home'], 'away_players': number['away']})

        return steps, offs

    def players_number(self):
        """The players on the pitch by StatsBomb: PFF misses the returns after an injury.

        sb_players_number.feather: the number of both teams from t on.
        sb_players_off.feather: who is off, from when to when; period_to 9 is to the end of the match.
        """
        match_ids = sorted(pd.read_feather(self.decisions_path, columns=['match_id'])['match_id'].unique())

        teams = pd.read_feather(self.sb_events_path, columns=['match_id', 'team', 'is_home']).dropna()
        home_teams = teams.loc[teams['is_home'] == True].groupby('match_id')['team'].first()

        steps, offs = [], []

        for match_id in match_ids:
            match_steps, match_offs = self._match_players(int(match_id), home_teams[match_id])

            steps += match_steps
            offs += match_offs

        steps, offs = pd.DataFrame(steps), pd.DataFrame(offs)

        save_feather(steps, self.players_number_path)
        save_feather(offs, self.players_off_path)

        is_short = (steps['home_players'] < 11) | (steps['away_players'] < 11)

        print(f"{len(offs):,} spells off the pitch, {(offs['period_to'] == 9).sum()} to the end")
        print(f"{len(match_ids)} matches, {len(steps):,} steps; "
              f"a team short in {steps.loc[is_short, 'match_id'].nunique()} matches")
        print(self.players_number_path, self.players_off_path)

    def _is_control(self, event: dict) -> bool:
        """Does the player control the ball. Duels, blocks, deflections, a miscontrol, fouls and clearances do not count."""
        kind = event['type']['name']

        if kind in ('Pass', 'Carry', 'Shot'):
            return True

        if kind == 'Dribble':
            return self._nested_name(event, 'dribble', 'outcome') == 'Complete'

        if kind == 'Ball Receipt*':
            return 'outcome' not in event.get('ball_receipt', {})

        if kind == 'Ball Recovery':
            return not event.get('ball_recovery', {}).get('recovery_failure', False)

        if kind == 'Goal Keeper':
            return (self._nested_name(event, 'goalkeeper', 'type') in self.keeper_types
                    and self._nested_name(event, 'goalkeeper', 'outcome') in self.keeper_outcomes)

        return False

    def _possession_states(self, match_id: int) -> pd.DataFrame:
        """Every action with control of a match and the possession right after it.

        The possession changes hands only on an action with control of the other team. A restart of the same team starts
        a new subpossession.
        """
        events = [event for event in self._open_events(match_id) if self._is_control(event)]
        events = sorted(events, key=lambda event: event['index'])

        rows = []
        owner = None

        for event in events:
            kind = event['type']['name']
            period, team = event['period'], event['team']['name']
            t = self._seconds(event['timestamp'])

            is_restart = self._nested_name(event, 'pass', 'type') in self.raw_restarts

            is_kick_off = (kind == 'Pass'
                           and self._nested_name(event, 'play_pattern') == 'From Kick Off'
                           and t < 1.0)

            if (period, team) != owner:
                owner = (period, team)
                start = sub = t
                start_x = event.get('location', [60.0])[0] / 120.0

                if is_restart or is_kick_off:
                    how = 'restart'
                elif kind == 'Goal Keeper':
                    how = 'keeper'
                else:
                    how = 'turnover'

            elif is_restart:
                sub = t

            rows.append((period, t, team, start, sub, start_x, how))

        return pd.DataFrame(rows, columns=['period', 't', 'team', 'start', 'sub', 'start_x', 'how'])

    @staticmethod
    def _add_possession(decisions: pd.DataFrame, own: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
        """The possession at the decisions of one team in one period: no look ahead.

        own, other: the actions with control of the team and of its opponent. The ball is ours if ours is the last one.
        """
        decisions = decisions.sort_values('sb_t')

        own = own.sort_values('t')
        other = other[['t']].sort_values('t').rename(columns={'t': 'other_t'})

        rows = pd.merge_asof(decisions, own, left_on='sb_t', right_on='t', direction='backward')
        rows = pd.merge_asof(rows, other, left_on='sb_t', right_on='other_t', direction='backward')

        is_ours = rows['t'].notna() & ~(rows['other_t'] > rows['t'])

        rows['possession_seconds'] = (rows['sb_t'] - rows['start']).where(is_ours, 0.0)
        rows['subpossession_seconds'] = (rows['sb_t'] - rows['sub']).where(is_ours, 0.0)
        rows['possession_start_x'] = rows['start_x'].where(is_ours)

        for how in ('turnover', 'restart', 'keeper'):
            rows[f'start_{how}'] = (is_ours & (rows['how'] == how)).astype('float32')

        return rows

    def possession(self):
        """The possession of the acting team at every decision; data/pff/sb_possession.feather."""
        decisions = pd.read_feather(self.decisions_path, columns=['game_id', 'match_id', 'sb_id', 'period', 'sb_t', 'team'])

        columns = ['game_id', 'sb_id', 'possession_seconds', 'subpossession_seconds', 'possession_start_x',
                   'start_turnover', 'start_restart', 'start_keeper']

        rows = []

        for match_id, match in decisions.groupby('match_id'):
            states = self._possession_states(int(match_id))

            for (period, team), part in match.groupby(['period', 'team']):
                period_states = states.loc[states['period'] == period].drop(columns='period')
                is_own = period_states['team'] == team

                own = period_states.loc[is_own].drop(columns='team')
                other = period_states.loc[~is_own]

                rows.append(self._add_possession(part, own, other))

        rows = pd.concat(rows, ignore_index=True)
        rows = rows.loc[:, columns]

        print(rows.describe().round(2).T)

        save_feather(rows, self.possession_path)
