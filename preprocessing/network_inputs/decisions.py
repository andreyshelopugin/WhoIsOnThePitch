import json
import os
import urllib.request

import numpy as np
import pandas as pd

from config import config
from utils.functions import save_feather


class StatsBombDecisions(object):
    """What the StatsBomb events say of the ball: the decisions, the players on the pitch, the possession.

    decisions
        The decision rows from the StatsBomb events on the PFF tracking: StatsBomb is the truth of who did
        what, PFF gives the frame the tracking is read at.

        The events: preprocessing/statsbomb/data/preprocessed_events.feather (sb_preprocessor.py: a receipt before an
        action within 0.5 s or before a header is gone, a carry under 0.5 s between a receipt and a pass is gone, the carries typed as
        Carry / StayCarry / WalkCarry / HandCarry / DribbleCarry). A spell: the on-ball events of one player in a row.
            the first touch of a spell   CARRY when the spell holds a carry (or a keeper's catch), or a touch kept before
                                         the release (held: kept only when he held the ball 0.5 s or more)
            the release, no carry        its class, the row at the release (not at a receipt sb_preprocessor.py kept)
            the release after a carry    its own class
            the release classes          PASS (passes, restarts), SHOT, CLEARANCE (a punch too)
        A spell with no release and no carry gives no row. A block, a keeper sweeping, a 50/50, an
        interception make no row of their own (skipped: out of the spells once they are cut); a spell with an injury clearance,
        a penalty or a failed throw-in is out (dropped); taken, a bad touch, a failed pick-up are CARRY with the carry point censored
        (lost, is_lost). A dribble does not start a new row (carry into carry is 1.3% of the spells).
        The clock: data/sb_pff_clock_offsets.csv, per game and period a line dt(t) fitted on the paired passes,
            video_time = t + video_minus_t - (dt_intercept + dt_slope * t), t the StatsBomb clock of the period.
        The frame: the last PFF frame at or before video_time - lead (0.2 s: the PFF mark is ~0.07-0.1 s after the kick,
        11% of the passes more than 0.2 s, and a receiver reacts after ~0.2 s). The actor: the StatsBomb name to the PFF
        player through data/pff_statsbomb_passes_wc2022_names_fixed.csv.
        Out: data/pff/sb_decisions.feather. The 54 games of split_games.csv, the periods 1-4; the extra time has no clock
        (the paired passes are of the periods 1-2) and no frame yet.

    players_number
        How many players each team has on the pitch, by StatsBomb.

        PFF's count (preprocessing/pff/events.py: 11, PLAYER_OFF -1, PLAYER_ON +1) sticks: a PLAYER_OFF with no PLAYER_ON after it
        leaves the team a man short to the end (Ecuador from the 4th minute against the Netherlands, France against Morocco,
        Portugal against Korea, Croatia against Morocco: no red card in any); of ~3,400 rows off 11 v 11 ~70 were true (Wales,
        Hennessey). StatsBomb's open events have every change:
            a red card   Foul Committed or Bad Behaviour with a Red Card or a Second Yellow: -1 to the end
            a man off    Player Off: -1 until his Player On (an injury treated off the pitch), or until a Substitution takes him off
                         (his replacement comes on)
        Out: data/pff/sb_players_number.feather, the steps of every period: match_id, period, t (seconds of the period, the
        StatsBomb timestamp, as PFF's minute and second), home_players, away_players from t on; and
        data/pff/sb_players_off.feather, who is off and when (PFF keeps a man sent off in its player lists, Hennessey
        on at (-32, 3) after his red card): match_id, player (StatsBomb's name), period_from, t_from, period_to, t_to (period_to 9:
        to the end). The open events of a match are read from open_path/{match_id}.json, downloaded from the StatsBomb open
        data when missing.

    possession
        The possession of the acting team at every decision of sb_decisions, by the actions with control.

        The possession (long) changes hands only on an action with control of the other team: a pass, a carry, a dribble, a shot,
        a complete ball receipt, a ball recovery, a keeper's catch. Duels, blocks, deflections, pressures, a miscontrol, fouls
        and clearances neither start nor end it. The subpossession is reset by a restart of the team (a corner, a free kick, a
        throw-in, a goal kick, a kick-off). Only the events at or before the decision: no look ahead.

        Writes data/pff/sb_possession.feather:
            game_id  sb_id  possession_seconds  subpossession_seconds  possession_start_x  start_turnover  start_restart  start_keeper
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

        # decisions: seconds before the StatsBomb mark, seconds back to the incoming pass, metres of a tackle on the spot
        self.lead = 0.2
        self.incoming_seconds = 15
        self.tackle_m = 3.0

        self.carries = {'Carry', 'StayCarry', 'WalkCarry', 'HandCarry', 'DribbleCarry', 'Dribble', 'GoalkeeperBallCollected'}
        # a touch sb_preprocessor.py keeps only when the next action is 0.5 s or more later: he held the ball, a carry
        # with no progress
        self.held = {'Receipt', 'BallRecovery', 'FailedRecovery', 'ControlRecovery'}
        # he wanted to keep the ball and lost it (taken, a bad touch, a failed pick-up): CARRY, the carry point censored
        self.lost = {'Dispossessed', 'Miscontrol', 'FailedRecovery'}
        # defensive or not about the ball, no row of their own (the next action of the spell takes it)
        self.skipped = {'Block', 'GoalkeeperSweeper', '50/50', 'Interception'}
        # a fair-play kick out, a penalty, a failed throw-in: the whole spell is out
        # a pass after a won aerial duel is not a controlled reception, the paper takes those only: out
        self.dropped = {'InjuryClearance', 'ThrowInFailed', 'DuelRecoveryPass', 'DuelInterceptionPass'}
        # a penalty is no choice, no row; the carry that won it is a good example, it ends where he was
        # fouled (FoulWon): the point of the foul is the end of his carry, an exact point
        self.fouled = {'FoulWon', 'PenaltyShot'}
        self.passes = {'Pass', 'RecoveryPass', 'InterceptionPass', 'DuelRecoveryPass', 'DuelInterceptionPass'}
        self.restarts = {'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff'}
        self.shots = {'Shot', 'FreeKickShot', 'CornerShot'}
        self.clearances = {'Clearance', 'GoalkeeperPunch'}
        self.touches = {'Receipt', 'ControlRecovery', 'FailedRecovery', 'BallRecovery', 'Shield', 'Miscontrol', 'Dispossessed'}
        self.release = {**{name: 'PASS' for name in self.passes | self.restarts}, **{name: 'SHOT' for name in self.shots},
                        **{name: 'CLEARANCE' for name in self.clearances}}

        # players_number: the cards that send off
        self.sent_off = {'Red Card', 'Second Yellow'}
        # possession: the restarts by the names of the open events
        self.raw_restarts = {'Corner', 'Free Kick', 'Throw-in', 'Goal Kick', 'Kick Off'}

    def _read(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
        """"""
        games = pd.read_csv(self.split_path)['game_id']
        names = pd.read_csv(self.names_path, usecols=['game_id', 'player_id', 'sb_player', 'sb_match_id'])
        names = names[names['game_id'].isin(games)]

        match = names.dropna(subset=['sb_match_id']).groupby('game_id')['sb_match_id'].first().astype('int64')

        players = names.dropna(subset=['sb_player']).drop_duplicates(['game_id', 'sb_player'])

        events = pd.read_feather(self.sb_events_path, columns=['match_id', 'index', 'id', 'period', 'minute', 'second', 't',
                                                               'event', 'player', 'team', 'body_part', 'recipient_id',
                                                               'ball_x', 'ball_y', 'is_aerial_won', 'pass_height',
                                                               'is_pass_deflected', 'player_id', 'foul_player_id',
                                                               'aerial_lost_player_id'])

        events = events[events['match_id'].isin(match) & events['period'].between(1, 4)
                        & events['event'].isin(self.carries | self.touches | set(self.release) | self.dropped | self.skipped | self.fouled)]

        events = events.sort_values(['match_id', 'index']).reset_index(drop=True)

        events['game_id'] = events['match_id'].map(pd.Series(match.index, index=match.to_numpy()))

        clock = pd.read_csv(self.clock_path)
        frames = pd.read_feather(self.frames_path, columns=['game_id', 'frame_id', 'period', 'video_time_ms'])

        frames = frames[frames['game_id'].isin(games)].sort_values(['game_id', 'video_time_ms'])

        return events, clock, frames, players.set_index(['game_id', 'sb_player'])['player_id']

    def _decisions(self, events: pd.DataFrame) -> pd.DataFrame:
        """One row a decision: every carry of a spell (carry, dribble, carry are three decisions), and the
        release after a carry. The carry point is StatsBomb's: from where the carry starts to where the next on-ball event
        is (StatsBomb has no end of a carry); a failed dribble (Dribble: is_complete_dribble is False on all of them, the
        won one is DribbleCarry) ends where the opponent took the ball, a lower bound of what he wanted (is_carry_lower)."""
        is_same = (events['match_id'].shift(-1) == events['match_id']) & (events['period'].shift(-1) == events['period'])

        # the open-play passes that are not passes. A pass with no recipient
        # where an opponent lost an aerial to him: a touch in a duel, out with the duels. A recovery pass with no
        # recipient: more a clearance. A pass the passer is fouled on, or fouls on, within 3 s: no pass, a clearance
        is_open_pass = events['event'].isin(self.passes)
        is_aerial_touch = is_open_pass & events['recipient_id'].isna() & events['aerial_lost_player_id'].notna()

        events['is_aerial_won'] = events['is_aerial_won'].where(~is_aerial_touch, True)

        is_recovery_clearance = (events['event'] == 'RecoveryPass') & events['recipient_id'].isna()

        is_passer_foul = (is_open_pass
                          & ((events['player_id'] == events['foul_player_id'])
                             | ((events['event'].shift(-1) == 'FoulWon') & is_same
                                & (events['player_id'].shift(-1) == events['player_id'])
                                & (events['t'].shift(-1) - events['t'] < 3_000))))

        events['event'] = events['event'].where(~(is_recovery_clearance | is_passer_foul), 'Clearance')

        print(f'passes: an aerial touch {is_aerial_touch.sum():,} out, a recovery pass with no recipient '
              f'{is_recovery_clearance.sum():,} and a passer foul {is_passer_foul.sum():,} to clearances')

        events['next_x'] = events['ball_x'].shift(-1).where(is_same)
        events['next_y'] = events['ball_y'].shift(-1).where(is_same)
        events['next_event'] = events['event'].shift(-1).where(is_same)
        events['next_team'] = events['team'].shift(-1).where(is_same)

        is_new = ((events['player'] != events['player'].shift()) | (events['match_id'] != events['match_id'].shift())
                  | (events['period'] != events['period'].shift()))

        events['spell'] = is_new.cumsum()

        # the incoming pass of the spell, StatsBomb's, known before the decision: its height (1 ground,
        # 2 low, 3 high), a header, a deflection. The last pass or restart before the spell, of the same team, within
        # incoming_seconds seconds; none -> is_incoming 0
        seconds = events['minute'] * 60 + events['second']
        is_pass = events['event'].isin(self.passes | self.restarts)
        position = pd.Series(np.where(is_pass, np.arange(len(events)), np.nan), index=events.index)
        last = position.groupby([events['match_id'], events['period']]).transform(lambda x: x.ffill().shift())
        first_of_spell = events.groupby('spell').head(1)
        incoming = {}
        for spell_id, at in zip(first_of_spell['spell'], first_of_spell.index):
            k = last.loc[at]
            if np.isnan(k):
                continue
            source = events.iloc[int(k)]
            if source['team'] != events.loc[at, 'team'] or seconds.loc[at] - seconds.iloc[int(k)] > self.incoming_seconds:
                continue
            height = source['pass_height']
            incoming[spell_id] = {'is_incoming': 1.0, 'in_ground': float(height == 1), 'in_low': float(height == 2),
                                  'in_high': float(height == 3), 'in_head': float(source['body_part'] == 'Head'),
                                  'in_deflected': float(source['is_pass_deflected'] == True)}
        # the previous on-ball event, StatsBomb's: how long ago, the same team, the same player (the
        # context had PFF's, and a new row had its neighbour's)
        clock = seconds + (events['t'] % 1000) / 1000
        events['clock'] = clock
        is_same = (events['match_id'].shift() == events['match_id']) & (events['period'].shift() == events['period'])
        events['sb_prev_action_time'] = (clock - clock.shift()).where(is_same)
        events['sb_is_prev_same_team'] = ((events['team'] == events['team'].shift()) & is_same).astype('float32')
        events['sb_is_prev_same_player'] = ((events['player'] == events['player'].shift()) & is_same).astype('float32')
        # where the ball was at the previous on-ball event, from the ball now, StatsBomb metres (the pitch
        # flip and the attack go on in StatsBombLabels.relabel)
        events['sb_prev_dx'] = (events['ball_x'].shift() - events['ball_x']).where(is_same)
        events['sb_prev_dy'] = (events['ball_y'].shift() - events['ball_y']).where(is_same)
        none = {'is_incoming': 0.0, 'in_ground': 0.0, 'in_low': 0.0, 'in_high': 0.0, 'in_head': 0.0, 'in_deflected': 0.0}

        rows = []
        for _, spell in events.groupby('spell', sort=False):
            # the spells are cut with the skipped events in (an opponent's block between two touches of one player keeps
            # them apart), then those leave
            # the foul he won: the end of his last carry (call it before the restart he may take himself)
            fouls = spell[spell['event'] == 'FoulWon']
            foul_x, foul_y = (fouls['ball_x'].iloc[0], fouls['ball_y'].iloc[0]) if len(fouls) else (np.nan, np.nan)
            foul_clock = fouls['clock'].iloc[0] if len(fouls) else np.nan
            spell = spell[~spell['event'].isin(self.skipped | self.fouled)]
            if not len(spell):
                continue
            kinds = spell['event'].tolist()
            # the paper takes the controlled receptions only, an action right after a won aerial duel
            # (a header clearance, pass, shot, a miscontrol) is a contest: the whole spell out
            if any(kind in self.dropped for kind in kinds) or (spell['is_aerial_won'] == True).any():
                continue
            release = next((i for i, kind in enumerate(kinds) if kind in self.release), None)
            before = kinds[:release] if release is not None else kinds
            is_lost = release is None and any(kind in self.lost for kind in before)
            is_carry = (any(kind in self.carries for kind in before) or (release is not None and any(kind in self.held for kind in before))
                        or is_lost)

            if release is None and not is_carry:
                continue

            if not is_carry:
                # no carry: the row at the release itself (a receipt kept by sb_preprocessor.py, a carry under 0.5 s
                # dropped, would put a pass 0.5-1 s before it is played)
                rows.append(spell.iloc[release].to_dict() | {'intention': self.release[kinds[release]], 'sb_release': kinds[release],
                                                             'is_restart': release == 0 and kinds[0] in self.restarts,
                                                             'is_after_carry': False, 'is_lost': False,
                                                             'carry_dx': np.nan, 'carry_dy': np.nan, 'is_carry_lower': False})
                continue

            # the carries: the first at the first touch (the decision to keep the ball), then every next carry event
            carries = [i for i, kind in enumerate(before) if kind in self.carries]
            # a dribble the same player goes on from is a won one
            # (is_complete_dribble is False on all of them, 58% go on with his own carry at the same point): the dribble
            # duplicates the next carry, no decision of its own. A dribble that ends the spell is the failed one
            # a won dribble that opens the spell (StatsBomb puts it and his carry at the same moment) is
            # no row of its own either: the spell starts at that carry (else two rows on one frame, one of them 0 m). The
            # same for any carry opening the spell with the next carry at the same moment (a keeper's catch and his hand
            # carry, GoalkeeperBallCollected + HandCarry)
            first = 1 if (len(kinds) > 1 and kinds[0] in self.carries and kinds[1] in self.carries
                          and (kinds[0] == 'Dribble' or spell['clock'].iloc[1] - spell['clock'].iloc[0] < 0.1)) else 0
            starts = [first] + [i for i in carries if i > first and not (kinds[i] == 'Dribble' and i + 1 < len(kinds))]
            for j, start in enumerate(starts):
                end = starts[j + 1] if j + 1 < len(starts) else release
                if j + 1 == len(starts) and np.isfinite(foul_x):
                    end_x, end_y = foul_x, foul_y
                elif end is not None:
                    end_x, end_y = spell['ball_x'].iloc[end], spell['ball_y'].iloc[end]
                else:
                    end_x, end_y = spell['next_x'].iloc[-1], spell['next_y'].iloc[-1]
                segment = before[start:end] if end is not None else before[start:]
                # the failed dribble: the last event of the spell, its own segment
                is_lower = kinds[start] == 'Dribble' and start == len(kinds) - 1
                # a failed dribble is a lower bound only when the opponent takes the ball on the spot (his
                # carry is the next event, 0 m on the median); the ball loose (a throw-in, a recovery 6 m away, a goal
                # kick) is where it bounced, not what he wanted: censored
                # (a teammate's carry after it: the ball ran on to him, loose too)
                is_loose = is_lower and (spell['next_event'].iloc[start] not in self.carries
                                         or spell['next_team'].iloc[start] == spell['team'].iloc[start]
                                         # an opponent who picks the ball up beyond tackle_m m took a loose ball
                                         or np.hypot(end_x - spell['ball_x'].iloc[start], end_y - spell['ball_y'].iloc[start]) > self.tackle_m)
                is_last = j + 1 == len(starts)
                row = spell.iloc[start]
                # a stay carry fouled within a second, he did not even touch the ball: no
                # intention
                if (is_last and set(segment) <= {'StayCarry'} | self.held and np.isfinite(foul_clock)
                        and foul_clock - row['clock'] < 1.0):
                    continue
                rows.append(row.to_dict() | {'intention': 'CARRY', 'sb_release': kinds[release] if release is not None else None,
                                             'is_restart': False, 'is_after_carry': start > first,
                                             'is_lost': (is_last and is_lost and not is_lower) or is_loose,
                                             'carry_dx': end_x - row['ball_x'], 'carry_dy': end_y - row['ball_y'],
                                             'is_carry_lower': is_lower and not is_loose})
            if release is not None:
                out = spell.iloc[release]
                rows.append(out.to_dict() | {'intention': self.release[kinds[release]], 'sb_release': kinds[release],
                                             'is_restart': False, 'is_after_carry': True, 'is_lost': False,
                                             'carry_dx': np.nan, 'carry_dy': np.nan, 'is_carry_lower': False})

        rows = pd.DataFrame(rows)
        extra = pd.DataFrame([incoming.get(spell_id, none) for spell_id in rows['spell']], index=rows.index)
        rows = pd.concat([rows, extra], axis=1)

        return rows.drop(
            columns=['spell', 'next_x', 'next_y', 'next_event', 'next_team', 'clock', 'is_aerial_won', 'pass_height', 'is_pass_deflected',
                     'foul_player_id', 'aerial_lost_player_id'], errors='ignore')

    def _frames_at(self, rows: pd.DataFrame, clock: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """The PFF frame lead seconds before the StatsBomb mark, on the clock of the game and period."""
        start = rows['period'].map({1: 0, 2: 2700, 3: 5400, 4: 6300})
        rows['sb_t'] = rows['minute'] * 60 + rows['second'] + (rows['t'] % 1000) / 1000 - start

        rows = rows.merge(clock[['game_id', 'period', 'video_minus_t', 'dt_intercept', 'dt_slope']],
                          on=['game_id', 'period'], how='left', validate='many_to_one')
        rows['video_time'] = rows['sb_t'] + rows['video_minus_t'] - (rows['dt_intercept'] + rows['dt_slope'] * rows['sb_t'])

        rows['frame_id'] = np.nan
        for (game_id, period), part in rows.groupby(['game_id', 'period']):
            game = frames[(frames['game_id'] == game_id) & (frames['period'] == period)]
            times = game['video_time_ms'].to_numpy() / 1000
            index = np.searchsorted(times, part['video_time'].to_numpy() - self.lead, side='right') - 1
            # no clock (the extra time: the paired passes are of the periods 1-2 only) -> no frame
            is_inside = (index >= 0) & (index < len(times) - 1) & part['video_time'].notna().to_numpy()
            rows.loc[part.index[is_inside], 'frame_id'] = game['frame_id'].to_numpy()[index[is_inside]]

        return rows

    def decisions(self):
        """The decisions of the 54 games with their PFF frame; data/pff/sb_decisions.feather."""
        events, clock, frames, players = self._read()
        rows = self._decisions(events)
        rows['player_id'] = pd.Series(list(zip(rows['game_id'], rows['player']))).map(players).to_numpy()
        rows = self._frames_at(rows, clock, frames)

        rows = rows.rename(columns={'id': 'sb_id', 'event': 'sb_event', 'player': 'sb_player'})
        columns = ['game_id', 'match_id', 'sb_id', 'period', 'sb_t', 'video_time', 'frame_id', 'player_id', 'sb_player',
                   'team', 'sb_event', 'sb_release', 'intention', 'is_restart', 'is_after_carry', 'is_lost', 'body_part',
                   'recipient_id', 'carry_dx', 'carry_dy', 'is_carry_lower', 'is_incoming', 'in_ground', 'in_low',
                   'in_high', 'in_head', 'in_deflected', 'sb_prev_action_time', 'sb_is_prev_same_team',
                   'sb_is_prev_same_player', 'sb_prev_dx', 'sb_prev_dy']
        rows = rows[columns].reset_index(drop=True)
        save_feather(rows, self.decisions_path)

        print(f'{len(rows):,} decisions in {rows["game_id"].nunique()} games, actor mapped {rows["player_id"].notna().mean():.1%}, '
              f'frame found {rows["frame_id"].notna().mean():.1%}')
        print(rows['intention'].value_counts(normalize=True).round(3).to_dict())
        print(self.decisions_path)

    def _open_events(self, match_id: int) -> list[dict]:
        path = os.path.join(self.open_path, f'{match_id}.json')
        if not os.path.exists(path):
            os.makedirs(self.open_path, exist_ok=True)
            urllib.request.urlretrieve(self.open_url.format(match_id), path)
        with open(path) as file:
            return json.load(file)

    @staticmethod
    def _seconds(timestamp: str) -> float:
        hours, minutes, rest = timestamp.split(':')
        return int(hours) * 3600 + int(minutes) * 60 + float(rest)

    def _steps(self, match_id: int, home: str, offs: list[dict]) -> list[dict]:
        """The count of both teams after every change, the start of every period too; offs gets who is off and when."""
        number = {True: 11, False: 11}
        off = {}
        since = {}
        out = []
        for event in sorted(self._open_events(match_id), key=lambda event: (event['period'], self._seconds(event['timestamp']))):
            kind = event['type']['name']
            if kind == 'Half Start' and event['team']['name'] == home:
                out.append({'match_id': match_id, 'period': event['period'], 't': 0.0,
                            'home_players': number[True], 'away_players': number[False]})
                continue
            is_home = event['team']['name'] == home
            player = event.get('player', {}).get('id')
            card = (event.get('foul_committed', {}).get('card', {}).get('name')
                    or event.get('bad_behaviour', {}).get('card', {}).get('name'))
            name = event.get('player', {}).get('name')
            now = (event['period'], self._seconds(event['timestamp']))
            delta = 0
            if card in self.sent_off:
                delta = -1
                # sent off while off the pitch for an injury: no Player On will come
                if off.pop(player, None) is not None:
                    delta = 0
                start = since.pop(player, now)
                offs.append({'match_id': match_id, 'player': name, 'period_from': start[0], 't_from': start[1],
                             'period_to': 9, 't_to': 0.0})
            elif kind == 'Player Off':
                delta, off[player] = -1, is_home
                since[player] = now
            elif kind == 'Player On' and player in off:
                delta = 1
                off.pop(player)
                start = since.pop(player)
                offs.append({'match_id': match_id, 'player': name, 'period_from': start[0], 't_from': start[1],
                             'period_to': now[0], 't_to': now[1]})
            elif kind == 'Substitution' and player in off:
                delta = 1
                off.pop(player)
                start = since.pop(player)
                offs.append({'match_id': match_id, 'player': name, 'period_from': start[0], 't_from': start[1],
                             'period_to': now[0], 't_to': now[1]})
            if delta:
                number[is_home] += delta
                out.append({'match_id': match_id, 'period': event['period'], 't': self._seconds(event['timestamp']),
                            'home_players': number[True], 'away_players': number[False]})
        return out

    def players_number(self) -> None:
        """The players on the pitch after every change; data/pff/sb_players_number.feather, sb_players_off.feather."""
        matches = sorted(pd.read_feather(self.decisions_path, columns=['match_id'])['match_id'].unique())
        teams = pd.read_feather(self.sb_events_path, columns=['match_id', 'team', 'is_home']).dropna()
        homes = teams[teams['is_home'] == True].groupby('match_id')['team'].first()

        offs = []
        out = pd.DataFrame([step for match_id in matches for step in self._steps(int(match_id), homes[match_id], offs)])
        save_feather(out, self.players_number_path)
        save_feather(pd.DataFrame(offs), self.players_off_path)
        print(f'{len(offs):,} spells off the pitch, {sum(row["period_to"] == 9 for row in offs)} to the end')
        short = out[(out['home_players'] < 11) | (out['away_players'] < 11)]
        print(f"{len(matches)} matches, {len(out):,} steps; a team short in {short['match_id'].nunique()} matches")
        print(self.players_number_path, self.players_off_path)

    @staticmethod
    def _is_control(event: dict) -> bool:
        kind = event['type']['name']
        if kind in ('Pass', 'Carry', 'Shot'):
            return True
        if kind == 'Dribble':
            return event.get('dribble', {}).get('outcome', {}).get('name') == 'Complete'
        if kind == 'Ball Receipt*':
            return 'outcome' not in event.get('ball_receipt', {})
        if kind == 'Ball Recovery':
            return not event.get('ball_recovery', {}).get('recovery_failure', False)
        if kind == 'Goal Keeper':
            return event.get('goalkeeper', {}).get('type', {}).get('name') in ('Collected', 'Keeper Sweeper', 'Smother') \
                and event.get('goalkeeper', {}).get('outcome', {}).get('name') in (None, 'Success', 'Claim', 'Collected Twice',
                                                                                   'Success In Play', 'In Play Safe')
        return False

    def _possession_states(self, match_id: int) -> pd.DataFrame:
        """Every action with control of a match and the possession state right after it."""
        events = self._open_events(match_id)
        rows, owner, start, sub, start_x, how = [], None, 0.0, 0.0, 0.0, 'restart'
        period = None
        for event in sorted(events, key=lambda event: event['index']):
            if not self._is_control(event):
                continue
            hours, minutes, seconds = event['timestamp'].split(':')
            t = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            team = event['team']['name']
            pass_type = event.get('pass', {}).get('type', {}).get('name')
            is_restart = pass_type in self.raw_restarts
            if team != owner or event['period'] != period:
                owner, period, start, sub = team, event['period'], t, t
                start_x = event.get('location', [60.0])[0] / 120.0
                how = 'restart' if is_restart or event['type']['name'] == 'Pass' and event.get('play_pattern', {}).get(
                    'name') == 'From Kick Off' and t < 1.0 else 'keeper' if event['type']['name'] == 'Goal Keeper' else 'turnover'
            elif is_restart:
                sub = t
            rows.append((event['period'], t, team, start, sub, start_x, how))

        return pd.DataFrame(rows, columns=['period', 't', 'team', 'start', 'sub', 'start_x', 'how'])

    def possession(self) -> None:
        """The possession of the acting team at every decision; data/pff/sb_possession.feather."""
        decisions = pd.read_feather(self.decisions_path, columns=['game_id', 'match_id', 'sb_id', 'period', 'sb_t', 'team'])
        out = []
        for match_id, rows in decisions.groupby('match_id'):
            states = self._possession_states(int(match_id))
            for (period, team), part in rows.groupby(['period', 'team']):
                # the state after the last action with control of the team at or before the decision (the decision included)
                own = states[(states['period'] == period) & (states['team'] == team)].sort_values('t')
                part = part.sort_values('sb_t')
                merged = pd.merge_asof(part, own[['t', 'start', 'sub', 'start_x', 'how']], left_on='sb_t', right_on='t',
                                       direction='backward', tolerance=None)
                # the possession is ours only if no action with control of the other team came between
                other = states[(states['period'] == period) & (states['team'] != team)].sort_values('t')
                last_other = pd.merge_asof(part[['sb_t']], other[['t']].rename(columns={'t': 'other_t'}), left_on='sb_t',
                                           right_on='other_t', direction='backward')['other_t'].to_numpy()
                is_ours = merged['t'].notna().to_numpy() & ~(last_other > merged['t'].fillna(-1).to_numpy())
                merged['possession_seconds'] = np.where(is_ours, merged['sb_t'] - merged['start'], 0.0)
                merged['subpossession_seconds'] = np.where(is_ours, merged['sb_t'] - merged['sub'], 0.0)
                merged['possession_start_x'] = np.where(is_ours, merged['start_x'], np.nan)
                for kind in ('turnover', 'restart', 'keeper'):
                    merged[f'start_{kind}'] = (is_ours & (merged['how'] == kind)).astype('float32')
                out.append(merged)

        out = pd.concat(out)
        columns = ['game_id', 'sb_id', 'possession_seconds', 'subpossession_seconds', 'possession_start_x', 'start_turnover',
                   'start_restart', 'start_keeper']

        out = out[columns].reset_index(drop=True)

        print(out.describe().round(2).T)

        save_feather(out, self.possession_path)
