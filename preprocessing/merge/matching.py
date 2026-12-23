import difflib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from config import config


class NameMatcher(object):
    """Is it the same player: a shared word in the names, or a typo (with is_nicknames)."""

    def __init__(self, nicknames: dict, is_nicknames: bool, min_similarity: float):
        self.nicknames = nicknames
        self.is_nicknames = is_nicknames
        self.min_similarity = min_similarity
        self.cache = {}

    @staticmethod
    def _tokens(name: str) -> set:
        """'Kléper Laveran Lima-Ferreira' -> {'kleper', 'laveran', 'lima', 'ferreira'}."""
        name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()

        return set(name.lower().replace('-', ' ').split())

    def _is_typo(self, first: set, second: set) -> bool:
        """Example: Mohamed Kanno and Mohammed Kanoo."""
        first, second = ' '.join(sorted(first)), ' '.join(sorted(second))

        return difflib.SequenceMatcher(None, first, second).ratio() >= self.min_similarity

    def _compare(self, pff_name: str, sb_name: str) -> bool:
        pff_tokens, sb_tokens = self._tokens(pff_name), self._tokens(sb_name)

        if pff_tokens & sb_tokens:
            return True

        if not self.is_nicknames:
            return False

        nickname_tokens = self._tokens(self.nicknames.get(sb_name, sb_name))

        return (bool(pff_tokens & nickname_tokens)
                or self._is_typo(pff_tokens, sb_tokens)
                or self._is_typo(pff_tokens, nickname_tokens))

    def is_same(self, pff_name: str, sb_name: str) -> bool:
        if pd.isna(pff_name) or pd.isna(sb_name):
            return False

        key = (pff_name, sb_name)

        if key not in self.cache:
            self.cache[key] = self._compare(pff_name, sb_name)

        return self.cache[key]


class PffStatsBombMatching(object):
    """Which PFF pass is which StatsBomb pass.

    pass_matching   the same name and the nearest time
    names_fix       the players whose names differ (Rodri, Pedri, Casemiro): paired by the times of their passes
    clock           the difference between the two clocks, a line per game and period
    sequence_match  the passes still without a pair: by the order of the events between two paired passes

    Example: Vincent Janssen, the kick-off at 0.0 s in PFF -> Vincent Janssen, Kick Off at 0.0 s in StatsBomb.
    """

    def __init__(self, is_nicknames: bool = False):

        self.sb_raw_dir = Path('preprocessing/statsbomb/raw_data')
        self.sb_events_path = 'preprocessing/statsbomb/data/preprocessed_events.feather'
        self.split_path = 'config/split_games.csv'

        self.passes_path = 'data/pff_statsbomb_passes_wc2022.csv'
        self.names_fixed_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'
        self.clock_path = 'data/sb_pff_clock_offsets.csv'
        self.sequence_path = 'data/pff_sb_sequence_match.csv'

        # t of the PFF rows runs from 0 in every period, the minutes of StatsBomb from 45, 90, 105
        self.period_start_seconds = {1: 0, 2: 2700, 3: 5400, 4: 6300}

        # pass_matching
        self.competition_id, self.season_id = 43, 106
        self.is_nicknames = is_nicknames
        self.min_similarity = 0.8
        self.max_time_gap = 3.0

        self.pff_columns = ['game_id', 'event_id', 'period', 'event_time', 'minute', 'second', 'ms', 'event', 'player',
                            'player_id', 'target_player_id', 'receiver_player_id', 'pass_outcome', 'pass_type', 'team',
                            'frame_id', 'is_home']

        # names_fix: a StatsBomb player who passes within vote_seconds of the pass gets a vote
        self.vote_seconds, self.match_seconds = 1.0, 1.5
        self.min_votes, self.min_share = 5, 0.6

        # sequence_match
        self.anchor_seconds = 0.5

        self.sb_passes = ['Pass', 'RecoveryPass', 'InterceptionPass', 'DuelRecoveryPass', 'DuelInterceptionPass',
                          'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff', 'ThrowInFailed']

        self.off_ball = ['Carry', 'StayCarry', 'WalkCarry', 'HandCarry', 'DribbleCarry', 'Pressure', 'Receipt',
                         'HalfStart', 'HalfEnd', 'InjuryStoppage', 'GoalkeeperShotFaced', 'Offside', 'OffRicochet',
                         'RefereeBallDrop']

        # the scores of a pair: the same player, a teammate, an opponent (never), an event alone, a bonus for a pass
        self.same_score, self.team_score, self.opponent_score = 3.0, 0.5, -10.0
        self.gap_score, self.pass_bonus = -1.0, 1.0

        # an event a bit before the paired pass still belongs to the gap, seconds
        self.gap_margin = 1.0

        # the two providers time a restart up to 16 s apart
        self.max_gap, self.max_gap_restart = 5.0, 20.0

        self.restarts = ['FREE_KICK_PASS', 'FREE_KICK_CROSS', 'GOAL_KICK', 'THROW_IN', 'KICKOFF', 'CORNER_PASS',
                         'CORNER_CROSS', 'DROP_BALL_PASS']

        # what can stand in StatsBomb instead of the pass, seconds around it
        self.near_seconds, self.fallback_seconds, self.whistle_before = 2.5, 3.0, 6.0

        self.carries = ['Carry', 'StayCarry', 'WalkCarry', 'DribbleCarry']

        self.whistles = ['FoulWon', 'CommonFoul', 'AdvantageFoulWon', 'HandballFoul', 'DiveFoul', 'InjuryStoppage',
                         'InjuryClearance', 'HalfEnd', 'Offside', 'RefereeBallDrop']

        self.contests = ['Dispossessed', 'Block', 'Interception', 'Duel', '50/50', 'Miscontrol', 'BallRecovery',
                         'FailedRecovery', 'Dribble', 'Clearance']

    def _read_raw(self, folder: str, name) -> list[dict]:
        with open(self.sb_raw_dir / folder / f'{name}.json') as file:
            return json.load(file)

    @staticmethod
    def _seconds(timestamp: str) -> float:
        """Example: 00:01:30.500 -> 90.5."""
        hours, minutes, seconds = timestamp.split(':')

        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    @staticmethod
    def _pass_columns(event: dict) -> dict:
        """The columns of a raw StatsBomb pass."""
        sb_pass = event['pass']

        return {'sb_team': event['team']['name'],
                'sb_player': event['player']['name'],
                'sb_recipient': sb_pass.get('recipient', {}).get('name'),
                'sb_outcome': sb_pass.get('outcome', {}).get('name', 'Complete'),
                'sb_type': sb_pass.get('type', {}).get('name', 'Open play'),
                'sb_height': sb_pass.get('height', {}).get('name'),
                'sb_body': sb_pass.get('body_part', {}).get('name'),
                'sb_length': sb_pass.get('length'),
                'sb_aerial_won': sb_pass.get('aerial_won', False),
                'sb_pressure': event.get('under_pressure', False)}

    def _nicknames(self, match_ids: list[int]) -> dict:
        """Full name -> nickname."""
        nicknames = {}

        for match_id in match_ids:
            for team in self._read_raw('lineups', match_id):
                for player in team['lineup']:
                    nicknames[player['player_name']] = player.get('player_nickname') or player['player_name']

        return nicknames

    def _sb_raw_passes(self, matches: list[dict]) -> pd.DataFrame:
        """The raw StatsBomb passes of the first two periods."""
        rows = []

        for match in matches:
            match_columns = {'sb_match_id': match['match_id'],
                             'date': match['match_date'],
                             'home': match['home_team']['home_team_name'],
                             'away': match['away_team']['away_team_name']}

            for event in self._read_raw('events', match['match_id']):
                if event['type']['name'] == 'Pass' and event['period'] <= 2:
                    time = {'period': event['period'], 't': self._seconds(event['timestamp'])}
                    rows.append(match_columns | time | self._pass_columns(event))

        passes = pd.DataFrame(rows)

        # as in sb_preprocessor._pass_types: a won aerial duel without a recipient is a clearance
        passes['sb_clearance'] = (passes['sb_type'].isin(['Interception', 'Recovery'])
                                  & passes['sb_aerial_won']
                                  & passes['sb_recipient'].isna())

        return passes

    def _pff_passes(self) -> pd.DataFrame:
        """The PFF passes of the first two periods with the names, the date and the teams."""
        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.pff_columns)
        events = events.loc[events['pass_outcome'].notna() & events['period'].isin([1, 2])]

        rosters = pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'player_id', 'player'])
        rosters = rosters.drop_duplicates(['game_id', 'player_id'])

        targets = rosters.rename(columns={'player_id': 'target_player_id', 'player': 'target'})
        receivers = rosters.rename(columns={'player_id': 'receiver_player_id', 'player': 'receiver'})

        meta = pd.read_feather(config.data['pff']['meta'], columns=['game_id', 'date', 'homeTeam', 'awayTeam'])

        games = pd.DataFrame({'game_id': meta['game_id'],
                              'date': meta['date'].str[:10],
                              'home': [team['name'] for team in meta['homeTeam']],
                              'away': [team['name'] for team in meta['awayTeam']]})

        events = (events
                  .merge(targets, on=['game_id', 'target_player_id'], how='left', validate='m:1')
                  .merge(receivers, on=['game_id', 'receiver_player_id'], how='left', validate='m:1')
                  .merge(games, on='game_id', validate='m:1'))

        events['t'] = events['minute'] * 60 + events['second'] + events['ms'].fillna(0) / 1000

        return events

    @staticmethod
    def _paired_games(pff: pd.DataFrame, sb: pd.DataFrame, names: NameMatcher) -> dict:
        """game_id -> sb_match_id: the same date, the PFF home team is one of the two StatsBomb teams."""
        pff_games = pff[['game_id', 'date', 'home']].drop_duplicates()
        sb_games = sb[['sb_match_id', 'date', 'home', 'away']].drop_duplicates()

        pairs = {}

        for game in pff_games.itertuples():
            same_day = sb_games.loc[sb_games['date'] == game.date]

            match_ids = [match.sb_match_id for match in same_day.itertuples()
                         if names.is_same(game.home, match.home) or names.is_same(game.home, match.away)]

            if len(match_ids) == 1:
                pairs[game.game_id] = match_ids[0]

        return pairs

    def _pair_passes(self, game: pd.DataFrame, match: pd.DataFrame, names: NameMatcher) -> list[dict]:
        """Every PFF pass of a game with the nearest in time free StatsBomb pass of the same player."""
        sb_period, sb_t, sb_player = match['period'].to_numpy(), match['t'].to_numpy(), match['sb_player'].to_numpy()
        sb_records = match.drop(columns=['date', 'home', 'away', 'period', 't']).to_dict('records')

        is_free = np.ones(len(match), dtype=bool)
        rows = []

        for row in game.to_dict('records'):
            gaps = np.abs(sb_t - row['t'])

            near = np.flatnonzero((sb_period == row['period']) & (gaps <= self.max_time_gap) & is_free)
            candidates = [k for k in near if names.is_same(row['player'], sb_player[k])]

            if candidates:
                nearest = candidates[np.argmin(gaps[candidates])]
                is_free[nearest] = False

                row = row | sb_records[nearest] | {'dt': sb_t[nearest] - row['t']}

            rows.append(row)

        return rows

    def pass_matching(self) -> pd.DataFrame:
        """Pairs the passes by the name and the time; data/pff_statsbomb_passes_wc2022.csv."""
        matches = self._read_raw(f'matches/{self.competition_id}', self.season_id)
        nicknames = self._nicknames([match['match_id'] for match in matches])

        sb = self._sb_raw_passes(matches)
        pff = self._pff_passes()

        names = NameMatcher(nicknames, self.is_nicknames, self.min_similarity)
        games = self._paired_games(pff, sb, names)

        rows = []

        for game_id, match_id in games.items():
            game = pff.loc[pff['game_id'] == game_id]
            match = sb.loc[sb['sb_match_id'] == match_id]

            rows += self._pair_passes(game, match, names)

        matched = pd.DataFrame(rows)
        matched.to_csv(self.passes_path, index=False)

        print(f"games paired: {len(games)} of {pff['game_id'].nunique()}")
        print(f"PFF passes {len(matched):,}, with a StatsBomb pass {matched['sb_player'].notna().mean():.1%}, "
              f"dt median {matched['dt'].median():.2f} s -> {self.passes_path}")

        return matched

    def _on_sb_clock(self, data: pd.DataFrame) -> pd.DataFrame:
        """t as in StatsBomb, from 45, 90, 105 minutes; sb_match_id on every row of the game."""
        games = data.dropna(subset=['sb_match_id']).drop_duplicates('game_id').set_index('game_id')['sb_match_id']
        period_start = data['period'].map(self.period_start_seconds).fillna(0)

        return data.assign(t=data['t'] + period_start, sb_match_id=data['game_id'].map(games))

    def _sb_match_passes(self, match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The passes and the clearances of one StatsBomb match, the time in seconds."""
        passes, clearances = [], []

        for event in self._read_raw('events', match_id):
            milliseconds = float('0.' + event['timestamp'].split('.')[-1])
            time = {'period': event['period'], 'sb_time': event['minute'] * 60 + event['second'] + milliseconds}

            if event['type']['name'] == 'Pass':
                passes.append(time | self._pass_columns(event))

            if event['type']['name'] == 'Clearance':
                clearances.append(time | {'sb_player': event['player']['name']})

        return pd.DataFrame(passes), pd.DataFrame(clearances, columns=['period', 'sb_time', 'sb_player'])

    def _vote_names(self, unnamed: pd.DataFrame, passes: pd.DataFrame) -> dict:
        """player_id -> the StatsBomb player who passes at the times of his passes.

        unnamed: the PFF passes of the players without a name in StatsBomb. passes: the StatsBomb passes of the players
        without a pair. Example: Rodri -> Rodrigo Hernández Cascante.
        """
        candidates = passes[['period', 'sb_team', 'sb_time', 'sb_player']].rename(columns={'sb_team': 'team'})

        votes = unnamed.reset_index(names='row').merge(candidates, on=['period', 'team'], validate='m:m', suffixes=('_pff', ''))

        is_near = (votes['sb_time'] - votes['t'] - votes['offset']).abs() < self.vote_seconds
        votes = votes.loc[is_near].drop_duplicates(['row', 'sb_player'])

        counts = votes.groupby(['player_id', 'sb_player'], sort=False).size().rename('votes').reset_index()
        counts['share'] = counts['votes'] / counts.groupby('player_id')['votes'].transform('sum')

        winners = counts.sort_values('votes', ascending=False, kind='stable').drop_duplicates('player_id')
        winners = winners.loc[(winners['votes'] >= self.min_votes) & (winners['share'] >= self.min_share)]

        return dict(zip(winners['player_id'], winners['sb_player']))

    def _nearest_pass(self, row, passes: pd.DataFrame, clearances: pd.DataFrame) -> dict | None:
        """The nearest in time pass of the StatsBomb player, None if it is too far. row.offset: the clock difference."""
        passes = passes.loc[passes['period'] == row.period]
        gaps = (passes['sb_time'] - row.t - row.offset).abs()

        if not gaps.min() < self.match_seconds:
            return None

        nearest = passes.loc[gaps.idxmin()]

        clearances = clearances.loc[clearances['period'] == row.period]
        clearance_gaps = (clearances['sb_time'] - row.t - row.offset).abs()

        columns = nearest.drop(['period', 'sb_time']).to_dict()

        return columns | {'sb_clearance': bool((clearance_gaps < self.vote_seconds).any()),
                          'dt': nearest['sb_time'] - row.t}

    def names_fix(self) -> pd.DataFrame:
        """Pairs the passes of the players with different names; data/pff_statsbomb_passes_wc2022_names_fixed.csv.

        Every unpaired PFF pass votes for the StatsBomb players of the same team who pass at that moment.
        """
        raw = pd.read_csv(self.passes_path)
        data = self._on_sb_clock(raw)

        is_named = data['player_id'].isin(data.loc[data['sb_player'].notna(), 'player_id'])
        data['is_unnamed'] = data['player_id'].notna() & ~is_named

        fixed, pairs = {}, set()

        for (_, match_id), game in data.groupby(['game_id', 'sb_match_id']):
            passes, clearances = self._sb_match_passes(int(match_id))

            offsets = game.groupby('period')['dt'].median()
            game = game.assign(offset=game['period'].map(offsets).fillna(0.0))

            free_passes = passes.loc[~passes['sb_player'].isin(game['sb_player'])]
            names = self._vote_names(game.loc[game['is_unnamed'], ['period', 'team', 't', 'offset', 'player_id']], free_passes)

            for player_id, sb_player in names.items():
                player_rows = game.loc[game['player_id'] == player_id]
                pairs.add((player_rows['player'].iloc[0], sb_player))

                his_passes = passes.loc[passes['sb_player'] == sb_player]
                his_clearances = clearances.loc[clearances['sb_player'] == sb_player]

                for row in player_rows.itertuples():
                    nearest = self._nearest_pass(row, his_passes, his_clearances)

                    if nearest is not None:
                        fixed[row.Index] = nearest

        fixed = pd.DataFrame.from_dict(fixed, orient='index')

        # t goes back to the seconds of the period
        period_start = data['period'].map(self.period_start_seconds).fillna(0)
        data = data.assign(t=data['t'] - period_start).drop(columns='is_unnamed')

        for column in fixed:
            data[column] = data[column].astype('object')
            data.loc[fixed.index, column] = fixed[column].astype('object')

        data.to_csv(self.names_fixed_path, index=False)

        print('the names by the times of the passes:')
        for pff_name, sb_name in sorted(pairs):
            print(f'  {pff_name} -> {sb_name}')

        print(f"rows filled {len(fixed):,}; without a pair {raw['sb_player'].isna().mean():.1%} -> "
              f"{data['sb_player'].isna().mean():.1%} -> {self.names_fixed_path}")

        return data

    def clock(self) -> pd.DataFrame:
        """The clock difference dt = intercept + slope * t by game and period; data/sb_pff_clock_offsets.csv."""
        games = pd.read_csv(self.split_path)['game_id']

        passes = pd.read_csv(self.names_fixed_path, usecols=['game_id', 'period', 'event_time', 't', 'dt', 'sb_player'])
        passes = passes.loc[passes['game_id'].isin(games)].dropna(subset=['sb_player', 'dt'])

        rows = []

        for (game_id, period), pairs in passes.groupby(['game_id', 'period']):
            slope, intercept = np.polyfit(pairs['t'], pairs['dt'], 1)

            # again without the worst 10%
            residuals = (pairs['dt'] - (intercept + slope * pairs['t'])).abs()
            kept = pairs.loc[residuals <= residuals.quantile(0.9)]

            slope, intercept = np.polyfit(kept['t'], kept['dt'], 1)

            rows.append({'game_id': game_id,
                         'period': period,
                         'pairs': len(pairs),
                         'video_minus_t': (pairs['event_time'] - pairs['t']).median(),
                         'dt_intercept': intercept,
                         'dt_slope': slope,
                         'dt_median': pairs['dt'].median(),
                         'dt_iqr': pairs['dt'].quantile(0.75) - pairs['dt'].quantile(0.25)})

        clock = pd.DataFrame(rows)
        clock.to_csv(self.clock_path, index=False)

        print(f'{len(clock)} game-periods -> {self.clock_path}')

        return clock

    def _pair_scores(self, passes: pd.DataFrame, sb_events: pd.DataFrame) -> np.ndarray:
        """The score of every PFF pass with every StatsBomb event: [passes, events]."""
        is_same_player = passes['sb_name'].to_numpy()[:, None] == sb_events['player'].to_numpy()[None, :]
        is_same_team = passes['team'].to_numpy()[:, None] == sb_events['team'].to_numpy()[None, :]
        is_pass = (sb_events['type'] == 'Pass').to_numpy()

        scores = np.where(is_same_player, self.same_score, self.team_score) + self.pass_bonus * is_pass

        return np.where(is_same_team, scores, self.opponent_score)

    def _align(self, pair_scores: np.ndarray) -> list[int | None]:
        """Needleman-Wunsch: the StatsBomb event of every PFF pass in the best alignment, None if it is left alone."""
        n, m = pair_scores.shape
        gap = self.gap_score
        pair_scores = pair_scores.tolist()

        # total[i][j]: the best score of the first i passes and the first j events
        total = [[gap * j for j in range(m + 1)]]

        for i in range(1, n + 1):
            row = [gap * i]

            for j in range(1, m + 1):
                row.append(max(total[i - 1][j - 1] + pair_scores[i - 1][j - 1],
                               total[i - 1][j] + gap,
                               row[j - 1] + gap))

            total.append(row)

        # back from the end
        events = [None] * n
        i, j = n, m

        while i > 0 and j > 0:
            score = pair_scores[i - 1][j - 1]

            if total[i][j] == total[i - 1][j - 1] + score:
                i, j = i - 1, j - 1

                # a pair that costs as much as leaving both alone is no pair
                if score > 2 * gap:
                    events[i] = j

            elif total[i][j] == total[i - 1][j] + gap:
                i -= 1

            else:
                j -= 1

        return events

    def _anchors(self, passes: pd.DataFrame, sb_events: pd.DataFrame, offset: float) -> list[tuple]:
        """The reliably paired passes of a period, in the same order in both: (PFF time, StatsBomb time, StatsBomb id)."""
        is_reliable = passes['sb_player'].notna() & ((passes['dt'] - offset).abs() < self.anchor_seconds)

        sb_passes = sb_events.loc[sb_events['type'] == 'Pass']
        passes_by_player = {player: (part['s'].to_numpy(), part['id'].to_numpy())
                            for player, part in sb_passes.groupby('player')}

        anchors = []

        for row in passes.loc[is_reliable].itertuples():
            if row.sb_player not in passes_by_player:
                continue

            sb_times, sb_ids = passes_by_player[row.sb_player]
            gaps = np.abs(sb_times - row.t - offset)
            nearest = gaps.argmin()

            if gaps[nearest] < self.anchor_seconds:
                anchors.append((row.t, sb_times[nearest], sb_ids[nearest]))

        ordered = []

        for anchor in sorted(anchors):
            if not ordered or anchor[1] > ordered[-1][1]:
                ordered.append(anchor)

        return ordered

    def _nearest_free_action(self, row, sb_events: pd.DataFrame, used: set, offset: float) -> pd.Series | None:
        """The nearest in time free StatsBomb action of the same player, else a pass of a teammate."""
        gaps = (sb_events['s'] - row.t - offset).abs()

        is_near = (gaps < self.fallback_seconds) & (sb_events['team'] == row.team) & ~sb_events['id'].isin(used)
        near = sb_events.loc[is_near].assign(gap=gaps).sort_values('gap')

        same_player = near.loc[near['player'] == row.sb_name]
        passes = near.loc[near['type'] == 'Pass']

        for candidates in (same_player, passes):
            if len(candidates):
                return candidates.iloc[0]

        return None

    def _fix_without_pair(self, row, sb_period: pd.DataFrame, offset: float) -> str:
        """The fix of a pass without a pair: what StatsBomb has around this moment."""
        gaps = sb_period['s'] - row.t - offset

        near = sb_period.loc[gaps.abs() < self.near_seconds]
        before = sb_period.loc[gaps.between(-self.whistle_before, 0)]

        is_his_carry = near['event'].isin(self.carries) & (near['player'] == row.sb_name)
        is_contest = near['event'].isin(self.contests) & (near['team'] != row.team)
        is_whistle = near['event'].isin(self.whistles).any() or before['event'].isin(self.whistles).any()

        if is_his_carry.any():
            return 'carry'

        if is_whistle:
            return 'whistle'

        if is_contest.any():
            return 'contested'

        return 'whistle' if row.pass_outcome == 'STOPPAGE' else 'unresolved'

    def _is_too_far(self, row, sb_event: pd.Series, offset: float) -> bool:
        """A restart or a pass of the same player may be timed further apart."""
        is_own_pass = sb_event['type'] == 'Pass' and sb_event['player'] == row.sb_name
        max_gap = self.max_gap_restart if row.event in self.restarts or is_own_pass else self.max_gap

        return abs(sb_event['s'] - row.t - offset) >= max_gap

    def _pass_fix(self, row, sb_event: pd.Series | None, sb_events: pd.DataFrame, sb_period: pd.DataFrame,
                  used: set, offset: float) -> tuple[str, pd.Series | None]:
        """The fix of one pass and its StatsBomb event; sb_event is the pair found by the order."""
        # a pass to himself is a carry
        if row.receiver_player_id == row.player_id:
            return 'carry', sb_event

        is_by_time = sb_event is None or self._is_too_far(row, sb_event, offset)

        if is_by_time:
            nearest = self._nearest_free_action(row, sb_events, used, offset)

            if nearest is None:
                return self._fix_without_pair(row, sb_period, offset), sb_event

            sb_event = nearest

        is_pass = sb_event['type'] == 'Pass'

        if sb_event['player'] == row.sb_name:
            return 'pair' if is_pass else 'type', sb_event

        if is_by_time:
            return 'actor', sb_event

        if sb_event['event'] in self.whistles:
            return 'whistle', sb_event

        return 'actor' if is_pass else 'other player, other type', sb_event

    @staticmethod
    def _fix_row(row, fix: str, sb_event: pd.Series | None, offset: float) -> dict:
        """The row of the output."""
        columns = {'fix': fix, 'game_id': row.game_id, 'event_id': row.event_id, 'period': row.period, 't': row.t,
                   'event': row.event, 'player': row.player, 'pass_outcome': row.pass_outcome}

        if sb_event is None:
            return columns | {'sb_type': None, 'sb_player': None, 'is_same_player': False, 'sb_event': None, 'gap_s': None}

        return columns | {'sb_type': sb_event['type'],
                          'sb_player': sb_event['player'],
                          'is_same_player': sb_event['player'] == row.sb_name,
                          'sb_event': sb_event['event'],
                          'gap_s': sb_event['s'] - row.t - offset}

    def _period_fixes(self, passes: pd.DataFrame, sb_period: pd.DataFrame, offset: float) -> list[dict]:
        """The fixes of the unpaired passes of one period, aligned between every two neighbouring anchors."""
        is_on_ball = ~sb_period['event'].isin(self.off_ball) & (sb_period['player'] != '')
        sb_events = sb_period.loc[is_on_ball].sort_values('s').reset_index(drop=True)

        anchors = self._anchors(passes, sb_events, offset)
        used = {sb_id for _, _, sb_id in anchors}

        times = [-np.inf] + [t for t, _, _ in anchors] + [np.inf]
        sb_times = [-np.inf] + [sb_t for _, sb_t, _ in anchors] + [np.inf]

        unpaired = passes.loc[passes['sb_player'].isna()]
        rows = []

        for t_from, t_to, sb_from, sb_to in zip(times, times[1:], sb_times, sb_times[1:]):
            pff_part = unpaired.loc[(unpaired['t'] > t_from) & (unpaired['t'] < t_to)]

            if pff_part.empty:
                continue

            is_inside = (sb_events['s'] > sb_from - self.gap_margin) & (sb_events['s'] < sb_to + self.gap_margin)
            sb_part = sb_events.loc[is_inside & ~sb_events['id'].isin(used)]

            pairs = self._align(self._pair_scores(pff_part, sb_part))

            for row, k in zip(pff_part.itertuples(), pairs):
                sb_event = sb_part.iloc[k] if k is not None else None

                if sb_event is not None:
                    used.add(sb_event['id'])

                fix, sb_event = self._pass_fix(row, sb_event, sb_events, sb_period, used, offset)

                if sb_event is not None:
                    used.add(sb_event['id'])

                rows.append(self._fix_row(row, fix, sb_event, offset))

        return rows

    def sequence_match(self) -> pd.DataFrame:
        """What StatsBomb has for every unpaired PFF pass, the column fix; data/pff_sb_sequence_match.csv.

        pair: a pass of the same player. type: another event of the same player. actor: a pass of a teammate.
        other player, other type: another event of a teammate.
        carry, whistle, contested: no pass, but such an event nearby. unresolved: nothing nearby.
        """
        games = pd.read_csv(self.split_path)['game_id']

        data = pd.read_csv(self.names_fixed_path)
        data = self._on_sb_clock(data.loc[data['game_id'].isin(games)])

        # the most frequent name of the player in StatsBomb
        sb_names = data.dropna(subset=['sb_player']).groupby('player_id')['sb_player'].agg(lambda names: names.mode().iloc[0])
        data['sb_name'] = data['player_id'].map(sb_names)

        sb = pd.read_feather(self.sb_events_path, columns=['match_id', 'id', 'period', 't', 'event', 'player', 'team'])
        sb['s'] = sb['t'] / 1000
        sb['type'] = sb['event'].where(~sb['event'].isin(self.sb_passes), 'Pass')

        sb_periods = dict(list(sb.groupby(['match_id', 'period'])))

        rows = []

        for (_, match_id), game in data.groupby(['game_id', 'sb_match_id']):
            offset = game['dt'].median()

            for period, passes in game.sort_values('t').groupby('period'):
                rows += self._period_fixes(passes, sb_periods[(int(match_id), period)], offset)

        fixes = pd.DataFrame(rows)
        fixes.to_csv(self.sequence_path, index=False)

        print(f"PFF passes {len(data):,}, without a pair {len(fixes):,}: {fixes['fix'].value_counts().to_dict()} "
              f"-> {self.sequence_path}")

        return fixes
