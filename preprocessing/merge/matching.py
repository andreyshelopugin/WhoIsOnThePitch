import difflib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from config import config


def tokens(name: str) -> frozenset:
    """'Kléper Laveran Lima-Ferreira' -> {'kleper', 'laveran', 'lima', 'ferreira'}."""
    name = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode()

    return frozenset(name.lower().replace('-', ' ').split())


class NameMatcher(object):
    """Is it the same player: a shared word in the names, or a typo (with is_nicknames)."""

    def __init__(self, nicknames: dict, is_nicknames: bool, min_similarity: float):
        self.nicknames = nicknames
        self.is_nicknames = is_nicknames
        self.min_similarity = min_similarity
        self.cache = {}

    def is_same(self, pff_name, sb_name) -> bool:
        if pd.isna(pff_name) or pd.isna(sb_name):
            return False

        key = (pff_name, sb_name)
        if key not in self.cache:
            names = [sb_name, self.nicknames.get(sb_name, sb_name)] if self.is_nicknames else [sb_name]

            is_same = any(len(tokens(pff_name) & tokens(name)) > 0 for name in names)

            if not is_same and self.is_nicknames:
                sorted_name = ' '.join(sorted(tokens(pff_name)))
                is_same = any(difflib.SequenceMatcher(None, sorted_name, ' '.join(sorted(tokens(name)))).ratio() >= self.min_similarity
                              for name in names)

            self.cache[key] = is_same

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

        # t of the PFF rows runs from 0 in every period, StatsBomb's from 45, 90, 105 minutes
        self.period_start_seconds = {1: 0, 2: 2700, 3: 5400, 4: 6300}

        # pass_matching
        self.competition_id, self.season_id = 43, 106
        self.max_time_gap = 3.0
        self.min_similarity = 0.8
        self.is_nicknames = is_nicknames
        self.pff_columns = ['game_id', 'event_id', 'period', 'event_time', 'minute', 'second', 'ms', 'event', 'player',
                            'player_id', 'target_player_id', 'receiver_player_id', 'pass_outcome', 'pass_type', 'team',
                            'frame_id', 'is_home']

        # names_fix
        self.vote_seconds, self.match_seconds = 1.0, 1.5
        self.min_votes, self.min_share = 5, 0.6
        self.sb_columns = ['sb_team', 'sb_player', 'sb_recipient', 'sb_outcome', 'sb_type', 'sb_height', 'sb_body',
                           'sb_length', 'sb_aerial_won', 'sb_pressure', 'sb_clearance', 'dt']

        # sequence_match
        self.anchor_seconds = 0.5
        self.sb_passes = ['Pass', 'RecoveryPass', 'InterceptionPass', 'DuelRecoveryPass', 'DuelInterceptionPass',
                          'Throw-in', 'FreeKick', 'GoalKick', 'Corner', 'KickOff', 'ThrowInFailed']
        self.off_ball = ['Carry', 'StayCarry', 'WalkCarry', 'HandCarry', 'DribbleCarry', 'Pressure', 'Receipt',
                         'HalfStart', 'HalfEnd', 'InjuryStoppage', 'GoalkeeperShotFaced', 'Offside', 'OffRicochet',
                         'RefereeBallDrop']
        self.same_score, self.team_score, self.gap_score, self.pass_bonus = 3.0, 0.5, -1.0, 1.0
        # an event a bit before the paired pass still belongs to the gap, seconds
        self.gap_margin = 1.0
        # the two providers time a restart up to 16 s apart
        self.max_gap, self.max_gap_restart = 5.0, 20.0
        self.restarts = ['FREE_KICK_PASS', 'FREE_KICK_CROSS', 'GOAL_KICK', 'THROW_IN', 'KICKOFF', 'CORNER_PASS',
                         'CORNER_CROSS', 'DROP_BALL_PASS']
        # what can stand in StatsBomb instead of the pass
        self.carries = ['Carry', 'StayCarry', 'WalkCarry', 'DribbleCarry']
        self.whistles = ['FoulWon', 'CommonFoul', 'AdvantageFoulWon', 'HandballFoul', 'DiveFoul', 'InjuryStoppage',
                         'InjuryClearance', 'HalfEnd', 'Offside', 'RefereeBallDrop']
        self.near_seconds = 2.5
        self.fallback_seconds = 3.0
        self.whistle_before = 6.0
        self.contests = ['Dispossessed', 'Block', 'Interception', 'Duel', '50/50', 'Miscontrol', 'BallRecovery',
                         'FailedRecovery', 'Dribble', 'Clearance']

    def _sb_raw_passes(self) -> tuple[pd.DataFrame, dict]:
        """The raw StatsBomb passes of the first two periods and the nicknames: full name -> nickname."""
        with open(self.sb_raw_dir / 'matches' / str(self.competition_id) / f'{self.season_id}.json') as f:
            matches = json.load(f)

        rows, nicknames = [], {}
        for match in matches:
            match_id = match['match_id']

            with open(self.sb_raw_dir / 'lineups' / f'{match_id}.json') as f:
                for team in json.load(f):
                    for player in team['lineup']:
                        nicknames[player['player_name']] = player.get('player_nickname') or player['player_name']

            with open(self.sb_raw_dir / 'events' / f'{match_id}.json') as f:
                events = json.load(f)

            for event in events:
                if event['type']['name'] != 'Pass' or event['period'] > 2:
                    continue

                sb_pass = event['pass']
                hours, minutes, seconds = event['timestamp'].split(':')

                rows.append({'sb_match_id': match_id,
                             'date': match['match_date'],
                             'home': match['home_team']['home_team_name'],
                             'away': match['away_team']['away_team_name'],
                             'period': event['period'],
                             't': int(hours) * 3600 + int(minutes) * 60 + float(seconds),
                             'sb_team': event['team']['name'],
                             'sb_player': event['player']['name'],
                             'sb_recipient': sb_pass.get('recipient', {}).get('name'),
                             'sb_outcome': sb_pass.get('outcome', {}).get('name', 'Complete'),
                             'sb_type': sb_pass.get('type', {}).get('name', 'Open play'),
                             'sb_height': sb_pass.get('height', {}).get('name'),
                             'sb_body': sb_pass.get('body_part', {}).get('name'),
                             'sb_length': sb_pass.get('length'),
                             'sb_aerial_won': sb_pass.get('aerial_won', False),
                             'sb_pressure': event.get('under_pressure', False)})

        passes = pd.DataFrame(rows)

        # as in sb_preprocessor._pass_types: a won aerial duel without a recipient is a clearance
        passes['sb_clearance'] = (passes['sb_type'].isin(['Interception', 'Recovery'])
                                  & passes['sb_aerial_won']
                                  & passes['sb_recipient'].isna())

        return passes, nicknames

    def _pff_passes(self) -> pd.DataFrame:
        """The PFF passes of the first two periods with the names, the date and the teams."""
        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.pff_columns)
        events = events.loc[events['pass_outcome'].notna() & events['period'].isin([1, 2])].copy()

        rosters = pd.read_feather(config.data['pff']['rosters']).drop_duplicates(['game_id', 'player_id'])
        names = rosters.set_index(['game_id', 'player_id'])['player']

        events['target'] = [names.get((g, p)) for g, p in zip(events['game_id'], events['target_player_id'])]
        events['receiver'] = [names.get((g, p)) for g, p in zip(events['game_id'], events['receiver_player_id'])]

        meta = pd.read_feather(config.data['pff']['meta'], columns=['game_id', 'date', 'homeTeam', 'awayTeam'])
        meta['home'] = [team['name'] for team in meta['homeTeam']]
        meta['away'] = [team['name'] for team in meta['awayTeam']]
        meta['date'] = meta['date'].str[:10]

        events = events.merge(meta[['game_id', 'date', 'home', 'away']], on='game_id', validate='m:1')

        events['t'] = events['minute'] * 60 + events['second'] + events['ms'].fillna(0) / 1000

        return events

    def pass_matching(self) -> pd.DataFrame:
        """Pairs the passes by the name and the time; data/pff_statsbomb_passes_wc2022.csv."""
        sb, nicknames = self._sb_raw_passes()
        pff = self._pff_passes()

        names = NameMatcher(nicknames, self.is_nicknames, self.min_similarity)

        # the games: the same date and the PFF home team among the two StatsBomb teams
        sb_games = sb[['sb_match_id', 'date', 'home', 'away']].drop_duplicates()

        links = {}
        for game in pff[['game_id', 'date', 'home', 'away']].drop_duplicates().itertuples():
            is_same = np.array([names.is_same(game.home, home) or names.is_same(game.home, away)
                                for home, away in zip(sb_games['home'], sb_games['away'])])

            candidates = sb_games.loc[(sb_games['date'] == game.date) & is_same]
            if len(candidates) == 1:
                links[game.game_id] = candidates['sb_match_id'].iloc[0]

        print(f"games paired: {len(links)} of {pff['game_id'].nunique()}")

        sb_columns = [c for c in sb.columns if c not in ('date', 'home', 'away', 'period', 't')]

        rows = []
        for game_id, match_id in links.items():
            game = pff.loc[pff['game_id'] == game_id]
            match = sb.loc[sb['sb_match_id'] == match_id]

            sb_period, sb_t, sb_player = match['period'].to_numpy(), match['t'].to_numpy(), match['sb_player'].to_numpy()
            sb_records = match[sb_columns].to_dict('records')

            is_used = np.zeros(len(match), dtype=bool)

            for row in game.to_dict('records'):
                gap = np.abs(sb_t - row['t'])

                candidates = np.flatnonzero((sb_period == row['period']) & (gap <= self.max_time_gap) & ~is_used)
                candidates = [j for j in candidates if names.is_same(row['player'], sb_player[j])]

                if candidates:
                    j = candidates[int(np.argmin(gap[candidates]))]
                    is_used[j] = True

                    row.update(sb_records[j])
                    row['dt'] = sb_t[j] - row['t']

                rows.append(row)

        matched = pd.DataFrame(rows)
        matched.to_csv(self.passes_path, index=False)

        is_matched = matched['sb_player'].notna()
        print(f"PFF passes {len(matched):,}, with a StatsBomb pass {int(is_matched.sum()):,} ({is_matched.mean():.1%}), "
              f"dt median {matched['dt'].median():.2f} s -> {self.passes_path}")

        return matched

    def _sb_passes_and_clearances(self, match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The passes and the clearances of one StatsBomb match, the time in seconds."""
        events = json.load(open(self.sb_raw_dir / 'events' / f'{int(match_id)}.json'))
        clock = lambda x: x['minute'] * 60 + x['second'] + float('0.' + x['timestamp'].split('.')[-1])
        passes = pd.DataFrame([{
            'period': x['period'], 'sb_time': clock(x), 'sb_team': x['team']['name'], 'sb_player': x['player']['name'],
            'sb_recipient': x['pass'].get('recipient', {}).get('name'), 'sb_outcome': x['pass'].get('outcome', {}).get('name', 'Complete'),
            'sb_type': x['pass'].get('type', {}).get('name', 'Open play'), 'sb_height': x['pass']['height']['name'],
            'sb_body': x['pass'].get('body_part', {}).get('name'), 'sb_length': x['pass']['length'],
            'sb_aerial_won': bool(x['pass'].get('aerial_won', False)), 'sb_pressure': bool(x.get('under_pressure', False))}
            for x in events if x['type']['name'] == 'Pass'])
        clearances = pd.DataFrame([{'period': x['period'], 'sb_time': clock(x), 'sb_player': x['player']['name']}
                                   for x in events if x['type']['name'] == 'Clearance'],
                                  columns=['period', 'sb_time', 'sb_player'])
        return passes, clearances

    def names_fix(self) -> pd.DataFrame:
        """Pairs the passes of the players with different names; data/pff_statsbomb_passes_wc2022_names_fixed.csv.

        Every unpaired PFF pass votes for the StatsBomb players of the same team who pass at that moment.
        """
        data = pd.read_csv(self.passes_path)
        # t runs from 0 in every period, in StatsBomb from 45, 90, 105 minutes
        start = data['period'].map(self.period_start_seconds).fillna(0)
        data['t'] = data['t'] + start
        data['sb_match_id'] = data['game_id'].map(data.dropna(subset=['sb_match_id']).groupby('game_id')['sb_match_id'].first())
        is_paired = data['sb_player'].notna()
        paired_players = data.loc[is_paired].groupby('player_id')['sb_player'].agg(lambda s: s.mode().iloc[0])
        unpaired_players = set(data['player_id'].dropna()) - set(paired_players.index)
        print(f'rows {len(data):,}, unpaired {int((~is_paired).sum()):,}; PFF players with no paired pass: {len(unpaired_players)}')

        names, fixed = {}, []
        for (_, sb_match_id), game in data.groupby(['game_id', 'sb_match_id']):
            passes, clearances = self._sb_passes_and_clearances(sb_match_id)
            taken = set(game.loc[game['sb_player'].notna(), 'sb_player'])
            offsets = (game.loc[game['dt'].notna()].groupby('period')['dt'].median())
            votes = {}
            for row in game[game['player_id'].isin(unpaired_players)].itertuples():
                offset = offsets.get(row.period, 0.0)
                near = passes[(passes['period'] == row.period) & (passes['sb_team'] == row.team)
                              & ((passes['sb_time'] - row.t - offset).abs() < self.vote_seconds) & ~passes['sb_player'].isin(taken)]
                for sb_player in near['sb_player'].unique():
                    votes.setdefault(row.player_id, {}).setdefault(sb_player, 0)
                    votes[row.player_id][sb_player] += 1
            for player_id, counts in votes.items():
                sb_player, n = max(counts.items(), key=lambda item: item[1])
                share = n / sum(counts.values())
                if n >= self.min_votes and share >= self.min_share:
                    names.setdefault(player_id, set()).add(sb_player)
                    rows = game[(game['player_id'] == player_id) & game['sb_player'].isna()]
                    mine = passes[passes['sb_player'] == sb_player]
                    for index, row in rows.iterrows():
                        offset = offsets.get(row['period'], 0.0)
                        gap = mine.loc[mine['period'] == row['period'], 'sb_time'] - row['t']
                        if not len(gap) or (gap - offset).abs().min() >= self.match_seconds:
                            continue
                        best = mine.loc[(gap - offset).abs().idxmin()]
                        values = best[self.sb_columns[:-2]].to_dict()
                        values['sb_clearance'] = bool(((clearances['sb_player'] == sb_player) & (clearances['period'] == row['period'])
                                                       & ((clearances['sb_time'] - row['t'] - offset).abs() < self.vote_seconds)).any())
                        values['dt'] = best['sb_time'] - row['t']
                        fixed.append((index, values))

        for index, values in fixed:
            for column, value in values.items():
                data.at[index, column] = value
        pff_names = data.drop_duplicates('player_id').set_index('player_id')['player']
        print('\nthe pairs by the events:')
        for player_id, sb_names in sorted(names.items(), key=lambda item: pff_names.get(item[0], '')):
            print(f'  {pff_names.get(player_id)} -> {sorted(sb_names)}')
        print(f'\nrows filled: {len(fixed):,}; unpaired now {int(data["sb_player"].isna().sum()):,} '
              f'({data["sb_player"].isna().mean():.1%}, was {(~is_paired).mean():.1%})')
        games = data.groupby('game_id')['sb_player'].apply(lambda s: s.isna().mean())
        print(f'unpaired by game: median {games.median():.1%}, max {games.max():.1%}')
        data['t'] = data['t'] - start
        data.to_csv(self.names_fixed_path, index=False)
        print(self.names_fixed_path)

        return data

    def clock(self) -> pd.DataFrame:
        """The clock difference dt = intercept + slope * t by game and period; data/sb_pff_clock_offsets.csv."""
        games = pd.read_csv(self.split_path)['game_id']

        passes = pd.read_csv(self.names_fixed_path, usecols=['game_id', 'period', 'event_time', 't', 'dt', 'sb_player'])
        passes = passes.loc[passes['game_id'].isin(games) & (passes['period'] <= 4)].dropna(subset=['sb_player', 'dt'])

        rows = []
        for (game_id, period), pairs in passes.groupby(['game_id', 'period']):
            slope, intercept = np.polyfit(pairs['t'], pairs['dt'], 1)

            residuals = (pairs['dt'] - (intercept + slope * pairs['t'])).abs()
            is_kept = residuals <= residuals.quantile(0.9)

            slope, intercept = np.polyfit(pairs['t'][is_kept], pairs['dt'][is_kept], 1)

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

    def _align_sequences(self, pff: list, sb: list) -> list:
        """Needleman-Wunsch: the index of the StatsBomb event for every PFF pass, None if no pair.

        A PFF item is (player, team), a StatsBomb item (player, team, is_pass). The same player scores the most, then
        a teammate; a pass gets a bonus; opponents are never paired.
        """
        def match(a, b):
            if a[1] != b[1]:
                return -10.0
            return (self.same_score if a[0] == b[0] else self.team_score) + (self.pass_bonus if b[2] else 0.0)

        gap = self.gap_score
        n, m = len(pff), len(sb)
        score = np.zeros((n + 1, m + 1))
        score[:, 0] = gap * np.arange(n + 1)
        score[0, :] = gap * np.arange(m + 1)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                score[i, j] = max(score[i - 1, j - 1] + match(pff[i - 1], sb[j - 1]), score[i - 1, j] + gap, score[i, j - 1] + gap)
        pairs, i, j = [None] * n, n, m
        while i > 0 and j > 0:
            if score[i, j] == score[i - 1, j - 1] + match(pff[i - 1], sb[j - 1]):
                pairs[i - 1] = j - 1
                i, j = i - 1, j - 1
            elif score[i, j] == score[i - 1, j] + gap:
                i -= 1
            else:
                j -= 1
        # a pair that costs more than leaving both alone is no pair
        return [k if k is not None and match(pff[i], sb[k]) > 2 * gap else None for i, k in enumerate(pairs)]

    def _nearest_free_action(self, row: pd.Series, sb_name: str, sb_events: pd.DataFrame, used: set,
                             offset: float) -> pd.Series | None:
        """The nearest in time unpaired StatsBomb action of the same player, else a pass of a teammate."""
        gaps = (sb_events['s'] - row['t'] - offset).abs()
        near = sb_events[~sb_events['id'].isin(used) & (gaps < self.fallback_seconds) & (sb_events['team'] == row['team'])]
        near = near.assign(gap=gaps).sort_values('gap')

        same_player = near[near['player'] == sb_name]
        if len(same_player):
            return same_player.iloc[0]

        passes = near[near['type'] == 'Pass']
        return passes.iloc[0] if len(passes) else None

    def _anchors(self, passes: pd.DataFrame, sb_events: pd.DataFrame, offset: float) -> list[tuple]:
        """The reliably paired passes of a period in the same order in both: (PFF time, StatsBomb time, StatsBomb id)."""
        is_reliable = passes['sb_player'].notna() & ((passes['dt'] - offset).abs() < self.anchor_seconds)

        anchors = []
        for row in passes[is_reliable].itertuples():
            candidates = sb_events[(sb_events['type'] == 'Pass') & (sb_events['player'] == row.sb_player)]
            gaps = (candidates['s'] - row.t - offset).abs()

            if len(candidates) and gaps.min() < self.anchor_seconds:
                nearest = candidates.iloc[gaps.argmin()]
                anchors.append((row.t, nearest['s'], nearest['id']))

        ordered = []
        for anchor in sorted(anchors):
            if not ordered or anchor[1] > ordered[-1][1]:
                ordered.append(anchor)

        return ordered

    def _fix_without_pair(self, row: pd.Series, sb_name: str, sb_all: pd.DataFrame, offset: float) -> str:
        """The fix of a pass without a pair: what StatsBomb has around this moment."""
        gaps = sb_all['s'] - row['t'] - offset
        near = sb_all[gaps.abs() < self.near_seconds]
        before = sb_all[gaps.between(-self.whistle_before, 0)]

        if (near['event'].isin(self.carries) & (near['player'] == sb_name)).any():
            return 'carry'
        if near['event'].isin(self.whistles).any() or before['event'].isin(self.whistles).any():
            return 'whistle'
        if (near['event'].isin(self.contests) & (near['team'] != row['team'])).any():
            return 'contested'

        return 'whistle' if row['pass_outcome'] == 'STOPPAGE' else 'unresolved'

    def _is_too_far(self, row: pd.Series, sb_name: str, sb_event: pd.Series, offset: float) -> bool:
        """A restart or a pass of the same player may be timed further apart."""
        is_own_pass = sb_event['type'] == 'Pass' and sb_event['player'] == sb_name
        max_gap = self.max_gap_restart if row['event'] in self.restarts or is_own_pass else self.max_gap

        return abs(sb_event['s'] - row['t'] - offset) >= max_gap

    def _pass_fix(self, row: pd.Series, sb_name: str, sb_event: pd.Series | None, sb_events: pd.DataFrame,
                  sb_all: pd.DataFrame, used: set, offset: float) -> tuple[str, pd.Series | None]:
        """The fix of one pass and its StatsBomb event; sb_event is the pair found by the order."""
        # a pass to himself is a carry
        if row['receiver_player_id'] == row['player_id']:
            return 'carry', sb_event

        is_by_time = False
        if sb_event is None or self._is_too_far(row, sb_name, sb_event, offset):
            nearest = self._nearest_free_action(row, sb_name, sb_events, used, offset)
            if nearest is None:
                return self._fix_without_pair(row, sb_name, sb_all, offset), sb_event

            sb_event, is_by_time = nearest, True

        is_pass = sb_event['type'] == 'Pass'
        if sb_event['player'] == sb_name:
            return 'pair' if is_pass else 'type', sb_event
        if is_by_time:
            return 'actor', sb_event
        if sb_event['event'] in self.whistles:
            return 'whistle', sb_event

        return 'actor' if is_pass else 'other player, other type', sb_event

    def _period_fixes(self, passes: pd.DataFrame, sb_events: pd.DataFrame, sb_all: pd.DataFrame, sb_names: pd.Series,
                      offset: float) -> list[dict]:
        """The fixes of the unpaired passes of one period, aligned between every two neighbouring anchors."""
        anchors = self._anchors(passes, sb_events, offset)
        used = {sb_id for _, _, sb_id in anchors}
        bounds = [(-np.inf, -np.inf)] + [(t, sb_t) for t, sb_t, _ in anchors] + [(np.inf, np.inf)]
        unpaired = passes[passes['sb_player'].isna()]

        rows = []
        for (t_from, sb_from), (t_to, sb_to) in zip(bounds[:-1], bounds[1:]):
            pff_part = unpaired[(unpaired['t'] > t_from) & (unpaired['t'] < t_to)]
            if not len(pff_part):
                continue

            sb_part = sb_events[(sb_events['s'] > sb_from - self.gap_margin) & (sb_events['s'] < sb_to + self.gap_margin)
                                & ~sb_events['id'].isin(used)]

            pairs = self._align_sequences([(sb_names.get(p.player_id), p.team) for p in pff_part.itertuples()],
                                          [(e.player, e.team, e.type == 'Pass') for e in sb_part.itertuples()])

            for (_, row), k in zip(pff_part.iterrows(), pairs):
                sb_name = sb_names.get(row['player_id'])
                sb_event = sb_part.iloc[k] if k is not None else None
                if sb_event is not None:
                    used.add(sb_event['id'])

                fix, sb_event = self._pass_fix(row, sb_name, sb_event, sb_events, sb_all, used, offset)
                is_found = sb_event is not None
                if is_found:
                    used.add(sb_event['id'])

                rows.append({'fix': fix,
                             'game_id': row['game_id'],
                             'event_id': row['event_id'],
                             'period': row['period'],
                             't': row['t'],
                             'event': row['event'],
                             'player': row['player'],
                             'pass_outcome': row['pass_outcome'],
                             'sb_type': sb_event['type'] if is_found else None,
                             'sb_player': sb_event['player'] if is_found else None,
                             'is_same_player': is_found and sb_event['player'] == sb_name,
                             'sb_event': sb_event['event'] if is_found else None,
                             'gap_s': sb_event['s'] - row['t'] - offset if is_found else None})

        return rows

    def sequence_match(self) -> pd.DataFrame:
        """What StatsBomb has for every unpaired PFF pass, the column fix; data/pff_sb_sequence_match.csv.

        pair: a pass of the same player. type: another event of the same player. actor: a pass of a teammate.
        other player, other type: another event of a teammate.
        carry, whistle, contested: no pass, but such an event nearby. unresolved: nothing nearby.
        """
        data = pd.read_csv(self.names_fixed_path)
        data = data[data['game_id'].isin(pd.read_csv(self.split_path)['game_id'])].copy()

        # StatsBomb counts from 45, 90, 105 minutes
        data['t'] = data['t'] + data['period'].map(self.period_start_seconds).fillna(0)
        data['sb_match_id'] = data['game_id'].map(data.dropna(subset=['sb_match_id']).groupby('game_id')['sb_match_id'].first())
        sb_names = data.dropna(subset=['sb_player']).groupby('player_id')['sb_player'].agg(lambda s: s.mode().iloc[0])

        sb_all = pd.read_feather(self.sb_events_path, columns=['match_id', 'id', 'period', 't', 'event', 'player', 'team'])
        sb_all['s'] = sb_all['t'] / 1000
        sb_all['type'] = np.where(sb_all['event'].isin(self.sb_passes), 'Pass', sb_all['event'])

        rows = []
        for (_, sb_match_id), game in data.groupby(['game_id', 'sb_match_id']):
            sb_match = sb_all[sb_all['match_id'] == int(sb_match_id)]
            offset = game['dt'].median()

            for period, passes in game.sort_values('t').groupby('period'):
                sb_period = sb_match[sb_match['period'] == period]
                is_on_ball = ~sb_period['event'].isin(self.off_ball) & (sb_period['player'] != '')
                sb_events = sb_period[is_on_ball].sort_values('s').reset_index(drop=True)

                rows += self._period_fixes(passes, sb_events, sb_period, sb_names, offset)

        fixes = pd.DataFrame(rows)
        fixes.to_csv(self.sequence_path, index=False)

        print(f'PFF passes {len(data):,}, paired by name and clock {int(data["sb_player"].notna().sum()):,}; '
              f'the rest {len(fixes):,} in {fixes["game_id"].nunique()} games:')
        print(fixes['fix'].value_counts().to_string())
        print('the types:', fixes.loc[fixes['fix'] == 'type', 'sb_event'].value_counts().head(10).to_dict())
        print(self.sequence_path)

        return fixes
