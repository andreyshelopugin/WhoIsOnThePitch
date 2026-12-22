import gc
import os
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import config, sb
from utils.functions import save_feather


class StatsBomb(object):
    """Preprocessing raw event and 360-degree data from StatsBomb."""

    def __init__(self, is_matches_preprocessing=False, is_new_raw_data=True, is_update_indexes=False):

        self.is_matches_preprocessing = is_matches_preprocessing
        self.is_new_raw_data = is_new_raw_data
        self.is_update_indexes = is_update_indexes

        # 'Starting XI', 'Tactical Shift', 'Substitution', 'Player Off', 'Player On' move to another table
        # OwnGoalFor is a team without player
        self.useless_events = {'StartingXI', 'TacticalShift', 'Substitution', 'PlayerOff', 'PlayerOn', 'OwnGoalFor'}

        self.raw_input_events_columns = ['id', 'period', 'timestamp', 'minute', 'second', 'type', 'possession_team', 'team',
                                         'tactics', 'player', 'position', 'location', 'pass',
                                         'under_pressure', 'ball_receipt', 'out',
                                         'dribble', 'duel', 'off_camera', 'shot', 'goalkeeper',
                                         'injury_stoppage', '50_50', 'foul_won', 'clearance', 'ball_recovery',
                                         'foul_committed', 'block', 'bad_behaviour', 'miscontrol', 'duration']

        self.input_events_columns = ['match_id', 'id', 'period', 't', 'minute', 'second', 'event',
                                     'pos_team_id', 'team_id', 'team',
                                     'player_id', 'player', 'position', 'location', 'pass',
                                     'under_pressure', 'ball_receipt', 'out',
                                     'dribble', 'duel', 'off_camera', 'shot', 'goalkeeper',
                                     'injury_stoppage', '50_50', 'foul_won', 'clearance', 'ball_recovery',
                                     'foul_committed', 'block', 'bad_behaviour', 'miscontrol',
                                     'old_id', 'is_home', 'tactics', 'duration']

        self.all_events = {'50/50', 'AdvantageCommonFoul', 'AdvantageFoulWon', 'AdvantageHandballFoul', 'BackpassPickFoul',
                           'BallRecovery', 'Block', 'Carry', 'Clearance', 'CommonFoul', 'ControlRecovery', 'Corner', 'CornerShot', 'DefError',
                           'Dispossessed', 'DiveFoul', 'Dribble', 'DribbleCarry', 'DuelInterceptionPass', 'DuelRecoveryPass', 'FailedRecovery',
                           'FoulWon', 'FreeKick', 'FreeKickShot', 'GoalKeeper', 'GoalKick', 'GoalkeeperBallCollected',
                           'GoalkeeperGoal', 'GoalkeeperPunch', 'GoalkeeperSaved', 'GoalkeeperShotFaced', 'GoalkeeperShotSaved', 'GoalkeeperSmoother',
                           'GoalkeeperSweeper', 'HalfEnd', 'HalfStart', 'HandCarry', 'HandballFoul', 'IncompleteReceipt', 'InjuryClearance',
                           'InjuryStoppage', 'Interception', 'InterceptionPass', 'KickOff', 'Miscontrol',
                           'OffError', 'OffRicochet', 'Offside', 'OwnGoalAgainst',
                           'Pass', 'PenaltyShot', 'Pressure', 'Receipt', 'RecoveryPass', 'RefereeBallDrop', 'Shield', 'Shot', 'SixSecondsFoul',
                           'StayCarry', 'Throw-in', 'ThrowInFailed', 'WalkCarry'}

        self.standards = {'Corner', 'CornerShot',
                          'FreeKick', 'FreeKickShot', 'GoalKick',
                          'KickOff', 'KickOffShot',
                          'PenaltyShot',
                          'Throw-in', 'ThrowInFailed'}

        self.referee_events = {'HalfStart', 'HalfEnd', 'RefereeBallDrop', 'InjuryStoppage'}

        self.open_play_control_actions = {'BallRecovery', 'Carry', 'ControlRecovery', 'Dispossessed', 'Dribble', 'DribbleCarry',
                                          'GoalkeeperBallCollected', 'HandCarry', 'InterceptionPass',
                                          'OffError', 'Pass', 'Receipt', 'RecoveryPass', 'Shot', 'StayCarry', 'WalkCarry'}

        self.control_actions = self.open_play_control_actions.union(self.standards)

        self.open_play_on_ball_actions = {'Carry', 'Pass', 'StayCarry',
                                          'RecoveryPass', 'Block',
                                          'InterceptionPass', 'Interception', 'Dribble', 'HandCarry', 'Shot',
                                          'GoalKeeper', 'Clearance', 'WalkCarry', 'Receipt',
                                          'Dispossessed', 'FailedRecovery', 'DuelRecoveryPass', 'DuelInterceptionPass', '50/50', 'Miscontrol',
                                          'BallRecovery', 'ControlRecovery', 'DefError',
                                          'DribbleCarry', 'InjuryClearance', 'OwnGoalAgainst', 'OffError', 'OffRicochet',
                                          'GoalkeeperBallCollected', 'GoalkeeperSweeper', 'GoalkeeperPunch', 'GoalkeeperSmoother',
                                          'GoalkeeperShotSaved', 'GoalkeeperSaved'}

        self.pass_events = {'Pass', 'Throw-in', 'DuelRecoveryPass', 'DuelInterceptionPass',
                            'RecoveryPass', 'InterceptionPass', 'Corner', 'GoalKick', 'FreeKick', 'KickOff'}

        self.shot_events = {'Shot', 'CornerShot', 'FreeKickShot', 'KickOffShot', 'PenaltyShot'}

        self.ball_defensive_actions = {'Block', 'Clearance', 'Interception',
                                       'GoalkeeperSweeper', 'GoalkeeperPunch', 'GoalkeeperSmoother',
                                       'GoalkeeperShotSaved', 'GoalkeeperSaved', 'GoalKeeper', 'GoalkeeperSweeper', 'GoalkeeperPunch'}

        self.output_events_columns = ['match_id', 'id', 'team_id', 'is_home',
                                      'player_id', 'recipient_id', 'period', 'minute', 'second', 't', 'ball_x', 'ball_y',
                                      'team', 'player', 'event', 'position', 'body_part',
                                      'is_under_pressure', 'pass_height', 'pass_outcome', 'pass_end_x', 'pass_end_y',
                                      'aerial_lost_player_id', 'tackle_player_id', 'dribble_past_player_id',
                                      'foul_player_id', '50_50_player_id',
                                      'pressure_player_id1', 'pressure_player_id2', 'pressure_player_id3',
                                      '50_50_outcome', 'is_50_50_first_touch', 'tackle_outcome',
                                      'shot_end_location', 'is_one_touch_shot', 'shot_freeze_frame',
                                      'statsbomb_xg', 'shot_outcome', 'shot_technique',
                                      'is_out', 'is_pass_deflected', 'is_pass_miscommunication',
                                      'pass_technique', 'goalkeeper',
                                      'is_no_touch_dribble', 'is_complete_dribble',
                                      'is_aerial_won', 'is_deflection_block', 'is_save_block',
                                      'foul_card', 'old_id', 'is_duel_to_remove', '#home_players', '#away_players']

    @staticmethod
    def _file_paths(directory: str, file_type='.feather') -> list[str]:
        """All files of this type under the directory, subfolders included."""
        file_paths = []
        for root, _, files in os.walk(directory):
            for file in files:
                if file_type in file:
                    file_paths.append(os.path.join(root, file))
        return file_paths

    @staticmethod
    def matches_preprocessing():
        """Matches preprocessing"""
        matches_paths = StatsBomb._file_paths(config.statsbomb['data'] + '/matches', file_type='.json')
        coords_paths = StatsBomb._file_paths(config.statsbomb['data'] + '/three-sixty', file_type='.json')

        matches_list = []
        for matches_path in matches_paths:
            matches = pd.read_json(matches_path)

            if not matches.empty:
                matches = matches.loc[:, ['match_id', 'match_date', 'competition', 'season',
                                          'home_team', 'away_team', 'home_score', 'away_score']]
                matches_list.append(matches)

        matches = pd.concat(matches_list)

        matches = (matches
                   .loc[:, ['match_id', 'match_date', 'competition', 'season', 'home_team', 'away_team', 'home_score', 'away_score']]
                   .reset_index(drop=True))

        json_columns = ['competition', 'season', 'home_team', 'away_team']

        matches = pd.concat([matches.drop(columns=json_columns),
                             pd.json_normalize(matches['competition'], sep='_'),
                             pd.json_normalize(matches['season'], sep='_'),
                             pd.json_normalize(matches['home_team'], sep='_').drop(columns=['home_team_group', 'home_team_gender',
                                                                                            'managers', 'country_id', 'country_name']),
                             pd.json_normalize(matches['away_team'], sep='_').drop(columns=['away_team_group', 'away_team_gender',
                                                                                            'managers', 'country_id', 'country_name'])
                             ], axis=1)

        coords_match_ids = [int(x.replace('.json', '').split('/')[-1]) for x in coords_paths]
        matches['is_with_coords'] = matches['match_id'].isin(coords_match_ids)

        matches = matches.loc[:, ['match_id', 'match_date', 'home_score', 'away_score', 'competition_id', 'country_name',
                                  'competition_name', 'season_id', 'season_name', 'home_team_id', 'home_team_name',
                                  'away_team_id', 'away_team_name', 'is_with_coords']]

        # the order of the matches as a column, index
        matches = matches.reset_index(drop=True).reset_index()
        save_feather(matches, config.statsbomb['matches'])

    @staticmethod
    def _create_indexes():
        """Create custom integer indexes for easier processing and memory optimization.
        The original index is a long string."""

        indexes = {}
        max_id = 0

        matches = pd.read_feather(config.statsbomb['matches'])

        matches = matches.loc[matches['is_with_coords'] == True]

        for match_id in tqdm(matches['match_id'].unique(), desc='create indexes'):
            events = pd.read_json(config.statsbomb['data'] + '/events/' + str(match_id) + '.json')
            # sorted: the same ids on every run, a set has no order
            old_ids = sorted(set(events['id']))
            indexes.update({old_ids[k]: max_id + k for k in range(len(set(old_ids)))})
            max_id = max(indexes.values()) + 1

        joblib.dump(indexes, config.statsbomb['indexes'])

    @staticmethod
    def _coords_normalize(coords: pd.DataFrame) -> pd.DataFrame:
        """Dicts to pandas columns"""

        # create index column
        coords = coords.reset_index()

        # list of players to columns of players
        frames_expanded = pd.DataFrame(coords['freeze_frame'].to_list(), index=coords.index)

        frames_expanded.columns = [i for i in range(frames_expanded.shape[1])]

        players = pd.concat([coords.drop(columns='freeze_frame'), frames_expanded], axis=1)

        players = (pd.melt(players, id_vars=['index'], value_vars=list(range(frames_expanded.shape[1])), value_name='players')
                   .drop(columns='variable'))

        coords = (coords
                  .drop(columns='freeze_frame')
                  .merge(players, how='left', on='index')
                  .sort_values('index'))

        coords = pd.concat([coords.drop(columns='players'),
                            pd.json_normalize(coords['players'], sep='_')], axis=1)

        coords = coords.dropna(subset='location')

        coords['coord_x'] = coords['location'].map(lambda x: x[0]).round(3)
        coords['coord_y'] = coords['location'].map(lambda x: x[1]).round(3)

        coords = (coords
                  .drop_duplicates(['event_uuid', 'teammate', 'actor', 'keeper', 'coord_x', 'coord_y'])
                  .sort_values(['index', 'actor', 'keeper', 'teammate', 'coord_x', 'coord_y'],
                               ascending=[True, False, False, False, False, False])
                  .drop(columns=['index', 'location'])
                  .rename(columns={'teammate': 'is_teammate',
                                   'actor': 'is_actor',
                                   'keeper': 'is_gk'}))

        return coords

    @staticmethod
    def _fix_duplicate_gks(coords: pd.DataFrame) -> pd.DataFrame:
        """Some frames contain duplicate goalkeepers.
        Keep the goalkeeper closest to the goal,
        and set all others to 'is_gk' = False."""

        many_gks = coords.loc[coords['is_gk'] == True].groupby(['is_teammate', 'event_uuid']).size().reset_index()
        many_gks_ids = set(many_gks.loc[many_gks[0] > 1, 'event_uuid'])

        if len(many_gks_ids) > 0:
            for event_uuid in many_gks_ids:
                gks = coords.loc[(coords['event_uuid'] == event_uuid) & (coords['is_gk'] == True)]

                gks['distance1'] = (gks['coord_x'] - sb.x_max) ** 2 + (gks['coord_y'] - sb.y_max / 2) ** 2
                gks['distance2'] = (gks['coord_x'] - sb.x_min) ** 2 + (gks['coord_y'] - sb.y_min / 2) ** 2

                gks['distance'] = gks[['distance1', 'distance2']].min(axis=1)
                index = gks.loc[gks['distance'] == gks['distance'].min(), 'index'].max()

                coords.loc[coords['event_uuid'] == event_uuid, 'is_gk'] = False
                coords.loc[coords['index'] == index, 'is_gk'] = True

        return coords

    def _fix_raw_coords_bugs(self, coords: pd.DataFrame) -> pd.DataFrame:
        """"""
        # reindex: index of row
        coords = coords.reset_index(drop=True).reset_index()

        # nans in coords, looks like it is impossible to handle
        nans_frames = set(coords.loc[coords['is_teammate'].isna() | coords['is_actor'].isna(), 'event_uuid'])
        coords = coords.loc[~coords['event_uuid'].isin(nans_frames)]

        coords = self._fix_duplicate_gks(coords)

        coords = coords.drop(columns='index')

        return coords

    @staticmethod
    def _rename_positions(data: pd.DataFrame) -> pd.DataFrame:
        """Rename columns values for memory economy and more comfortable working"""
        # StatsBomb writes 'Goalkeeper': with 'GoalKeeper' alone every keeper got NaN, and all the == 'GK' rules
        # below never fired
        rename_dict = {'GoalKeeper': 'GK',
                       'Goalkeeper': 'GK',
                       'Left Center Back': 'LCB',
                       'Right Center Back': 'RCB',
                       'Center Back': 'CB',
                       'Left Back': 'LB',
                       'Left Wing Back': 'LWB',
                       'Right Back': 'RB',
                       'Right Wing Back': 'RWB',
                       'Left Center Midfield': 'LCM',
                       'Right Center Midfield': 'RCM',
                       'Center Defensive Midfield': 'CDM',
                       'Right Defensive Midfield': 'RDM',
                       'Left Defensive Midfield': 'LDM',
                       'Center Midfield': 'CM',
                       'Center Attacking Midfield': 'CAM',
                       'Left Attacking Midfield': 'LAM',
                       'Right Midfield': 'RM',
                       'Left Midfield': 'LM',
                       'Right Attacking Midfield': 'RAM',
                       'Left Wing': 'LW',
                       'Right Wing': 'RW',
                       'Left Center Forward': 'LCF',
                       'Center Forward': 'CF',
                       'Right Center Forward': 'RCF'}

        data['position'] = data['position'].map(rename_dict)

        return data

    @staticmethod
    def _rename_events(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        renaming = {'Ball Receipt*': 'Receipt',
                    'Dribbled Past': 'DribbledPast',
                    'Goal Keeper': 'GoalKeeper',
                    'Ball Recovery': 'BallRecovery',
                    'Half End': 'HalfEnd',
                    'Half Start': 'HalfStart',
                    'Injury Stoppage': 'InjuryStoppage',
                    'Starting XI': 'StartingXI',
                    'Tactical Shift': 'TacticalShift',
                    'Foul Committed': 'Foul',
                    'Foul Won': 'FoulWon',
                    'Bad Behaviour': 'BadBehaviour',
                    'Player On': 'PlayerOn',
                    'Player Off': 'PlayerOff',
                    'Referee Ball-Drop': 'RefereeBallDrop',
                    'Own Goal Against': 'OwnGoalAgainst',
                    'Own Goal For': 'OwnGoalFor'}

        events['event'] = events['event'].map(lambda x: renaming[x] if x in renaming else x)

        return events

    def _raw_data_preprocess_one_match(self, match_id: int, home_teams: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
        """For parallel data reading."""

        try:
            events = pd.read_json(config.statsbomb['data'] + '/events/' + str(match_id) + '.json')

            for col in self.raw_input_events_columns:
                if col not in events.columns:
                    events[col] = np.nan

            events = events.loc[:, self.raw_input_events_columns]
            events['match_id'] = match_id
            events['home_team_id'] = home_teams[match_id]

            coords = pd.read_json(config.statsbomb['data'] + '/three-sixty/' + str(match_id) + '.json')

            coords = coords.loc[:, ['event_uuid', 'visible_area', 'freeze_frame']]

            coords = self._coords_normalize(coords)
            coords = self._fix_raw_coords_bugs(coords)

            coords['match_id'] = match_id

            return coords, events

        except Exception as ex:
            print(f"Error in _raw_data_preprocess_one_match: {ex}, match_id: {match_id}")
            traceback.print_exc()
            return None, None

    @staticmethod
    def _time_events_preprocessing(events: pd.DataFrame) -> pd.DataFrame:
        """timestamp-column to integer.
        Milliseconds from the start of the match clock: 1 s = 1000 ms."""
        events['timestamp'] = events['timestamp'].map(lambda x: x.time()).astype(str).map(lambda s: s if '.' in s else s + '.000')

        events['timestamp'] = pd.to_datetime(events['timestamp'], format='%H:%M:%S.%f')

        events['timestamp'] = ((1000 * 60) * events['minute']
                               + 1000 * events['second']
                               + (events['timestamp'].dt.microsecond / 1000).round()).to_numpy('int')

        events = events.rename(columns={'timestamp': 't'})

        return events

    def raw_data_json_to_feather(self):
        """"""

        matches = pd.read_feather(config.statsbomb['matches'],
                                  columns=['match_id', 'competition_id', 'is_with_coords', 'home_team_id'])

        home_teams = dict(zip(matches['match_id'], matches['home_team_id']))

        matches = matches.loc[matches['is_with_coords'] == True]

        # one process is enough for 64 games
        events_list, coords_list = [], []
        for match_id in tqdm(matches['match_id'].unique(), desc='Processing matches'):
            coords, events = self._raw_data_preprocess_one_match(match_id, home_teams)
            coords_list.append(coords)
            events_list.append(events)

        events = pd.concat(events_list)
        coords = pd.concat(coords_list)

        del events_list, coords_list

        # reindex, leave old ids for debugging
        indexes = joblib.load(config.statsbomb['indexes'])

        events = events.rename(columns={'id': 'old_id'})
        events['id'] = events['old_id'].map(indexes).to_numpy('int')

        events['type'] = events['type'].map(lambda x: x['name'])
        events['team_id'] = events['team'].map(lambda x: x['id'])
        events['team'] = events['team'].map(lambda x: x['name'])
        events['position'] = events['position'].map(lambda x: x['name'] if isinstance(x, dict) else np.nan)
        events['possession_team'] = events['possession_team'].map(lambda x: x['id'])

        # player_id, player_name
        events['player_id'] = events['player'].map(lambda x: x.get('id', 0) if isinstance(x, dict) else 0)
        events['player'] = events['player'].map(lambda x: x.get('name', '') if isinstance(x, dict) else '')
        events['player_id'] = events['player_id'].fillna(0).to_numpy('int')

        events['is_home'] = (events['home_team_id'] == events['team_id'])

        events = events.rename(columns={'type': 'event',
                                        'possession_team': 'pos_team_id'})

        events = self._rename_positions(events)
        events = self._time_events_preprocessing(events)
        events = self._rename_events(events)

        events = events.loc[:, self.input_events_columns].reset_index(drop=True).reset_index()
        assert events.shape[0] == events['id'].nunique(), 'Duplicate ids in events'
        save_feather(events, config.statsbomb['all_events'])
        print("raw events saved")

        coords = coords.rename(columns={'event_uuid': 'old_id'})
        coords['id'] = coords['old_id'].map(indexes).to_numpy('int')

        coords = coords.reset_index(drop=True).reset_index()
        assert coords.shape[0] == coords['index'].nunique(), 'Duplicate ids in coords'
        save_feather(coords, config.statsbomb['all_coords'])
        print("raw coords saved")

    @staticmethod
    def _sb_x_to_normal_x(x: float) -> float:
        """"""
        return round((sb.field_length / sb.x_max) * x, 2)

    @staticmethod
    def _sb_y_to_normal_y(y: float) -> float:
        """"""
        return round((sb.field_width / sb.y_max) * y, 2)

    def _lineups_table_from_events(self, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Save lineups from events into a separate table.

        EDA revealed some inconsistencies where a player appears in the events,
        even though he has already been substituted according to the lineups.

        Note that a 'Substitution' event refers to a player being substituted off.

        As a result, the 'shifts' table contains continuous time periods
        during which a player was on the field.

        Call for one match only.
        """
        # for card information
        events = self._fouls_parse(events)

        is_tactics = events['tactics'].notna()
        events.loc[is_tactics, 'formation'] = events.loc[is_tactics, 'tactics'].map(lambda x: x['formation'])
        events.loc[is_tactics, 'lineup'] = events.loc[is_tactics, 'tactics'].map(lambda x: x['lineup'])

        events['max_match_period'] = events['period'].max()
        events['max_match_t'] = events['t'].max()

        # 'Starting XI', 'Tactical Shift' events
        # tactical shift also contains information about substitutions on
        lineups = (events
                   .loc[events['formation'].notna(), ['match_id', 'is_home', 'formation', 'lineup', 'period', 't', 'max_match_period', 'max_match_t']]
                   .reset_index(drop=True))

        # one column per lineup slot (0..10), a player dict in each: new pandas refuses json_normalize of lists
        lineup_players = pd.DataFrame(lineups['lineup'].map(lambda x: list(x) if x is not None else []).tolist())

        lineups = pd.concat([lineups.drop(columns='lineup'),
                             lineup_players], axis=1)

        lineups = (pd.melt(lineups,
                           id_vars=['match_id', 'is_home', 'formation', 'period', 't', 'max_match_period', 'max_match_t'],
                           value_vars=list(range(11)),
                           value_name='players')
                   .drop(columns='variable')
                   .reset_index(drop=True))

        lineups = pd.concat([lineups.drop(columns='players'),
                             pd.json_normalize(lineups['players'], sep='_')], axis=1)

        # there are duplicates in raw data
        lineups = (lineups
                   .drop(columns='position_id')
                   .sort_values(['period', 't', 'is_home'])
                   .drop_duplicates(['period', 't', 'is_home', 'player_id'])
                   .rename(columns={'player_name': 'player',
                                    'position_name': 'position',
                                    'jersey_number': 'jersey'}))

        # need to check for bugs with time
        # small test
        number_players = lineups.groupby(['period', 't', 'is_home'])['player_id'].transform('count')
        assert (number_players > 11).sum() == 0, 'A lot of players in lineups table'

        # save player positions (that could change) into a separate table
        lineup_positions = lineups.loc[:, ['match_id', 'period', 't', 'is_home', 'formation', 'player_id', 'position']].reset_index()

        lineup_positions = self._rename_positions(lineup_positions)

        lineup_positions['formation'] = lineup_positions['formation'].to_numpy('int')

        # when players come to the field
        lineups = (lineups
                   .drop(columns=['position', 'formation'])
                   .drop_duplicates('player_id'))

        # information about players and game
        player_game_info = lineups.loc[:, ['match_id', 'is_home', 'player_id', 'player', 'jersey', 'max_match_period', 'max_match_t']]

        player_game_starts = lineups.loc[:, ['player_id', 'period', 't']]

        # fix raw data bugs, for instance the player is in events but not in shifts
        # temporary fix: ids of events when player actually was not on the field
        wrong_raw_id = '5ca1251c-07f6-4c55-b257-5f7fb9c163b2'

        players_events_starts = (events
                                 .loc[events['old_id'] != wrong_raw_id, ['player_id', 'period', 't']]
                                 .sort_values(['player_id', 'period', 't'])
                                 .drop_duplicates('player_id')
                                 .rename(columns={'period': 'event_period', 't': 'event_t'}))

        player_game_starts = player_game_starts.merge(players_events_starts, how='left', on='player_id', validate='1:1')

        player_game_starts['period'] = np.where(player_game_starts['event_period'] < player_game_starts['period'],
                                                player_game_starts['event_period'],
                                                player_game_starts['period'])

        player_game_starts['t'] = np.where(player_game_starts['event_t'] < player_game_starts['t'],
                                           player_game_starts['event_t'],
                                           player_game_starts['t'])

        player_game_starts = player_game_starts.loc[:, ['player_id', 'period', 't']]

        # "PlayerOn" is also the start of a shift
        player_ons = events.loc[events['event'] == 'PlayerOn', ['player_id', 'period', 't']]

        player_starts = pd.concat([player_game_starts, player_ons])

        player_offs = (events
                       .loc[events['event'] == 'PlayerOff', ['player_id', 'period', 't']]
                       .rename(columns={'period': 'off_period', 't': 'off_t'}))

        # subs or red cards
        left_field_players = (events
                              .loc[(events['event'] == 'Substitution') | (events['foul_card'] == 'Red'), ['player_id', 'period', 't']]
                              .rename(columns={'period': 'end_period', 't': 'end_t'}))

        # firstly solve situations when the player had more than one player off/on situations
        shifts = player_starts.merge(player_offs, how='left', on='player_id')

        # merging results in duplicates.
        # keep only valid entries where shift start is before shift end,
        # and extract continuous shifts.
        # at the end merge when the player left the field as it unique
        shifts = (shifts
                  .loc[(shifts['t'] < shifts['off_t']) | shifts['off_t'].isna()]
                  .sort_values(['player_id', 'period', 't', 'off_period', 'off_t'])
                  .drop_duplicates(['player_id', 'period', 't'])
                  .merge(left_field_players, how='left', on='player_id', validate='m:1')
                  .merge(player_game_info, how='left', on='player_id', validate='m:1'))

        masks = [shifts['off_period'].notna(), shifts['end_period'].notna()]

        shifts['end_period'] = np.select(masks, [shifts['off_period'], shifts['end_period']], default=shifts['max_match_period'])
        shifts['end_t'] = np.select(masks, [shifts['off_t'], shifts['end_t']], default=shifts['max_match_t'])

        shifts = (shifts
                  .loc[:, ['match_id', 'is_home', 'jersey', 'player_id', 'player',
                           'period', 't', 'end_period', 'end_t']]
                  .rename(columns={'period': 'start_period', 't': 'start_t'}))

        to_int = ['start_period', 'start_t', 'end_period', 'end_t']

        shifts[to_int] = shifts[to_int].to_numpy('int')

        shifts = shifts.sort_values(['match_id', 'is_home', 'player_id', 'start_period', 'start_t', 'end_t']).reset_index(drop=True)

        # tests
        assert (shifts['start_period'] > shifts['end_period']).sum() == 0, "Bug in shifts"
        assert (shifts['start_t'] > shifts['end_t']).sum() == 0, "Bug in shifts"

        return lineup_positions, shifts

    def _one_touches(self, events: pd.DataFrame) -> pd.DataFrame:
        """Drop events that have the same time as the following and the same player.
        Call after coordinates fixes.

        Need to check is_one_touch_shot"""

        # if the time difference is small — it seems like a single touch
        is_to_one_touch_action = (events['event'].isin({'Receipt', 'BallRecovery', 'FailedRecovery', 'ControlRecovery', 'Interception'})
                                  & (events['event'].shift(-1).isin(self.open_play_control_actions)
                                     | (events['event'].shift(-1) == 'Miscontrol'))
                                  & (events['t'].shift(-1) - events['t'] < 500)
                                  & (events['player_id'] == events['player_id'].shift(-1)))

        events = events.loc[~is_to_one_touch_action]

        # bug in raw data when a player receives the ball and plays it with their head afterward
        # in theory, this could lead to issues when recovering players, since we later drop frames with unique timestamps
        # however, neighboring frames are almost identical, as the time difference is small and actor is the same
        is_to_head = ((events['event'] == 'Receipt')
                      & events['event'].shift(-1).isin({'Pass', 'DuelRecoveryPass', 'DuelInterceptionPass', 'RecoveryPass', 'InterceptionPass',
                                                        'Shot'})
                      & (events['body_part'].shift(-1) == 'Head')
                      & (events['player_id'] == events['player_id'].shift(-1)))

        events = events.loc[~is_to_head]

        # short carry to pass/shot/dribble, seems like a one touch
        is_to_one_touch_action = (events['event'].isin({'Carry', 'DribbleCarry', 'StayCarry', 'WalkCarry'})
                                  & events['event'].shift(-1).isin({'Pass', 'Shot', 'Dribble', 'Miscontrol', 'Dispossessed'})
                                  & (events['t'].shift(-1) - events['t'] < 500)  # 0.5 s
                                  & (events['player_id'] != events['player_id'].shift())
                                  & (events['player_id'] == events['player_id'].shift(-1)))

        events = events.loc[~is_to_one_touch_action]

        return events

    @staticmethod
    def _fix_incomplete_recipient_time(events: pd.DataFrame) -> pd.DataFrame:
        """
            Fix raw data bug: the time of IncompleteReceipt is a time of out (interception of line).
            t1 = t0 + (t1 - t0) * (d_rec / d_out)
        """

        is_incomplete_to_out = ((events['event'] == 'IncompleteReceipt')
                                & (events['pass_outcome'].shift() == 'Out')
                                & events['pass_end_x'].shift().notna())

        receipt_pass_distance = np.sqrt((events['ball_x'] - events['ball_x'].shift()) ** 2
                                        + (events['ball_y'] - events['ball_y'].shift()) ** 2)

        out_pass_distance = np.sqrt((events['pass_end_x'].shift() - events['ball_x'].shift()) ** 2
                                    + (events['pass_end_y'].shift() - events['ball_y'].shift()) ** 2)

        events['t'] = np.where(is_incomplete_to_out,
                               events['t'].shift() + (events['t'] - events['t'].shift()) * (receipt_pass_distance / out_pass_distance),
                               events['t'])

        events['t'] = events['t'].round().to_numpy('int')

        events['minute'] = (events['t'] // (1000 * 60)).to_numpy('int')
        events['second'] = ((events['t'] % (1000 * 60)) // 1000).to_numpy('int')

        return events

    @staticmethod
    def _fouls_parse(events: pd.DataFrame) -> pd.DataFrame:
        """
            Possible foul types:
                1) None
                2) Handball
                3) Dive
                4) Dangerous Play
                5) Foul Out
                6) Backpass Pick
                7) 6 Seconds

        Drop penalty foul parameters as it could be recovered.
        """
        foul_committed = events.loc[events['foul_committed'].notna(), ['id', 'foul_committed']]

        foul_committed['foul_committed'] = foul_committed['foul_committed'].map(
            lambda x: {
                'advantage': x['advantage'] if 'advantage' in x else None,
                'card': x['card']['name'] if ('card' in x) and (x['card'] is not None) else None,
                'type': x['type']['name'] if ('type' in x and x['type'] is not None) else None,
            })

        foul_committed['is_foul_advantage'] = foul_committed['foul_committed'].map(lambda x: x['advantage']).fillna(False)
        foul_committed['foul_card'] = foul_committed['foul_committed'].map(lambda x: x['card'])
        foul_committed['foul_type'] = foul_committed['foul_committed'].map(lambda x: x['type'])

        foul_committed['foul_card'] = np.select([foul_committed['foul_card'] == 'Yellow Card',
                                                 foul_committed['foul_card'].isin({'Second Yellow', 'Red Card'})],
                                                ['Yellow', 'Red'],
                                                default=foul_committed['foul_card'])

        is_advantage = (foul_committed['is_foul_advantage'] == True)
        is_not_advantage = (foul_committed['is_foul_advantage'] == False)

        masks = [is_advantage & (foul_committed['foul_type'] == 'Handball'),
                 is_not_advantage & (foul_committed['foul_type'] == 'Handball'),
                 is_advantage & (foul_committed['foul_type'] == 'Dangerous Play'),
                 is_not_advantage & (foul_committed['foul_type'] == 'Dangerous Play'),
                 foul_committed['foul_type'] == 'Dive',
                 foul_committed['foul_type'] == 'Foul Out',
                 foul_committed['foul_type'] == 'Backpass Pick',
                 foul_committed['foul_type'] == '6 Seconds']

        values = ['AdvantageHandballFoul',
                  'HandballFoul',
                  'AdvantageDangerousPlayFoul',
                  'DangerousPlayFoul',
                  'DiveFoul',
                  'ThrowInFailed',
                  'BackpassPickFoul',
                  'SixSecondsFoul']

        foul_committed['foul_event'] = np.select(masks, values, default='CommonFoul')

        foul_committed['foul_event'] = np.where(is_advantage & (foul_committed['foul_event'] == 'CommonFoul'),
                                                'AdvantageCommonFoul', foul_committed['foul_event'])

        events = events.merge(foul_committed.drop(columns=['foul_committed', 'foul_type']), how='left', on='id', validate='1:1')

        events['event'] = np.where(events['foul_event'].notna(), events['foul_event'], events['event'])

        # some fouls are without parameters
        events['event'] = np.where(events['event'] == 'Foul', 'CommonFoul', events['event'])

        # bad behaviour card
        events['bad_behaviour'] = events['bad_behaviour'].map(lambda x: x['card']['name'] if isinstance(x, dict) and 'card' in x else None)

        events['foul_card'] = np.select([events['bad_behaviour'] == 'Yellow Card', events['bad_behaviour'].isin({'Second Yellow', 'Red Card'})],
                                        ['Yellow', 'Red'],
                                        default=events['foul_card'])

        foul_won = events.loc[events['foul_won'].notna(), ['id', 'foul_won']]

        foul_won['foul_won'] = foul_won['foul_won'].map(
            lambda x: {
                'advantage': x['advantage'] if 'advantage' in x else None,
            })

        foul_won['is_foul_won_advantage'] = foul_won['foul_won'].map(lambda x: x['advantage'])

        events = events.merge(foul_won.drop(columns='foul_won'), how='left', on='id', validate='1:1')

        events['event'] = np.where(events['is_foul_won_advantage'] == True, 'AdvantageFoulWon', events['event'])

        # bugs in raw data
        is_throw_in_foul = ((events['event'] == 'Throw-in')
                            & (events['event'].shift(-1) == 'ThrowInFailed')
                            & (events['player_id'].shift(-1) == events['player_id']))

        events['event'] = np.where(is_throw_in_foul, 'ThrowInFailed', events['event'])

        is_foul_to_remove = ((events['event'] == 'ThrowInFailed')
                             & (events['event'].shift() == 'ThrowInFailed')
                             & (events['player_id'].shift() == events['player_id']))

        events = (events
                  .loc[~is_foul_to_remove]
                  .drop(columns=['foul_committed', 'is_foul_advantage', 'foul_won', 'is_foul_won_advantage', 'bad_behaviour', 'foul_event']))

        return events

    @staticmethod
    def _dribble_parse(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        dribbles = events.loc[events['dribble'].notna(), ['id', 'dribble']]

        dribbles['is_no_touch_dribble'] = dribbles['dribble'].map(lambda x: x['no_touch'])
        dribbles['is_complete_dribble'] = dribbles['dribble'].map(lambda x: x['outcome'])

        dribbles['is_complete_dribble'] = (dribbles['is_complete_dribble'] == 'Complete')

        events = (events
                  .drop(columns='dribble')
                  .merge(dribbles.drop(columns='dribble'), how='left', on='id', validate='1:1'))

        return events

    def _ball_recovery_parse(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""

        # a player appears to pass to himself — likely data error, but worth checking.
        is_pass_to_themself = (events['event'].shift().isin(self.pass_events)
                               & (events['event'] == 'BallRecovery')
                               & (events['player_id'] == events['player_id'].shift()))

        if is_pass_to_themself.sum() > 0:
            print("warning: invalid ball recoveries removed, count:", is_pass_to_themself.sum())
            events = events.loc[~is_pass_to_themself]

        recoveries = events.loc[events['ball_recovery'].notna(), ['id', 'ball_recovery']]

        recoveries['is_recovery_failure'] = recoveries['ball_recovery'].map(lambda x: x['recovery_failure']).fillna(False)

        events = (events
                  .drop(columns='ball_recovery')
                  .merge(recoveries.loc[:, ['id', 'is_recovery_failure']], how='left', on='id', validate='1:1'))

        return events

    @staticmethod
    def _block_parse(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        block = events.loc[events['block'].notna(), ['id', 'block']]

        block['block'] = block['block'].map(lambda x:
                                            {
                                                'is_deflection': x['deflection'] if 'deflection' in x else None,
                                                'is_save_block': x['save_block'] if 'save_block' in x else None
                                            })

        block['is_deflection_block'] = block['block'].map(lambda x: x['is_deflection']).fillna(False)
        block['is_save_block'] = block['block'].map(lambda x: x['is_save_block']).fillna(False)

        events = (events
                  .drop(columns='block')
                  .merge(block.loc[:, ['id', 'is_deflection_block', 'is_save_block']], how='left', on='id', validate='1:1'))

        return events

    @staticmethod
    def _miscontrol_parse(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        miscontrol = events.loc[events['miscontrol'].notna(), ['id', 'miscontrol']]

        miscontrol['miscontrol'] = miscontrol['miscontrol'].map(lambda x: {'is_aerial_won': x['aerial_won'] if 'aerial_won' in x else None})

        miscontrol['is_miscontrol_aerial_won'] = miscontrol['miscontrol'].map(lambda x: x['is_aerial_won'])

        events = (events
                  .drop(columns='miscontrol')
                  .merge(miscontrol.loc[:, ['id', 'is_miscontrol_aerial_won']], how='left', on='id', validate='1:1'))

        return events

    def _ball_recovery_types(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""

        control_actions = events.loc[events['event'].isin(self.open_play_control_actions)
                                     | (events['event'] == 'BallRecovery')]

        # kinda miscontrol
        is_failed_recovery = ((control_actions['event'] == 'BallRecovery')
                              & (control_actions['is_recovery_failure'] == True))

        # kinda receipt
        is_control_recovery = ((control_actions['event'] == 'BallRecovery')
                               & (control_actions['player_id'].shift(-1) == control_actions['player_id'])
                               & (control_actions['period'].shift(-1) == control_actions['period']))

        # ball recovery actually is very similar with recipient event
        control_actions['recovery_event'] = np.select([is_failed_recovery, is_control_recovery],
                                                      ['FailedRecovery', 'ControlRecovery'],
                                                      default=control_actions['event'])

        events = events.merge(control_actions.loc[:, ['id', 'recovery_event']], how='left', on='id', validate='1:1')

        events['event'] = np.where(events['recovery_event'].notna(), events['recovery_event'], events['event'])

        events = events.drop(columns=['is_recovery_failure', 'recovery_event'])

        return events

    def _shots_parse(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""
        shots = pd.json_normalize(events['shot'], sep='_')

        # 'key_pass_id', 'one_on_one', 'body_part_id', 'outcome_id', 'technique_id', 'type_id',
        shots_columns = ['aerial_won', 'end_location', 'first_time', 'freeze_frame', 'statsbomb_xg', 'body_part_name', 'outcome_name',
                         'technique_name', 'type_name']

        for column in shots_columns:
            if column not in shots.columns:
                shots[column] = np.nan

        shots = (shots
                 .loc[:, shots_columns]
                 .rename(columns={'aerial_won': 'is_shot_aerial_won', 'end_location': 'shot_end_location', 'first_time': 'is_one_touch_shot',
                                  'body_part_name': 'shot_body_part', 'outcome_name': 'shot_outcome', 'technique_name': 'shot_technique',
                                  'type_name': 'shot_type', 'freeze_frame': 'shot_freeze_frame'}))

        events = pd.concat([events.drop(columns='shot'), shots], axis=1)

        events['is_one_touch_shot'] = (events['is_one_touch_shot'] == True)

        shot_frames = events.loc[events['shot_freeze_frame'].notna(), ['id', 'is_home', 'shot_freeze_frame']]

        shot_frames['shot_freeze_frame'] = shot_frames['shot_freeze_frame'].map(lambda frames: [
            {'player_id': p['player']['id'],
             'player': p['player']['name'],
             'x': np.clip(p['location'][0], 0.01, sb.x_max - 0.01),
             'y': np.clip(p['location'][1], 0.01, sb.y_max - 0.01),
             'is_teammate': p['teammate'],
             'is_gk': p['position']['name'] in ('GoalKeeper', 'Goalkeeper')
             }
            for p in frames
        ])

        # to absolute
        shot_frames['shot_freeze_frame'] = (shot_frames
                                            .loc[:, ['is_home', 'shot_freeze_frame']]
                                            .apply(lambda df: [{'player_id': p['player_id'],
                                                                'player': p['player'],
                                                                'x': self._sb_x_to_normal_x(p['x'] if df.iloc[0] == True else sb.x_max - p['x']),
                                                                'y': self._sb_y_to_normal_y(p['y'] if df.iloc[0] == True else sb.y_max - p['y']),
                                                                'is_teammate': p['is_teammate'],
                                                                'is_gk': p['is_gk']}
                                                               for p in df.iloc[1]], axis=1))

        events = (events
                  .drop(columns='shot_freeze_frame')
                  .merge(shot_frames.drop(columns='is_home'), how='left', on='id'))

        # shot_end_location
        # if blocked than only two coordinates

        return events

    @staticmethod
    def _shot_type(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        masks = [events['shot_type'] == 'Penalty',
                 events['shot_type'] == 'Free Kick',
                 events['shot_type'] == 'Corner',
                 events['shot_type'] == 'Kick Off']

        values = ['PenaltyShot',
                  'FreeKickShot',
                  'CornerShot',
                  'KickOffShot']

        events['event'] = np.select(masks, values, default=events['event'])

        events = events.drop(columns='shot_type')

        return events

    def _passes_parse(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""
        passes = pd.json_normalize(events['pass'], sep='_')

        passes_columns = ['aerial_won', 'deflected', 'end_location', 'miscommunication',
                          'body_part_name', 'height_name', 'recipient_id', 'type_name', 'outcome_name', 'technique_name']

        for column in passes_columns:
            if column not in passes.columns:
                passes[column] = np.nan

        passes = passes.loc[:, passes_columns]

        # not always the same as coords of pass receiver
        is_end_location = passes['end_location'].notna()
        passes.loc[is_end_location, 'pass_end_x'] = passes.loc[is_end_location, 'end_location'].map(lambda x: x[0])
        passes.loc[is_end_location, 'pass_end_y'] = passes.loc[is_end_location, 'end_location'].map(lambda x: x[1])

        # to absolute
        passes['pass_end_x'] = np.where(events['is_home'] == True, passes['pass_end_x'], sb.x_max - passes['pass_end_x'])
        passes['pass_end_y'] = np.where(events['is_home'] == True, passes['pass_end_y'], sb.y_max - passes['pass_end_y'])

        passes['pass_end_x'] = passes['pass_end_x'].map(lambda x: self._sb_x_to_normal_x(x) if x is not None else x)
        passes['pass_end_y'] = passes['pass_end_y'].map(lambda y: self._sb_y_to_normal_y(y) if y is not None else y)

        events = pd.concat([events.drop(columns='pass').reset_index(drop=True),
                            passes.reset_index(drop=True)], axis=1)

        events = events.rename(columns={'aerial_won': 'is_pass_aerial_won',
                                        'deflected': 'is_pass_deflected',
                                        'miscommunication': 'is_pass_miscommunication',
                                        'body_part_name': 'pass_body_part',
                                        'type_name': 'pass_type',
                                        'outcome_name': 'pass_outcome',
                                        'technique_name': 'pass_technique',
                                        'height_name': 'pass_height',
                                        })

        # strange bug
        events['pass_body_part'] = np.where(events['pass_body_part'].isna() & (events['is_pass_aerial_won'] == True),
                                            'Head',
                                            events['pass_body_part'])

        for column in ['is_pass_deflected', 'is_pass_miscommunication']:
            events[column] = (events[column] == 1) | (events[column] == True)

        # categorical features
        masks = [events['pass_height'] == 'Ground Pass',
                 events['pass_height'] == 'Low Pass',
                 events['pass_height'] == 'High Pass']

        values = [1, 2, 3]

        events['pass_height'] = np.select(masks, values, default=0)

        return events

    @staticmethod
    def _pass_types(events: pd.DataFrame) -> pd.DataFrame:
        """
        DuelRecoveryPass and RecoveryPass are distinguished as uncontrolled and controlled, respectively.
        If a DuelRecoveryPass has no recipient, interpret it as a Clearance (this may be tricky).

        Think about 50/50.

        """

        is_aerial = (events['is_aerial_won'] == True)

        # Injury Clearance is the pass to out after injury
        # also, combination of no recipient, pass to out, and injury stoppage has the same meaning

        masks = [(events['pass_outcome'] == 'Injury Clearance'),
                 (events['pass_type'] == 'Kick Off'),
                 (events['pass_type'] == 'Interception') & is_aerial & events['recipient_id'].isna(),
                 (events['pass_type'] == 'Interception') & is_aerial & events['recipient_id'].notna(),
                 (events['pass_type'] == 'Interception') & (~is_aerial),
                 (events['pass_type'] == 'Recovery') & is_aerial & events['recipient_id'].isna(),
                 (events['pass_type'] == 'Recovery') & is_aerial & events['recipient_id'].notna(),
                 (events['pass_type'] == 'Recovery') & (~is_aerial),
                 (events['pass_type'] == 'Goal Kick'),
                 (events['pass_type'] == 'Free Kick'),
                 (events['pass_type'] == 'Throw-in'),
                 (events['pass_type'] == 'Corner')]

        values = ['InjuryClearance',
                  'KickOff',
                  'Clearance',
                  'DuelInterceptionPass',
                  'InterceptionPass',
                  'Clearance',
                  'DuelRecoveryPass',
                  'RecoveryPass',
                  'GoalKick',
                  'FreeKick',
                  'Throw-in',
                  'Corner']

        events['event'] = np.select(masks, values, default=events['event'])

        return events

    @staticmethod
    def _gk_parse(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        goalkeepers = events.loc[events['goalkeeper'].notna(), ['id', 'goalkeeper']]

        goalkeepers['goalkeeper'] = goalkeepers['goalkeeper'].map(
            lambda x:
            {
                'body_part': x['body_part']['name'] if ('body_part' in x) and (x['body_part'] is not None) else None,
                'end_location': x['end_location'] if 'end_location' in x else None,
                'type': None if x['type'] is None else x['type']['name'],
                'outcome': x['outcome']['name'] if ('outcome' in x) & (x['outcome'] is not None) else None,
                'position': x['position']['name'] if ('position' in x) & (x['position'] is not None) else None,
                'punched_out': x['punched_out'] if 'punched_out' in x else None,
                'shot_saved_off_target': x['shot_saved_off_target'] if 'shot_saved_off_target' in x else None,
                'shot_saved_to_post': x['shot_saved_to_post'] if 'shot_saved_to_post' in x else None,
                'success_in_play': x['success_in_play'] if 'success_in_play' in x else None,
                'technique': x['technique']['name'] if ('technique' in x) & (x['technique'] is not None) else None,
                'success_out': x['success_out'] if 'success_out' in x else None,
                'lost_in_play': x['lost_in_play'] if 'lost_in_play' in x else None,
                'penalty_saved_to_post': x['penalty_saved_to_post'] if 'penalty_saved_to_post' in x else None,
            }
        )

        goalkeepers['gk_body_part'] = goalkeepers['goalkeeper'].map(lambda x: x['body_part'])

        events = (events
                  .drop(columns='goalkeeper')
                  .merge(goalkeepers, how='left', on='id', validate='1:1'))

        return events

    @staticmethod
    def _clearance_parse(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        clearance = events.loc[events['clearance'].notna(), ['id', 'clearance']]

        clearance['clearance'] = clearance['clearance'].map(lambda x:
                                                            {
                                                                'is_aerial_won': x['aerial_won'] if 'aerial_won' in x else None,
                                                                'body_part': x['body_part']['name'] if 'body_part' in x else None
                                                            })

        clearance['is_clearance_aerial_won'] = clearance['clearance'].map(lambda x: x['is_aerial_won'])
        clearance['clearance_body_part'] = clearance['clearance'].map(lambda x: x['body_part'])

        events = (events
                  .drop(columns='clearance')
                  .merge(clearance.loc[:, ['id', 'is_clearance_aerial_won', 'clearance_body_part']], how='left', on='id', validate='1:1'))

        return events

    @staticmethod
    def _50_50_parse(events: pd.DataFrame) -> pd.DataFrame:
        """According to documentation:
            Won - The player wins the 50/50 contest and regain possession
            Lost - The player loses the 50/50 contest
            Success To Team - The player wins the 50/50 contest and knocks the ball for their team’s possession
            Success To Opposition - The player wins the 50/50 contest but knocks the ball for their opponent’s possession
        """

        fifty = events.loc[events['event'] == '50/50']

        fifty['50_50_outcome'] = fifty['50_50'].map(lambda x: x['outcome']['name'])

        # maybe need to extend
        masks = [fifty['50_50_outcome'] == 'Won',
                 fifty['50_50_outcome'] == 'Lost',
                 fifty['50_50_outcome'] == 'Success To Team',
                 fifty['50_50_outcome'] == 'Success To Opposition']

        values = ['Won',
                  'Lost',
                  'ToTeammate',
                  'ToOpponent']

        fifty['50_50_outcome'] = np.select(masks, values, default='NoName')

        assert (fifty['50_50_outcome'] == 'NoName').sum() == 0, "there are 50/50 duels without outcome"

        fifty['is_50_50_first_touch'] = fifty['50_50_outcome'].isin({'Won', 'ToTeammate', 'ToOpponent'})

        events = (events
                  .drop(columns='50_50')
                  .merge(fifty.loc[:, ['id', '50_50_outcome', 'is_50_50_first_touch']], how='left', on='id', validate='1:1'))

        return events

    @staticmethod
    def _duels_parse(events: pd.DataFrame) -> pd.DataFrame:
        """Tackle outcomes:
            Won - A tackle that ended up in possession of the tackler
            Lost In Play - A tackle that knocked the ball to an opponent
            Lost Out - A tackle that knocked the ball out of bounds in favor of opposition
            Success - N/A
            Success In Play - A tackle that knocked the ball to a teammate
            Success Out - A tackle that knocked the ball out of bounds in favor of tackler’s team
        """
        is_duel = events['duel'].notna()
        events.loc[is_duel, 'duel_type'] = events.loc[is_duel, 'duel'].map(lambda x: x['type']['name'])

        masks = [(events['duel_type'] == 'Aerial Lost'), (events['duel_type'] == 'Tackle')]

        values = ['AerialLost', 'Tackle']

        events['event'] = np.select(masks, values, default=events['event'])

        tackles = events.loc[events['event'] == 'Tackle']

        tackles['tackle_outcome'] = tackles['duel'].map(lambda x: x['outcome']['name'])

        tackle_outcomes = dict(zip(tackles['id'], tackles['tackle_outcome']))

        events['tackle_outcome'] = events['id'].map(tackle_outcomes)

        events = events.drop(columns=['duel', 'duel_type'])

        return events

    @staticmethod
    def _50_50_opponents(events: pd.DataFrame) -> pd.DataFrame:
        """"""

        # sometimes we have pair IncompleteReceipt and 50/50 without touch
        fifty_wins = events.loc[((events['event'] == '50/50') & (events['is_50_50_first_touch'] == True))
                                | (events['event'] == 'IncompleteReceipt'), ['id', 'period', 't', 'is_home']]

        fifty_losses = (events
                        .loc[(events['event'] == '50/50') & (events['is_50_50_first_touch'] == False), ['id', 'period', 't', 'is_home', 'player_id']]
                        .rename(columns={'id': 'opp_id', 'player_id': '50_50_lost_player_id'}))

        fifty_losses['is_home'] = (fifty_losses['is_home'] == False)

        fifty_wins = fifty_wins.merge(fifty_losses, how='inner', on=['period', 't', 'is_home'], validate='1:1')

        # drop as the same timestamp, so we don't loss 360-frames
        events['is_duel_to_remove'] = (events['is_duel_to_remove'] == True) | events['id'].isin(set(fifty_wins['opp_id']))

        fifty_lost_players = dict(zip(fifty_wins['id'], fifty_wins['50_50_lost_player_id']))
        events['50_50_player_id'] = events['id'].map(fifty_lost_players)

        # several 50/50 are left without a pair

        return events

    @staticmethod
    def _aerials_opponents(events: pd.DataFrame) -> pd.DataFrame:
        """"""

        aerial_wins = events.loc[events['is_aerial_won'] == True, ['id', 'period', 't', 'is_home']]

        aerial_losses = (events
                         .loc[events['event'] == 'AerialLost', ['id', 'period', 't', 'is_home', 'player_id']]
                         .rename(columns={'id': 'opp_id', 'player_id': 'aerial_lost_player_id'}))

        aerial_losses['is_home'] = (aerial_losses['is_home'] == False)

        aerial_wins = aerial_wins.merge(aerial_losses, how='inner', on=['period', 't', 'is_home'], validate='1:1')

        # drop as the same timestamp, so we don't loss 360-frames,
        # but do it later as we need to recover actors in these frames
        events['is_duel_to_remove'] = (events['is_duel_to_remove'] == True) | events['id'].isin(set(aerial_wins['opp_id']))

        aerial_lost_players = dict(zip(aerial_wins['id'], aerial_wins['aerial_lost_player_id']))
        events['aerial_lost_player_id'] = events['id'].map(aerial_lost_players)

        return events

    @staticmethod
    def _tackle_players(events: pd.DataFrame) -> pd.DataFrame:
        """"""
        dribbles = events.loc[events['event'].isin({'Dribble', 'Dispossessed'}), ['id', 'period', 't', 'is_home']]

        tackles = (events
                   .loc[events['event'] == 'Tackle', ['id', 'period', 't', 'is_home', 'player_id']]
                   .rename(columns={'id': 'opp_id', 'player_id': 'tackle_player_id'}))

        tackles['is_home'] = (tackles['is_home'] == False)

        dribbles = dribbles.merge(tackles, how='inner', on=['period', 't', 'is_home'], validate='1:1')

        # drop as the same timestamp, so we don't loss 360-frames
        events['is_duel_to_remove'] = (events['is_duel_to_remove'] == True) | events['id'].isin(set(dribbles['opp_id']))

        tackle_players = dict(zip(dribbles['id'], dribbles['tackle_player_id']))
        events['tackle_player_id'] = events['id'].map(tackle_players)

        return events

    @staticmethod
    def _dribble_past_players(events: pd.DataFrame) -> pd.DataFrame:
        """
            Quote from documentation: "Almost every dribbled past event has a related id for a dribble event,
            but not every dribble event has a related dribbled past event (Incomplete dribbles)."
        """
        dribbles = events.loc[events['event'] == 'Dribble', ['id', 'period', 't', 'is_home']]

        dribble_pasts = (events
                         .loc[events['event'] == 'DribbledPast', ['id', 'period', 't', 'is_home', 'player_id']]
                         .rename(columns={'id': 'opp_id', 'player_id': 'dribble_past_player_id'}))

        dribble_pasts['is_home'] = (dribble_pasts['is_home'] == False)

        # only one possible dribble past player
        dribbles = dribbles.merge(dribble_pasts, how='inner', on=['period', 't', 'is_home'], validate='1:1')

        # drop as the same timestamp, so we don't loss 360-frames
        events['is_duel_to_remove'] = (events['is_duel_to_remove'] == True) | events['id'].isin(set(dribbles['opp_id']))

        tackle_players = dict(zip(dribbles['id'], dribbles['dribble_past_player_id']))
        events['dribble_past_player_id'] = events['id'].map(tackle_players)

        return events

    @staticmethod
    def _fouls_committed_players(events: pd.DataFrame) -> pd.DataFrame:
        """"""

        # there are strange situations when foul is paired with IncompleteReceipt
        fouls_with_opponent = {'CommonFoul', 'DangerousPlayFoul', 'AdvantageDangerousPlayFoul', 'AdvantageCommonFoul'}

        # firstly, find situations with the same t
        fouls_committed_players = {}
        for foul_won in ['FoulWon', 'AdvantageFoulWon', 'IncompleteReceipt']:
            foul_wins = events.loc[events['event'] == foul_won, ['id', 'period', 't', 'is_home']]

            fouls_committed = (events
                               .loc[events['event'].isin(fouls_with_opponent), ['id', 'period', 't', 'is_home', 'player_id']]
                               .rename(columns={'id': 'opp_id', 'player_id': 'foul_player_id'}))

            fouls_committed['is_home'] = (fouls_committed['is_home'] == False)

            foul_wins = foul_wins.merge(fouls_committed, how='inner', on=['period', 't', 'is_home'], validate='1:1')

            # drop as the same timestamp, so we don't loss 360-frames
            events['is_duel_to_remove'] = (events['is_duel_to_remove'] == True) | events['id'].isin(set(foul_wins['opp_id']))

            fouls_committed_players.update(dict(zip(foul_wins['id'], foul_wins['foul_player_id'])))

        events['foul_player_id'] = events['id'].map(fouls_committed_players)

        # find foul pairs with a small (0.5 seconds) time difference
        foul_wins = (events
                     .loc[events['event'].isin({'FoulWon', 'AdvantageFoulWon'}), ['id', 'period', 't', 'is_home']]
                     .rename(columns={'t': 'foul_won_t'}))

        fouls = (events
                 .loc[events['event'].isin(fouls_with_opponent), ['id', 'period', 't', 'is_home', 'player_id']]
                 .rename(columns={'id': 'opp_id', 't': 'foul_t', 'player_id': 'foul_player_id'}))

        fouls['is_home'] = (fouls['is_home'] == False)

        foul_wins = foul_wins.merge(fouls, how='inner', on=['period', 'is_home'])

        foul_wins = foul_wins.loc[(foul_wins['foul_won_t'] - foul_wins['foul_t']).abs() < 500]

        fouls_committed_players = dict(zip(foul_wins['id'], foul_wins['foul_player_id']))

        events['is_duel_to_remove'] = (events['is_duel_to_remove'] == True) | events['id'].isin(set(foul_wins['opp_id']))

        events['foul_player_id'] = events['id'].map(fouls_committed_players)

        # several fouls are left without a pair

        return events

    def _pressure_players(self, events: pd.DataFrame) -> pd.DataFrame:
        """From documentation: Calculated as every on-the-ball event that overlaps the duration of a pressure event.
        For example, if a pressure event appears before a pass, and the pressure’s timestamp plus its duration encompasses the pass’s timestamp,
        that pass is said to have been made under pressure.
        If a pressure event occurs after a pass, but before the end of the pass (as calculated by using its duration),
        that pass is said to have been received under pressure.
        """
        # pressures
        # don't drop because it helps in players recover
        pressure_related = events.loc[events['event'].isin(self.open_play_on_ball_actions)
                                      & (events['is_under_pressure'] == True), ['id', 'is_home', 'period', 't']]

        pressures = events.loc[events['event'] == 'Pressure']

        pressures['is_home'] = (pressures['is_home'] == False)

        pressures['end_t'] = (pressures['t'] + 1_000 * pressures['duration'].fillna(0)).to_numpy('int') + 1

        pressures = (pressures
                     .loc[:, ['is_home', 'period', 't', 'end_t', 'player_id']]
                     .rename(columns={'t': 'start_t'}))

        pressure_related = pressure_related.merge(pressures, how='inner', on=['is_home', 'period'])

        pressure_related = (pressure_related
                            .loc[(pressure_related['t'] >= pressure_related['start_t'])
                                 & (pressure_related['t'] <= pressure_related['end_t'])]
                            .drop_duplicates(['id', 'player_id']))

        pressure_players = pressure_related.groupby('id')['player_id'].agg(list).to_dict()

        pressure_players1 = {}
        pressure_players2 = {}
        pressure_players3 = {}
        for event_id, players in pressure_players.items():
            if len(players) == 1:
                pressure_players1[event_id] = players[0]
                pressure_players2[event_id] = np.nan
                pressure_players3[event_id] = np.nan
            elif len(players) == 2:
                pressure_players1[event_id] = players[0]
                pressure_players2[event_id] = players[1]
                pressure_players3[event_id] = np.nan
            else:
                pressure_players1[event_id] = players[0]
                pressure_players2[event_id] = players[1]
                pressure_players3[event_id] = players[2]

        events['pressure_player_id1'] = events['id'].map(pressure_players1)
        events['pressure_player_id2'] = events['id'].map(pressure_players2)
        events['pressure_player_id3'] = events['id'].map(pressure_players3)

        return events

    @staticmethod
    def _carry_types(events: pd.DataFrame) -> pd.DataFrame:
        """Classify carries for convenient work"""

        events_copy = events.copy()

        events_copy = events_copy.loc[(events_copy['event'] != 'Pressure')]

        is_gk_hands_carry = ((events_copy['event'] == 'Carry')
                             & (events_copy['position'] == 'GK')
                             & (events_copy['event'].shift(-1) == 'Pass')
                             & events_copy['pass_body_part'].shift(-1).isin({'Drop Kick', 'Keeper Arm'})
                             & (events_copy['player_id'].shift(-1) == events_copy['player_id']))

        gk_hands_carry_ids = set(events_copy.loc[is_gk_hands_carry, 'id'])

        events_copy['distance'] = np.sqrt((events['ball_x'].shift(-1) - events['ball_x']) ** 2
                                          + (events['ball_y'].shift(-1) - events['ball_y']) ** 2)
        events_copy['duration'] = (events['t'].shift(-1) - events['t']) / 1000
        events_copy['velocity'] = (events_copy['distance'] / events_copy['duration'])

        # fast tov
        is_dribble_carry = ((events_copy['event'] == 'Carry')
                            & (events_copy['event'].shift(-1) == 'Block')
                            & (events_copy['duration'] == 0))

        dribble_carry_ids = set(events_copy.loc[is_dribble_carry, 'id'])

        is_stay_with_the_ball = ((events_copy['event'] == 'Carry')
                                 & (((events_copy['distance'] <= 2)
                                     & (events_copy['velocity'] <= 0.5))
                                    | (events_copy['distance'] <= 1)))

        stay_with_the_ball_ids = set(events_copy.loc[is_stay_with_the_ball, 'id'])

        is_walking_with_the_ball = ((events_copy['event'] == 'Carry')
                                    & (events_copy['velocity'] <= 1.5))

        walking_with_the_ball_ids = set(events_copy.loc[is_walking_with_the_ball, 'id'])

        masks = [events['id'].isin(gk_hands_carry_ids),
                 events['id'].isin(dribble_carry_ids),
                 events['id'].isin(stay_with_the_ball_ids),
                 events['id'].isin(walking_with_the_ball_ids)]

        values = ['HandCarry', 'DribbleCarry', 'StayCarry', 'WalkCarry']

        events['event'] = np.select(masks, values, default=events['event'])

        return events

    @staticmethod
    def _goalkeeper_types(events: pd.DataFrame) -> pd.DataFrame:
        """
           Collected - Keeper coming out to collect a ball
           Goal Conceded - Goalkeeper concedes a goal
           Keeper Sweeper - When keeper comes off his line and/or out of his box to clear the ball
           Penalty Conceded - Goalkeeper concedes a goal from a penalty kick
           Penalty Saved - Save from a penalty kick
           Punch - Keeper punch away (similar to clear)
           Penalty Saved To Post - Goalkeeper saved a shot into the post
           Save - Keeper save from a non-shot (for example, an errant pass from a teammate).
           Saved to Post
           Shot Faced - A shot faced that did not lead to a save or goal conceded
           Shot Saved - Keeper save from opposing team shot
           Shot Saved Off T - Goalkeeper saved a shot that would have missed the frame
           Shot Saved To Post - Goalkeeper saved a shot into the post
           Smother - Equivalent to a tackle for an outfield player, keeper coming out to dispossess a player.
        """

        goalkeepers = events.loc[events['goalkeeper'].notna(), ['id', 'goalkeeper']]

        goalkeepers['gk_type'] = goalkeepers['goalkeeper'].map(lambda x: x['type'])

        collected_ids = set(goalkeepers.loc[goalkeepers['gk_type'] == 'Collected', 'id'])

        sweeper_ids = set(goalkeepers.loc[goalkeepers['gk_type'] == 'Keeper Sweeper', 'id'])
        punch_ids = set(goalkeepers.loc[goalkeepers['gk_type'] == 'Punch', 'id'])
        smother_ids = set(goalkeepers.loc[goalkeepers['gk_type'] == 'Smother', 'id'])

        goal_ids = set(goalkeepers.loc[goalkeepers['gk_type'].isin({'Goal Conceded', 'Penalty Conceded'}), 'id'])

        shot_saved_ids = set(goalkeepers.loc[goalkeepers['gk_type'].isin({'Shot Saved', 'Penalty Saved', 'Penalty Saved To Post',
                                                                          'Shot Saved To Post', 'Shot Saved Off T'}), 'id'])

        save_ids = set(goalkeepers.loc[goalkeepers['gk_type'].isin({'Save', 'Saved to Post'}), 'id'])

        shot_faced_ids = set(goalkeepers.loc[goalkeepers['gk_type'] == 'Shot Faced', 'id'])

        masks = [events['id'].isin(collected_ids),
                 events['id'].isin(sweeper_ids),
                 events['id'].isin(punch_ids),
                 events['id'].isin(smother_ids),
                 events['id'].isin(goal_ids),
                 events['id'].isin(shot_saved_ids),
                 events['id'].isin(save_ids),
                 events['id'].isin(shot_faced_ids)]

        values = ['GoalkeeperBallCollected',
                  'GoalkeeperSweeper',
                  'GoalkeeperPunch',
                  'GoalkeeperSmoother',
                  'GoalkeeperGoal',
                  'GoalkeeperShotSaved',
                  'GoalkeeperSaved',
                  'GoalkeeperShotFaced']

        events['event'] = np.select(masks, values, default=events['event'])

        return events

    @staticmethod
    def _referee_ball_drop_players(events: pd.DataFrame) -> pd.DataFrame:
        """RefereeBallDrop is event without player near the ball.
        Recover player from the next event.
        It is useful as some these events have frames."""

        no_pressures = events.loc[events['event'] != 'Pressure'].copy()

        useless_referee_ball_drop_ids = set(no_pressures.loc[((no_pressures['event'] == 'RefereeBallDrop')
                                                              & (no_pressures['event'].shift(-1) != 'RefereeBallDrop')
                                                              & (no_pressures['is_home'] != no_pressures['is_home'].shift(-1)))
                                                             | ((no_pressures['event'] == 'RefereeBallDrop')
                                                                & (no_pressures['event'].shift(-1) == 'RefereeBallDrop')
                                                                & (no_pressures['event'].shift(-2) != 'RefereeBallDrop')
                                                                & (no_pressures['is_home'] != no_pressures['is_home'].shift(-2))), 'id'])

        events = events.loc[~events['id'].isin(useless_referee_ball_drop_ids)]
        no_pressures = no_pressures.loc[~no_pressures['id'].isin(useless_referee_ball_drop_ids)]

        no_pressures['+1_player_id'] = no_pressures['player_id'].shift(-1)
        no_pressures['+1_position'] = no_pressures['position'].shift(-1)

        players_for_recover = no_pressures.loc[(no_pressures['event'] == 'RefereeBallDrop')
                                               & (no_pressures['player_id'] == 0)
                                               & (no_pressures['event'].shift(-1) != 'RefereeBallDrop')
                                               & (no_pressures['is_home'] == no_pressures['is_home'].shift(-1)), ['id', '+1_player_id',
                                                                                                                  '+1_position']]

        players_for_recover_dict = dict(zip(players_for_recover['id'], players_for_recover['+1_player_id']))
        positions_for_recover_dict = dict(zip(players_for_recover['id'], players_for_recover['+1_position']))

        events['player_id'] = np.where(events['id'].isin(players_for_recover_dict.keys()),
                                       events['id'].map(players_for_recover_dict),
                                       events['player_id'])

        events['position'] = np.where(events['id'].isin(positions_for_recover_dict.keys()),
                                      events['id'].map(positions_for_recover_dict),
                                      events['position'])

        # raw data bugs
        events = events.loc[~((events['event'] == 'RefereeBallDrop') & (events['player_id'] == 0))]

        events['player_id'] = events['player_id'].to_numpy('int')

        return events

    def _body_part(self, events: pd.DataFrame) -> pd.DataFrame:
        """should be extended to other events"""

        masks = [events['pass_body_part'].notna(),
                 events['shot_body_part'].notna(),
                 events['clearance_body_part'].notna(),
                 events['gk_body_part'].notna()]

        values = [events['pass_body_part'],
                  events['shot_body_part'],
                  events['clearance_body_part'],
                  events['gk_body_part']]

        events['body_part'] = np.select(masks, values, default=np.nan)

        events = events.drop(columns=['pass_body_part', 'shot_body_part', 'clearance_body_part', 'gk_body_part'])

        masks = [events['body_part'] == 'Right Foot',
                 events['body_part'] == 'Left Foot',
                 events['body_part'] == 'Keeper Arm',
                 events['body_part'] == 'Drop Kick',
                 events['body_part'] == 'No Touch',
                 events['body_part'] == 'Head',
                 events['body_part'] == 'Other',

                 events['body_part'] == 'Both Hands',
                 events['body_part'] == 'Left Hand',
                 events['body_part'] == 'Right Hand',
                 events['body_part'] == 'Chest']

        values = ['RightFoot', 'LeftFoot', 'KeeperArm', 'DropKick', 'NoTouch', 'Head', 'Other',
                  'BothHands', 'LeftHand', 'RightHand', 'Chest']

        events['body_part'] = np.select(masks, values, default=events['body_part'])

        # recover body parts
        is_nan_body_part = events['body_part'].isna()

        is_head = is_nan_body_part & (events['is_aerial_won'] == True)

        is_foot = is_nan_body_part & events['event'].isin({'Carry', 'StayCarry', 'WalkCarry', 'Dribble', 'DribbleCarry', 'Dispossessed'})

        is_no_touch = is_nan_body_part & events['event'].isin({'Shield', 'GoalkeeperGoal', 'GoalkeeperShotFaced', 'Pressure'})

        is_hand = is_nan_body_part & events['event'].isin({'Throw-in', 'ThrowInFailed', 'HandCarry', 'GoalkeeperBallCollected', 'GoalkeeperPunch'})

        is_refery = is_nan_body_part & events['event'].isin(self.referee_events)

        masks = [is_head, is_foot, is_no_touch, is_hand, is_refery]
        values = ['Head', 'Foot', 'NoTouch', 'Hand', 'Refery']

        events['body_part'] = np.select(masks, values, default=events['body_part'])

        no_pressures = events.loc[events['event'] != 'Pressure']

        is_gk_hand_receipt = (no_pressures['body_part'].isna()
                              & (no_pressures['event'] == 'Receipt')
                              & (no_pressures['position'] == 'GK')
                              & (no_pressures['player_id'].shift(-1) == no_pressures['player_id'])
                              & no_pressures['body_part'].shift(-1).isin({'KeeperArm', 'DropKick', 'Hand'}))

        hand_ids = set(no_pressures.loc[is_gk_hand_receipt, 'id'])

        events['body_part'] = np.where(events['id'].isin(hand_ids), 'Hand', events['body_part'])

        # recover body part by the previous pass height
        is_prev_pass_ground = (no_pressures['body_part'].isna()
                               & (no_pressures['pass_height'].shift() == 1)
                               & no_pressures['event'].isin(self.open_play_on_ball_actions))

        is_same_player_carry = (no_pressures['body_part'].isna()
                                & (no_pressures['player_id'].shift() == no_pressures['player_id'])
                                & no_pressures['event'].shift().isin({'Carry', 'StayCarry', 'WalkCarry', 'Dribble', 'DribbleCarry'})
                                & no_pressures['body_part'].shift().isin({'RightFoot', 'LeftFoot', 'Foot'})
                                & no_pressures['event'].isin(self.open_play_on_ball_actions))

        foot_ids = set(no_pressures.loc[is_prev_pass_ground | is_same_player_carry, 'id'])

        events['body_part'] = np.where(events['id'].isin(foot_ids), 'Foot', events['body_part'])

        return events

    @staticmethod
    def _is_aerial_won(events: pd.DataFrame) -> pd.DataFrame:
        """Call after shot, pass and clearance parse."""
        events['is_aerial_won'] = ((events['is_shot_aerial_won'] == True)
                                   | (events['is_clearance_aerial_won'] == True)
                                   | (events['is_pass_aerial_won'] == True)
                                   | (events['is_miscontrol_aerial_won'] == True))

        events = events.drop(columns=['is_shot_aerial_won', 'is_clearance_aerial_won', 'is_pass_aerial_won', 'is_miscontrol_aerial_won'])

        return events

    @staticmethod
    def _players_on_field(events: pd.DataFrame) -> pd.DataFrame:
        """Calculates number of players on the field for each team in a single match.
        Call after fouls parse."""

        # detect player leaving or entering the field
        masks = [events['foul_card'].isin({'Second Yellow', 'Red'}) | (events['event'] == 'PlayerOff'),
                 events['event'] == 'PlayerOn']
        values = [-1, 1]
        events['player_change'] = np.select(masks, values, default=0)

        events['home_player_change'] = np.where(events['is_home'] == True, events['player_change'], 0)
        events['away_player_change'] = np.where(events['is_home'] == False, events['player_change'], 0)

        events['#home_players'] = 11 + events['home_player_change'].cumsum()
        events['#away_players'] = 11 + events['away_player_change'].cumsum()

        # clean up and validate
        events = (events
                  .loc[events['event'] != 'BadBehaviour']
                  .drop(columns=['player_change', 'home_player_change', 'away_player_change']))

        bad_matches = events.loc[(events['#home_players'] > 11) | (events['#away_players'] > 11)]
        assert bad_matches.empty, f"Wrong player numbers in match(es): {bad_matches['match_id'].unique()}"

        return events

    def _drop_wrong_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""
        # strange situation when player pass or shot and block,
        # I guess, need to drop Block-events as often there is other Block-event from the opponent
        is_block_by_themselves = ((events['player_id'].shift() == events['player_id'])
                                  & (events['event'] == 'Block')
                                  & (events['event'].shift().isin(self.pass_events) | events['event'].shift().isin(self.shot_events)))

        events = events.loc[~is_block_by_themselves]

        return events

    def _error_event_decomposition(self, events: pd.DataFrame) -> pd.DataFrame:
        """Decomposition of Error event on OffError and DefError"""

        controls = events.loc[events['event'].isin(self.control_actions)
                              | (events['event'] == 'Error')]

        # remove errors with the same player as inaccurate pass is already error
        same_player_error_ids = set(controls.loc[(controls['event'] == 'Error') & (controls['player_id'] == controls['player_id'].shift()), 'id'])

        events = events.loc[~events['id'].isin(same_player_error_ids)]

        off_error_ids = set(controls.loc[(controls['event'] == 'Error') & (controls['is_home'] == controls['is_home'].shift()), 'id'])
        def_error_ids = set(controls.loc[(controls['event'] == 'Error') & (controls['is_home'] != controls['is_home'].shift()), 'id'])

        events['event'] = np.select([events['id'].isin(off_error_ids), events['id'].isin(def_error_ids)],
                                    ['OffError', 'DefError'],
                                    events['event'])

        return events

    def _possession(self, events: pd.DataFrame) -> pd.DataFrame:
        """
        Assign possession index based on control events and team changes (is_home).
        A new possession starts when a controlled event occurs and:
            - the team changes,
            - the period changes, or
            - an active defensive action leads to a change of possession.

        Possession outcomes:
            1) Directly to a teammate's control action
            2) Directly to an opponent's control action
            3) Via duel, foul, or ricochet to a teammate
            4) Via duel, foul, or ricochet to an opponent
            5) Neutral (e.g., end of half)
        """

        control_actions = events.loc[events['event'].isin(self.control_actions)]

        control_actions['possession'] = (((control_actions['is_home'] != control_actions['is_home'].shift())
                                          | (control_actions['match_id'] != control_actions['match_id'].shift())
                                          | (control_actions['period'] != control_actions['period'].shift()))
                                         .astype(int)
                                         .cumsum())

        possessions = dict(zip(control_actions['id'], control_actions['possession']))

        # add events that can lead to possession change (start of possession)
        control_related = events.loc[events['event'].isin(self.control_actions)
                                     | events['event'].isin({'AdvantageFoulWon', 'DuelRecoveryPass', 'DuelInterceptionPass'})
                                     | events['event'].isin(self.ball_defensive_actions)]

        control_related['possession'] = control_related['id'].map(possessions)

        for _ in range(10):
            # if defensive action or duel lead to the possession steal
            is_def_to_pos = (control_related['possession'].isna()
                             & control_related['possession'].shift(-1).notna()
                             & (control_related['is_home'] == control_related['is_home'].shift(-1)))

            control_related['possession'] = np.where(is_def_to_pos, control_related['possession'].shift(-1), control_related['possession'])

        # fill possession forward until next controlled possession
        # zero is for the first row
        control_related['possession'] = control_related['possession'].ffill().fillna(0)

        possessions = dict(zip(control_related['id'], control_related['possession']))
        possession_teams = dict(zip(control_related['possession'], control_related['team_id']))

        # fill possession forward until next controlled possession
        # zero is for the first row
        events['possession'] = events['id'].map(possessions).ffill().fillna(0)
        events['pos_team_id'] = events['possession'].map(possession_teams).fillna(-1)
        events['is_pos_team'] = (events['pos_team_id'] == events['team_id'])

        # outcomes
        # last possession in the period
        touches = events.loc[~events['event'].isin({'Pressure', 'GoalkeeperShotFaced', 'HalfStart', 'HalfEnd', 'InjuryStoppage',
                                                    'Offside', 'Shield', 'RefereeBallDrop'})]

        touches['+1_event'] = touches['event'].shift(-1)

        is_pos_team = (touches['is_pos_team'] == True)

        is_duel = (touches['aerial_lost_player_id'].notna() | touches['50_50_player_id'].notna())
        is_aerial_outcome = touches['aerial_lost_player_id'].shift(-1).notna()
        is_50_50_outcome = touches['50_50_player_id'].shift(-1).notna()

        neutral_possessions = set(touches.loc[touches['period'].shift(-1) != touches['period'], 'possession'])
        is_neutral_possession = touches['possession'].isin(neutral_possessions)
        is_not_neutral_possession = ~is_neutral_possession

        is_save = (touches['possession'].shift(-1) == touches['possession'])
        is_tov = (touches['possession'].shift(-1) != touches['possession'])

        is_control = touches['event'].isin(self.control_actions)
        is_next_control = touches['+1_event'].isin(self.control_actions)

        is_saved_outcome = is_pos_team & is_save & (is_next_control | touches['+1_event'].isin({'Miscontrol', 'FoulWon'}))

        is_saved_to_uncontrolled_outcome = is_pos_team & is_save & (~is_saved_outcome)

        is_tov_event = (is_control
                        | is_duel
                        | touches['event'].isin({'Miscontrol',
                                                 'AdvantageHandballFoul', 'DiveFoul', 'BackpassPickFoul',
                                                 'CommonFoul', 'HandballFoul', 'SixSecondsFoul'}))

        is_tov_outcome = (is_pos_team
                          & is_tov
                          & is_not_neutral_possession
                          & is_tov_event)

        is_last_uncontrolled_touch_outcome = (is_pos_team
                                              & is_tov
                                              & is_not_neutral_possession
                                              & (~is_tov_event))

        is_neutral = is_pos_team & is_tov & (is_neutral_possession | (touches['event'] == 'InjuryClearance'))

        masks = [is_aerial_outcome,
                 is_50_50_outcome,
                 is_saved_outcome,
                 is_saved_to_uncontrolled_outcome,
                 is_tov_outcome,
                 is_neutral,
                 is_last_uncontrolled_touch_outcome,
                 ~is_pos_team]

        values = ['Aerial',
                  '50/50',
                  'Saved',
                  'SavedToUncontrolled',
                  'TOV',
                  'Neutral',
                  'LastUncontrolledTouch',
                  'OppAction']

        touches['pos_outcome'] = np.select(masks, values, default='Bug')

        assert (touches['pos_outcome'] == 'Bug').sum() == 0, "there are unlabeled possession outcomes"

        pos_outcomes = dict(zip(touches['id'], touches['pos_outcome']))

        events['pos_outcome'] = events['id'].map(pos_outcomes).fillna('NoTouchAction')

        return events

    def _parameters_parse(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""

        # the order is not important, as we're not using the shift function or anything similar.
        events = self._fouls_parse(events)
        events = self._passes_parse(events)
        events = self._shots_parse(events)
        events = self._gk_parse(events)
        events = self._clearance_parse(events)
        events = self._dribble_parse(events)
        events = self._ball_recovery_parse(events)
        events = self._block_parse(events)
        events = self._miscontrol_parse(events)
        events = self._50_50_parse(events)
        events = self._duels_parse(events)

        return events

    @staticmethod
    def _duel_players_test(events: pd.DataFrame):
        """"""
        # check if different types of duels occur in the same frame.
        non_nan_counts = (events
                          .loc[:, ['id', 'aerial_lost_player_id', 'tackle_player_id', 'dribble_past_player_id', '50_50_player_id']]
                          .notna()
                          .sum(axis=1))

        wrong_ids = set(events.loc[non_nan_counts > 2, 'id'])

        if len(wrong_ids) > 0:
            print(events.loc[events['id'].isin(wrong_ids), ['match_id', 'id', 'minute', 'second', 'event',
                                                            'aerial_lost_player_id', 'tackle_player_id', 'dribble_past_player_id',
                                                            '50_50_player_id']])

        assert (non_nan_counts > 2).sum() == 0, "Check Duel Players"

    def _duel_opponents(self, events: pd.DataFrame) -> pd.DataFrame:
        """Reformat data related to duels. Add losing opponents as a new column and drop duel events where the player lost.
        However, remove these later, as the corresponding frames still need fixing.
        For example, the FoulWon event does not have an actor, but Foul does."""

        events['is_duel_to_remove'] = False

        events = self._aerials_opponents(events)
        events = self._50_50_opponents(events)
        events = self._tackle_players(events)
        events = self._dribble_past_players(events)
        events = self._fouls_committed_players(events)
        events = self._pressure_players(events)

        self._duel_players_test(events)
        return events

    def _event_types(self, events: pd.DataFrame) -> pd.DataFrame:
        """Idea is to extract information from parameters and "insert" it into event name for more convenient work.
        The order is not important."""
        events = self._shot_type(events)
        events = self._pass_types(events)
        events = self._ball_recovery_types(events)
        events = self._carry_types(events)
        events = self._goalkeeper_types(events)
        return events

    def _offensive_blocks(self, events: pd.DataFrame) -> pd.DataFrame:
        """A block right after a pass or a shot of the own team: a ricochet off a teammate, not a defensive block."""

        is_off_ricochet = ((events['is_home'] == events['is_home'].shift())
                           & (events['event'].shift().isin(self.pass_events) | events['event'].shift().isin(self.shot_events))
                           & (events['event'] == 'Block'))

        events['event'] = np.where(is_off_ricochet, 'OffRicochet', events['event'])

        return events

    def events_preprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """
        IncompleteReceipt: if pass to IncompleteReceipt, then pass_end_x pass_end_y are the same as +2_ball_x  +2_ball_y
        """

        # after lineups extraction
        events = (events
                  .loc[~events['event'].isin(self.useless_events)]
                  .reset_index(drop=True))

        # ball receipt player
        is_receipt = events['ball_receipt'].notna()
        events.loc[is_receipt, 'ball_receipt'] = events.loc[is_receipt, 'ball_receipt'].map(lambda x: x['outcome']['name'])

        events['event'] = np.where(events['ball_receipt'] == 'Incomplete', 'IncompleteReceipt', events['event'])

        binary_columns = ['under_pressure', 'out']
        for column in binary_columns:
            events['is_' + column] = (events[column] == 1) | (events[column] == True)

        events = events.drop(columns=['tactics', 'ball_receipt', 'under_pressure', 'out'])

        events = self._events_coordinates_to_absolute(events)

        events = self._parameters_parse(events)

        # after fouls parse to get cards, drop BadBehaviour-event
        events = self._players_on_field(events)
        events = self._drop_wrong_events(events)

        events = self._is_aerial_won(events)

        events = self._duel_opponents(events)

        events = self._event_types(events)

        events = self._offensive_blocks(events)

        events = self._referee_ball_drop_players(events)
        events = self._body_part(events)
        events = self._error_event_decomposition(events)

        assert events.shape[0] == events['id'].nunique(), 'Duplicate ids in events'

        events = events.loc[:, self.output_events_columns]

        return events

    def _events_coordinates_to_absolute(self, events: pd.DataFrame) -> pd.DataFrame:
        """
            Translate coordinates to absolute for correct calculation of distance and other metrics.
            Home gk is on the right, away_gk is on the left that does not depend on off period.
        """

        is_location = events['location'].notna()
        events.loc[is_location, 'ball_x'] = events.loc[is_location, 'location'].map(lambda x: x[0])
        events.loc[is_location, 'ball_y'] = events.loc[is_location, 'location'].map(lambda x: x[1])
        events = events.drop(columns='location')

        events['ball_x'] = np.clip(events['ball_x'], 0.01, sb.x_max - 0.01)
        events['ball_y'] = np.clip(events['ball_y'], 0.01, sb.y_max - 0.01)

        events['ball_x'] = events['ball_x'].map(lambda x: self._sb_x_to_normal_x(x) if x is not None else x)
        events['ball_y'] = events['ball_y'].map(lambda y: self._sb_y_to_normal_y(y) if y is not None else y)

        # to absolute
        events['ball_x'] = np.where(events['is_home'] == True, events['ball_x'], sb.field_length - events['ball_x'])
        events['ball_y'] = np.where(events['is_home'] == True, events['ball_y'], sb.field_width - events['ball_y'])

        # there are a couple of nans in coordinates in GoalKeeper-event
        events['ball_x'] = np.where((events['event'] == 'GoalKeeper') & events['ball_x'].isna(), 103, events['ball_x'])
        events['ball_y'] = np.where((events['event'] == 'GoalKeeper') & events['ball_y'].isna(), events['ball_y'].shift(), events['ball_y'])

        return events

    @staticmethod
    def _current_score(events: pd.DataFrame) -> pd.DataFrame:
        """Calculate the current score for each game at each event time."""

        # Identify goals for home and away teams
        events['is_home_goal'] = (events['shot_outcome'] == 'Goal') & (events['is_home'] == True)
        events['is_away_goal'] = (events['shot_outcome'] == 'Goal') & (events['is_home'] == False)

        # Compute cumulative sum of goals within each match
        events['home_score'] = events.groupby('match_id')['is_home_goal'].cumsum().fillna(0)
        events['away_score'] = events.groupby('match_id')['is_away_goal'].cumsum().fillna(0)

        events = events.drop(columns=['is_home_goal', 'is_away_goal'])

        return events

    def _coords_coordinates_to_absolute(self, coords: pd.DataFrame) -> pd.DataFrame:
        """The home goalkeeper is on the right, and the away goalkeeper is on the left, regardless of the period.
        However, some frames have incorrect rotation, which will be fixed later."""

        # to absolute
        coords['coord_x'] = np.clip(coords['coord_x'], 0.01, sb.x_max - 0.01)
        coords['coord_y'] = np.clip(coords['coord_y'], 0.01, sb.y_max - 0.01)

        coords['coord_x'] = np.where(coords['is_home'] == True, coords['coord_x'], sb.x_max - coords['coord_x'])
        coords['coord_y'] = np.where(coords['is_home'] == True, coords['coord_y'], sb.y_max - coords['coord_y'])

        coords['coord_x'] = coords['coord_x'].map(lambda x: self._sb_x_to_normal_x(x))
        coords['coord_y'] = coords['coord_y'].map(lambda y: self._sb_y_to_normal_y(y))

        # list to list of points
        # the first point and the last one are the same
        coords['visible_area'] = coords['visible_area'].map(lambda v: [(v[i], v[i + 1]) for i in range(0, len(v) - 2, 2)])

        # to absolute & normal
        coords['visible_area'] = np.where(coords['is_home'] == True,
                                          coords['visible_area'].map(lambda v: [(
                                              self._sb_x_to_normal_x(p[0]),
                                              self._sb_y_to_normal_y(p[1])
                                          ) for p in v]),
                                          coords['visible_area'].map(lambda v: [(
                                              self._sb_x_to_normal_x(sb.x_max - p[0]),
                                              self._sb_y_to_normal_y(sb.y_max - p[1])
                                          ) for p in v]))

        return coords

    @staticmethod
    def _fix_incomplete_coordinates(coords: pd.DataFrame) -> pd.DataFrame:
        """The problem with IncompleteReceipt is is_teammate and is_actor are wrong and, as result, coordinates
        """
        coords_copy = coords.copy().loc[:, ['is_actor', 't', 'id', 'is_teammate', 'coord_x', 'coord_y', 'event']]

        # for merging players from different frames
        coords_copy['x'] = coords_copy['coord_x'].round().to_numpy('int')
        coords_copy['y'] = coords_copy['coord_y'].round().to_numpy('int')

        # a lot of bugs with this event
        # drop duplicates due to correct merging
        bug_coords = (coords_copy
                      .loc[(coords_copy['event'] == 'IncompleteReceipt')
                           & (coords_copy['is_actor'] == False), ['t', 'id', 'is_teammate', 'x', 'y']]
                      .drop_duplicates(['t', 'x', 'y']))

        # leave only first group for dropping duplicates, just in case
        first_id = bug_coords.groupby(['t'])['id'].min().reset_index()

        bug_coords = bug_coords.merge(first_id, how='inner', on=['t', 'id'], validate='m:m')

        correct_coords = (coords_copy
                          .loc[(coords_copy['event'] != 'IncompleteReceipt')
                               & (coords_copy['is_actor'] == False), ['t', 'id', 'is_teammate', 'x', 'y']]
                          .drop_duplicates(['t', 'x', 'y']))

        # leave only first group for dropping duplicates
        first_id = correct_coords.groupby(['t'])['id'].min().reset_index()

        correct_coords = correct_coords.merge(first_id, how='inner', on=['t', 'id'])

        # for correct matching of players
        bug_coords['#players'] = bug_coords.groupby(['t'])['id'].transform('count')
        correct_coords['#players'] = correct_coords.groupby(['t'])['id'].transform('count')

        bug_coords['x'] = (sb.field_length - bug_coords['x'])
        bug_coords['y'] = (sb.field_width - bug_coords['y'])

        # should be 1:1, but in the practice it is not necessary
        errors = bug_coords.merge(correct_coords, how='inner', on=['t', '#players', 'is_teammate', 'x', 'y'])

        # if 1:1 match, then coordinates are the same after rotation
        errors['#players_test'] = errors.groupby(['t'])['id_x'].transform('count')
        errors = errors.loc[errors['#players'] == errors['#players_test']]

        is_wrong_id = coords['id'].isin(set(errors['id_x']))

        # fix coords in the original data
        coords['coord_x'] = np.where(is_wrong_id, sb.field_length - coords['coord_x'], coords['coord_x'])
        coords['coord_y'] = np.where(is_wrong_id, sb.field_width - coords['coord_y'], coords['coord_y'])

        # IncompleteReceipt bug
        masks = [is_wrong_id & (coords['is_teammate'] == True), is_wrong_id & (coords['is_teammate'] == False)]
        values = [False, True]
        coords['is_teammate'] = np.select(masks, values, default=coords['is_teammate'])

        # wrong is actor for bug
        actors = coords.loc[is_wrong_id & (coords['is_teammate'] == True)]

        # find the nearest player
        actors['distance'] = (actors['coord_x'] - actors['ball_x']) ** 2 + (actors['coord_y'] - actors['ball_y']) ** 2

        actors = (actors
                  .sort_values(['id', 'distance'])
                  .drop_duplicates('id'))

        true_actor_indexes = set(actors['index'])

        coords['is_actor'] = np.where(is_wrong_id, False, coords['is_actor'])
        coords['is_actor'] = np.where(coords['index'].isin(true_actor_indexes), True, coords['is_actor'])

        coords['is_rotated'] = np.where(is_wrong_id, True, coords['is_rotated'])

        return coords

    @staticmethod
    def _fix_coordinates_by_event(coords: pd.DataFrame, is_exact=True) -> pd.DataFrame:
        """The problem with FoulWon event is the wrong coordinates (not absolute)"""

        coords_copy = coords.copy().loc[:, ['index', 't', 'id', 'is_teammate', 'is_actor', 'coord_x', 'coord_y', 'event', 'ball_x', 'ball_y']]

        # for merging players from different frames
        coords_copy['x'] = coords_copy['coord_x'].round().to_numpy('int')
        coords_copy['y'] = coords_copy['coord_y'].round().to_numpy('int')

        bug_events = ['FoulWon', 'Dispossessed', 'Dribble', 'DribbleCarry', 'WalkCarry', 'HandCarry', 'StayCarry', 'Carry',
                      '50/50', 'GoalKeeper']

        # drop duplicates due to correct merging
        bug_coords = (coords_copy
                      .loc[coords_copy['event'].isin(bug_events), ['index', 't', 'id', 'is_teammate', 'is_actor', 'x', 'y',
                                                                   'coord_x', 'coord_y', 'ball_x', 'ball_y']]
                      .drop_duplicates(['t', 'x', 'y']))

        no_bug_coords = (coords_copy
                         .loc[~coords_copy['event'].isin(bug_events), ['t', 'id', 'is_teammate', 'is_actor', 'x', 'y']]
                         .drop_duplicates(['t', 'x', 'y']))

        # find wrong frames by comparing with events ball coordinates
        actors = bug_coords.loc[bug_coords['is_actor'] == True, ['id', 'coord_x', 'coord_y', 'ball_x', 'ball_y']]

        actors['distance_error'] = ((actors['coord_x'] - actors['ball_x']) ** 2
                                    + (actors['coord_y'] - actors['ball_y']) ** 2)

        # check if is_actor correct after "rotating"
        actors['distance_error_new'] = ((sb.field_length - actors['coord_x'] - actors['ball_x']) ** 2
                                        + (sb.field_width - actors['coord_y'] - actors['ball_y']) ** 2)

        wrong_ids = set(actors.loc[actors['distance_error_new'] + 1 < actors['distance_error'], 'id'])

        # sometimes there is a mismatch with actor
        bug_coords = bug_coords.loc[bug_coords['id'].isin(wrong_ids) & (bug_coords['is_actor'] == False)]
        no_bug_coords = no_bug_coords.loc[no_bug_coords['is_actor'] == False]

        bug_coords['is_teammate'] = np.where(bug_coords['is_teammate'] == True, False, True)

        bug_coords['x'] = (sb.field_length - bug_coords['x'])
        bug_coords['y'] = (sb.field_width - bug_coords['y'])

        # for correct matching of players
        bug_coords['#players'] = bug_coords.groupby(['t'])['id'].transform('count')
        no_bug_coords['#players'] = no_bug_coords.groupby(['t'])['id'].transform('count')

        # if the merge is successful, it means that we fix is_teammate correctly
        # but is_teammate is_correct in original frame
        if is_exact:
            errors = bug_coords.merge(no_bug_coords, how='inner', on=['t', '#players', 'is_teammate', 'x', 'y'], suffixes=('_bug', ''))
        else:
            errors = bug_coords.merge(no_bug_coords, how='inner', on=['t', '#players', 'is_teammate'], suffixes=('_bug', ''))

            errors['mistake'] = (errors['x_bug'] - errors['x']) ** 2 + (errors['y_bug'] - errors['y']) ** 2

            errors = (errors
                      .loc[errors['mistake'] < 100]
                      .sort_values(['t', 'index', 'mistake'])
                      .drop_duplicates(['t', 'index']))

        errors['#players_test'] = errors.groupby(['t'])['id_bug'].transform('count')

        errors = errors.loc[errors['#players'] == errors['#players_test']]

        is_wrong_id = coords['id'].isin(set(bug_coords['id']).intersection(set(errors['id_bug'])))

        # to absolute
        coords['coord_x'] = np.where(is_wrong_id, sb.field_length - coords['coord_x'], coords['coord_x'])
        coords['coord_y'] = np.where(is_wrong_id, sb.field_width - coords['coord_y'], coords['coord_y'])

        coords['is_rotated'] = is_wrong_id | (coords['is_rotated'] == True)

        return coords

    @staticmethod
    def _rotate_wrong_frames_center_mass(coords: pd.DataFrame, is_with_incomplete=False) -> pd.DataFrame:
        """Use only after translating coordinates to absolute.
        """
        coords_copy = coords.loc[:, ['index', 't', 'id', 'is_teammate', 'is_actor', 'coord_x', 'coord_y', 'event', 'ball_x', 'ball_y']].copy()

        # calculate the average coordinates of players for further correction
        coords_copy['avg_x'] = coords_copy.groupby('id')['coord_x'].transform('mean')
        coords_copy['avg_y'] = coords_copy.groupby('id')['coord_y'].transform('mean')

        # ignore IncompleteReceipt as it has a lot of bugs
        if is_with_incomplete:
            actors = coords_copy.loc[coords_copy['is_actor'] == True]
        else:
            actors = coords_copy.loc[(coords_copy['is_actor'] == True) & (coords_copy['event'] != 'IncompleteReceipt')]

        # > 20m and < 5 seconds
        # in the center of the field this difference could be quite low
        is_big_avg_x_difference = (
                (
                        ((actors['avg_x'] - actors['avg_x'].shift()).abs() > 10)
                        & (actors['t'] - actors['t'].shift() < 5_000))
                | (
                        ((actors['avg_x'].shift(-1) - actors['avg_x']).abs() > 10)
                        & (actors['t'].shift(-1) - actors['t'] < 5_000)
                )
        )

        # fix wrong coordinates compare with events data, when actors coordinates are very differ from events
        actors = actors.loc[is_big_avg_x_difference
                            | ((actors['avg_x'] - sb.field_length / 2).abs() < 10), ['id', 'coord_x', 'coord_y', 'ball_x', 'ball_y']]

        actors['distance_error'] = np.sqrt((actors['coord_x'] - actors['ball_x']) ** 2 + (actors['coord_y'] - actors['ball_y']) ** 2)

        # check if error in distance becomes lower after rotation
        actors['new_distance_error'] = np.sqrt((sb.field_length - actors['coord_x'] - actors['ball_x']) ** 2
                                               + (sb.field_width - actors['coord_y'] - actors['ball_y']) ** 2)

        is_wrong_id = coords['id'].isin(set(actors.loc[actors['new_distance_error'] + 5 < actors['distance_error'], 'id']))

        coords['coord_x'] = np.where(is_wrong_id, sb.field_length - coords['coord_x'], coords['coord_x'])
        coords['coord_y'] = np.where(is_wrong_id, sb.field_width - coords['coord_y'], coords['coord_y'])

        coords['is_rotated'] = is_wrong_id | (coords['is_rotated'] == True)

        return coords

    @staticmethod
    def _gk_actor_fix(coords: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
        """Sometimes SB label is_gk wrong on coordinates, when in events actor is gk."""

        wrong_coords_gks = (coords
                            .loc[(coords['is_actor'] == True) & (coords['is_gk'] == False)]
                            .merge(events.loc[events['position'] == 'GK', ['id', 'position']], how='inner', on='id'))

        is_wrong_id = coords['id'].isin(set(wrong_coords_gks['id']))

        # fix only teammates as opponent gk could be labeled
        coords['is_gk'] = np.where(is_wrong_id & (coords['is_teammate'] == True), False, coords['is_gk'])
        coords['is_gk'] = np.where(is_wrong_id & (coords['is_actor'] == True), True, coords['is_gk'])

        coords['is_gk_fixed'] = is_wrong_id

        # no information about gk, so just fill gks with False
        no_gk_events_ids = set(events.loc[(events['position'] != 'GK')
                                          & (events['position'].shift(-1) != 'GK')
                                          & (events['position'].shift(-1) != 'GK'), 'id'])

        wrong_coords_gks = coords.loc[(coords['is_actor'] == True) & (coords['is_gk'] == True) & coords['id'].isin(no_gk_events_ids)]

        is_wrong_id = coords['id'].isin(set(wrong_coords_gks['id']))

        coords['is_gk'] = np.where(is_wrong_id & (coords['is_teammate'] == True), False, coords['is_gk'])

        coords['is_gk_fixed'] = is_wrong_id | (coords['is_gk_fixed'] == True)

        return coords

    @staticmethod
    def _rotate_wrong_frames(coords: pd.DataFrame) -> pd.DataFrame:

        # fix wrong coordinates compare with events data, when actors coordinates are very differ from events
        actors = coords.loc[coords['is_actor'] == True, ['id', 'coord_x', 'coord_y', 'ball_x', 'ball_y']]

        actors['distance_error'] = np.sqrt((actors['coord_x'] - actors['ball_x']) ** 2 + (actors['coord_y'] - actors['ball_y']) ** 2)

        # check if error in distance becomes lower after rotation
        actors['new_distance_error'] = np.sqrt((sb.field_length - actors['coord_x'] - actors['ball_x']) ** 2
                                               + (sb.field_width - actors['coord_y'] - actors['ball_y']) ** 2)

        # big mistake
        for distance_error in [40, 20, 10]:
            actors_sample = actors.loc[actors['distance_error'] > distance_error]

            is_wrong_id = coords['id'].isin(set(actors_sample.loc[actors_sample['new_distance_error'] < distance_error / 2, 'id']))

            coords['coord_x'] = np.where(is_wrong_id, sb.field_length - coords['coord_x'], coords['coord_x'])
            coords['coord_y'] = np.where(is_wrong_id, sb.field_width - coords['coord_y'], coords['coord_y'])

            coords['is_rotated'] = is_wrong_id | (coords['is_rotated'] == True)

        return coords

    def fix_coords_coordinates(self, coords: pd.DataFrame, events: pd.DataFrame):
        """Wrong frames for IncompleteReceipt.
        And drop useless Duel events after fixes."""
        coords['is_rotated'] = False

        coords = self._fix_incomplete_coordinates(coords)

        coords = self._fix_coordinates_by_event(coords, is_exact=True)
        coords = self._fix_coordinates_by_event(coords, is_exact=False)

        coords = self._rotate_wrong_frames_center_mass(coords)

        events = events.loc[events['is_duel_to_remove'] == False].drop(columns='is_duel_to_remove')
        coords = coords.loc[coords['id'].isin(set(events['id']))]

        # repeat operation after removing useless events
        coords = self._fix_incomplete_coordinates(coords)

        coords = self._rotate_wrong_frames_center_mass(coords)
        coords = self._rotate_wrong_frames_center_mass(coords, is_with_incomplete=True)

        coords = self._gk_actor_fix(coords, events)

        coords = self._rotate_wrong_frames(coords)

        # outside functions for optimization reason
        coords['visible_area'] = np.where(coords['is_rotated'] == True,
                                          coords['visible_area'].map(lambda v: [(round(sb.field_length - p[0], 2),
                                                                                 round(sb.field_width - p[1], 2)) for p in v]),
                                          coords['visible_area'])

        return coords, events

    @staticmethod
    def _coords_test(coords: pd.DataFrame, events: pd.DataFrame):
        """"""
        coords_copy = coords.loc[coords['event'] != 'RefereeBallDrop']
        coords_copy['x1'] = sb.field_length - coords_copy['coord_x']
        coords_copy['y1'] = sb.field_width - coords_copy['coord_y']

        match_id = str(max(events['match_id']))

        # test to find actor duplicates or frames without actors in coords
        actors = coords_copy.loc[coords_copy['is_actor'] == True]
        no_actors = coords_copy.loc[~coords_copy['id'].isin(actors['id'])]

        actors = actors.groupby('id').size()
        many_actors_ids = set(actors[actors > 1].index)

        if len(many_actors_ids) > 0:
            print()
            print('many actors')
            print(coords.loc[coords['id'].isin(many_actors_ids)])
            print()

        assert len(many_actors_ids) == 0, "Duplicates in is_actor, match_id: " + str(match_id) + str(many_actors_ids)

        if no_actors.shape[0] != 0:
            print()
            print("number frames without actor:", no_actors['id'].nunique())
            print(coords.loc[coords['t'].isin(no_actors['t'])])
            print()

        assert no_actors.shape[0] == 0, "No actors in some frames"

        # there more than one gk in one team for one frame
        many_gks = coords_copy.loc[coords_copy['is_gk'] == True].groupby(['is_teammate', 'id']).size().reset_index()
        many_gks_ids = set(many_gks.loc[many_gks[0] > 1, 'id'])

        assert len(many_gks_ids) == 0, 'Duplicates in is_gk, match_id: ' + match_id + '' + str(many_gks_ids)

        # actor is gk but event player is not gk
        wrong_coords_gks = coords_copy.loc[(coords_copy['is_actor'] == True)
                                           & (coords_copy['is_gk'] == True)
                                           & (coords_copy['position'] != 'GK')]

        assert len(set(wrong_coords_gks['id'])) == 0, ("Wrong is_gk == True or is_actor == True "
                                                       + 'match_id: ' + match_id + ''
                                                       + str(set(wrong_coords_gks['id']))
                                                       + str(set(wrong_coords_gks['old_id'])))

        # actor is not gk, but events player is not gk
        wrong_coords_gks = coords.loc[(coords['is_actor'] == True)
                                      & (coords['is_gk'] == False)
                                      & (coords_copy['position'] == 'GK')]

        assert len(set(wrong_coords_gks['id'])) == 0, ("Wrong is_gk == False or is_actor == False "
                                                       + 'match_id: ' + match_id + ''
                                                       + str(set(wrong_coords_gks['id']))
                                                       + str(set(wrong_coords_gks['old_id'])))

    def _add_frames(self, coords: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
        """Should be called after to absolute.
        There are events with the same time, but for not all events there are frames.
        Add these frames."""

        coords['is_additional'] = False

        events = (events
                  .loc[:, ['id', 'is_home', 'minute', 'second', 't', 'event', 'old_id', 'ball_x', 'ball_y',
                           'is_duel_to_remove', 'player_id', 'position']]
                  .reset_index(drop=True)
                  .reset_index()
                  .rename(columns={'index': 'event_index'}))

        is_event_with_frame_id = events['id'].isin(set(coords['id']))
        is_event_with_frame_t = events['t'].isin(set(coords['t']))

        # for these ids we will recover frames
        events_with_t_without_frame = (events
                                       .loc[(~is_event_with_frame_id)
                                            & is_event_with_frame_t
                                            & (events['is_duel_to_remove'] == False)]
                                       .drop(columns=['event_index', 'is_duel_to_remove']))

        # leave only one frame for each t for optimization reason
        old_frame_ids = (coords
                         .loc[(coords['is_actor'] == True)
                              & (coords['t'].isin(events_with_t_without_frame['t']))]
                         .groupby('t')
                         ['id']
                         .min()
                         .to_dict())

        old_frames = coords.loc[coords['id'] == coords['t'].map(old_frame_ids)]

        # "new" id and other features are from events
        additional_frames = (old_frames
                             .loc[:, ['match_id', 'is_home', 'visible_area', 't', 'is_actor', 'is_gk', 'is_teammate', 'coord_x', 'coord_y']]
                             .rename(columns={'is_home': 'old_frame_is_home'})
                             .merge(events_with_t_without_frame, how='inner', on='t', validate='m:m'))

        if additional_frames.shape[0] == 0:
            return coords

        # if is_home is not the same need to change is_teammate
        masks = [(additional_frames['is_home'] != additional_frames['old_frame_is_home']) & (additional_frames['is_teammate'] == True),
                 (additional_frames['is_home'] != additional_frames['old_frame_is_home']) & (additional_frames['is_teammate'] == False)]

        additional_frames['is_teammate'] = np.select(masks, [False, True], default=additional_frames['is_teammate'])

        additional_frames = additional_frames.drop(columns='old_frame_is_home').reset_index(drop=True).reset_index()

        additional_frames['distance'] = ((additional_frames['coord_x'] - additional_frames['ball_x']) ** 2
                                         + (additional_frames['coord_y'] - additional_frames['ball_y']) ** 2)

        # the problem is sometimes the frames don't contain any teammates
        additional_frames = additional_frames.groupby('id').filter(lambda x: x['is_teammate'].any())

        actors = (additional_frames
                  .loc[additional_frames['is_teammate'] == True]
                  .sort_values(['id', 'distance'])
                  .drop_duplicates('id'))

        true_actor_indexes = set(actors['index'])

        additional_frames['is_actor'] = False
        additional_frames['is_actor'] = np.where(additional_frames['index'].isin(true_actor_indexes), True, additional_frames['is_actor'])

        additional_frames = additional_frames.drop(columns=['distance', 'player_id'])

        additional_frames['is_additional'] = True
        additional_frames['is_recovered_actor'] = False
        additional_frames = additional_frames.loc[:, coords.columns]
        additional_frames = self._recover_actors(additional_frames)
        additional_frames = self._drop_duplicated_actors(additional_frames)
        additional_frames = self._fix_gk_actors(additional_frames)
        assert coords.shape[1] == additional_frames.shape[1], "Wrong shapes"
        coords = pd.concat([coords, additional_frames])

        # update indexes
        coords = (coords
                  .merge(events.loc[:, ['id', 'event_index']], how='left', on='id', validate='m:1')
                  .sort_values(['event_index', 'is_actor', 'is_gk', 'is_teammate'], ascending=[True, False, False, False])
                  .drop(columns=['index', 'event_index'])
                  .reset_index(drop=True)
                  .reset_index())

        return coords

    @staticmethod
    def _drop_wrong_frames_with_same_time(coords: pd.DataFrame) -> pd.DataFrame:
        """Remove incorrectly labeled frames based on timing overlaps.

        There are two types of problematic frames:
        1) Frames without an actor, when another frame with the same timestamp (`t`) has an actor.
        2) 'IncompleteReceipt' events incorrectly labeled by StatsBomb, which occur at the same time as valid non-duel events.

        These removed frames will later be restored properly in `_add_frames`.
        """

        # drop frames without actor if there is the frame with the same t
        actor_ids = coords.loc[coords['is_actor'] == True, 'id']

        # frames with 't' values where there are actor frames
        correct_frames = coords[coords['id'].isin(actor_ids)]
        t_with_actors = correct_frames['t']

        # the wrong ids (those without an actor but sharing the same 't')
        wrong_ids = coords.loc[~coords['id'].isin(actor_ids) & coords['t'].isin(t_with_actors), 'id']

        # filter out the wrong frames
        coords = coords.loc[~coords['id'].isin(wrong_ids)]

        # find frames with IncompleteReceipt but with condition that there are frames with the same t
        incomplete_frames = coords.loc[coords['event'] == 'IncompleteReceipt']
        other_frames_ts = set(coords.loc[(coords['event'] != 'IncompleteReceipt')
                                         & (coords['is_duel_to_remove'] == False), 't'])

        wrong_ids = set(incomplete_frames.loc[incomplete_frames['t'].isin(other_frames_ts), 'id'])

        # column is_duel_for_remove is useless because frames with duels for remove will be dropped after removing events
        coords = coords.loc[~coords['id'].isin(wrong_ids)].drop(columns='is_duel_to_remove')

        return coords

    @staticmethod
    def _recover_actors(coords: pd.DataFrame) -> pd.DataFrame:
        """Some frames are without actors.
        Recover them based on the distance to the ball.
        Also, take into account the position of player."""

        coords['is_recovered_actor'] = False

        actors_ids = set(coords.loc[coords['is_actor'] == True, 'id'])

        no_actors_ids = set([i for i in coords['id'] if i not in actors_ids])

        teammates = coords.loc[coords['id'].isin(no_actors_ids)
                               & (coords['is_teammate'] == True)
                               & (((coords['is_gk'] == True)
                                   & (coords['position'] == 'GK'))
                                  | ((coords['is_gk'] == False)
                                     & (coords['position'] != 'GK'))), ['index', 'id', 'event', 'coord_x', 'coord_y', 'ball_x', 'ball_y']]

        teammates['distance'] = np.sqrt((teammates['coord_x'] - teammates['ball_x']) ** 2
                                        + (teammates['coord_y'] - teammates['ball_y']) ** 2)

        # separate logic for no ball events
        teammates = (teammates
                     .loc[((teammates['distance'] < 10)
                           & teammates['event'].isin({'IncompleteReceipt', 'FoulWon', 'AdvantageFoulWon'}))
                          | (teammates['distance'] < 5)]
                     .sort_values(['id', 'distance'])
                     .drop_duplicates('id'))

        recovered_indexes = set(teammates['index'])

        coords['is_actor'] = (coords['is_actor'] == True) | coords['index'].isin(recovered_indexes)
        coords['is_recovered_actor'] = (coords['is_recovered_actor'] == True) | coords['index'].isin(recovered_indexes)

        return coords

    @staticmethod
    def _drop_duplicated_actors(coords: pd.DataFrame) -> pd.DataFrame:
        """Some frames are without actors or contain multiple actors.
        Recover actors based on the distance to the ball and ensure only the nearest is marked as actor."""

        actors = coords.loc[coords['is_actor'] == True]

        actors_number = actors.groupby('id').size()
        many_actors_ids = set(actors_number[actors_number > 1].index)

        actors = coords.loc[coords['id'].isin(many_actors_ids)
                            & (coords['is_actor'] == True)
                            & (((coords['is_gk'] == True)
                                & (coords['position'] == 'GK'))
                               | ((coords['is_gk'] == False)
                                  & (coords['position'] != 'GK'))), ['index', 'id', 'event', 'coord_x', 'coord_y', 'ball_x', 'ball_y']]

        actors['distance'] = np.sqrt((actors['coord_x'] - actors['ball_x']) ** 2
                                     + (actors['coord_y'] - actors['ball_y']) ** 2)

        # if distance error is more than need to rotate
        true_actors = (actors
                       .loc[((actors['distance'] < 20) & actors['event'].isin({'IncompleteReceipt', 'FoulWon', 'AdvantageFoulWon'}))
                            | (actors['distance'] < 10)]
                       .sort_values(['id', 'distance'])
                       .drop_duplicates('id', keep='first'))

        coords.loc[coords['id'].isin(true_actors['id']), 'is_actor'] = False
        coords.loc[coords['index'].isin(true_actors['index']), 'is_actor'] = True
        coords.loc[coords['index'].isin(true_actors['index']), 'is_recovered_actor'] = True

        return coords

    @staticmethod
    def _fix_gk_actors(coords: pd.DataFrame) -> pd.DataFrame:
        """"""
        # actor is gk but event player is not gk
        # label for gk player who nearest to the goalies but not actor
        wrong_coords_gk_ids = coords.loc[(coords['is_actor'] == True)
                                         & (coords['is_gk'] == True)
                                         & (coords['position'] != 'GK'), 'id']

        # opponent gk should have the same label
        coords['is_gk'] = np.where(coords['id'].isin(wrong_coords_gk_ids) & (coords['is_teammate'] == True), False, coords['is_gk'])

        for frame_id in wrong_coords_gk_ids:
            # find gk among teammates
            teammates = coords.loc[(coords['id'] == frame_id)
                                   & (coords['is_teammate'] == True)
                                   & (coords['is_actor'] == False)]

            teammates['distance1'] = (teammates['coord_x'] - sb.x_max) ** 2 + (teammates['coord_y'] - sb.y_max / 2) ** 2
            teammates['distance2'] = (teammates['coord_x'] - sb.x_min) ** 2 + (teammates['coord_y'] - sb.y_min / 2) ** 2

            teammates['distance'] = teammates[['distance1', 'distance2']].min(axis=1)
            gk_index = teammates.loc[teammates['distance'] == teammates['distance'].min(), 'index'].max()

            coords.loc[coords['index'] == gk_index, 'is_gk'] = True

        # actor is not gk, but events player is not gk
        wrong_coords_gks = coords.loc[(coords['is_actor'] == True)
                                      & (coords['is_gk'] == False)
                                      & (coords['position'] == 'GK'), ['id', 'index']]

        coords['is_gk'] = np.where(coords['id'].isin(wrong_coords_gks['id']) & (coords['is_teammate'] == True), False, coords['is_gk'])
        coords['is_gk'] = np.where(coords['index'].isin(wrong_coords_gks['index']), True, coords['is_gk'])

        return coords

    @staticmethod
    def _huge_actor_ball_distance(coords: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
        """Fix bugs related to the distance between the ball (from events) and the actor in the coordinates.
        Call this at the end, as it directly modifies coordinates and may be risky."""

        # update after fixing
        coords = (coords
                  .drop(columns=['ball_x', 'ball_y', 'is_home', 'minute', 'second', 't', 'event', 'old_id'])
                  .merge(events.loc[:, ['id', 'is_home', 'minute', 'second', 't', 'event', 'old_id', 'ball_x', 'ball_y']],
                         how='inner', on='id', validate='m:1'))

        coords['ball_player_distance'] = np.sqrt((coords['ball_x'] - coords['coord_x']) ** 2
                                                 + (coords['ball_y'] - coords['coord_y']) ** 2)

        actor_ball_distance = (coords
                               .loc[coords['is_actor'] == True]
                               .groupby('id')
                               ['ball_player_distance']
                               .min()
                               .to_dict())

        min_ball_player_distance = (coords
                                    .loc[(coords['is_actor'] == False) & (coords['is_teammate'] == True)]
                                    .groupby('id')
                                    ['ball_player_distance']
                                    .min()
                                    .to_dict())

        coords['actor_ball_distance'] = coords['id'].map(actor_ball_distance)
        coords['min_ball_player_distance'] = coords['id'].map(min_ball_player_distance)

        # find wrong actor coordinates
        is_huge_actor_ball_distance = (
                (coords['is_actor'] == True)
                & (coords['actor_ball_distance'] > 20)
                & (~coords['event'].isin({'IncompleteReceipt', 'FoulWon', 'AdvantageFoulWon', 'Pressure'}))
                & (coords['min_ball_player_distance'] > 10)  # the condition that wrong are coordinates (not is_actor label)
        )

        is_huge_actor_ball_distance_throw_in = (
                (coords['is_actor'] == True)
                & (coords['event'] == 'Throw-in')
                & (coords['coord_y'].between(5, sb.field_width - 5))  # on the field
                & (coords['ball_y'].between(5, sb.field_width - 5) == False)  # near the side line
        )

        is_huge_actor_ball_distance_corner = (
                (coords['is_actor'] == True)
                & (coords['event'] == 'Corner')
                & (coords['coord_y'].between(5, sb.field_width - 5))  # on the field
                & (coords['coord_x'].between(5, sb.field_length - 5))  # on the field
                & (coords['ball_y'].between(5, sb.field_width - 5) == False)  # near the corner
                & (coords['ball_x'].between(5, sb.field_length - 5) == False)  # near the corner
        )

        is_huge_actor_ball_distance_goal_kick = (
                (coords['is_actor'] == True)
                & (coords['event'] == 'GoalKick')
                & (coords['coord_x'].between(11, sb.field_length - 11) == False)
                & (coords['ball_x'].between(11, sb.field_length - 11))  # near the corner
        )

        is_huge_error = (is_huge_actor_ball_distance
                         | is_huge_actor_ball_distance_throw_in
                         | is_huge_actor_ball_distance_corner
                         | is_huge_actor_ball_distance_goal_kick)

        coords['coord_x'] = np.where(is_huge_error, coords['ball_x'], coords['coord_x'])
        coords['coord_y'] = np.where(is_huge_error, coords['ball_y'], coords['coord_y'])

        coords = coords.drop(columns=['ball_x', 'ball_y', 'ball_player_distance', 'min_ball_player_distance', 'actor_ball_distance'])

        return coords

    def coords_preprocessing(self, coords: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """For one match_id"""

        coords = coords.merge(events.loc[:, ['id', 'is_home', 'minute', 'second', 't', 'event', 'ball_x', 'ball_y',
                                             'is_duel_to_remove', 'position']],
                              how='inner', on='id', validate='m:1')

        number_unique_t = coords.loc[coords['is_duel_to_remove'] == False, 't'].nunique()

        # firstly drop useless frames and relate coordinates to absolute
        # secondly recover actors

        coords = self._drop_wrong_frames_with_same_time(coords)
        coords = self._coords_coordinates_to_absolute(coords)
        coords = self._recover_actors(coords)
        coords = self._drop_duplicated_actors(coords)
        coords = self._fix_gk_actors(coords)
        coords = self._add_frames(coords, events)

        # drop is_duel_to_remove
        coords, events = self.fix_coords_coordinates(coords, events)

        assert number_unique_t <= coords['t'].nunique(), "Some important frames were dropped."

        # fix t and drop one touch events after fixing coordinates as they may contain useful frames
        events = self._fix_incomplete_recipient_time(events)
        events = self._one_touches(events)

        coords = coords.loc[coords['id'].isin(set(events['id']))]

        self._coords_test(coords, events)

        coords = self._huge_actor_ball_distance(coords, events)

        unknown_events = set(events['event'].unique()) - set(self.all_events)
        assert not unknown_events, f"Unknown events found: {unknown_events}"

        return coords, events

    def _one_match_preprocessing(self, coords: pd.DataFrame,
                                 events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Process one match in a single thread."""

        with threadpool_limits(limits=1, user_api='blas'):
            try:
                # better to call this before events_preprocessing
                # as _lineups_table_from_events remove some almost useless events

                events_copy = events.copy()
                lineup_positions, shifts = self._lineups_table_from_events(events_copy)
                events = self.events_preprocessing(events)
                coords, events = self.coords_preprocessing(coords, events)

                return coords, events, lineup_positions, shifts

            except Exception as ex:
                print(f"Error in _one_match_preprocessing: {ex}")
                traceback.print_exc()
                return None, None, None, None

    @staticmethod
    def _events_on_field_players(events: pd.DataFrame, shifts: pd.DataFrame) -> pd.DataFrame:
        """Table with ids from events and players who are on the field at that moment."""

        events_shifts = events.loc[:, ['match_id', 'id', 'period', 't']]
        shifts = (shifts
                  .loc[:, ['match_id', 'player_id', 'is_home', 'start_period', 'start_t', 'end_period', 'end_t']]
                  .sort_values(['match_id', 'is_home', 'start_period', 'start_t', 'end_t'])
                  .reset_index(drop=True))

        events_shifts = events_shifts.merge(shifts, on='match_id', how='left')

        # keep only players who were active at the time of the event
        is_active = (
                ((events_shifts['start_period'] < events_shifts['period'])
                 | ((events_shifts['start_period'] == events_shifts['period'])
                    & (events_shifts['start_t'] < events_shifts['t'])))
                & ((events_shifts['end_period'] > events_shifts['period'])
                   | ((events_shifts['end_period'] == events_shifts['period'])
                      & (events_shifts['end_t'] >= events_shifts['t'])))
        )

        events_shifts = events_shifts.loc[is_active, ['match_id', 'id', 'is_home', 'player_id']]

        return events_shifts

    @staticmethod
    def _players_info(events: pd.DataFrame, lineup_positions: pd.DataFrame) -> pd.DataFrame:
        """"""

        player_names = dict(zip(events['player_id'], events['player']))

        player_foots = events.loc[events['body_part'].isin({'LeftFoot', 'RightFoot'}), ['player_id', 'body_part']]

        player_foots['is_right_foot'] = (player_foots['body_part'] == 'RightFoot')

        player_foots = (player_foots
                        .groupby('player_id')
                        ['is_right_foot']
                        .mean()
                        .to_dict())

        # just in case, use both sources of positions
        events_positions = events.loc[:, ['match_id', 'player_id', 'position']]

        # only start players or after tactic changes, "tactics"-column from events table
        lineup_positions = lineup_positions.loc[:, ['match_id', 'player_id', 'position']]

        positions = pd.concat([events_positions, lineup_positions])

        total_matches = (positions
                         .loc[:, ['player_id', 'match_id']]
                         .drop_duplicates()
                         .groupby('player_id')
                         ['match_id']
                         .count()
                         .rename('#matches'))

        player_position_counts = (positions
                                  .drop_duplicates(['match_id', 'player_id', 'position'])
                                  .groupby(['player_id', 'position'])
                                  ['match_id']
                                  .count()
                                  .reset_index()
                                  .rename(columns={'match_id': 'position_count'}))

        # Merge to calculate percentage
        player_positions = player_position_counts.merge(total_matches, on='player_id')

        player_positions['position_percent'] = (player_positions['position_count'] / player_positions['#matches'])

        player_positions['name'] = player_positions['player_id'].map(player_names)
        player_positions['right_foot_percent'] = player_positions['player_id'].map(player_foots)

        players_info = (player_positions
                        .loc[:, ['player_id', 'name', '#matches', 'right_foot_percent', 'position', 'position_percent']]
                        .sort_values(['player_id', 'position_percent'], ascending=[True, False])
                        .drop_duplicates('player_id'))

        return players_info

    def _incomplete_receipts(self, events: pd.DataFrame) -> pd.DataFrame:
        """drop IncompleteReceipt events for more convenient processing"""

        # need to check if the pass is not related to an incomplete receipt
        # InjuryClearance is actually a bad case, but there are several cases like that
        is_incomplete_recipient = (events['event'] == 'IncompleteReceipt')

        control_actions = events.loc[events['event'].isin(self.pass_events)
                                     | is_incomplete_recipient
                                     | (events['event'] == 'InjuryClearance')]

        is_to_incomplete = ((control_actions['period'].shift(-1) == control_actions['period']) &
                            ((control_actions['t'].shift(-1) - control_actions['t']) < 50_000) &
                            (control_actions['event'].shift(-1) == 'IncompleteReceipt'))

        # number of passes to incomplete must match number of IncompleteReceipt events
        assert (is_incomplete_recipient.sum() == is_to_incomplete.sum()), "number of passes to incomplete is not the same as IncompleteReceipt"

        control_actions['incomplete_x'] = np.where(is_to_incomplete, control_actions['ball_x'].shift(-1), np.nan)
        control_actions['incomplete_y'] = np.where(is_to_incomplete, control_actions['ball_y'].shift(-1), np.nan)
        control_actions['incomplete_player_id'] = np.where(is_to_incomplete, control_actions['player_id'].shift(-1), np.nan)

        passes = control_actions.loc[is_to_incomplete]

        assert (passes['recipient_id'] != passes['incomplete_player_id']).sum() == 0, "recipient_id is different from incomplete_player_id"

        assert (passes['incomplete_x'].isna().sum() + passes['incomplete_y'].isna().sum() == 0), "NaNs in incomplete_x or incomplete_y"

        # merge incomplete receipt data back into events
        events = (events
                  .loc[events['event'] != 'IncompleteReceipt']
                  .merge(control_actions.loc[:, ['id', 'incomplete_x', 'incomplete_y']], how='left', on='id'))

        return events

    def _metrics_related_preprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """Calculate some features that help us in various tasks."""
        events = self._incomplete_receipts(events)
        events = self._current_score(events)
        events = self._possession(events)

        return events

    def preprocessing(self):
        """"""
        if self.is_matches_preprocessing:
            self.matches_preprocessing()
        if self.is_update_indexes:
            self._create_indexes()
        if self.is_new_raw_data:
            self.raw_data_json_to_feather()

        events = pd.read_feather(config.statsbomb['all_events'], columns=self.input_events_columns)
        coords = pd.read_feather(config.statsbomb['all_coords'])

        coords_list = []
        events_list = []
        lineup_positions_list = []
        shifts_list = []
        # one process is enough for 64 games
        all_coords, all_events = coords, events
        for match_id in tqdm(all_events['match_id'].unique(), desc='preprocessing'):
            match_coords, match_events, lineup_positions, lineups = self._one_match_preprocessing(
                all_coords.loc[all_coords['match_id'] == match_id], all_events.loc[all_events['match_id'] == match_id])
            coords_list.append(match_coords)
            events_list.append(match_events)
            lineup_positions_list.append(lineup_positions)
            shifts_list.append(lineups)

        coords = pd.concat(coords_list)
        events = pd.concat(events_list)
        lineup_positions = pd.concat(lineup_positions_list)
        shifts = pd.concat(shifts_list)

        del coords_list, events_list, lineup_positions_list, shifts_list
        gc.collect()

        events_players_on_field = self._events_on_field_players(events, shifts)
        players_info = self._players_info(events, lineup_positions)
        events = self._metrics_related_preprocessing(events)

        # the index as a column, index: the order of the events in the match, the network inputs sort by it
        events = events.reset_index()

        save_feather(events, config.statsbomb['preprocessed_events'])
        save_feather(coords, config.statsbomb['preprocessed_coords'])
        save_feather(lineup_positions, config.statsbomb['lineup_positions'])
        save_feather(shifts, config.statsbomb['shifts'])
        save_feather(events_players_on_field, config.statsbomb['events_players_on_field'])
        save_feather(players_info, config.statsbomb['players_info'])

        return coords, events
