from pathlib import Path

import orjson
import pandas as pd
from tqdm import tqdm

from config import config
from utils.functions import save_feather

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)


class ParseJsons(object):

    def __init__(self):
        self.game_ids = None

        # all keys in the raw_data
        self.raw_events_keys = ['gameId', 'gameEventId', 'possessionEventId', 'startTime', 'endTime', 'duration', 'eventTime',
                                'sequence', 'gameEvents', 'initialTouch', 'possessionEvents', 'fouls', 'grades', 'stadiumMetadata',
                                'homePlayers', 'awayPlayers', 'ball']

        self.raw_meta_keys = ['awayTeam', 'awayTeamKit', 'competition', 'date', 'endPeriod1', 'endPeriod2', 'halfPeriod',
                              'homeTeam', 'homeTeamKit', 'homeTeamStartLeft', 'homeTeamStartLeftExtraTime',
                              'id', 'period1', 'period2', 'season', 'stadium', 'startPeriod1', 'startPeriod2',
                              'week', 'fps', 'videoUrl']

        self.raw_rosters_keys = ['player', 'positionGroupType', 'shirtNumber', 'started', 'team']

        # after filtering, 'stadiumMetadata' is in meta.
        # frozenset for O(1) membership in the per-row filter (order not relied upon).
        self.events_keys = frozenset(['gameId', 'gameEventId', 'possessionEventId', 'eventTime', 'ball',
                                      'sequence', 'gameEvents', 'initialTouch', 'possessionEvents', 'fouls', 'grades',
                                      'homePlayers', 'awayPlayers'])

        self.meta_keys = ['id', 'date', 'fps', 'season', 'stadium', 'homeTeam', 'awayTeam', 'competition',
                          'period1', 'startPeriod1', 'endPeriod1', 'period2', 'startPeriod2', 'endPeriod2', 'halfPeriod',
                          'homeTeamStartLeft', 'homeTeamStartLeftExtraTime']

    def _get_game_ids(self):
        """Discover game ids from the raw event JSON filenames (stem = integer game_id)."""
        events_dir = Path(config.raw_data['pff']['events'])

        paths = sorted(events_dir.glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"No .json files found in {events_dir}")

        self.game_ids = [int(Path(path).stem) for path in paths]

    def load_events_from_json(self):
        """Load raw event JSONs (a list of event records per game), filter to the
        event keys, rename to snake_case ids, concat all games, write one feather."""
        events_list = []
        for game_id in tqdm(self.game_ids, desc='events parsing'):
            file_path = config.raw_data['pff']['events'] + '/' + str(game_id) + '.json'

            # orjson parses bytes (UTF-8 native) ~2x faster than json.load
            with open(file_path, "rb") as f:
                json_data = orjson.loads(f.read())

            game_events = []
            for row in json_data:
                row = {k: v for k, v in row.items() if k in self.events_keys}
                game_events.append(row)

            events = pd.DataFrame(game_events)

            events = events.rename(columns={'gameId': 'game_id',
                                            'gameEventId': 'game_event_id',
                                            'possessionEventId': 'event_id',
                                            'eventTime': 'event_time'})

            events_list.append(events)

        # ignore_index: to_feather requires a default RangeIndex, and per-game frames
        # each carry their own 0..n index — concat without this yields a non-default
        # index and the write raises.
        events = pd.concat(events_list, ignore_index=True)

        events['game_id'] = events['game_id'].astype('int32')

        save_feather(events, config.data['pff']['events'], compression_level=3)

    def load_meta_from_json(self) -> None:
        """Load per-game metadata JSONs, normalize period boundaries to int ms,
        flatten the stadium struct, concat all games, write one feather."""
        meta_list = []
        for game_id in self.game_ids:
            file_path = config.raw_data['pff']['meta'] + '/' + str(game_id) + '.json'
            with open(file_path, "rb") as f:
                json_data = orjson.loads(f.read())

            meta = pd.DataFrame(json_data)

            # NOTE: missing boundary -> -1 ms sentinel (fillna(-0.001)*1000, int-truncated).
            # Downstream consumers must treat -1 as "absent", not a real timestamp.
            for col in ['startPeriod1', 'endPeriod1', 'startPeriod2', 'endPeriod2']:
                meta[col] = (1000 * meta[col].fillna(-0.001)).to_numpy('int')

            meta['homeTeamStartLeftExtraTime'] = meta['homeTeamStartLeftExtraTime'].fillna(False)

            meta = (meta
                    .loc[:, self.meta_keys]
                    .rename(columns={'id': 'game_id',
                                     'startPeriod1': 'start_period1_ms',
                                     'endPeriod1': 'end_period1_ms',
                                     'startPeriod2': 'start_period2_ms',
                                     'endPeriod2': 'end_period2_ms',
                                     'homeTeamStartLeft': 'is_home_start_left',
                                     'homeTeamStartLeftExtraTime': 'is_home_start_left_extra_time'}))

            meta['pitch'] = meta['stadium'].map(lambda s: s['pitches'])
            meta['stadium_id'] = meta['stadium'].map(lambda s: s['id'])
            meta['stadium'] = meta['stadium'].map(lambda s: s['name'])

            meta_list.append(meta)

        meta = pd.concat(meta_list, ignore_index=True)

        meta['game_id'] = meta['game_id'].to_numpy('int')

        save_feather(meta, config.data['pff']['meta'])

    def load_rosters_from_json(self):
        """Flatten per-game roster JSONs (player/team structs -> id + name columns),
        concat all games, write one feather."""

        rosters_list = []
        for game_id in self.game_ids:
            file_path = config.raw_data['pff']['rosters'] + '/' + str(game_id) + '.json'
            with open(file_path, "rb") as f:
                json_data = orjson.loads(f.read())

            rosters = pd.DataFrame(json_data)

            rosters['player_id'] = rosters['player'].map(lambda p: p['id'])
            rosters['player'] = rosters['player'].map(lambda p: p['nickname'])

            rosters['team_id'] = rosters['team'].map(lambda p: p['id'])
            rosters['team'] = rosters['team'].map(lambda p: p['name'])

            rosters['game_id'] = game_id

            rosters = (rosters
                       .loc[:, ['game_id', 'team_id', 'team', 'player_id', 'player', 'positionGroupType', 'shirtNumber', 'started']]
                       .rename(columns={'positionGroupType': 'position',
                                        'shirtNumber': 'jersey',
                                        'started': 'is_start'}))

            rosters_list.append(rosters)

        rosters = pd.concat(rosters_list, ignore_index=True)

        # source stores ids/jersey as strings — cast to nullable int so downstream
        # joins compare on int, not str (a str/float == is silently False).
        for col in ['team_id', 'player_id', 'jersey']:
            rosters[col] = rosters[col].astype('Int64')

        save_feather(rosters, config.data['pff']['rosters'])

    def transform(self):
        """Discover game ids, then parse rosters, meta, and events to feather."""

        self._get_game_ids()

        self.load_rosters_from_json()
        self.load_meta_from_json()
        self.load_events_from_json()


