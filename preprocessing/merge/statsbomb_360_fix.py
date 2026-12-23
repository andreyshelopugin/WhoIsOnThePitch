import os

import numpy as np
import pandas as pd

from config import config
from utils.functions import save_feather


class StatsBomb360Fix(object):
    """Fixes the player locations of the PFF frames by StatsBomb. Reads intentions_raw, writes intentions.

    The actor, the column actor_fix:
        set_piece  a restart: to the StatsBomb point, not moving
        swap       > 10 m from the point and a teammate is there: the two exchange their ids
        flag       > 10 m and the whole frame does not match the 360: is_frame_broken, not used
        moved      > 10 m otherwise: to the StatsBomb point
        ok         not changed
    Then the wrong receivers, the mixed up opponents and the unseen goalkeepers.

    Example: Amrabat is 47.7 m from the point in PFF, a teammate is 1 m from it -> swap.
    """

    def __init__(self):

        self.path = config.data['pff']['intentions']
        self.raw_path = str(self.path).replace('.feather', '_raw.feather')
        self.matched_passes_path = 'data/pff_statsbomb_passes_wc2022.csv'

        # PffStatsBombPositions.passes_check, actions_check
        self.passes_check_path = 'experiments/results/call_pff_sb_360_check_54.csv'
        self.actions_check_path = 'experiments/results/call_pff_sb_actions_check.csv'

        # PffStatsBombLabels.receiver_relabels
        self.relabels_path = 'data/pff/pff_sb_relabels.feather'

        # PffStatsBombPositions.opponents_check, keepers_check
        self.opponent_swaps_path = 'data/pff/pff_sb_opponent_swaps.feather'
        self.keeper_moves_path = 'data/pff/pff_sb_keeper_moves.feather'

        self.keys = ['game_id', 'event_time', 'player_id']
        self.set_pieces = ['Corner', 'Throw-in', 'Free Kick', 'Goal Kick', 'Kick Off']

        # metres: the actor is far from the StatsBomb point, a teammate is at it
        self.max_actor_distance, self.swap_radius = 10.0, 3.0

        # the share of the players with a 360 player nearby
        self.min_frame_ok = 0.7

        # the velocity of a moved actor: his previous event at most so long ago, seconds; not faster than, m/s
        self.max_velocity_gap, self.max_speed = 3.0, 10.0

        self.goal_x, self.goal_half_width = 52.5, 3.66

    def _actor_fixes(self) -> pd.DataFrame:
        """The fix and the StatsBomb point of every matched action."""
        types = pd.read_csv(self.matched_passes_path, usecols=self.keys + ['sb_type']).drop_duplicates(self.keys)

        passes = pd.read_csv(self.passes_check_path).merge(types, on=self.keys, how='left', validate='1:1')
        actions = pd.read_csv(self.actions_check_path)

        checks = pd.concat([passes, actions]).drop_duplicates(self.keys)

        is_set_piece = checks['sb_type'].isin(self.set_pieces)
        is_far = checks['d_actor'] > self.max_actor_distance

        is_teammate_there = ((checks['start_gap'] <= self.swap_radius)
                             & (checks['start_id'] != checks['player_id'])
                             & (checks['start_visible'] == True))

        is_swap = is_teammate_there & (checks['frame_ok'] >= self.min_frame_ok)
        is_broken = checks['frame_ok'] < self.min_frame_ok

        checks['actor_fix'] = np.select([is_set_piece, ~is_far, is_swap, is_broken],
                                        ['set_piece', 'ok', 'swap', 'flag'], default='moved')

        # from the centre, the actor attacks to the right
        checks['point_x'] = checks['sign_x'] * (checks['sb_x'] - 52.5)
        checks['point_y'] = checks['sign_y'] * (checks['sb_y'] - 34)

        return checks[self.keys + ['actor_fix', 'point_x', 'point_y', 'start_id']]

    @staticmethod
    def _find(players: list[dict], player_id: float) -> dict | None:
        """The player of the frame, None if he is not there."""
        return next((player for player in players if player['player_id'] == player_id), None)

    def _exchange_ids(self, players: list[dict], first_id: int, second_id: int) -> list[dict] | None:
        """The frame where the two players exchanged their ids, None if one of them is not there."""
        players = [dict(player) for player in players]
        first, second = self._find(players, first_id), self._find(players, second_id)

        if first is None or second is None:
            return None

        first['player_id'], second['player_id'] = second_id, first_id

        return players

    def _previous_velocity(self, data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """The velocity from the previous event of the player to the StatsBomb point, NaN if it is not clean.

        From the past only, never from the future.
        """
        columns = ['period', 'event_time', 'actor_x_frame', 'actor_y_frame', 'actor_fix']

        previous = data.sort_values(['game_id', 'player_id', 'event_time']).groupby(['game_id', 'player_id'])[columns].shift()
        previous = previous.reindex(data.index)

        seconds = data['event_time'] - previous['event_time']

        v_x = (data['point_x'] - previous['actor_x_frame']) / seconds
        v_y = (data['point_y'] - previous['actor_y_frame']) / seconds

        is_clean = ((previous['period'] == data['period'])
                    & (previous['actor_fix'] == 'ok')
                    & (seconds > 0)
                    & (seconds <= self.max_velocity_gap)
                    & (np.hypot(v_x, v_y) <= self.max_speed))

        return v_x.where(is_clean), v_y.where(is_clean)

    @staticmethod
    def _place_actor(data: pd.DataFrame, x: pd.Series, y: pd.Series, v_x: pd.Series, v_y: pd.Series) -> pd.DataFrame:
        """The new location and velocity of the actor; actor_x and actor_y shift by as much as the frame."""
        old_x, old_y = data['actor_x_frame'].astype('float64'), data['actor_y_frame'].astype('float64')

        is_fixed = data['actor_fix'].isin(['set_piece', 'swap', 'moved'])

        return data.assign(actor_x=data['actor_x'].where(~is_fixed, data['actor_x'] + (x - old_x)),
                           actor_y=data['actor_y'].where(~is_fixed, data['actor_y'] + (y - old_y)),
                           actor_x_frame=x, actor_y_frame=y, actor_v_x=v_x, actor_v_y=v_y)

    def _fix_actors(self, data: pd.DataFrame) -> pd.DataFrame:
        """The actor at the StatsBomb point: he is moved there or takes the id of the teammate who is there."""
        is_set_piece, is_moved = data['actor_fix'] == 'set_piece', data['actor_fix'] == 'moved'
        is_to_point = is_set_piece | is_moved

        frame = data[['actor_x_frame', 'actor_y_frame', 'actor_v_x', 'actor_v_y']].astype('float64')
        frame.columns = ['x', 'y', 'v_x', 'v_y']

        previous_v_x, previous_v_y = self._previous_velocity(data)

        frame['x'] = frame['x'].where(~is_to_point, data['point_x'])
        frame['y'] = frame['y'].where(~is_to_point, data['point_y'])

        frame['v_x'] = frame['v_x'].where(~is_moved, previous_v_x.fillna(frame['v_x'])).where(~is_set_piece, 0.0)
        frame['v_y'] = frame['v_y'].where(~is_moved, previous_v_y.fillna(frame['v_y'])).where(~is_set_piece, 0.0)

        for row in data.loc[is_to_point].itertuples():
            players = [dict(player) for player in row.frame_offensive_players]
            actor = self._find(players, row.player_id)

            if actor is not None:
                actor.update(frame.loc[row.Index])

            data.at[row.Index, 'frame_offensive_players'] = players

        for row in data.loc[data['actor_fix'] == 'swap'].itertuples():
            players = self._exchange_ids(row.frame_offensive_players, row.player_id, row.start_id)

            if players is not None:
                actor = self._find(players, row.player_id)

                frame.loc[row.Index] = [actor[column] for column in frame]
                data.at[row.Index, 'frame_offensive_players'] = players

        return self._place_actor(data, **frame)

    def _relabel_targets(self, data: pd.DataFrame, relabels: pd.DataFrame) -> pd.DataFrame:
        """The passes with a wrong receiver: the ids exchanged in the frame (swap), or no receiver (flag)."""
        moment = ['game_id', 'event_time']

        flagged = relabels.loc[relabels['fix'] == 'flag', moment]
        swaps = relabels.loc[relabels['fix'] == 'swap', moment + ['old_id', 'new_id']]

        moments = pd.MultiIndex.from_frame(data[moment])
        data['is_target_broken'] = moments.isin(pd.MultiIndex.from_frame(flagged))

        rows = data[moment].reset_index().merge(swaps, on=moment, validate='m:m').set_index('index')

        for row in rows.itertuples():
            players = self._exchange_ids(data.at[row.Index, 'frame_offensive_players'], row.old_id, row.new_id)

            if players is not None:
                data.at[row.Index, 'frame_offensive_players'] = players
                data.at[row.Index, 'is_frame_relabelled'] = True

        return data

    def _relabel_actors(self, data: pd.DataFrame, relabels: pd.DataFrame) -> pd.DataFrame:
        """The next events of a wrong receiver belong to the right one.

        swap: the ids are mixed up in the frame too. relabel: only the name of the event, the actor stands elsewhere.
        """
        relabels = (relabels
                    .rename(columns={'old_id': 'player_id'})
                    .drop_duplicates(self.keys)
                    .loc[:, self.keys + ['new_id', 'fix']])

        rows = data.reset_index().merge(relabels, on=self.keys, validate='m:1').set_index('index')

        for row in rows.itertuples():
            if row.fix == 'swap':
                players = self._exchange_ids(row.frame_offensive_players, row.player_id, row.new_id)

                if players is None:
                    continue

                data.at[row.Index, 'frame_offensive_players'] = players

            else:
                receiver = self._find(row.frame_offensive_players, row.new_id)

                if receiver is None or receiver['x'] is None:
                    continue

                data.at[row.Index, 'actor_x'] = row.actor_x + receiver['x'] - row.actor_x_frame
                data.at[row.Index, 'actor_y'] = row.actor_y + receiver['y'] - row.actor_y_frame
                data.at[row.Index, 'actor_x_frame'] = receiver['x']
                data.at[row.Index, 'actor_y_frame'] = receiver['y']
                data.at[row.Index, 'actor_v_x'] = receiver['v_x']
                data.at[row.Index, 'actor_v_y'] = receiver['v_y']

            data.at[row.Index, 'player_id'] = row.new_id
            data.at[row.Index, 'actor_relabel'] = row.fix
            data.at[row.Index, 'is_frame_relabelled'] = True

        return data

    def _relabel_receivers(self, data: pd.DataFrame) -> pd.DataFrame:
        """Applies PffStatsBombLabels.receiver_relabels to the pass and to the next events of the wrong receiver.

        Example: Süle to Sané, PFF says Gnabry -> the next events belong to Sané.
        """
        relabels = pd.read_feather(self.relabels_path)

        data = data.assign(actor_relabel='none', is_frame_relabelled=False)

        data = self._relabel_targets(data, relabels.loc[relabels['kind'] == 'target'])

        return self._relabel_actors(data, relabels.loc[relabels['kind'] == 'actor'])

    def _swap_opponents(self, data: pd.DataFrame) -> pd.DataFrame:
        """Exchanges the ids of the opponents found by PffStatsBombPositions.opponents_check.

        Example: the presser is 24 m away in PFF, another opponent is 1.4 m from the passer -> their ids are exchanged.
        """
        swaps = pd.read_feather(self.opponent_swaps_path, columns=['intention_id', 'opponent_id', 'nearest_id'])

        rows = data[['intention_id', 'frame_defensive_players']].reset_index()
        rows = rows.merge(swaps, on='intention_id', validate='1:1').set_index('index')

        for row in rows.itertuples():
            players = self._exchange_ids(row.frame_defensive_players, row.opponent_id, row.nearest_id)

            if players is not None:
                data.at[row.Index, 'frame_defensive_players'] = players
                data.at[row.Index, 'is_frame_relabelled'] = True

        return data

    def _move_keepers(self, data: pd.DataFrame) -> pd.DataFrame:
        """Moves the unseen goalkeepers to the goalkeeper of the 360 frame; not moving, marked as seen.

        Example: PFF puts him 14 m off his line, the 360 frame 4 m -> 4 m.
        """
        moves = pd.read_feather(self.keeper_moves_path).rename(columns={'player_id': 'keeper_id'})
        moves = moves[['intention_id', 'keeper_id', 'is_own_keeper', 'point_x', 'point_y']]

        for move in moves.itertuples():
            side = 'frame_offensive_players' if move.is_own_keeper else 'frame_defensive_players'

            for index in data.index[data['intention_id'] == move.intention_id]:
                players = [dict(player) for player in data.at[index, side]]
                keeper = self._find(players, move.keeper_id)

                if keeper is None or keeper['is_visible']:
                    continue

                keeper.update(x=move.point_x, y=move.point_y, v_x=0.0, v_y=0.0, a_x=0.0, a_y=0.0, is_visible=True)

                data.at[index, side] = players
                data.at[index, 'is_frame_relabelled'] = True

        return data

    def _goal_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """The speed and the goal features again, as in IntentionPreprocessor._geometry_features."""
        x = data['actor_x_frame'].astype('float64').fillna(data['actor_x'].astype('float64')).to_numpy()
        y = data['actor_y_frame'].astype('float64').fillna(data['actor_y'].astype('float64')).to_numpy()

        dx = self.goal_x - x
        left_y, right_y = self.goal_half_width - y, -self.goal_half_width - y

        with np.errstate(invalid='ignore', divide='ignore'):
            cosine = (dx * dx + left_y * right_y) / (np.hypot(dx, left_y) * np.hypot(dx, right_y))

        return data.assign(actor_speed=np.hypot(data['actor_v_x'].astype('float64'), data['actor_v_y'].astype('float64')),
                           goal_distance=np.hypot(dx, y),
                           goal_bearing=np.arctan2(y, dx),
                           goal_visible_angle=np.arccos(np.clip(cosine, -1.0, 1.0)))

    def _update_prev_distance(self, data: pd.DataFrame, raw_x: pd.Series, raw_y: pd.Series) -> pd.DataFrame:
        """Updates prev_action_distance by how much the fix changed the distance to the previous action.

        The other team attacks the other way, its locations are turned by 180 degrees.
        """
        events = data[self.keys + ['period', 'team_id']].assign(x=data['actor_x_frame'], y=data['actor_y_frame'],
                                                                raw_x=raw_x, raw_y=raw_y)

        events = events.drop_duplicates(self.keys).sort_values(['game_id', 'event_time'])
        previous = events.groupby(['game_id', 'period']).shift()

        is_same_team = events['team_id'] == previous['team_id']
        sign = np.where(is_same_team, -1.0, 1.0)

        distance = np.hypot(events['x'] + sign * previous['x'], events['y'] + sign * previous['y'])
        raw_distance = np.hypot(events['raw_x'] + sign * previous['raw_x'], events['raw_y'] + sign * previous['raw_y'])

        events['change'] = (distance - raw_distance).fillna(0.0)

        change = data[self.keys].merge(events[self.keys + ['change']], on=self.keys, how='left', validate='m:1')['change']

        return data.assign(prev_action_distance=data['prev_action_distance'] + change.fillna(0.0).to_numpy())

    def transform(self):
        """Applies all the fixes to intentions_raw and writes intentions."""
        data = pd.read_feather(self.raw_path)

        raw_x, raw_y = data['actor_x_frame'].astype('float64'), data['actor_y_frame'].astype('float64')

        data = data.merge(self._actor_fixes(), on=self.keys, how='left', validate='m:1')

        data['actor_fix'] = data['actor_fix'].fillna('ok')
        data['is_frame_broken'] = data['actor_fix'] == 'flag'

        data = self._fix_actors(data).drop(columns=['point_x', 'point_y', 'start_id'])
        data = self._relabel_receivers(data)

        # the first time they are not checked yet
        if os.path.exists(self.opponent_swaps_path):
            data = self._swap_opponents(data)

        if os.path.exists(self.keeper_moves_path):
            data = self._move_keepers(data)

        data = self._goal_features(data)
        data = self._update_prev_distance(data, raw_x, raw_y)

        save_feather(data, self.path)

        print(f"{len(data):,} intentions, the actors {data['actor_fix'].value_counts().to_dict()}, "
              f"the next events of a wrong receiver {(data['actor_relabel'] != 'none').sum():,}, "
              f"no receiver {data['is_target_broken'].sum():,}, other ids or keepers {data['is_frame_relabelled'].sum():,} "
              f"-> {self.path}")
