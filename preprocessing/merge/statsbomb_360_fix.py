import os
import shutil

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
        self.passes_check_path = 'experiments/results/call_pff_sb_360_check_54.csv'
        self.actions_check_path = 'experiments/results/call_pff_sb_actions_check.csv'
        self.matched_passes_path = 'data/pff_statsbomb_passes_wc2022.csv'
        # from PffStatsBombLabels.receiver_relabels
        self.relabels_path = 'data/pff/pff_sb_relabels.feather'
        # from PffStatsBombPositions.opponents_check
        self.opponent_swaps_path = 'data/pff/pff_sb_opponent_swaps.feather'
        # from PffStatsBombPositions.keepers_check
        self.keeper_moves_path = 'data/pff/pff_sb_keeper_moves.feather'

        self.keys = ['game_id', 'event_time', 'player_id']
        self.set_pieces = ['Corner', 'Throw-in', 'Free Kick', 'Goal Kick', 'Kick Off']

        self.max_actor_distance = 10.0
        self.swap_radius = 3.0
        self.min_frame_ok = 0.7
        self.max_velocity_gap = 3.0
        self.max_speed = 10.0

    def _actor_fixes(self) -> pd.DataFrame:
        """The fix and the StatsBomb point of every matched action."""
        passes = pd.read_csv(self.passes_check_path)
        types = pd.read_csv(self.matched_passes_path, usecols=self.keys + ['sb_type']).drop_duplicates(self.keys)
        passes = passes.merge(types, on=self.keys, how='left', validate='1:1')
        actions = pd.read_csv(self.actions_check_path)
        actions['sb_type'] = actions['sb_event']
        columns = self.keys + ['sb_x', 'sb_y', 'sign_x', 'sign_y', 'sb_type', 'd_actor', 'start_id', 'start_gap',
                               'start_visible', 'frame_ok']
        checks = pd.concat([passes[columns], actions[columns]]).drop_duplicates(self.keys).reset_index(drop=True)

        is_far = checks['d_actor'] > self.max_actor_distance
        is_frame_ok = checks['frame_ok'] >= self.min_frame_ok
        is_swap = (is_far & is_frame_ok & (checks['start_gap'] <= self.swap_radius)
                   & (checks['start_id'] != checks['player_id'])
                   & checks['start_visible'].astype('boolean').fillna(False).to_numpy(dtype=bool))

        checks['actor_fix'] = np.select([checks['sb_type'].isin(self.set_pieces), ~is_far, is_swap,
                                         checks['frame_ok'] < self.min_frame_ok],
                                        ['set_piece', 'ok', 'swap', 'flag'], default='moved')

        # the StatsBomb point in the actor's frame (the centre 0, x along his attack)
        checks['point_x'] = checks['sign_x'] * (checks['sb_x'] - 52.5)
        checks['point_y'] = checks['sign_y'] * (checks['sb_y'] - 34.0)
        print(f"{len(checks):,} matched actions: {checks['actor_fix'].value_counts().to_dict()}")
        return checks

    @staticmethod
    def _swap_actor(row, start_id: float) -> tuple:
        """The actor and the teammate at the StatsBomb point exchange their ids."""
        players = [dict(p) for p in row.frame_offensive_players]
        actor = [i for i, p in enumerate(players) if p['player_id'] == row.player_id]
        other = [i for i, p in enumerate(players) if p['player_id'] == start_id]
        if not other:
            return row.frame_offensive_players, row.actor_x_frame, row.actor_y_frame, row.actor_v_x, row.actor_v_y
        mate = players[other[0]]
        if actor:
            players[actor[0]]['player_id'] = start_id
        mate['player_id'] = row.player_id
        return players, mate['x'], mate['y'], mate['v_x'], mate['v_y']

    @staticmethod
    def _move_actor(row, x: float, y: float, v_x: float, v_y: float) -> list:
        """The actor of the frame moved to the point."""
        players = [dict(p) for p in row.frame_offensive_players]
        for p in players:
            if p['player_id'] == row.player_id:
                p['x'], p['y'], p['v_x'], p['v_y'] = x, y, v_x, v_y
        return players

    def _relabel_receivers(self, data: pd.DataFrame) -> pd.DataFrame:
        """Applies PffStatsBombLabels.receiver_relabels to the pass and to the next events of the wrong receiver.

        Example: Süle to Sané, PFF says Gnabry -> the next events belong to Sané.
        """
        relabels = pd.read_feather(self.relabels_path)
        data['actor_relabel'] = 'none'
        # the original PFF actor: the network joins the pass target by him
        if 'actor_id_raw' not in data.columns:
            data['actor_id_raw'] = data['player_id']
        data['is_frame_relabelled'] = False
        data['is_target_broken'] = False
        broken = relabels.loc[(relabels['kind'] == 'target') & (relabels['fix'] == 'flag'), ['game_id', 'event_time']]
        is_broken = pd.MultiIndex.from_frame(data[['game_id', 'event_time']]).isin(pd.MultiIndex.from_frame(broken))
        data['is_target_broken'] = is_broken

        # swap: the ids are exchanged in the frame of the pass too
        swaps = relabels.loc[(relabels['kind'] == 'target') & (relabels['fix'] == 'swap')]
        swapped = 0
        for s in swaps.itertuples():
            for k in np.flatnonzero(((data['game_id'] == s.game_id) & (data['event_time'] == s.event_time)).to_numpy()):
                players = [dict(p) for p in data.iat[k, data.columns.get_loc('frame_offensive_players')]]
                old = [p for p in players if p['player_id'] == s.old_id]
                new = [p for p in players if p['player_id'] == s.new_id]
                if old and new:
                    old[0]['player_id'], new[0]['player_id'] = s.new_id, s.old_id
                    data.iat[k, data.columns.get_loc('frame_offensive_players')] = players
                    data.iat[k, data.columns.get_loc('is_frame_relabelled')] = True
                    swapped += 1

        print(f'the pass frames with the receiver ids swapped: {swapped}')
        actors = relabels.loc[relabels['kind'] == 'actor'].rename(columns={'old_id': 'player_id'})
        rows = len(data)
        actors = actors.drop_duplicates(['game_id', 'event_time', 'player_id'])
        data = data.merge(actors[['game_id', 'event_time', 'player_id', 'new_id', 'fix']], on=self.keys, how='left', validate='m:1')

        assert len(data) == rows, 'the relabels duplicated rows'

        moved = 0
        for k in np.flatnonzero(data['new_id'].notna().to_numpy()):
            row = data.iloc[k]
            players = [dict(p) for p in row['frame_offensive_players']]
            old = [p for p in players if p['player_id'] == row['player_id']]
            new = [p for p in players if p['player_id'] == row['new_id']]
            if row['fix'] == 'swap' and old and new:
                old[0]['player_id'], new[0]['player_id'] = row['new_id'], row['player_id']
            elif row['fix'] == 'relabel' and new and new[0]['x'] is not None:
                # actor_x / actor_y follow the frame, as in transform
                data.iat[k, data.columns.get_loc('actor_x')] = row['actor_x'] + new[0]['x'] - row['actor_x_frame']
                data.iat[k, data.columns.get_loc('actor_y')] = row['actor_y'] + new[0]['y'] - row['actor_y_frame']
                data.iat[k, data.columns.get_loc('actor_x_frame')] = new[0]['x']
                data.iat[k, data.columns.get_loc('actor_y_frame')] = new[0]['y']
                data.iat[k, data.columns.get_loc('actor_v_x')] = new[0]['v_x']
                data.iat[k, data.columns.get_loc('actor_v_y')] = new[0]['v_y']
                moved += 1
            else:
                continue
            data.iat[k, data.columns.get_loc('frame_offensive_players')] = players
            data.iat[k, data.columns.get_loc('player_id')] = row['new_id']
            data.iat[k, data.columns.get_loc('actor_relabel')] = row['fix']
            data.iat[k, data.columns.get_loc('is_frame_relabelled')] = True
        print(f"the receivers relabelled: {data['actor_relabel'].value_counts().to_dict()} ({moved} moved to the recipient's "
              f"spot); passes with no telling receiver: {int(data['is_target_broken'].sum())}")
        return data.drop(columns=['new_id', 'fix'])

    def _swap_opponents(self, data: pd.DataFrame) -> pd.DataFrame:
        """Exchanges the ids of the opponents found by PffStatsBombPositions.opponents_check.

        Example: the presser is 24 m away in PFF, another opponent is 1.4 m from the passer -> their ids are exchanged.
        """
        if not os.path.exists(self.opponent_swaps_path):
            print(f'no {self.opponent_swaps_path}: the opponents are left as PFF has them')
            return data
        swaps = pd.read_feather(self.opponent_swaps_path).set_index('intention_id')
        column = data.columns.get_loc('frame_defensive_players')
        relabelled = data.columns.get_loc('is_frame_relabelled')
        done = 0
        for k in np.flatnonzero(data['intention_id'].isin(swaps.index).to_numpy()):
            swap = swaps.loc[data['intention_id'].iat[k]]
            players = [dict(p) for p in data.iat[k, column]]
            named = [p for p in players if p['player_id'] == swap['opponent_id']]
            near = [p for p in players if p['player_id'] == swap['nearest_id']]
            if not named or not near:
                continue
            named[0]['player_id'], near[0]['player_id'] = near[0]['player_id'], named[0]['player_id']
            data.iat[k, column] = players
            data.iat[k, relabelled] = True
            done += 1
        print(f'the opponents with the ids exchanged: {done:,} frames of {len(swaps):,}')
        return data

    def _move_keepers(self, data: pd.DataFrame) -> pd.DataFrame:
        """Moves the unseen goalkeepers to the goalkeeper of the 360 frame; not moving, marked as seen.

        Example: PFF puts him 14 m off his line, the 360 frame 4 m -> 4 m.
        """
        if not os.path.exists(self.keeper_moves_path):
            print(f'no {self.keeper_moves_path}: the keepers are left as PFF has them')
            return data
        moves = pd.read_feather(self.keeper_moves_path).set_index('intention_id')
        relabelled = data.columns.get_loc('is_frame_relabelled')
        done = 0
        for k in np.flatnonzero(data['intention_id'].isin(moves.index).to_numpy()):
            move = moves.loc[data['intention_id'].iat[k]]
            column = data.columns.get_loc('frame_offensive_players' if move['is_own_keeper']
                                          else 'frame_defensive_players')
            players = [dict(p) for p in data.iat[k, column]]
            keeper = [p for p in players if p['player_id'] == move['player_id'] and not p['is_visible']]
            if not keeper:
                continue
            keeper[0].update(x=float(move['point_x']), y=float(move['point_y']), v_x=0.0, v_y=0.0, a_x=0.0, a_y=0.0,
                             is_visible=True)
            data.iat[k, column] = players
            data.iat[k, relabelled] = True
            done += 1
        print(f'the estimated keepers moved to the 360 keeper: {done:,} frames of {len(moves):,}')
        return data

    @staticmethod
    def _goal_features(data: pd.DataFrame) -> pd.DataFrame:
        """The speed and the goal features again, as in IntentionPreprocessor._geometry_features."""
        goal_x, goal_half_width = 52.5, 3.66
        x = data['actor_x_frame'].astype('float64').fillna(data['actor_x'].astype('float64')).to_numpy()
        y = data['actor_y_frame'].astype('float64').fillna(data['actor_y'].astype('float64')).to_numpy()
        data['actor_speed'] = np.hypot(data['actor_v_x'].astype('float64'), data['actor_v_y'].astype('float64'))
        dx = goal_x - x
        data['goal_distance'] = np.hypot(dx, y)
        data['goal_bearing'] = np.arctan2(y, dx)
        left_y, right_y = goal_half_width - y, -goal_half_width - y
        with np.errstate(invalid='ignore', divide='ignore'):
            cosine = (dx * dx + left_y * right_y) / (np.hypot(dx, left_y) * np.hypot(dx, right_y))
        data['goal_visible_angle'] = np.arccos(np.clip(cosine, -1.0, 1.0))
        return data

    @staticmethod
    def _update_prev_distance(data: pd.DataFrame, raw_x: np.ndarray, raw_y: np.ndarray) -> pd.DataFrame:
        """Updates prev_action_distance by how much the fix changed the distance to the previous action.

        The other team attacks the other way, its locations are turned by 180 degrees.
        """
        events = data[['game_id', 'period', 'event_time', 'player_id', 'team_id']].assign(
            x=data['actor_x_frame'].astype('float64'), y=data['actor_y_frame'].astype('float64'), x0=raw_x, y0=raw_y)
        events = events.drop_duplicates(['game_id', 'event_time', 'player_id']).sort_values(['game_id', 'event_time'])
        before = events.groupby(['game_id', 'period']).shift(1)
        same = (events['team_id'] == before['team_id']).to_numpy()
        sign = np.where(same, -1.0, 1.0)

        def distance(x, y, px, py):
            return np.hypot(x + sign * px, y + sign * py)

        change = (distance(events['x'], events['y'], before['x'], before['y'])
                  - distance(events['x0'], events['y0'], before['x0'], before['y0']))
        change = pd.Series(np.nan_to_num(change), index=pd.MultiIndex.from_frame(events[['game_id', 'event_time', 'player_id']]))
        key = pd.MultiIndex.from_frame(data[['game_id', 'event_time', 'player_id']])
        moved = change.reindex(key).fillna(0.0).to_numpy()
        data['prev_action_distance'] = data['prev_action_distance'] + moved
        print(f'prev_action_distance moved on {int((np.abs(moved) > 0.01).sum()):,} rows, '
              f'median |change| {np.median(np.abs(moved[np.abs(moved) > 0.01])):.1f} m')
        return data

    def transform(self):
        """Applies all the fixes to intentions_raw and writes intentions."""
        if not os.path.exists(self.raw_path):
            shutil.copyfile(self.path, self.raw_path)
            print(f'the raw PFF kept: {self.raw_path}')

        data = pd.read_feather(self.raw_path)
        raw_x = data['actor_x_frame'].to_numpy(dtype='float64').copy()
        raw_y = data['actor_y_frame'].to_numpy(dtype='float64').copy()
        checks = self._actor_fixes()
        rows = len(data)
        data = data.merge(checks[self.keys + ['actor_fix', 'point_x', 'point_y', 'start_id']], on=self.keys, how='left', validate='m:1')
        assert len(data) == rows, 'the checks duplicated rows'
        data['actor_fix'] = data['actor_fix'].fillna('ok')

        # the velocity of a moved actor: from his previous location, never from the future
        order = data.sort_values(['game_id', 'player_id', 'event_time']).index
        previous = data.loc[order, ['game_id', 'player_id', 'period', 'event_time', 'actor_x_frame', 'actor_y_frame',
                                    'actor_fix']].groupby(['game_id', 'player_id']).shift(1)
        previous = previous.reindex(data.index)
        dt = data['event_time'] - previous['event_time']
        is_clean_before = ((previous['period'] == data['period']) & (dt > 0) & (dt <= self.max_velocity_gap)
                           & (previous['actor_fix'] == 'ok')).to_numpy()
        v_x = (data['point_x'] - previous['actor_x_frame']) / dt
        v_y = (data['point_y'] - previous['actor_y_frame']) / dt
        speed = np.hypot(v_x, v_y)
        is_clean_before = is_clean_before & (speed <= self.max_speed).to_numpy()

        players, xs, ys, vxs, vys = [], [], [], [], []
        for k, row in enumerate(data.itertuples()):
            fix = row.actor_fix
            if fix == 'swap':
                frame, x, y, vx, vy = self._swap_actor(row, row.start_id)
            elif fix in ('set_piece', 'moved'):
                x, y = row.point_x, row.point_y
                if fix == 'set_piece':
                    vx, vy = 0.0, 0.0
                elif is_clean_before[k]:
                    vx, vy = v_x.iat[k], v_y.iat[k]
                else:
                    vx, vy = row.actor_v_x, row.actor_v_y
                frame = self._move_actor(row, x, y, vx, vy)
            else:
                frame, x, y, vx, vy = row.frame_offensive_players, row.actor_x_frame, row.actor_y_frame, row.actor_v_x, row.actor_v_y
            players.append(frame)
            xs.append(x)
            ys.append(y)
            vxs.append(vx)
            vys.append(vy)

        is_fixed = data['actor_fix'].isin(['set_piece', 'swap', 'moved']).to_numpy()
        shift_x = np.asarray(xs, dtype='float64') - data['actor_x_frame'].to_numpy(dtype='float64')
        shift_y = np.asarray(ys, dtype='float64') - data['actor_y_frame'].to_numpy(dtype='float64')
        print(f'the actor shifted: median {np.nanmedian(np.hypot(shift_x, shift_y)[is_fixed]):.1f} m on '
              f'{int(is_fixed.sum()):,} rows; by the fix {data["actor_fix"].value_counts().to_dict()}')

        # actor_x / actor_y follow the frame (the same spot before the fix)
        data['actor_x'] = np.where(is_fixed, data['actor_x'] + shift_x, data['actor_x'])
        data['actor_y'] = np.where(is_fixed, data['actor_y'] + shift_y, data['actor_y'])
        data['actor_x_frame'] = xs
        data['actor_y_frame'] = ys
        data['actor_v_x'] = vxs
        data['actor_v_y'] = vys
        data['frame_offensive_players'] = players
        data['is_frame_broken'] = data['actor_fix'] == 'flag'

        data = data.drop(columns=['point_x', 'point_y', 'start_id'])
        data = self._relabel_receivers(data)
        data = self._swap_opponents(data)
        data = self._move_keepers(data)
        data = self._goal_features(data)
        data = self._update_prev_distance(data, raw_x, raw_y)

        save_feather(data, self.path)
        print(f'written {self.path}: {len(data):,} rows, {int(data["is_frame_broken"].sum()):,} flagged')
