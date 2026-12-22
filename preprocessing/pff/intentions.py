import numpy as np
import pandas as pd

from config import config
from preprocessing.pff.events import EventsPreprocessing
from utils.functions import save_feather

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)


class IntentionPreprocessor(EventsPreprocessing):

    def __init__(self):

        super().__init__()

        self.events_columns = ['game_id', 'game_event_id', 'event_id', 'event_time', 'sequence', 'frame_id',
                               'is_disallowed_game_event', 'is_disallowed_possession', 'foul_final_offense_type', 'foul_type',
                               'is_actor_visible', 'is_actor_visible_frame', 'is_video_missing',
                               'team_id', 'is_home', 'player_id', 'period', 'minute', 'second',
                               'ms', 'team', 'player', 'event',

                               'first_touch_difficulty', 'body_part', 'ball_peak_height_after', 'pass_type',
                               'is_aerial', 'is_ground', 'is_control',

                               'target_player_id',

                               'is_actor_disputed', 'is_target_disputed',

                               'home_goals', 'away_goals', 'home_players_number', 'away_players_number',

                               'attack_sign',

                               'ball_x_norm', 'ball_y_norm',
                               'ball_x_frame_fixed_norm', 'ball_y_frame_fixed_norm',
                               'actor_x_norm', 'actor_y_norm', 'actor_v_x_norm', 'actor_v_y_norm',
                               'target_x_norm', 'target_y_norm', 'target_v_x_norm', 'target_v_y_norm',
                               'is_target_visible',
                               'ball_x_frame_norm', 'ball_y_frame_norm',
                               'actor_x_frame_norm', 'actor_y_frame_norm',
                               'home_players_norm', 'away_players_norm',
                               'frame_home_players_norm', 'frame_away_players_norm',

                               'ball_x', 'ball_y', 'ball_x_frame_fixed', 'ball_y_frame_fixed',

                               'ball_z', 'ball_z_frame', 'ball_z_lagged', 'is_ball_z_lagged_known',
                               'actor_confidence_frame', 'is_ball_fixed',

                               ]

        self.restart_states = {
            'KICKOFF': 'KICKOFF',
            'THROW_IN': 'THROW_IN',
            'THROW_IN_CLEARANCE': 'THROW_IN',
            'GOAL_KICK': 'GOAL_KICK',
            'FREE_KICK_PASS': 'FREE_KICK',
            'FREE_KICK_CROSS': 'FREE_KICK',
            'FREE_KICK_SHOT': 'FREE_KICK',
            'CORNER_CROSS': 'CORNER',
            'CORNER_PASS': 'CORNER',
            'DROP_BALL_PASS': 'DROP_BALL',
            'DROP_BALL_FIRST_TOUCH': 'DROP_BALL',
            'DROP_BALL_CLEARANCE': 'DROP_BALL',
            'PENALTY_SHOT': 'PENALTY',
        }

        # PENALTY gets no one-hot: the kickoff after it must not read OPEN_PLAY
        self.state_labels = ['KICKOFF', 'THROW_IN', 'GOAL_KICK', 'FREE_KICK', 'CORNER', 'DROP_BALL', 'OPEN_PLAY']

        # attack-normalized, pitch centred: opponents' goal line at +52.5
        self.goal_x = 52.5
        self.goal_half_width = 3.66

        # a 4-0 and a 6-0 are the same game for the decision
        self.max_goals_difference = 3

        # horizontal ball speed (m/s) by pass type -> flight time
        self.pass_ball_speed = {
            'STANDARD_PASS': 18.0,
            'THROUGH_BALL': 20.0,
            'OVER_THE_TOP': 15.0,
            'CUTBACK': 17.0,
            'CREATES_CONTEST': 14.0,
            'FLICK_ON': 15.0,
            'DRILLED': 19.0,
            'INSWINGER': 16.0,
            'OUTSWINGER': 16.0,
            'PLACED': 16.0,
            'FLOATED': 13.0,
        }
        self.default_ball_speed = 18.0

        # PassLead output, one row per pass
        self.pass_lead_keys = ['game_id', 'period', 'event_time', 'event_id', 'player_id']
        self.max_flight_time = 1.5

        self.useless_events = ['PERIOD_END', 'BALL_HITS_WOODWORK_OR_CORNER_FLAG', 'PLAYER_ON', 'PLAYER_OFF']

        # no decision made: neighbours and previous state only, never a target
        self.fair_play_events = ['THROW_IN_CLEARANCE', 'DROP_BALL_PASS', 'DROP_BALL_FIRST_TOUCH', 'DROP_BALL_CLEARANCE']

        self.pause_events = ['WHISTLE', 'SUBSTITUTION']

        # extra time: actor positions are not side-corrected upstream
        self.excluded_periods = [3, 4]

        self.carry_max_stoppage_seconds = 10

        # _statsbomb_events: the PFF passes fixed by StatsBomb, PffStatsBombMatching
        self.sb_sequence_path = 'data/pff_sb_sequence_match.csv'
        self.sb_names_path = 'data/pff_statsbomb_passes_wc2022_names_fixed.csv'
        self.sb_event_names = {'Clearance': 'CLEARANCE', 'Shot': 'SHOT', 'Dribble': 'DRIBBLE', 'Miscontrol': 'HEAVY_TOUCH'}
        self.actor_slack = 1.0

        # the carry target: the next touch, but never later than this (carry_cap)
        self.carry_cap_seconds = 5.0

        self.left_body_parts = ['LEFT_FOOT', 'LEFT_SHIN', 'LEFT_THIGH', 'LEFT_KNEE',
                                'LEFT_SHOULDER', 'LEFT_BACK_HEEL', 'LEFT_HAND', 'LEFT_ARM']
        self.right_body_parts = ['RIGHT_FOOT', 'RIGHT_SHIN', 'RIGHT_THIGH', 'RIGHT_KNEE',
                                 'RIGHT_SHOULDER', 'RIGHT_BACK_HEEL', 'RIGHT_HAND', 'RIGHT_ARM']
        self.foot_body_parts = ['LEFT_FOOT', 'RIGHT_FOOT', 'LEFT_BACK_HEEL', 'RIGHT_BACK_HEEL']
        self.hand_body_parts = ['TWO_HANDS', 'TWO_HAND_CATCH', 'TWO_HAND_PALM', 'TWO_HAND_PUNCH',
                                'LEFT_HAND', 'RIGHT_HAND', 'LEFT_ARM', 'RIGHT_ARM']

        # ordinal, previous row only: on its own row the peak is the outcome
        self.ball_height_order = {
            'ON_THE_GROUND': 0.0,
            'BETWEEN_GROUND_AND_WAIST': 1.0,
            'BETWEEN_WAIST_AND_HEAD': 2.0,
            'ABOVE_HEAD': 3.0,
        }

        body_part_columns = ['body_part_prev']
        prev_state_columns = ['prev_state']
        pass_type_prev_columns = ['pass_type_prev']
        # NaN where unknown
        prev_ball_peak_columns = ['prev_ball_peak_level']
        prev_event_columns = ['prev_event']
        # one categorical: restarts, and open play split by duel
        state_columns = ['state']

        self.output_columns = [
            # meta, never a feature
            'game_id', 'event_id', 'event_time', 'frame_id',
            'period', 'minute', 'second', 'ms',
            'team_id', 'player_id', 'is_home', 'team', 'player', 'event',
            # the PFF actor before the StatsBomb fix: the key of the ids, the targets of the network
            'actor_id_raw',

            # source flags: slicing only
            'is_video_missing', 'is_actor_visible', 'is_actor_visible_frame', 'actor_confidence_frame',
            'is_ball_present', 'is_blind_frame',

            'attack_sign',

            # targets
            'intention', 'is_pass_target_censored', 'is_carry_target_censored', 'is_carry_target_cut',
            'pass_target_delta_x', 'pass_target_delta_y', 'pass_target_x', 'pass_target_y',
            'carry_target_delta_x', 'carry_target_delta_y', 'carry_target_x', 'carry_target_y',

            # restart vs open play for slicing; a feature only in the network
            'is_open_play',

            # features
            'goals_difference', 'players_number_difference', 'game_minute',

            # ball x/y leak the action; ball_z_lagged is read before the strike
            'ball_z_lagged', 'is_ball_z_lagged_known',

            'actor_x', 'actor_y', 'actor_v_x', 'actor_v_y',
            'actor_x_frame', 'actor_y_frame',
            'actor_speed', 'goal_distance', 'goal_bearing', 'goal_visible_angle',

            'offensive_players', 'defensive_players', 'frame_offensive_players', 'frame_defensive_players',

            # the touch comes out of a duel charted on the row before
            *state_columns,

            'is_prev_same_team', 'is_prev_same_player', 'is_hard_to_control_first_touch',
            'prev_action_time', 'prev_action_distance',

            *prev_event_columns,
            *body_part_columns,
            *prev_state_columns,
            *pass_type_prev_columns,
            *prev_ball_peak_columns,
        ]

    @staticmethod
    def _goals_preprocessing(events: pd.DataFrame) -> pd.DataFrame:
        """Flag the touch before a goal of the OTHER team, then drop the goal rows.

        Heuristic (parries and deflections included), used only to censor carries.
        """
        events['is_to_own_goal'] = (((events['event'].shift(-1) == 'HOME_GOAL') & (events['is_home'] == False))
                                    | ((events['event'].shift(-1) == 'AWAY_GOAL') & (events['is_home'] == True)))

        events = events[~events['event'].isin({'HOME_GOAL', 'AWAY_GOAL'})]

        return events

    def _states(self, events: pd.DataFrame) -> pd.DataFrame:
        """Restart state of the current and the previous row; previous is blanked across periods."""
        state = events['event'].map(self.restart_states).fillna('OPEN_PLAY')

        is_same_block = ((events['game_id'].shift() == events['game_id'])
                         & (events['period'].shift() == events['period']))

        prev_state = state.shift().where(is_same_block)

        events['prev_state'] = prev_state.astype('category')

        for label in self.state_labels:
            events['is_' + label.lower()] = (state == label)

        # a duel only splits open play: restarts never overlap the duel flags
        masks = [state != 'OPEN_PLAY', events['is_aerial'] == True, events['is_ground'] == True]
        values = [state, 'AERIAL_DUEL', 'GROUND_DUEL']

        events['state'] = pd.Series(np.select(masks, values, default='OPEN_PLAY'), index=events.index).astype('category')

        return events

    @staticmethod
    def _voided_possessions(events: pd.DataFrame) -> pd.DataFrame:
        """is_disallowed: the referee voided the possession (target censored).
        is_allowed: the row is still a decision to label.

        A voided episode is a run of consecutive voided rows within a period: VAR can void play that
        spans several sequences. Up to and including the row carrying the offence the play was live;
        after it the ball was dead. An advantage is not an offence: play went on. A run whose offence
        sits on the row right before it is dead throughout; a run with no offence at all is dropped.
        Example: PASS, PASS (OFFSIDE), SHOT, WHISTLE -> both passes kept, the shot dropped.
        """
        disallowed_game_event_ids = set(events.loc[events['is_disallowed_game_event'] == True, 'game_event_id'].dropna())

        is_voided = (events['game_event_id'].isin(disallowed_game_event_ids)
                     | (events['is_disallowed_possession'] == True))

        is_offence = events['foul_final_offense_type'].notna() & (events['foul_type'] != 'ADVANTAGE')

        is_same_block = ((events['game_id'].shift() == events['game_id'])
                         & (events['period'].shift() == events['period']))

        is_run_start = ~is_same_block | (is_voided != is_voided.shift(fill_value=False))
        run = is_run_start.cumsum()

        # rows strictly after the first offence of their run
        offences_before = is_offence.groupby(run).cumsum() - is_offence
        has_offence = is_offence.groupby(run).transform('any')

        # the offence charted on the live row just before the run
        is_offence_before_run = (is_offence.shift(fill_value=False) & is_same_block).where(is_run_start, False)
        has_offence_before_run = is_offence_before_run.groupby(run).transform('any')

        is_live = is_voided & has_offence & (offences_before == 0) & ~has_offence_before_run

        events['is_disallowed'] = is_voided
        events['is_allowed'] = ~is_voided | is_live

        print(f'voided rows: {int(is_voided.sum()):,} in {int(run[is_voided].nunique()):,} runs, '
              f'live before the offence (kept): {int(is_live.sum()):,}, '
              f'after the offence (dropped): {int((is_voided & has_offence & ~is_live).sum()):,}, '
              f'offence right before the run (dropped): {int((is_voided & ~has_offence & has_offence_before_run).sum()):,}, '
              f'no offence (dropped): {int((is_voided & ~has_offence & ~has_offence_before_run).sum()):,}')

        return events

    def _statsbomb_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """The PFF passes StatsBomb sees as another event or another player, fixed on the event itself.

        PffStatsBombMatching pairs every PFF pass of the 54 games with StatsBomb (the preprocessed
        events): by name and clock, then by the order of the touches between anchors. Its fix, here before any
        feature, so the target and the features of the next rows (prev_event, the previous pass type) both see it:
            type       the same player, another StatsBomb event: the event becomes it (a clearance, a shot, a dribble,
                       a miscontrol a heavy touch; an interception, a foul won, a lost ball, a block, ... an SB_ event
                       out of the control states, so never an intention)
            carry      a pass to himself: a carry
            whistle    a touch around a whistle or an injury: SB_WHISTLE, never an intention
            contested  an opponent's loss, block or duel at the touch: SB_CONTESTED, never an intention
            actor      a pass of a teammate: the actor and his position at the frame become the teammate's, only when
                       he stands no farther from the ball than the PFF actor (+ actor_slack m): two fallback pairs of
                       the final put the ball 17-18 m from the new actor
            pair, unresolved and the rest stay as PFF has them.
        """
        fixes = pd.read_csv(self.sb_sequence_path, usecols=['game_id', 'event_id', 'fix', 'sb_event', 'sb_player'])
        names = pd.read_csv(self.sb_names_path, usecols=['player_id', 'player', 'sb_player']).dropna()
        sb_to_pff = names.groupby('sb_player')['player_id'].agg(lambda s: s.mode().iloc[0])
        pff_names = names.drop_duplicates('player_id').set_index('player_id')['player']

        events = events.merge(fixes, how='left', on=['game_id', 'event_id'], validate='many_to_one')
        old_events = events['event'].copy()

        is_type = events['fix'] == 'type'

        events.loc[is_type, 'event'] = (events
                                        .loc[is_type, 'sb_event']
                                        .map(self.sb_event_names)
                                        .fillna('SB_' + events.loc[is_type, 'sb_event'].astype(str).str.upper()))

        events.loc[events['fix'] == 'carry', 'event'] = 'CARRY'
        events.loc[events['fix'] == 'whistle', 'event'] = 'SB_WHISTLE'
        events.loc[events['fix'] == 'contested', 'event'] = 'SB_CONTESTED'

        # the actor: the teammate StatsBomb names, his point at the frame, if he is not farther from the ball
        # actor_id_raw keeps the PFF actor: the targets of the network are keyed by him
        events['actor_id_raw'] = events['player_id']
        is_actor = (events['fix'] == 'actor').to_numpy()
        new_ids = events['sb_player'].map(sb_to_pff)
        swapped = 0
        for i in np.flatnonzero(is_actor & new_ids.notna().to_numpy()):
            row = events.iloc[i]
            players = row['home_players_norm'] if row['is_home'] else row['away_players_norm']
            mate = [p for p in (players if players is not None else []) if p['player_id'] == new_ids.iloc[i]]
            if not mate or mate[0]['x'] is None or pd.isna(row['ball_x_norm']):
                continue
            new_gap = np.hypot(mate[0]['x'] - row['ball_x_norm'], mate[0]['y'] - row['ball_y_norm'])
            old_gap = np.hypot(row['actor_x_norm'] - row['ball_x_norm'], row['actor_y_norm'] - row['ball_y_norm'])
            if pd.notna(old_gap) and new_gap > old_gap + self.actor_slack:
                continue
            column = events.columns.get_loc
            events.iat[i, column('player_id')] = new_ids.iloc[i]
            events.iat[i, column('player')] = pff_names.get(new_ids.iloc[i], row['player'])
            events.iat[i, column('actor_x_norm')] = mate[0]['x']
            events.iat[i, column('actor_y_norm')] = mate[0]['y']
            events.iat[i, column('actor_v_x_norm')] = mate[0].get('v_x', np.nan)
            events.iat[i, column('actor_v_y_norm')] = mate[0].get('v_y', np.nan)
            swapped += 1

        changed = events['event'] != old_events
        print(f"StatsBomb events: {int(changed.sum()):,} PFF events renamed "
              f"({events.loc[changed, 'event'].value_counts().head(8).to_dict()}), "
              f"{swapped:,} of {int(is_actor.sum()):,} actors swapped")

        return events.drop(columns=['fix', 'sb_event', 'sb_player'])

    def _preprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """Order the stream and build the next-row helpers. Every shift(-1) runs on the FULL stream."""
        keys = ['game_id', 'period', 'event_time', 'sequence', 'event_id']

        assert events.sort_values(keys).index.equals(events.index), \
            'preprocessed_events is not in the pipeline order: shifts differ between the two scripts'

        events = (events
                  .loc[~events['event'].isin(self.useless_events)]
                  .reset_index(drop=True))

        events = self._goals_preprocessing(events)
        events = self._states(events)

        events = self._voided_possessions(events)

        events['is_next_in_period'] = ((events['game_id'].shift(-1) == events['game_id'])
                                       & (events['period'].shift(-1) == events['period']))

        # nullable Int64 `==` gives pd.NA
        events['is_next_same_player'] = (events['player_id'].shift(-1) == events['player_id']).fillna(False)

        events['next_event'] = events['event'].shift(-1)

        events['delta_t'] = (events['event_time'].shift(-1) - events['event_time'])

        events['is_to_ball_out'] = (events['event'].shift(-1) == 'BALL_OUT')

        events = events.drop(columns=['game_event_id', 'sequence', 'is_disallowed_game_event', 'is_disallowed_possession',
                                      'foul_final_offense_type', 'foul_type'])

        return events

    def _target_intentions(self, events: pd.DataFrame) -> pd.DataFrame:
        """Four intention classes plus censoring flags for the coordinate heads.

        PASS target lives on this row, CARRY needs the same player at i+1.
        Duel touches are targets; fair play rows are OTHER; a voided
        possession keeps its live actions with a censored target. Censored rows stay: the loss
        must EXCLUDE them, not mask with zero.
        """
        is_fair_play = events['event'].isin(self.fair_play_events)

        # control_states, not is_control: is_control also drops duel touches
        is_control_action = (events['event'].isin(self.control_states)
                             & (events['is_allowed'] == True)
                             & events['player_id'].notna()
                             & events['team_id'].notna()
                             & ~is_fair_play)

        masks = [
            events['event'].isin(self.carries) & is_control_action,
            events['event'].isin(self.clearances) & is_control_action,
            events['event'].isin(self.passes) & is_control_action,
            events['event'].isin(self.shots) & is_control_action
        ]

        values = ['CARRY', 'CLEARANCE', 'PASS', 'SHOT']

        events['intention'] = np.select(masks, values, default='OTHER')

        # PffStatsBombLabels.event_flags: a Miscontrol censors the carry endpoint, an injury kick-out is no decision at all,
        # a deflection PFF calls a pass neither
        flags = pd.read_feather(config.data['pff']['sb_event_flags'])
        flag_keys = ['game_id', 'period', 'event_time', 'event', 'player_id']

        events = events.merge(flags[flag_keys + ['is_sb_miscontrol', 'is_sb_injury_kickout', 'is_sb_deflection']]
                              .drop_duplicates(flag_keys),
                              on=flag_keys, how='left', validate='many_to_one')

        is_injury_kickout = (events['is_sb_injury_kickout'] == True) & events['intention'].isin(['PASS', 'CLEARANCE'])
        events.loc[is_injury_kickout, 'intention'] = 'OTHER'

        is_deflection = (events['is_sb_deflection'] == True) & (events['intention'] == 'PASS')
        events.loc[is_deflection, 'intention'] = 'OTHER'

        print(f"StatsBomb flags: {int(is_injury_kickout.sum())} injury kick-outs -> OTHER, "
              f"{int(is_deflection.sum()):,} deflections called a pass -> OTHER, "
              f"{int(((events['is_sb_miscontrol'] == True) & (events['intention'] == 'CARRY')).sum()):,} "
              f"miscontrolled carries censored")

        # the vote of PFF and StatsBomb (PffStatsBombLabels.clearances): a headed or contested pass StatsBomb calls a clearance
        sb_clearances = pd.read_feather(config.data['pff']['sb_clearances'])
        sb_clearances = sb_clearances.loc[sb_clearances['is_sb_clearance'], ['game_id', 'event_id']]

        is_sb_clearance = (pd.MultiIndex.from_frame(events[['game_id', 'event_id']])
                           .isin(pd.MultiIndex.from_frame(sb_clearances)))
        is_sb_clearance = is_sb_clearance & (events['intention'] == 'PASS').to_numpy()

        events.loc[is_sb_clearance, 'intention'] = 'CLEARANCE'

        print(f'StatsBomb vote: {int(is_sb_clearance.sum()):,} passes -> CLEARANCE')

        is_actor_missing = events['actor_x_norm'].isna()

        events['is_pass_target_censored'] = (
                (events['intention'] == 'PASS')
                & ((events['is_disallowed'] == True)
                   | events['target_player_id'].isna()
                   | (events['is_actor_disputed'] == True)
                   | (events['is_target_disputed'] == True)
                   | events['target_x_norm'].isna()
                   | events['actor_x_norm'].isna())
        )

        # a different actor at i+1 is a distance between two bodies, not a carry
        events['is_carry_target_censored'] = (
                (events['intention'] == 'CARRY')
                & ((events['is_disallowed'] == True)
                   # a failed reception or a heavy touch is a will to keep the ball (CARRY stays), but
                   # where he would have taken it nobody knows: the endpoint is a bounce (4-10% were not censored)
                   | events['event'].isin(['FAILED_RECEPTION', 'HEAVY_TOUCH', 'HEAVY_TOUCH_CARRY'])
                   | (events['delta_t'] > self.carry_max_stoppage_seconds)
                   | (events['is_next_in_period'] == False)
                   | (events['is_next_same_player'] == False)
                   | events['next_event'].isin(self.pause_events)
                   | (events['is_aerial'].shift(-1) == True)
                   | (events['is_ground'].shift(-1) == True)
                   | (events['is_to_ball_out'] == True)
                   | (events['is_to_own_goal'] == True)
                   | (events['is_actor_disputed'] == True)
                   # StatsBomb Miscontrol: the ball bounced off, the endpoint is a ricochet
                   | (events['is_sb_miscontrol'] == True)
                   | is_actor_missing
                   | is_actor_missing.shift(-1, fill_value=True))
        )

        drop_columns = ['is_actor_disputed', 'is_target_disputed', 'is_sb_miscontrol', 'is_sb_injury_kickout', 'is_sb_deflection', 'is_allowed',
                        'is_next_in_period', 'is_next_same_player', 'next_event',
                        'delta_t', 'is_control', 'is_to_ball_out', 'is_to_own_goal']

        events = events.drop(columns=drop_columns)

        return events

    def _pass_targets(self, events: pd.DataFrame) -> pd.DataFrame:
        """Receiver at ball arrival: as a delta from the passer's body and as a point.

        Example: receiver 20 m ahead running 5 m/s forward, STANDARD_PASS -> delta_x ~25.6.
        Plus the learned lead of PassLead (out of fold by game): on a through ball the receiver accelerates onto
        the ball, the straight run alone leaves the target 6-8 m behind the reception.
        """
        is_pass = events['intention'] == 'PASS'
        is_censored = events['is_pass_target_censored']

        # passer's body, not the ball: the ball has already left the foot
        origin_x = np.where(is_pass, events['actor_x_norm'], np.nan)
        origin_y = np.where(is_pass, events['actor_y_norm'], np.nan)

        target_player_x = np.where(is_pass, events['target_x_norm'], np.nan)
        target_player_y = np.where(is_pass, events['target_y_norm'], np.nan)

        pass_delta_x = target_player_x - origin_x
        pass_delta_y = target_player_y - origin_y

        ball_speed = (events['pass_type']
                      .map(self.pass_ball_speed)
                      .fillna(self.default_ball_speed))

        release_dist = np.hypot(pass_delta_x, pass_delta_y)
        flight_t = np.clip(release_dist / ball_speed, 0.0, self.max_flight_time)

        is_target_velocity_known = (is_pass & events['target_v_x_norm'].notna() & events['target_v_y_norm'].notna())

        run_shift_x = np.where(is_target_velocity_known, events['target_v_x_norm'] * flight_t, 0.0)
        run_shift_y = np.where(is_target_velocity_known, events['target_v_y_norm'] * flight_t, 0.0)

        is_usable = (is_pass & ~is_censored)

        # the learned lead on top of the straight run (PassLead): the receiver accelerates onto a ball played ahead
        lead = pd.read_feather(config.data['pff']['pass_lead'])
        lead = events[self.pass_lead_keys].merge(lead, on=self.pass_lead_keys, how='left', validate='many_to_one')

        lead_x = lead['pass_lead_x'].fillna(0).to_numpy()
        lead_y = lead['pass_lead_y'].fillna(0).to_numpy()

        print(f"pass lead: {lead.loc[is_usable.to_numpy(), 'pass_lead_x'].notna().mean():.2%} of the usable passes, "
              f"mean shift {np.hypot(lead_x, lead_y)[is_usable.to_numpy()].mean():.2f} m")

        events['pass_target_delta_x'] = np.where(is_usable, pass_delta_x + run_shift_x + lead_x, np.nan)
        events['pass_target_delta_y'] = np.where(is_usable, pass_delta_y + run_shift_y + lead_y, np.nan)

        events['pass_target_x'] = np.where(is_usable, target_player_x + run_shift_x + lead_x, np.nan)
        events['pass_target_y'] = np.where(is_usable, target_player_y + run_shift_y + lead_y, np.nan)

        return events

    def _carry_targets(self, events: pd.DataFrame) -> pd.DataFrame:
        """Carry endpoint: the same player's position one row on, but never later than carry_cap_seconds.

        Actor, not ball: the ball carries a release lag of whatever happens at i+1.
        Single-step: a multi-touch drive gives the next touch, not the terminal disposal.
        Next touch later than the cap: the carrier's tracked position at the cap (carry_cap), is_carry_target_cut.
        The ball is still his then, so only a missing position censors it, whatever censored the next touch.
        Example: next touch 8 s later and 40 m on -> where he is after 5 s, ~25 m on.
        """
        is_carry = events['intention'] == 'CARRY'

        origin_x = events['actor_x_norm']
        origin_y = events['actor_y_norm']

        next_x = origin_x.shift(-1)
        next_y = origin_y.shift(-1)

        is_next_in_period = ((events['game_id'].shift(-1) == events['game_id'])
                             & (events['period'].shift(-1) == events['period']))
        next_time = events['event_time'].shift(-1).where(is_next_in_period, np.inf)

        cap = pd.read_feather(config.data['pff']['carry_cap'])
        cap = events[self.pass_lead_keys].merge(cap, on=self.pass_lead_keys, how='left', validate='many_to_one')

        cap_x = cap['carry_cap_x'].to_numpy()
        cap_y = cap['carry_cap_y'].to_numpy()

        is_cut = (is_carry & (next_time - events['event_time'] > self.carry_cap_seconds)).to_numpy()

        events['is_carry_target_cut'] = is_cut
        events['is_carry_target_censored'] = np.where(is_cut, np.isnan(cap_x), events['is_carry_target_censored'])

        end_x = np.where(is_cut, cap_x, next_x)
        end_y = np.where(is_cut, cap_y, next_y)

        is_usable = (is_carry & ~events['is_carry_target_censored'].astype(bool)).to_numpy()

        print(f"carry cap {self.carry_cap_seconds} s: {is_cut[is_carry.to_numpy()].mean():.2%} of the carries cut, "
              f"{np.isnan(cap_x[is_cut]).mean():.2%} of them without a position")

        events['carry_target_delta_x'] = np.where(is_usable, end_x - origin_x, np.nan)
        events['carry_target_delta_y'] = np.where(is_usable, end_y - origin_y, np.nan)

        events['carry_target_x'] = np.where(is_usable, end_x, np.nan)
        events['carry_target_y'] = np.where(is_usable, end_y, np.nan)

        return events

    @staticmethod
    def _ball_presence_flag(events: pd.DataFrame) -> pd.DataFrame:
        """is_ball_present for slicing, then drop the raw ball coordinates."""
        events['is_ball_present'] = events['ball_x'].notna()

        events = events.drop(columns=['ball_x', 'ball_y', 'ball_x_frame_fixed', 'ball_y_frame_fixed'])

        return events

    @staticmethod
    def _acting_team_players(events: pd.DataFrame) -> pd.DataFrame:
        """Re-key score and tracking arrays by the acting team instead of by venue."""
        is_home = events['is_home'] == True

        events['goals_difference'] = np.where(is_home,
                                              events['home_goals'] - events['away_goals'],
                                              events['away_goals'] - events['home_goals'])

        events['players_number_difference'] = np.where(is_home,
                                                       events['home_players_number'] - events['away_players_number'],
                                                       events['away_players_number'] - events['home_players_number'])

        events['offensive_players'] = np.where(is_home, events['home_players'], events['away_players'])
        events['defensive_players'] = np.where(is_home, events['away_players'], events['home_players'])

        events['frame_offensive_players'] = np.where(is_home, events['frame_home_players'], events['frame_away_players'])
        events['frame_defensive_players'] = np.where(is_home, events['frame_away_players'], events['frame_home_players'])

        # a blind frame, PFF sees nobody of the 22 (a replay or a close-up while the event is charted):
        # the whole frame is extrapolated, the passer too (10506 at 592: Kovacic 12 m off the StatsBomb pass point).
        # 9.6% of the intentions on the 54 games, is_video_missing catches a quarter of them; out of the splits
        events['is_blind_frame'] = [not any(p['is_visible'] for p in list(mates) + list(opponents) if p['x'] is not None)
                                    for mates, opponents in zip(events['frame_offensive_players'],
                                                                events['frame_defensive_players'])]

        return events

    def _geometry_features(self, events: pd.DataFrame) -> pd.DataFrame:
        """The actor's speed, polar position to the opponents' goal, the game clock; goals_difference clipped.

        goal_bearing is signed, so goal_distance + goal_bearing are (x, y) again: the flank survives.
        goal_visible_angle is the angle between the posts, the xG staple.
        Example: on the penalty spot (41.5, 0) -> distance 11.0, bearing 0.0, visible angle ~0.64 rad.
        game_minute is PFF's clock; extra time is out of the dataset.
        """
        x = events['actor_x_frame'].astype('float64').fillna(events['actor_x'].astype('float64')).to_numpy()
        y = events['actor_y_frame'].astype('float64').fillna(events['actor_y'].astype('float64')).to_numpy()

        events['actor_speed'] = np.hypot(events['actor_v_x'].astype('float64'), events['actor_v_y'].astype('float64'))

        dx = self.goal_x - x

        events['goal_distance'] = np.hypot(dx, y)
        events['goal_bearing'] = np.arctan2(y, dx)

        # angle between the vectors to the two posts: well defined behind the goal line too
        left_y = self.goal_half_width - y
        right_y = -self.goal_half_width - y

        with np.errstate(invalid='ignore', divide='ignore'):
            cosine = (dx * dx + left_y * right_y) / (np.hypot(dx, left_y) * np.hypot(dx, right_y))

        events['goal_visible_angle'] = np.arccos(np.clip(cosine, -1.0, 1.0))

        # PFF's minute restarts every period: the second half is put after the first
        events['game_minute'] = (45.0 * (events['period'].astype('float64') - 1)
                                 + events['minute'].astype('float64') + events['second'].astype('float64') / 60.0)

        events['goals_difference'] = events['goals_difference'].clip(-self.max_goals_difference,
                                                                     self.max_goals_difference)

        return events

    def _postprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """Keep labelled rows outside extra time, strip _norm. Filtered only here: dropped rows were neighbours."""
        is_excluded_period = events['period'].isin(self.excluded_periods) & (events['intention'] != 'OTHER')

        events = events.loc[(events['intention'] != 'OTHER') & ~is_excluded_period].reset_index(drop=True)

        columns_about_target = ['target_x_norm', 'target_y_norm', 'target_v_x_norm', 'target_v_y_norm',
                                'is_target_visible', 'target_player_id']

        events = events.drop(columns=columns_about_target)

        boolean_columns = ['is_actor_visible', 'is_actor_visible_frame', 'is_video_missing', 'is_home',
                           'is_pass_target_censored', 'is_carry_target_censored', 'is_carry_target_cut',
                           'is_ball_z_lagged_known', 'is_aerial', 'is_ground']

        events[boolean_columns] = events[boolean_columns].fillna(False).astype(bool)

        events = events.rename(columns={c: c[:-5] for c in events.columns if c.endswith('_norm')})

        events = self._acting_team_players(events)
        events = self._geometry_features(events)

        events = events.loc[:, self.output_columns]

        assert events['is_home'].notna().all(), 'labelled row with an unresolved side'

        return events

    def _ball_peak_height_features(self, events: pd.DataFrame) -> pd.DataFrame:
        """Previous ball's peak on the ordinal scale. HALF_VOLLEY is timing, not height -> NaN.

        Example: ABOVE_HEAD -> 3.0; unknown -> NaN.
        """
        height = events['ball_peak_height'].replace(['VIDEO_MISSING', 'HALF_VOLLEY'], np.nan)

        level = height.map(self.ball_height_order).astype('float64')

        events['prev_ball_peak_level'] = level

        return events.drop(columns='ball_peak_height')

    @staticmethod
    def _body_part_features(events: pd.DataFrame) -> pd.DataFrame:
        """Previous body part, a raw categorical."""
        events['body_part_prev'] = events['body_part_prev'].astype('category')

        return events

    @staticmethod
    def _pass_type_features(events: pd.DataFrame) -> pd.DataFrame:
        """Previous pass type. NaN means the previous action was not a pass."""
        events['pass_type_prev'] = events['pass_type_prev'].astype('category')

        return events

    @staticmethod
    def _events_features(events: pd.DataFrame) -> pd.DataFrame:
        """Previous-row context on the full stream, blanked across game/period boundaries.

        Distance on raw coordinates: the neighbour may belong to the other team.
        Example: prev_event BALL_RECEIPT vs CHALLENGE — both OPEN_PLAY in prev_state.
        """
        is_same_block = ((events['game_id'].shift() == events['game_id'])
                         & (events['period'].shift() == events['period']))

        events['body_part'] = events['body_part'].replace('VIDEO_MISSING', np.nan)

        events['prev_event'] = pd.Series(np.where(is_same_block, events['event'].shift(), None),
                                         index=events.index).astype('category')

        prev_only_columns = ['body_part', 'pass_type', 'ball_peak_height_after']
        for col in prev_only_columns:
            events[col + '_prev'] = np.where(is_same_block, events[col].shift(), np.nan)

        events['is_prev_same_team'] = (events['team_id'].shift() == events['team_id']).fillna(False) & is_same_block
        events['is_prev_same_player'] = (events['player_id'].shift() == events['player_id']).fillna(False) & is_same_block

        events['prev_action_time'] = np.where(is_same_block, events['event_time'] - events['event_time'].shift(), np.nan)

        actor_x_raw = events['actor_x_norm'] * events['attack_sign']
        actor_y_raw = events['actor_y_norm'] * events['attack_sign']

        prev_distance = np.hypot(actor_x_raw - actor_x_raw.shift(), actor_y_raw - actor_y_raw.shift())
        events['prev_action_distance'] = np.where(is_same_block, prev_distance, np.nan)

        events = (events
                  .rename(columns={'ball_peak_height_after_prev': 'ball_peak_height'})
                  .drop(columns=prev_only_columns))

        events['is_hard_to_control_first_touch'] = (events['first_touch_difficulty'] == 'HARD_TO_CONTROL')

        events = events.drop(columns='first_touch_difficulty')

        return events

    @staticmethod
    def _frame_target_deltas(intentions: pd.DataFrame) -> pd.DataFrame:
        """Target deltas from the actor at the event frame, the position the models read.

        The targets are built from the event annotation (actor_x_norm), the features from the frame (actor_x_frame),
        16% of the rows differ by a few metres; actor_x_frame + delta now gives the target. No frame: the delta
        from the event stays.
        Example: target (20, 5), event actor (10, 0), frame actor (8, 1) -> delta (12, 4), was (10, 5).
        """
        for prefix in ['pass', 'carry']:
            for axis in ['x', 'y']:
                frame = intentions[f'actor_{axis}_frame']

                intentions[f'{prefix}_target_delta_{axis}'] = np.where(frame.notna(),
                                                                       intentions[f'{prefix}_target_{axis}'] - frame,
                                                                       intentions[f'{prefix}_target_delta_{axis}'])

        return intentions

    def carry_cap(self) -> pd.DataFrame:
        """Where the actor of every event is carry_cap_seconds after it: the end of a carry that runs longer than the cap.

        The carry target is the next touch (_carry_targets): 0.3 s or a 40 m run, so a long run
        becomes the intention at its first touch. The analyst: a carrier decides again within 5 s at most. So the target is
        the next touch when it comes within the cap, otherwise the carrier's tracked position carry_cap_seconds after the touch
        (9% of the carries cut, the model miss the same as on the next touch).
        The frame carry_cap_seconds later: the first frame at least that late, within 200 ms, in the same period.
        Coordinates in the attacking frame of the actor, like actor_x_norm.
        Example: carry at t0, next touch at t0 + 8 s -> his frame position at t0 + 5 s.
        """
        # one row per event, the keys of the pass lead
        keys = ['game_id', 'period', 'event_time', 'event_id', 'player_id']

        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=keys + ['frame_id', 'is_home', 'attack_sign'])
        events = events[events['frame_id'].notna() & events['player_id'].notna()].reset_index(drop=True)

        rosters = (pd.read_feather(config.data['pff']['rosters'], columns=['game_id', 'player_id', 'jersey'])
                   .drop_duplicates(subset=['game_id', 'player_id']))

        events = events.merge(rosters, on=['game_id', 'player_id'], how='left', validate='many_to_one')

        frames = pd.read_feather(config.data['pff']['frames'], columns=['game_id', 'frame_id', 'period', 'video_time_ms'])

        positions = []
        for game_id, part in events.groupby('game_id'):
            game_frames = frames[frames['game_id'] == game_id].sort_values('video_time_ms')

            start = part[['frame_id']].merge(game_frames[['frame_id', 'video_time_ms']], on='frame_id', how='left')

            query = (part[['period']]
                     .assign(time=start['video_time_ms'].to_numpy() + 1000 * self.carry_cap_seconds, row=part.index)
                     .dropna(subset=['time'])
                     .sort_values('time'))

            found = pd.merge_asof(query, game_frames[['video_time_ms', 'frame_id', 'period']]
                                  .rename(columns={'period': 'frame_period', 'frame_id': 'cap_frame_id'}),
                                  left_on='time', right_on='video_time_ms', direction='forward',
                                  tolerance=200)

            found = found[found['frame_period'] == found['period']]

            players = pd.read_feather(f"{config.data['pff']['preprocessed_players']}/{game_id}.feather",
                                      columns=['frame_id', 'is_home_team', 'jersey', 'x', 'y'])

            found = found.merge(part[['is_home', 'jersey']], left_on='row', right_index=True)
            found = found.merge(players, left_on=['cap_frame_id', 'is_home', 'jersey'],
                                right_on=['frame_id', 'is_home_team', 'jersey'], how='inner')

            positions.append(found[['row', 'x', 'y']])

        positions = pd.concat(positions, ignore_index=True).drop_duplicates(subset='row').set_index('row')

        sign = events['attack_sign']

        events['carry_cap_x'] = positions['x'].reindex(events.index) * sign
        events['carry_cap_y'] = positions['y'].reindex(events.index) * sign

        cap = events[keys + ['carry_cap_x', 'carry_cap_y']].dropna(subset=['carry_cap_x'])

        assert not cap.duplicated(subset=keys).any(), 'two positions for one event'

        print(f'carry cap {self.carry_cap_seconds} s: {len(cap):,} of {len(events):,} events with a position '
              f'({len(cap) / len(events):.2%})')

        save_feather(cap.reset_index(drop=True), config.data['pff']['carry_cap'])

        return cap

    def transform(self):
        """Run the pipeline and write the intentions."""
        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.events_columns)

        events = self._statsbomb_events(events)

        events = self._preprocessing(events)

        events = self._target_intentions(events)

        events = self._pass_targets(events)
        events = self._carry_targets(events)

        events = self._ball_presence_flag(events)

        events = self._events_features(events)
        events = self._body_part_features(events)
        events = self._pass_type_features(events)
        events = self._ball_peak_height_features(events)

        intentions = self._postprocessing(events)

        intentions = self._frame_target_deltas(intentions)

        # our own id of an intention: a plain 0..n-1 over the rows in a fixed order, the key unique; everything
        # downstream (the tracking history, the network) carries it, the key stays next to it for checks
        key = ['game_id', 'period', 'event_time', 'player_id']
        intentions = intentions.sort_values(key, kind='stable').reset_index(drop=True)
        assert not intentions.duplicated(key).any(), 'two intentions share game_id, period, event_time, player_id'
        intentions.insert(0, 'intention_id', np.arange(len(intentions), dtype='int64'))

        save_feather(intentions, config.data['pff']['intentions'])

        print(intentions['intention'].value_counts())
        print('pass censored, ', f"{intentions.loc[intentions['intention'] == 'PASS', 'is_pass_target_censored'].mean():.2%}")
        print('carry censored,', f"{intentions.loc[intentions['intention'] == 'CARRY', 'is_carry_target_censored'].mean():.2%}")

        return intentions
