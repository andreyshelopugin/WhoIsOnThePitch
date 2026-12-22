import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import config
from preprocessing.pff.constants import COLUMN_LABEL_MAPS
from utils.functions import save_feather

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)


class EventsPreprocessing(object):

    def __init__(self, is_with_grades: bool = False, is_vote: bool = True):
        self.is_with_grades = is_with_grades
        # is_vote=False: the events PffStatsBombLabels.actor_vote votes on, without an older vote applied
        self.is_vote = is_vote

        self.input_columns = ['game_id', 'game_event_id', 'event_id', 'sequence', 'event_time', 'gameEvents',
                              'initialTouch', 'possessionEvents', 'fouls', 'homePlayers', 'awayPlayers', 'ball']

        self.frames_columns = ['game_id', 'period', 'frame_id', 'video_time_ms',
                               'ball_x', 'ball_y', 'ball_z', 'is_ball_visible',
                               'ball_x_smoothed', 'ball_y_smoothed', 'ball_z_smoothed', 'is_ball_visible_smoothed']

        self.preprocessed_players_columns = ['game_id', 'frame_id', 'is_home_team', 'jersey', 'x', 'y',
                                             'vx', 'vy', 'ax', 'ay', 'x_smoothed', 'y_smoothed',
                                             'confidence', 'is_visible', 'v_reason']

        self.attack_sides_columns = ['game_id', 'period', 'is_home_left']

        self.rosters_columns = ['game_id', 'team_id', 'player_id', 'jersey']

        # Thresholds sit at the ~90th percentile of separation on VISIBLE balls of the same
        # class: above it a distant ESTIMATED position is a diverged extrapolation, not a
        # ball in flight. Restarts are the exception — their visible share is 4-11% (vs 71%
        # on open-play passes), so that sample measures anchor lag, not restart geometry.
        # They keep a mechanical threshold: the ball sits at the taker's feet by construction.
        self.far_threshold_m = {
            # open play — measured (vis_p90)
            'PASS': 6.5, 'FIRST_TOUCH': 5.5, 'CLEARANCE': 8.0,
            'DRIBBLE': 9.5, 'CROSS': 10.5, 'SHOT': 8.5,
            'CARRY': 9.0, 'FAILED_RECEPTION': 4.0, 'HEAVY_TOUCH': 9.0,
            'TAKE_OVER': 10.0, 'HEAVY_TOUCH_CARRY': 5.0,
            # open play — too few visible rows, inherited from the nearest measured class
            'FAILED_PASS': 6.5, 'FAILED_SHOT': 8.5, 'FAILED_CROSS': 10.5,
            'FAILED_CLEARANCE': 8.0,
            'FAILED_CARRY': 4.0, 'TAKE_OVER_CARRY': 10.0,
            'FAILED_CROSS_CARRY': 5.0,
            # restarts — mechanical
            'THROW_IN': 3.0, 'GOAL_KICK': 3.0, 'KICKOFF': 3.0,
            'CORNER_CROSS': 3.0, 'CORNER_PASS': 3.0, 'THROW_IN_CLEARANCE': 3.0,
            'FREE_KICK_PASS': 5.0, 'FREE_KICK_CROSS': 5.0, 'FREE_KICK_SHOT': 5.0,
            'DROP_BALL_PASS': 5.0, 'DROP_BALL_FIRST_TOUCH': 5.0,
            'DROP_BALL_CLEARANCE': 5.0,
        }
        self.default_far_m = 8.0

        # Ball height is read this far before the charted instant. At 300 ms the clearance
        # signal survives intact (1.91 m against 2.09 at the row) while the shot's release
        # residue is gone (0.14 m against 0.60).
        # 500 and not 300: the strike is > 200 ms before the mark on 6.6% of the passes. The state survives:
        # clearances 2.86 m at 500 against 2.66 at 300, corr of the two columns 0.98.
        self.ball_height_lag_ms = 500

        # attack_sides (keeper anchor) is mirrored in extra time of two games: shots and crosses sit
        # at the own goal (median x -35..-41), clearances at the opponents' (+20..+36), and the meta
        # flag disagrees with the anchor exactly there. The meta is right, the anchor is not.
        # The third game with extra time (10508)
        # agrees everywhere. Hardcoded because this is one public dataset; _check_attack_direction
        # catches the same defect anywhere else.
        self.mirrored_attack_sides = {(10506, 3), (10506, 4), (10517, 3), (10517, 4)}

        # A header is charted as AERIAL_DUEL + the touch one frame later: 2,240 of the same player's
        # passes, clearances and shots follow within 0.2 s (95% headers, ball at ~4 m). The 61 later
        # ones are 85% not headers, ball at ~0.7 m: ordinary play after the duel.
        self.duel_touch_max_seconds = 0.2

        # after normalization a shot or a cross from deep in the own half is a wrong sign, not a shot
        self.own_half_x = -10.0
        self.max_own_half_share = 0.2

        self.output_columns = [
            # ============ IDENTIFIERS & CORE (META) ============
            'game_id', 'game_event_id', 'event_id', 'event_time', 'sequence',
            'is_disallowed_game_event', 'is_disallowed_possession', 'is_video_missing',
            'team_id', 'is_home', 'player_id',

            # ============ HUMAN-READABLE CLOCK (META, display only) ============
            'period', 'minute', 'second', 'ms',

            # ============ TEAM & ACTOR & EVENT (PRE) ============
            'team', 'player', 'event', 'is_quick_set_piece', 'touches',
            'is_sb_actor_replaced', 'is_actor_disputed', 'is_target_disputed',

            # ============ BALL POSITION AT THE EVENT (PRE) ============
            'ball_x', 'ball_y', 'ball_z', 'is_ball_visible',

            # ============ RECEPTION / FIRST TOUCH (PRE) ============
            'first_touch_difficulty',

            # ============ BALL PLAYED FROM (PRE) ============
            # is_control: possession is unambiguous on this row — the scope condition for
            # intention modelling. Requires _control_states to run in transform().
            'body_part', 'ball_height', 'is_aerial', 'is_ground', 'is_control',

            # ============ DISTRIBUTION: PASS/CROSS INTENTION (PRE) ============
            'pass_type', 'target_player_id', 'target_facing',

            # ============ DISTRIBUTION: OUTCOME (AFTER) ============
            'receiver_player_id', 'receiver_facing', 'ball_peak_height_after', 'line_breaking_type',
            'pass_outcome',
            'accuracy_type', 'incompletion_reason', 'second_incompletion_reason',
            'defender_id', 'deflector_player_id',
            'failed_blocker_player_id', 'failed_blocker2_player_id', 'failed_blocker3_player_id',

            # ============ SHOT: MECHANICS (PRE) ============
            'shot_body_movement_type', 'is_shot_ball_moving', 'shot_type', 'shot_nature_type',

            # ============ SHOT: OUTCOME (AFTER) ============
            'shot_goalline_height', 'shot_outcome', 'keeper_player_id', 'save_height',
            'save_rebound_type', 'keeper_beaten_touch_body_part', 'goalline_clearance_player_id',
            'is_bad_parry_shot', 'is_saveable_shot',

            # ============ CLEARANCE (AFTER) ============
            'clearance_outcome',

            # ============ CHALLENGE/DUEL: PARTICIPANTS (PRE) ============
            'dribble_type', 'tackle_attempt_type', 'trick_type',
            'challenger_player_id', 'challenger2_player_id',
            'home_duel_player_id', 'away_duel_player_id',
            'additional_dueler_player_id', 'additional_dueler2_player_id',
            'challenge_keeper_player_id',

            # ============ CHALLENGE/DUEL: OUTCOME (AFTER) ============
            'challenge_winner_player_id', 'challenge_outcome',

            # ============ CARRY/TOUCH: PARTICIPANTS & TYPE (PRE) ============
            'carry_type', 'carry_defender_player_id', 'carry_intent',

            # ============ CARRY/TOUCH: OUTCOME (AFTER) ============
            'carry_outcome', 'touch_outcome', 'rebound_outcome',
            'missed_touch_type', 'missed_touch_player_id',

            # ============ PRESSURE / OPPORTUNITY / BETTER OPTION ============
            'pressure_type', 'pressure_player_id',
            'is_creates_space', 'created_opportunity', 'better_action_option', 'better_option_player_id',

            # ============ FOUL: FINAL (POST-VAR) DECISION (AFTER) ============
            'foul_committed_player_id', 'foul_victim_player_id', 'foul_type',
            'foul_final_offense_type', 'foul_punishment', 'is_foul_var',
            'foul_var_reason', 'is_foul_correct_decision',

            # ============ SUBSTITUTION / END / OUT (META) ============
            'home_players_number', 'away_players_number',
            'player_off_id', 'player_off_reason',

            # ============ TRACKING (META) ============
            'home_goals', 'away_goals',
            'home_players', 'away_players',
            'frame_home_players', 'frame_away_players',

            'actor_x', 'actor_y', 'actor_v_x', 'actor_v_y', 'actor_cv_confidence', 'is_actor_visible',
            'target_x', 'target_y', 'target_v_x', 'target_v_y', 'target_cv_confidence', 'is_target_visible',
            'receiver_x', 'receiver_y', 'receiver_v_x', 'receiver_v_y', 'receiver_cv_confidence', 'is_receiver_visible',

            'frame_id',
            'ball_x_frame', 'ball_y_frame', 'ball_z_frame', 'is_ball_visible_frame',
            'ball_x_smoothed', 'ball_y_smoothed', 'ball_z_smoothed', 'is_ball_visible_smoothed',

            # height read before the strike — a state for every class, unlike ball_z
            'ball_z_lagged', 'is_ball_z_lagged_known',

            'actor_x_frame', 'actor_y_frame', 'actor_x_smoothed_frame', 'actor_y_smoothed_frame',
            'is_actor_visible_frame', 'actor_confidence_frame',

            'ball_x_frame_fixed', 'ball_y_frame_fixed', 'is_ball_fixed', 'is_ball_broken_unfixed',

            # normalized coordinates
            'attack_sign',
            'ball_x_norm', 'ball_y_norm',
            'actor_x_norm', 'actor_y_norm', 'target_x_norm', 'target_y_norm', 'receiver_x_norm', 'receiver_y_norm', 'ball_x_frame_norm',
            'ball_y_frame_norm', 'ball_x_smoothed_norm', 'ball_y_smoothed_norm', 'actor_x_frame_norm', 'actor_y_frame_norm',
            'actor_x_smoothed_frame_norm', 'actor_y_smoothed_frame_norm', 'ball_x_frame_fixed_norm', 'ball_y_frame_fixed_norm', 'actor_v_x_norm',
            'actor_v_y_norm',
            'target_v_x_norm', 'target_v_y_norm', 'receiver_v_x_norm', 'receiver_v_y_norm', 'home_players_norm', 'away_players_norm',
            'frame_home_players_norm', 'frame_away_players_norm'
        ]

        # ============ OFF-BALL SUB-GRADE POINTERS (META) ============
        # Grading only (spec 4.8) — no behavioral signal without the grade values,
        # which we don't collect. Kept only when is_with_grades=True.
        if self.is_with_grades:
            self.input_columns += ['grades']

            self.output_columns += [
                'grade_position_player_id', 'position2_player_id', 'position3_player_id',
                'position4_player_id', 'position5_player_id',
                'grade_closing_down_player_id', 'closing_down2_player_id',
                'defending_away_from_ball_player_id', 'dab2_player_id',
                'movement_player_id', 'movement2_player_id', 'movement3_player_id',
                'discipline_player_id', 'discipline2_player_id', 'discipline3_player_id',
                'cs_player_id', 'cs_grade',
            ]

        self.all_events = ['PASS', 'FIRST_TOUCH', 'BALL_OUT', 'CLEARANCE', 'AERIAL_DUEL', 'THROW_IN', 'REBOUND', 'TACKLE_FROM_BEHIND', 'DRIBBLE',
                           'WHISTLE', 'CROSS', 'FREE_KICK_PASS', 'STANDING_TACKLE', 'SHOT', 'FIFTY_FIFTY', 'GOAL_KICK', 'CARRY', 'FAILED_RECEPTION',
                           'SUBSTITUTION', 'SHOULDER_TO_SHOULDER', 'CORNER_CROSS', 'SHIELDING', 'HEAVY_TOUCH', 'SLIDE_TACKLE', 'KICKOFF',
                           'FREE_KICK_CROSS', 'TAKE_OVER', 'HOME_GOAL', 'HEAVY_TOUCH_CARRY', 'CORNER_PASS', 'PLAYER_OFF', 'DROP_BALL_PASS',
                           'AWAY_GOAL', 'PLAYER_ON', 'PENALTY_SHOT', 'FREE_KICK_SHOT', 'DROP_BALL_FIRST_TOUCH',
                           'FAILED_CARRY', 'BALL_HITS_WOODWORK_OR_CORNER_FLAG', 'FAILED_CATCH', 'DELIBERATE_HANDBALL', 'THROW_IN_CLEARANCE',
                           'FAILED_PASS', 'FAILED_SHOT', 'PERIOD_END', 'FAILED_CLEARANCE',
                           'GOALKEEPER_SMOTHERS_BALL', 'DROP_BALL_CLEARANCE', 'FAILED_CROSS_CARRY', 'TAKE_OVER_CARRY', 'HAND_TACKLE_BY_GOALKEEPER',
                           'FAILED_CROSS',
                           # never seen at WC 2022, produced by _values_preprocessing if they appear
                           'KICKOFF_SHOT', 'PENALTY_PASS']

        self.open_play_touches = ['PASS', 'CROSS', 'SHOT', 'CLEARANCE', 'CARRY',
                                  'FIRST_TOUCH', 'FAILED_RECEPTION', 'FAILED_CARRY',
                                  'HEAVY_TOUCH', 'HEAVY_TOUCH_CARRY',
                                  'FAILED_PASS', 'FAILED_CROSS', 'FAILED_CROSS_CARRY',
                                  'FAILED_SHOT', 'FAILED_CLEARANCE',
                                  'TAKE_OVER', 'TAKE_OVER_CARRY']

        self.action_events = ['PASS', 'FIRST_TOUCH', 'CLEARANCE', 'THROW_IN',
                              # REBOUND stays out: the next event belongs to the same player on 1.4% of
                              # 2,518 rebounds, and shins/knees/chest are common body parts — deflections,
                              # not controlled touches
                              'DRIBBLE',
                              'CROSS', 'FREE_KICK_PASS', 'SHOT', 'GOAL_KICK', 'CARRY', 'FAILED_RECEPTION',
                              'CORNER_CROSS', 'HEAVY_TOUCH', 'KICKOFF',
                              'FREE_KICK_CROSS', 'TAKE_OVER', 'HEAVY_TOUCH_CARRY', 'CORNER_PASS', 'DROP_BALL_PASS',
                              # 'PENALTY_SHOT', # in theory can give a pass
                              'FREE_KICK_SHOT', 'DROP_BALL_FIRST_TOUCH',
                              'FAILED_CARRY', 'THROW_IN_CLEARANCE',
                              'FAILED_PASS', 'FAILED_SHOT', 'FAILED_CLEARANCE',
                              'DROP_BALL_CLEARANCE', 'FAILED_CROSS_CARRY', 'TAKE_OVER_CARRY',
                              'FAILED_CROSS']

        self.carries = ['FIRST_TOUCH', 'DRIBBLE', 'CARRY', 'FAILED_RECEPTION', 'HEAVY_TOUCH',
                        'HEAVY_TOUCH_CARRY', 'DROP_BALL_FIRST_TOUCH',
                        'FAILED_CARRY', 'FAILED_CROSS_CARRY']

        self.clearances = ['CLEARANCE', 'FAILED_CLEARANCE', 'THROW_IN_CLEARANCE', 'DROP_BALL_CLEARANCE']

        # TAKE_OVER: letting a teammate take the ball over is a distribution, not a carry
        self.passes = ['PASS', 'THROW_IN', 'CROSS', 'FREE_KICK_PASS', 'GOAL_KICK',
                       'CORNER_CROSS', 'KICKOFF', 'FREE_KICK_CROSS', 'CORNER_PASS', 'DROP_BALL_PASS',
                       'FAILED_PASS', 'FAILED_CROSS', 'TAKE_OVER', 'TAKE_OVER_CARRY']

        self.shots = ['SHOT', 'FREE_KICK_SHOT', 'FAILED_SHOT']

        assert set(self.action_events) == set(self.carries) | set(self.clearances) | set(self.passes) | set(self.shots)

        self.control_states = ['KICKOFF', 'FIRST_TOUCH', 'PASS', 'STANDING_TACKLE', 'SHOULDER_TO_SHOULDER', 'SHOT',
                               'CORNER_CROSS', 'CLEARANCE', 'DRIBBLE',
                               'TACKLE_FROM_BEHIND', 'THROW_IN', 'FREE_KICK_PASS', 'CROSS', 'FAILED_RECEPTION',
                               'GOAL_KICK', 'DROP_BALL_FIRST_TOUCH', 'DROP_BALL_PASS', 'CARRY', 'HEAVY_TOUCH_CARRY', 'FREE_KICK_CROSS',
                               'CORNER_PASS', 'SLIDE_TACKLE', 'HEAVY_TOUCH', 'SHIELDING',
                               'TAKE_OVER', 'FREE_KICK_SHOT',
                               'PENALTY_SHOT', 'FAILED_PASS', 'FAILED_CARRY', 'FAILED_CLEARANCE',
                               'FAILED_SHOT', 'HAND_TACKLE_BY_GOALKEEPER', 'FAILED_CROSS_CARRY', 'FAILED_CROSS', 'TAKE_OVER_CARRY',
                               # restarts: the taker has the ball by construction
                               'THROW_IN_CLEARANCE', 'DROP_BALL_CLEARANCE']

    @staticmethod
    def _to_snake_case(name: str) -> str:
        """camelCase/PascalCase -> snake_case, e.g. 'gameEventType' -> 'game_event_type'."""
        return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()

    def _prefixed_snake_case(self, prefix: str, key: str) -> str:
        """Combine prefix + key, then snake_case, e.g. ('it','facingType') -> 'it_facing_type'."""
        if not prefix:
            return self._to_snake_case(key)
        return self._to_snake_case(prefix + key[0].upper() + key[1:])

    @staticmethod
    def _drop_periods_without_tracking_data(events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """Drop extra-time periods in games where PFF shipped no tracking for them.

        PFF delivers no frames at all for periods 3-4 in some games that went to extra time
        (2 of 5 at WC 2022: 10510 and 10511). The gap is a property of the feed, not of what
        the players did, so dropping is exogenous. Games whose extra time *is* tracked are
        kept; their events lose only the truncated tail, which the general no-frame filter
        handles. The tracked set is derived from `frames`, so this holds on other tournaments.
        """
        is_extra_time = (events['period'] > 2).to_numpy()

        is_untracked = is_extra_time.copy()
        if is_extra_time.any():
            frames_extra = frames.loc[frames['period'] > 2, ['game_id', 'period']]
            tracked = set(map(tuple, frames_extra.to_numpy()))

            events_extra = events.loc[is_extra_time, ['game_id', 'period']].to_numpy()
            is_untracked[is_extra_time] = [pair not in tracked for pair in map(tuple, events_extra)]

        assert is_untracked.mean() < 0.05, f'untracked extra time unexpectedly large: {is_untracked.mean():.2%}'

        events = events.loc[~is_untracked].reset_index(drop=True)

        return events

    @staticmethod
    def _sort_events(events: pd.DataFrame) -> pd.DataFrame:
        """One order for every shift in both scripts: IntentionPreprocessor sorts by the same keys.

        Multi-key sort is stable, so ties beyond the keys keep the file order.
        """
        keys = ['game_id', 'period', 'event_time', 'sequence', 'event_id']

        return events.sort_values(keys).reset_index(drop=True)

    @staticmethod
    def _apply_labels_to_events(events: pd.DataFrame) -> pd.DataFrame:
        """Map every coded column with a known mapping to its readable value.
        Print values missing from the mapping."""
        for col, mapping in COLUMN_LABEL_MAPS.items():
            if col in events.columns:
                missing = set(events[col].dropna().unique()) - set(mapping.keys())
                if missing:
                    print(f"Missing labels for column '{col}': {sorted(missing)}")

                events[col] = events[col].map(mapping).fillna(events[col])
            else:
                print('missed column:', col)

        return events

    def _parse_game_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """Expand `gameEvents`, map coded values, then drop/rename (spec section 2)."""

        expanded_game_events = pd.json_normalize(events['gameEvents'])
        expanded_game_events.columns = [self._to_snake_case(c) for c in expanded_game_events.columns]

        drop_columns = [
            'start_formatted_game_clock',
            'start_game_clock',
            'game_clock',
            'formatted_game_clock',
            'video_url',  # video link, useless for the model
            'player_off_name', 'player_on_name',  # recoverable from *_id
            'sub_type',  # constant STANDARD in WC
            'touches_in_box',
        ]
        expanded_game_events = expanded_game_events.drop(columns=[c for c in drop_columns if c in expanded_game_events])

        rename_columns = {
            'game_event_type': 'game_event',
            'team_name': 'team',
            'player_name': 'player',
            'early_distribution': 'is_quick_set_piece',
            'initial_non_event': 'is_disallowed_game_event',
            'video_missing': 'is_video_missing',
            'player_off_type': 'player_off_reason',
        }
        expanded_game_events = expanded_game_events.rename(columns=rename_columns)

        events = events.drop(columns='gameEvents').reset_index(drop=True)
        events = pd.concat([events, expanded_game_events.reset_index(drop=True)], axis=1)

        # missing == did not happen == False
        bool_columns = ['is_disallowed_game_event', 'is_video_missing', 'is_quick_set_piece']

        events[bool_columns] = events[bool_columns].fillna(False).astype(bool)

        return events

    def _parse_possession_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """Expand the nested `possessionEvents` dict (the main event columns, spec section 4).
        No prefix — these are the core columns."""

        expanded_pos_events = pd.json_normalize(events['possessionEvents'])
        expanded_pos_events.columns = [self._to_snake_case(c) for c in expanded_pos_events.columns]

        drop_columns = [
            'game_clock',
            'formatted_game_clock',
            'event_video_url', 'cross_zone_type',
            # actor ids recoverable from player_id + event type
            'passer_player_id', 'shooter_player_id', 'crosser_player_id',
            'clearer_player_id', 'rebounder_player_id',
            # challenge participant: carrier != possession owner on tackles (~90% match,
            # miss bucket contains genuine challenger ids). Not in the intention label space.
            'carrier_player_id',
            # ball_carrier == player_id on carries (0.998); redundant
            'ball_carrier_player_id',
            # two-regime: == player_id on touch events, but a SECONDARY player's missed
            # touch on distributions. Off-target for intention modeling.
            'touch_player_id',
            # dead constants (confirmed via audit)
            'carry_successful', 'better_option_time', 'originate_type',
        ]
        # every *_player_name is recoverable from its *_player_id
        drop_columns += [c for c in expanded_pos_events.columns if c.endswith('_player_name')]
        expanded_pos_events = expanded_pos_events.drop(columns=[c for c in drop_columns if c in expanded_pos_events])

        rename_columns = {
            'possession_event_type': 'event',
            'body_type': 'body_part',
            'ball_height_type': 'ball_height',
            'high_point_type': 'ball_peak_height_after',
            'pass_outcome_type': 'pass_outcome',
            'cross_outcome_type': 'cross_outcome',
            'incompletion_reason_type': 'incompletion_reason',
            'second_incompletion_reason_type': 'second_incompletion_reason',
            'lines_broken_type': 'line_breaking_type',
            'target_facing_type': 'target_facing',
            'receiver_facing_type': 'receiver_facing',
            'opportunity_type': 'created_opportunity',
            'better_option_type': 'better_action_option',
            'body_movement_type': 'shot_body_movement_type',
            'shot_outcome_type': 'shot_outcome',
            'shot_initial_height_type': 'shot_goalline_height',
            'save_height_type': 'save_height',
            'keeper_touch_type': 'keeper_beaten_touch_body_part',
            'ball_carry_outcome': 'carry_outcome',
            'clearance_outcome_type': 'clearance_outcome',
            'challenge_outcome_type': 'challenge_outcome',
            'touch_outcome_type': 'touch_outcome',
            'rebound_outcome_type': 'rebound_outcome',
            'gl_clearer_player_id': 'goalline_clearance_player_id',
            'non_event': 'is_disallowed_possession',
            'bad_parry': 'is_bad_parry_shot',
            'saveable': 'is_saveable_shot',
            'ball_moving': 'is_shot_ball_moving',
            'creates_space': 'is_creates_space',
            'position_player_id': 'grade_position_player_id',
            'closing_down_player_id': 'grade_closing_down_player_id',
            'dab_player_id': 'defending_away_from_ball_player_id',
        }
        expanded_pos_events = expanded_pos_events.rename(columns=rename_columns)

        events = events.drop(columns='possessionEvents').reset_index(drop=True)
        events = pd.concat([events, expanded_pos_events.reset_index(drop=True)], axis=1)

        # missing == did not happen == False
        bool_columns = ['is_disallowed_possession', 'is_shot_ball_moving', 'is_bad_parry_shot', 'is_saveable_shot', 'is_creates_space']
        events[bool_columns] = events[bool_columns].fillna(False).astype(bool)

        return events

    def _parse_initial_touch(self, events: pd.DataFrame) -> pd.DataFrame:
        """Expand the nested `initialTouch` dict (reception info, spec section 3).
        Prefixed 'it' to avoid clashes, then renamed to first_touch_*."""

        expanded_initial_touch = pd.json_normalize(events['initialTouch'])
        expanded_initial_touch.columns = [self._prefixed_snake_case('it', c) for c in expanded_initial_touch.columns]

        drop_columns = [
            'it_facing_type',  # dead constant (always GOAL in source)
            'it_initial_pressure_player_name',  # recoverable from *_id
        ]
        expanded_initial_touch = expanded_initial_touch.drop(columns=[c for c in drop_columns if c in expanded_initial_touch])

        rename_columns = {
            'it_initial_body_type': 'first_touch_body_part',
            'it_initial_height_type': 'first_touch_height',
            'it_initial_touch_type': 'first_touch_difficulty',
            'it_initial_pressure_type': 'first_touch_pressure',
            'it_initial_pressure_player_id': 'first_touch_pressure_player_id',
        }
        expanded_initial_touch = expanded_initial_touch.rename(columns=rename_columns)

        events = events.drop(columns='initialTouch').reset_index(drop=True)
        events = pd.concat([events, expanded_initial_touch.reset_index(drop=True)], axis=1)

        return events

    def _parse_fouls(self, events: pd.DataFrame) -> pd.DataFrame:
        """Expand the nested `fouls` dict (spec section 5), prefixed 'foul'.
        Keep the final (post-VAR) decision, drop the on-field one."""

        expanded_fouls = pd.json_normalize(events['fouls'])
        expanded_fouls.columns = [self._prefixed_snake_case('foul', c) for c in expanded_fouls.columns]

        drop_columns = [
            'foul_on_field_culprit_player_id',
            'foul_on_field_offense_type',
            'foul_on_field_foul_outcome_type',
        ]
        # every *_player_name is recoverable from its *_player_id
        drop_columns += [c for c in expanded_fouls.columns if c.endswith('_player_name')]
        expanded_fouls = expanded_fouls.drop(columns=[c for c in drop_columns if c in expanded_fouls])

        rename_columns = {
            'foul_final_culprit_player_id': 'foul_committed_player_id',
            'foul_foul_type': 'foul_type',
            'foul_final_foul_outcome_type': 'foul_punishment',
            'foul_var_reason_type': 'foul_var_reason',
            'foul_correct_decision': 'is_foul_correct_decision',
            'foul_var': 'is_foul_var',
        }
        expanded_fouls = expanded_fouls.rename(columns=rename_columns)

        # missing == did not happen == False
        bool_columns = ['is_foul_var', 'is_foul_correct_decision']
        expanded_fouls[bool_columns] = expanded_fouls[bool_columns].fillna(False).astype(bool)

        events = events.drop(columns='fouls').reset_index(drop=True)
        events = pd.concat([events, expanded_fouls.reset_index(drop=True)], axis=1)

        return events

    def _parse_grades(self, events: pd.DataFrame) -> pd.DataFrame:
        """Expand the nested `grades` dict (spec section 6). Post-hoc quality judgments
        (-2..+2) — AFTER info, unusable as pre-action features, but potentially useful as
        an RL reward signal. Dropped by default."""
        if not self.is_with_grades:
            return events

        expanded = pd.json_normalize(events['grades']).reset_index(drop=True)
        expanded.columns = [self._prefixed_snake_case('pff_grade', c) for c in expanded.columns]

        events = events.drop(columns='grades').reset_index(drop=True)

        return pd.concat([events, expanded], axis=1)

    @staticmethod
    def _parse_ball(events: pd.DataFrame) -> pd.DataFrame:
        """Expand `ball` (a list with 0/1 dicts per event) into ball_x/y/z/visibility."""

        ball = events['ball'].apply(lambda b: b[0] if len(b) else {})

        events = events.drop(columns='ball').reset_index(drop=True)

        events['ball_x'] = [d.get('x') for d in ball]
        events['ball_y'] = [d.get('y') for d in ball]
        events['ball_z'] = [d.get('z') for d in ball]
        events['is_ball_visible'] = [d.get('visibility') == 'VISIBLE' for d in ball]

        return events

    @staticmethod
    def _parse_event_frames(events: pd.DataFrame) -> pd.DataFrame:
        """Collapse homePlayers / awayPlayers into two list-of-struct columns, one row per
        event; each cell a list of {player_id, x, y, confidence, visibility}."""

        def _filter_players(players):
            return [{'player_id': p.get('playerId'),
                     'x': p.get('x'),
                     'y': p.get('y'),
                     'confidence': p.get('confidence'),
                     'visibility': p.get('visibility')} for p in players]

        events['home_players'] = events['homePlayers'].map(_filter_players)
        events['away_players'] = events['awayPlayers'].map(_filter_players)

        events = events.drop(columns=['homePlayers', 'awayPlayers'])

        return events

    @staticmethod
    def _values_preprocessing(events: pd.DataFrame) -> pd.DataFrame:
        """Fold challenge/game-event/touch types into `event`, resolve set-piece variants."""

        is_game_event_to_event = events['game_event'].isin({'BALL_HITS_WOODWORK_OR_CORNER_FLAG',
                                                            'BALL_OUT_OF_PLAY',
                                                            'END_OF_HALF_OR_GAME',
                                                            'PLAYER_OFF',
                                                            'PLAYER_ON',
                                                            'SUBSTITUTION'})

        events['event'] = np.where(is_game_event_to_event, events['game_event'], events['event'])

        # reception happened but no follow-up: BALL_POSSESSION, event NaN, first_touch_* set
        is_first_touch_only = ((events['game_event'] == 'BALL_POSSESSION')
                               & events['event'].isna()
                               & events['first_touch_body_part'].notna())

        events['event'] = np.where(is_first_touch_only, 'FIRST_TOUCH', events['event'])

        # A foul row carries nothing that is not already in the foul_* columns of the event
        # it attaches to, and PFF appends the additional ones after the next OUT event (spec
        # section 5), so they sit between actions they had no part in. Dropped here rather
        # than at the end so they never act as a shift(-1) neighbour downstream.
        events = events[events['event'] != 'FOUL'].reset_index(drop=True)

        # set pieces
        masks = [
            (events['setpiece_type'] == 'CORNER_KICK') & (events['event'] == 'CROSS'),
            (events['setpiece_type'] == 'CORNER_KICK') & (events['event'] == 'PASS'),

            (events['setpiece_type'] == 'FREE_KICK') & (events['event'] == 'CROSS'),
            (events['setpiece_type'] == 'FREE_KICK') & (events['event'] == 'PASS'),
            (events['setpiece_type'] == 'FREE_KICK') & (events['event'] == 'SHOT'),

            # not seen at WC
            (events['setpiece_type'] == 'KICKOFF') & (events['event'] == 'SHOT'),
            (events['setpiece_type'] == 'KICKOFF') & (events['event'] == 'PASS'),

            (events['setpiece_type'] == 'THROW_IN') & (events['event'] == 'PASS'),
            (events['setpiece_type'] == 'THROW_IN') & (events['event'] == 'CLEARANCE'),

            (events['setpiece_type'] == 'GOAL_KICK') & (events['event'] == 'PASS'),

            # not seen at WC
            (events['setpiece_type'] == 'PENALTY') & (events['event'] == 'SHOT'),
            (events['setpiece_type'] == 'PENALTY') & (events['event'] == 'PASS'),

            (events['setpiece_type'] == 'DROP_BALL') & (events['event'] == 'CLEARANCE'),
            (events['setpiece_type'] == 'DROP_BALL') & (events['event'] == 'FIRST_TOUCH'),
            (events['setpiece_type'] == 'DROP_BALL') & (events['event'] == 'PASS'),
        ]

        values = [
            'CORNER_CROSS',
            'CORNER_PASS',

            'FREE_KICK_CROSS',
            'FREE_KICK_PASS',
            'FREE_KICK_SHOT',

            'KICKOFF_SHOT',
            'KICKOFF',

            'THROW_IN',
            'THROW_IN_CLEARANCE',

            'GOAL_KICK',

            'PENALTY_SHOT',
            'PENALTY_PASS',

            'DROP_BALL_CLEARANCE',
            'DROP_BALL_FIRST_TOUCH',
            'DROP_BALL_PASS',
        ]

        events['event'] = np.select(masks, values, default=events['event'])

        events['event'] = np.where(events['event'] == 'CHALLENGE', events['challenge_type'], events['event'])

        is_hard_to_control = events['first_touch_difficulty'].isin({'HARD_TO_CONTROL_BUT_BAD', 'HARD_TO_CONTROL_AND_GOOD'})

        events['first_touch_difficulty'] = np.where(is_hard_to_control, 'HARD_TO_CONTROL', events['first_touch_difficulty'])

        # TOUCH / CARRY carry their real class in touch_type. Rows with a null touch_type
        # keep the placeholder: TOUCH is not an action class, CARRY is — so the split
        # decides whether they reach the model.

        is_touch = (events['event'] == 'TOUCH') & events['touch_type'].notna()
        events['event'] = np.where(is_touch, events['touch_type'], events['event'])

        is_carry_touch = (events['event'] == 'CARRY') & events['touch_type'].notna()
        events['event'] = np.where(is_carry_touch, events['touch_type'] + '_CARRY', events['event'])

        is_failed_ball_control_after_reception = (
                events['event'].isin(['FAILED_CARRY', 'FAILED_RECEPTION_CARRY'])
                | ((events['game_id'].shift() == events['game_id'])
                   & (events['period'].shift() == events['period'])
                   & (events['player_id'] == events['player_id'].shift())
                   & (events['event'] == 'FAILED_RECEPTION'))
        )

        events['event'] = np.where(is_failed_ball_control_after_reception, 'FAILED_CARRY', events['event'])

        # pauses
        masks = [
            (events['event'] == 'BALL_OUT_OF_PLAY') & (events['out_type'] == 'OUT_OF_TOUCH'),
            (events['event'] == 'BALL_OUT_OF_PLAY') & (events['out_type'] == 'WHISTLE'),
            (events['event'] == 'BALL_OUT_OF_PLAY') & (events['out_type'] == 'HOME_SCORE'),
            (events['event'] == 'BALL_OUT_OF_PLAY') & (events['out_type'] == 'AWAY_SCORE')
        ]

        values = ['BALL_OUT', 'WHISTLE', 'HOME_GOAL', 'AWAY_GOAL']

        events['event'] = np.select(masks, values, default=events['event'])

        # end of period (prefer end_type, fall back to event)
        events['event'] = events['end_type'].fillna(events['event'])

        end_period_events = ['END_OF_FIRST_HALF', 'END_OF_GAME', 'END_OF_SECOND_HALF', 'END_OF_FIRST_HALF_OF_EXTRA_TIME']

        events['event'] = np.where(events['event'].isin(end_period_events), 'PERIOD_END', events['event'])

        # raw-data bug: FAILED_SHOT rows carry the actor in failed_shooter_player_id only
        is_raw_data_bug = (events['event'] == 'FAILED_SHOT') & events['player_id'].isna()

        events['player_id'] = np.where(is_raw_data_bug, events['failed_shooter_player_id'], events['player_id'])

        # on DRIBBLE rows player_id is unreliable (NaN, the challenger, or a third player).
        # dribbler_player_id is the authoritative actor.
        is_dribble = events['event'] == 'DRIBBLE'

        is_dribbler_known = is_dribble & events['dribbler_player_id'].notna()

        is_actor_replaced = is_dribbler_known & (events['player_id'] != events['dribbler_player_id'])

        n_changed = int(is_actor_replaced.sum())

        assert n_changed < 10, f"unexpectedly many dribble player_id mismatches: {n_changed}"

        events['player_id'] = np.where(is_dribbler_known, events['dribbler_player_id'], events['player_id'])

        # the team columns still describe whoever the row was attributed to BEFORE the swap —
        # on a dribble that is the defender being taken on, i.e. the other team. Blank them so
        # _fix_missing_team resolves the side from the new actor's own rows; left in place they
        # make one player carry two teams within a game, which is what that recovery asserts on.
        events.loc[is_actor_replaced, ['team_id', 'team', 'home_team']] = np.nan

        events = events.drop(columns=['game_event', 'setpiece_type', 'challenge_type', 'touch_type', 'out_type', 'end_type',
                                      'failed_shooter_player_id', 'failed_passer_player_id',
                                      'failed_clearer_player_id', 'failed_crosser_player_id',
                                      'dribbler_player_id'])

        return events

    @staticmethod
    def _add_readable_period_clock(events: pd.DataFrame) -> pd.DataFrame:
        """Per-period clock (minute/second/ms), display only. The anchor is fragile
        (min event_time per period != true period start) — merge on video_time_ms instead."""
        anchor = events.groupby(['game_id', 'period'])['event_time'].transform('min')
        period_elapsed = events['event_time'] - anchor
        total_ms = (period_elapsed * 1000).round()

        events['minute'] = (total_ms // 60000).astype('int32')
        events['second'] = ((total_ms // 1000) % 60).astype('int32')
        events['ms'] = (total_ms % 1000).astype('int32')

        return events

    @staticmethod
    def _substitutions(events: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
        """Name the actor on roster-change rows and resolve their team and side from the roster.

        SUBSTITUTION, PLAYER_ON and PLAYER_OFF carry no player_id of their own, but each names
        a player in player_on_id or player_off_id — that player is the subject of the row. PFF
        also leaves team_id and home_team blank on them, and the neighbouring-possession
        heuristic guesses the side wrong here: a team often brings a player on before its OWN
        restart. The roster settles both, and it covers the substitute who never touches the
        ball afterwards, for whom _fix_missing_team has no donor row to work from.

        player_on_id is spent; player_off_id survives for _players_number_state, which needs
        the player LEAVING on a SUBSTITUTION row, not the one arriving.
        """
        is_roster_change = events['event'].isin(['SUBSTITUTION', 'PLAYER_ON', 'PLAYER_OFF'])

        # the subject arrives on a SUBSTITUTION or PLAYER_ON and leaves on a PLAYER_OFF;
        # every other row keeps the player_id it already has
        masks = [~is_roster_change,
                 events['event'].isin(['SUBSTITUTION', 'PLAYER_ON']),
                 events['event'] == 'PLAYER_OFF']

        values = [events['player_id'], events['player_on_id'], events['player_off_id']]

        events['player_id'] = np.select(masks, values)

        # the home team of a game is the team_id on rows already flagged as the home side
        home_teams = events.loc[(events['home_team'] == True) & events['team_id'].notna(), ['game_id', 'team_id']]

        home_teams = dict(zip(home_teams['game_id'], home_teams['team_id'].astype('int64')))

        # float on both sides of the key: rosters stores ids as Int64, events as float after
        # np.select, and a float/Int64 merge key silently matches nothing
        rosters = rosters.loc[:, ['game_id', 'player_id', 'team_id']].copy()

        rosters['player_id'] = rosters['player_id'].astype('float64')
        rosters['roster_is_home'] = rosters['team_id'].astype('int64') == rosters['game_id'].map(home_teams)
        rosters['roster_team_id'] = rosters['team_id'].astype('float64')

        rosters = rosters.drop(columns='team_id')

        events = events.merge(rosters, on=['game_id', 'player_id'], how='left', validate='m:1')

        resolved = events['roster_is_home'].astype('boolean').where(is_roster_change)

        home_team = events['home_team'].astype('boolean')

        # the roster is authoritative, so a disagreement means the side already on the row was
        # wrong — worth knowing about rather than silently keeping
        n_conflicts = int((home_team.notna() & resolved.notna() & (home_team != resolved)).sum())

        events['home_team'] = home_team.fillna(resolved)

        # the team NAME is left for _fix_missing_team, which reads PFF's own spelling off the
        # rows that carry it
        events['team_id'] = events['team_id'].fillna(events['roster_team_id'].where(is_roster_change))

        n_unresolved = int((is_roster_change & events['home_team'].isna()).sum())

        if n_conflicts or n_unresolved:
            print(f'roster-change rows: {int(is_roster_change.sum()):,}, '
                  f'side unresolved: {n_unresolved:,}, '
                  f'disagreeing with the existing side: {n_conflicts:,}')

        events = events.drop(columns=['player_on_id', 'roster_is_home', 'roster_team_id'])

        return events

    @staticmethod
    def _fix_missing_team(events: pd.DataFrame) -> pd.DataFrame:
        """PFF leaves team_id/home_team/team null on a handful of on-ball rows.

        Recover the team from the player himself: one tournament, one squad per player, so a
        single player_id -> team map covers the dataset. The SIDE is a property of the fixture
        rather than the player — home in one game, away in the next — so it is derived per game
        from whether his team is that game's home team.

        Must run before _actor_target_receiver_players, which picks the tracking list by side.
        Rows with no player_id to key on stay unattributed: they are valid shift(-1) neighbours
        for the one-touch and carry geometry, and _postprocessing drops the action rows among
        them once that geometry is computed."""

        is_bad = events['team_id'].isna() & events['player_id'].notna()

        if not is_bad.any():
            return events

        info = events.loc[events['team_id'].notna() & events['player_id'].notna()]

        # one World Cup, so a player belongs to exactly one squad throughout
        n_teams = info.groupby('player_id', observed=True)['team_id'].nunique()

        assert n_teams[n_teams > 1].empty, 'one player attributed to two teams'

        player_teams = dict(zip(info['player_id'], info['team_id']))
        team_names = dict(zip(info['team_id'], info['team']))

        # the home team of a game is the team_id on rows already flagged as the home side
        home_teams = info.loc[info['home_team'] == True, ['game_id', 'team_id']]
        home_teams = dict(zip(home_teams['game_id'], home_teams['team_id']))

        team_id = events.loc[is_bad, 'player_id'].map(player_teams)

        events.loc[is_bad, 'team_id'] = team_id
        events.loc[is_bad, 'team'] = team_id.map(team_names)
        events.loc[is_bad, 'home_team'] = (team_id == events.loc[is_bad, 'game_id'].map(home_teams))

        n_unrecovered = int(team_id.isna().sum())
        if n_unrecovered:
            print(f'team recovery: {n_unrecovered} of {int(is_bad.sum())} rows had no donor')

        return events

    def _home_team_preprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """Fill the acting side on rows PFF leaves blank.

        Goals name their side. Three kinds of row inherit from the one before, because they
        belong to the episode it started rather than to one of their own: a period end, a
        challenge contesting the ball the previous actor had, and a ball going out off an
        on-ball action. Whatever is left takes the opposite of the next row's side, a blank
        between two possessions marking the change of hands.

        Inheritance runs twice because challenges chain: a tackle following a tackle resolves
        only once its own neighbour has.

        Rows whose neighbour is blank as well stay NaN on purpose: _attack_sign then leaves
        the parity undetermined rather than mirroring the geometry the wrong way, and
        _postprocessing drops the action rows among them.
        """
        events['home_team'] = np.where(events['event'] == 'HOME_GOAL', True, events['home_team'])
        events['home_team'] = np.where(events['event'] == 'AWAY_GOAL', False, events['home_team'])

        # a challenge is charted from the ball carrier's side, so it belongs to whoever had the
        # ball on the row before — not to the defender who forced it
        challenges = ['SHIELDING', 'TACKLE_FROM_BEHIND', 'SHOULDER_TO_SHOULDER',
                      'SLIDE_TACKLE', 'STANDING_TACKLE', 'HAND_TACKLE_BY_GOALKEEPER',
                      'AERIAL_DUEL', 'FIFTY_FIFTY']

        on_ball_events = self.passes + self.clearances + self.carries

        for _ in range(2):
            is_period_end = (events['event'] == 'PERIOD_END')

            is_battle = (events['event'].isin(challenges)
                         & events['event'].shift().isin(on_ball_events + challenges))

            is_out = ((events['event'] == 'BALL_OUT')
                      & events['event'].shift().isin(on_ball_events))

            is_inheriting = (is_period_end | is_battle | is_out) & events['home_team'].isna()

            events['home_team'] = np.where(is_inheriting, events['home_team'].shift(), events['home_team'])

        # nullable boolean: `~` propagates pd.NA instead of raising on None, and np.where
        # would evaluate the inverted branch over the whole column including the blanks
        home_team = events['home_team'].astype('boolean')

        is_same_block = ((events['game_id'].shift(-1) == events['game_id'])
                         & (events['period'].shift(-1) == events['period']))

        events['home_team'] = home_team.fillna(~home_team.shift(-1).where(is_same_block))

        events = events.rename(columns={'home_team': 'is_home'})

        return events

    @staticmethod
    def _actor_target_receiver_players(events: pd.DataFrame) -> pd.DataFrame:
        """Resolve player_id (actor), target_player_id and receiver_player_id to their
        tracking structs. All three are on the same team, so they live in the SAME list as
        home_team indicates — which is why _fix_missing_team must run first.

        Each resolves to {player_id, x, y, confidence, visibility} or None; None means the
        id is set but the player is missing from the tracking frame (off-screen)."""

        role_players_map = {
            'actor': 'player_id',
            'target': 'target_player_id',
            'receiver': 'receiver_player_id',
        }

        def build_index(row) -> dict:
            # is_home is nullable boolean: pd.NA raises in a bare `if`. A row with no resolved
            # side has no roster to look the actor up in, so return nothing rather than silently
            # picking the away list, which would resolve him against the opponents.
            if pd.isna(row['is_home']):
                return {}

            players = row['home_players'] if row['is_home'] else row['away_players']
            return {int(p['player_id']): p for p in players if p['player_id'] is not None}

        players_by_id = events.apply(build_index, axis=1)

        for role, player_id in role_players_map.items():
            infos = [index.get(int(pid)) if pd.notna(pid) else None
                     for index, pid in zip(players_by_id, events[player_id])]

            events[f'{role}_x'] = [p['x'] if p else np.nan for p in infos]
            events[f'{role}_y'] = [p['y'] if p else np.nan for p in infos]
            events[f'{role}_cv_confidence'] = [p['confidence'] if p else np.nan for p in infos]
            events[f'is_{role}_visible'] = [p['visibility'] == 'VISIBLE' if p else np.nan for p in infos]

        return events

    @staticmethod
    def _merge_event_frames(events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """Attach the tracking frame that anchors each event.

        Joins on the shared video clock (event_time in seconds -> milliseconds), not on
        game_event_id: PFF tags frames 1-2 frames late, which drops ~33% of events and
        biases the survivors forward in time.

        Keyed by (game_id, period), not game_id alone — the video clock has gaps up to
        ~139s at period boundaries, so a nearest match could cross into the next period.

        Backward only: the last frame at or before the event, never a later one. The event
        clock has 3 decimals and the frame clock more, so the same instant can round 1 ms
        apart; without the slack 1.3% of events slide a whole frame back.
        Example: event 142.075 s, frames at 142.0754 and 142.0420 -> the first one.

        Tolerance is one frame period (33ms at 29.97 Hz) plus the slack.

        ~0.11% of events stay unmatched: non-action rows (substitutions, whistles, goals)
        and the truncated tail of each period. Both exogenous to the modelled decision.
        Games with no extra-time tracking are removed by `_drop_periods_without_tracking_data`.
        """

        ntsc_fps = 30000 / 1001
        frame_period_ms = 1000 / ntsc_fps  # 33.3667...
        rounding_slack_ms = 1
        tolerance_ms = round(frame_period_ms) + rounding_slack_ms  # int, matches the int64 key

        frames = frames.copy()

        frames['video_time_ms'] = frames['video_time_ms'].round().astype('int64')
        frames['period'] = frames['period'].astype('int64')
        events['video_time_ms'] = (events['event_time'] * 1000).round().astype('int64')

        # merge_asof `by` requires matching dtypes
        for key in ('game_id', 'period'):
            assert events[key].dtype == frames[key].dtype, f'{key} dtype mismatch: {events[key].dtype} vs {frames[key].dtype}'

        # event-row ball coords stay primary; tracking ones become the *_frame cross-check
        collisions = ['ball_x', 'ball_y', 'ball_z', 'is_ball_visible']
        frames = frames.rename(columns={c: f'{c}_frame' for c in collisions})

        events['row'] = np.arange(len(events))

        # the key carries the slack only for the match
        events['video_time_ms'] = events['video_time_ms'] + rounding_slack_ms

        events = pd.merge_asof(events.sort_values('video_time_ms'),
                               frames.sort_values('video_time_ms'),
                               on='video_time_ms',
                               by=['game_id', 'period'],
                               direction='backward',
                               tolerance=tolerance_ms)

        events['video_time_ms'] = events['video_time_ms'] - rounding_slack_ms

        # back to the pipeline order: every shift downstream relies on it
        events = events.sort_values('row').drop(columns='row').reset_index(drop=True)

        is_unmatched = events['frame_id'].isna()
        assert is_unmatched.mean() < 0.01, f'unmatched events: {is_unmatched.mean():.3%}'

        return events

    def _lagged_ball_height(self, events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """Ball height a fixed interval BEFORE the charted instant.

        ball_z on the event row mixes two things. On a clearance the height is a STATE: the
        ball arrived at ~1.9 m and stays there when you step back 400 ms, so the player saw
        it and it forced the choice. On a shot it is a TRACE: 0.60 m at the row against
        0.12 m at 400 ms back — the height was put there by the strike.

        Stepping back separates them. At self.ball_height_lag_ms the clearance signal
        survives intact while the shot's residue collapses, so the column reads as a state
        for every class rather than a state for one and an outcome for another.

        Unlike the ball's x/y, height CAN be fixed this way. Rolling the coordinates back
        helps passes and hurts carries — there the ball is still arriving from the PREVIOUS
        action — so no single lag cleans both. Height has no such conflict: it sits at ~0 on
        carries at every lag.

        A row whose lagged frame falls outside the period gets NaN plus a flag, so an
        imputed zero never reads as a measured ball on the ground.
        """
        ntsc_fps = 30000 / 1001
        tolerance_ms = round(1000 / ntsc_fps)

        ball = frames[['game_id', 'period', 'video_time_ms', 'ball_z']].copy()

        ball['video_time_ms'] = ball['video_time_ms'].round().astype('int64')
        ball['period'] = ball['period'].astype('int64')
        ball = ball.rename(columns={'ball_z': 'ball_z_lagged'}).sort_values('video_time_ms')

        # merge_asof needs the key sorted, but `events` is ordered by (game_id, event_time);
        # carry an explicit row index so the result lands back on the right rows
        lagged = events[['game_id', 'period', 'video_time_ms']].copy()
        lagged['row'] = np.arange(len(lagged))
        lagged['video_time_ms'] = lagged['video_time_ms'] - self.ball_height_lag_ms

        lagged = pd.merge_asof(lagged.sort_values('video_time_ms'),
                               ball,
                               on='video_time_ms',
                               by=['game_id', 'period'],
                               direction='nearest',
                               tolerance=tolerance_ms)

        lagged = lagged.sort_values('row')

        events['ball_z_lagged'] = lagged['ball_z_lagged'].to_numpy()
        events['is_ball_z_lagged_known'] = events['ball_z_lagged'].notna()

        return events

    @staticmethod
    def build_roster_key(events: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
        """Map (game_id, is_home_team, jersey) -> player_id.

        Tracking players are identified by shirt number and side; the roster carries team_id.
        The bridge is the home team per game, taken from the events flagged as the home side.
        Both team_id columns are cast to int64 before comparing — rosters stores it as str,
        events as float, and a str/float == is silently False."""

        rosters = rosters.copy()

        home_teams = events.loc[(events['is_home'] == True) & events['team_id'].notna(), ['game_id', 'team_id']]

        home_teams = dict(zip(home_teams['game_id'], home_teams['team_id'].astype('int64')))

        rosters['is_home_team'] = (rosters['team_id'] == rosters['game_id'].map(home_teams))

        rosters['jersey'] = rosters['jersey'].astype('int64').astype('Int16')

        rosters = rosters[['game_id', 'is_home_team', 'jersey', 'player_id']]

        dupes = rosters.duplicated(['game_id', 'is_home_team', 'jersey']).sum()
        if dupes > 0:
            raise ValueError(f"{dupes} duplicate (game, side, jersey) in rosters — cannot map to player_id")

        return rosters

    def _merge_tracking_players(self, events: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
        """Attach tracking-derived actor position, role velocities, and per-frame lists.

        Reads preprocessed_players once per game, filtered to the frames events land on
        (the full player-frame table is ~260M rows). frame_id comes from
        _merge_event_frames, so it is the frame at the event instant, not PFF's late tag.

        1. actor_*_frame: ball-carrier's tracked coordinates at the event frame. Kept
           next to the event-struct actor_x/actor_y — different source, lets us test
           which pairs better.
        2. Role velocities (actor/target/receiver *_v_x/_v_y): tracked velocity of each
           named player at the event frame.
        3. frame_home_players / frame_away_players: full tracked roster on that frame,
           kept alongside the event-struct lists, same reason.

        Each packed player carries v_reason and is_visible as missingness indicators:
        v_x/v_y are null exactly when v_reason != 0, so a downstream zero-fill cannot
        otherwise separate "velocity unknown" from "player stationary". is_visible is
        the endogenous channel — off-camera because the broadcast followed the ball,
        correlated with the pass being made.

        Velocity is causal (backward window ending at the frame). Smoothed coordinates
        stay on the actor_*_smoothed_frame columns for the causality audit only and are
        NOT packed into the lists: PFF's smoother is bidirectional, and the lists go to the models.
        """
        # jersey -> player_id
        rosters = self.build_roster_key(events, rosters)

        event_frames = events[['game_id', 'frame_id']].dropna()
        event_frames['frame_id'] = event_frames['frame_id'].astype('int32')

        frames_by_game = event_frames.groupby('game_id')['frame_id'].agg(set)

        players_list = []
        for game_id, frame_ids in frames_by_game.items():
            path = Path(config.data['pff']['preprocessed_players']) / f'{game_id}.feather'

            players = pd.read_feather(path, columns=self.preprocessed_players_columns)

            players = players[players['frame_id'].isin(frame_ids)]

            players_list.append(players)

        players = pd.concat(players_list, ignore_index=True)

        players = players.merge(rosters, on=['game_id', 'is_home_team', 'jersey'], how='left', validate='m:1')

        assert players['player_id'].notna().all(), 'unresolved jersey -> player_id in tracking'

        assert (players['vx'].isna() == (players['v_reason'] != 0)).all(), 'vx nulls and v_reason != 0 disagree'

        # actor location at the event frame
        # NOTE: *_smoothed are non-causal — audit only, not features until the
        # restart-anchor causality diagnostic passes.
        actor = (players
                 .loc[:, ['game_id', 'frame_id', 'player_id', 'x', 'y',
                          'x_smoothed', 'y_smoothed', 'is_visible', 'confidence']]
                 .rename(columns={'x': 'actor_x_frame',
                                  'y': 'actor_y_frame',
                                  'x_smoothed': 'actor_x_smoothed_frame',
                                  'y_smoothed': 'actor_y_smoothed_frame',
                                  'is_visible': 'is_actor_visible_frame',
                                  'confidence': 'actor_confidence_frame'}))

        events = events.merge(actor, on=['game_id', 'frame_id', 'player_id'], how='left', validate='m:1')

        # velocity for each named role
        role_velocities = (players
                           .loc[players['v_reason'] == 0, ['game_id', 'frame_id', 'player_id', 'vx', 'vy']]
                           .set_index(['game_id', 'frame_id', 'player_id']))

        assert role_velocities.index.is_unique, 'duplicate (game_id, frame_id, player_id) in tracking'

        vx, vy = role_velocities['vx'], role_velocities['vy']

        for role, player_id in (('actor', 'player_id'),
                                ('target', 'target_player_id'),
                                ('receiver', 'receiver_player_id')):
            idx = pd.MultiIndex.from_arrays([events['game_id'], events['frame_id'], events[player_id]])

            events[f'{role}_v_x'] = idx.map(vx).astype('float32')
            events[f'{role}_v_y'] = idx.map(vy).astype('float32')

        # per-frame player lists
        def _pack(players: pd.DataFrame) -> dict:
            # already rounded upstream; only NaN -> None is needed, NaN does not
            # survive serialization cleanly
            float_cols = {'x': 'x', 'y': 'y', 'vx': 'v_x', 'vy': 'v_y', 'ax': 'a_x', 'ay': 'a_y'}

            cleaned = {out: players[src].astype(object).where(players[src].notna(), None)
                       for src, out in float_cols.items()}

            records = [
                {'player_id': p,
                 'x': x,
                 'y': y,
                 'v_x': a,
                 'v_y': b,
                 'a_x': c,
                 'a_y': d,
                 'v_reason': int(r),
                 'is_visible': bool(vis)}
                for p, x, y, a, b, c, d, r, vis in zip(players['player_id'],
                                                       cleaned['x'], cleaned['y'], cleaned['v_x'], cleaned['v_y'],
                                                       cleaned['a_x'], cleaned['a_y'],
                                                       players['v_reason'], players['is_visible'])
            ]

            positions = players.groupby(['game_id', 'frame_id'], sort=False).indices

            return {key: [records[i] for i in pos] for key, pos in positions.items()}

        home_lists = _pack(players[players['is_home_team'] == True].reset_index(drop=True))
        away_lists = _pack(players[players['is_home_team'] == False].reset_index(drop=True))

        # keys must be int to match the tracking dtype; unmatched events carry a NaN
        # frame_id and get an empty list without being counted as a tracking gap
        has_frame = events['frame_id'].notna().to_numpy()
        keys = [(g, int(f)) if ok else None
                for g, f, ok in zip(events['game_id'], events['frame_id'], has_frame)]

        events['frame_home_players'] = [home_lists.get(k, []) for k in keys]
        events['frame_away_players'] = [away_lists.get(k, []) for k in keys]

        return events

    @staticmethod
    def _drop_touch_before_aerial_duel(events: pd.DataFrame) -> pd.DataFrame:
        """Drop a reception charted just before the same player's aerial duel.

        In play the duel comes first and the touch is its outcome; the action after the duel
        then reads is_aerial. Kept, the reception would be a carry decision out of order.
        Example: Kounde FIRST_TOUCH, AERIAL_DUEL, PASS at 26:01 -> FIRST_TOUCH goes.
        """
        is_same_block = ((events['game_id'].shift(-1) == events['game_id'])
                         & (events['period'].shift(-1) == events['period']))

        is_touch_before_duel = (events['event'].str.endswith('FIRST_TOUCH', na=False)
                                & (events['event'].shift(-1) == 'AERIAL_DUEL')
                                & (events['player_id'].shift(-1) == events['player_id']).fillna(False)
                                & is_same_block)

        return events[~is_touch_before_duel].reset_index(drop=True)

    def _drop_one_touch(self, events: pd.DataFrame) -> pd.DataFrame:
        """Drop a reception row when its single-touch possession has a later row carrying the decision.

        touches == 1: every row of the game event describes one touch. A tackle may sit between
        the reception and the decision, so the whole game event is searched, not the next row.
        A duel row counts as the later row too (control_states holds the tackles and shielding): received and
        tackled at once is no decision, so the reception goes and the duel is never an intention row.
        ~530 receptions of the tournament, 0.4% of the intention rows; with touches > 1 the reception stays.
        Example: IT, STANDING_TACKLE, PASS, touches 1 -> IT goes; IT + STANDING_TACKLE alone, touches 1 -> IT goes
        as well (de Paul fouled on the reception at 46:33 of the final); the same with touches 3 -> IT stays.
        """
        is_first_touch = events['event'].str.endswith('FIRST_TOUCH', na=False)
        is_decision = events['event'].isin(self.control_states) & ~is_first_touch

        position = pd.Series(np.arange(len(events)), index=events.index)
        last_decision = (position.where(is_decision, -1)
                         .groupby(events['game_event_id'])
                         .transform('max'))

        is_one_touch = (is_first_touch
                        & events['game_event_id'].notna()
                        & (last_decision > position)
                        & (events['touches'] == 1).fillna(False))

        return events[~is_one_touch].reset_index(drop=True)

    def _drop_simultaneous_actions(self, events: pd.DataFrame) -> pd.DataFrame:
        """One decision per player and instant: PFF charts two actions of a player in the same ms.

        A carry next to another action goes: the state is the one of the pass, the carry label is wrong.
        Of two rows of the same kind the last stays.
        Example: CARRY, PASS at 2512.112 -> PASS; DRIBBLE, DRIBBLE at 4386.654 -> the second DRIBBLE.
        """
        keys = ['game_id', 'period', 'event_time', 'player_id']

        is_action = events['event'].isin(self.action_events) & events['player_id'].notna()
        is_carry = events['event'].isin(self.carries)

        has_other_action = (is_action & ~is_carry).groupby([events[key] for key in keys]).transform('any')
        has_other_action = has_other_action.reindex(events.index, fill_value=False)

        is_carry_next_to_action = is_action & is_carry & has_other_action

        is_repeated = (is_action & ~is_carry_next_to_action
                       & events.loc[is_action & ~is_carry_next_to_action].duplicated(keys, keep='last')
                       .reindex(events.index, fill_value=False))

        is_dropped = is_carry_next_to_action | is_repeated

        print(f'simultaneous actions of one player dropped: {int(is_dropped.sum())} '
              f'{events.loc[is_dropped, "event"].value_counts().to_dict()}')

        return events[~is_dropped].reset_index(drop=True)

    def _attack_sign(self, events: pd.DataFrame, sides: pd.DataFrame) -> pd.DataFrame:
        """+1 if the acting team attacks toward +x, -1 toward -x.

        The side each team defended is measured from tracking per (game_id, period) — see
        CoordinatesPreprocessing.build_attack_sides — with the game-periods in mirrored_attack_sides
        flipped: there the keeper anchor contradicts both the meta and the events themselves.

        The table is already per-period, so there is no half-parity term: applying one would
        invert every second half.

        `is_home_left` names the side of the HOME GOAL, so the home team attacks the other
        way — hence the negation. The away team defends the opposite end, hence the XOR.

        NaN wherever parity is not fully determined: a neutral row with no is_home, or a
        period whose side could not be resolved. NaN propagates into every geometry feature,
        so a mirrored vector can never be fabricated.
        """
        sides = sides.copy()

        is_mirrored = pd.Series([(int(g), int(p)) in self.mirrored_attack_sides
                                 for g, p in zip(sides['game_id'], sides['period'])], index=sides.index)

        sides['is_home_left'] = sides['is_home_left'].astype('boolean')
        sides.loc[is_mirrored, 'is_home_left'] = ~sides.loc[is_mirrored, 'is_home_left']

        events = events.merge(sides, how='left', on=['game_id', 'period'], validate='m:1')

        # `== True` collapses NA to False, so missingness is read off the raw columns
        is_missing = events['is_home'].isna().to_numpy() | events['is_home_left'].isna().to_numpy()

        is_away = (events['is_home'] == False).fillna(False).to_numpy(dtype=bool)
        is_home_left = events['is_home_left'].fillna(False).to_numpy(dtype=bool)

        attacks_neg_x = ~(is_home_left ^ is_away)

        events['attack_sign'] = np.select([is_missing, attacks_neg_x], [np.nan, -1.0], default=1.0)

        events = events.drop(columns='is_home_left')

        return events

    @staticmethod
    def _normalize_coordinates(events: pd.DataFrame) -> pd.DataFrame:
        """Attack-normalize every spatial column so the acting team always attacks +x.

        A 180° rotation about pitch centre: x, y and the velocity components take the SAME
        per-row sign (centre-origin confirmed — median ~0, symmetric range). z (height) is
        left untouched, which is why ball_z_lagged needs no _norm twin; confidence /
        visibility / ids / jerseys are not spatial either.

        A NaN attack_sign blanks that row's *_norm columns. Expected on pause rows (no
        acting team); action rows without a sign are dropped in _postprocessing.

        The sign applies to BOTH player lists on a row: a whole-pitch rotation relative to
        the acting team, so home and away rotate together and handedness survives.
        """
        sign = events['attack_sign']

        # x, y flip; z stays; v_x/v_y rotate exactly like positions
        xy_columns = [
            'ball_x', 'ball_y',
            'actor_x', 'actor_y', 'target_x', 'target_y', 'receiver_x', 'receiver_y',
            'ball_x_frame', 'ball_y_frame',
            'ball_x_smoothed', 'ball_y_smoothed',
            'actor_x_frame', 'actor_y_frame',
            'actor_x_smoothed_frame', 'actor_y_smoothed_frame',
            'ball_x_frame_fixed', 'ball_y_frame_fixed',
            'actor_v_x', 'actor_v_y', 'target_v_x', 'target_v_y', 'receiver_v_x', 'receiver_v_y',
        ]
        for col in xy_columns:
            events[col + '_norm'] = events[col] * sign

        # home/away_players carry x/y only; frame_*_players also carry the velocity and the acceleration
        list_flip_keys = {
            'home_players': ('x', 'y'),
            'away_players': ('x', 'y'),
            'frame_home_players': ('x', 'y', 'v_x', 'v_y', 'a_x', 'a_y'),
            'frame_away_players': ('x', 'y', 'v_x', 'v_y', 'a_x', 'a_y'),
        }

        def _flip_list(players: list, s, keys: tuple) -> list:
            if not players:
                return players
            out = []
            for p in players:
                q = dict(p)
                for k in keys:
                    v = q.get(k)
                    if v is not None:
                        q[k] = v * s
                out.append(q)
            return out

        signs = sign.to_numpy()
        for col, keys in list_flip_keys.items():
            events[col + '_norm'] = [_flip_list(players, s, keys) for players, s in zip(events[col], signs)]

        return events

    def _check_attack_direction(self, events: pd.DataFrame) -> None:
        """Shots and crosses must happen in the opponents' half after normalization.

        A game-period where more than max_own_half_share of them sit beyond own_half_x has a
        mirrored attack_sign — the defect found in extra time of 10506 and 10517. Stops the run
        rather than letting every geometric feature of that period flip silently.
        """
        attacks = events.loc[events['event'].isin(['SHOT', 'CROSS']) & events['actor_x_norm'].notna()]

        share = (attacks['actor_x_norm'] < self.own_half_x).groupby([attacks['game_id'], attacks['period']]).mean()

        bad = share[share > self.max_own_half_share]

        assert bad.empty, (f'mirrored attack sign, shots/crosses from the own half: '
                           f'{bad.round(3).to_dict()} — add these game-periods to mirrored_attack_sides')

    def _fix_ball_coordinates(self, events: pd.DataFrame) -> pd.DataFrame:
        """Causal ball fix, regular time only.

        Broken = detection failed AND result implausible: coordinate missing, or the tracker
        flags the ball ESTIMATED (not seen) AND it lands further from the actor than a
        possession ball plausibly sits for this event. A VISIBLE ball is trusted at any
        distance — a long pass caught in flight is real geometry. Replacement is the actor's
        position in the same frame: present-moment, no smoothing, no future.

        Extra time (periods 3-4) is flagged but NOT fixed: the actor signal is itself ~62%
        wrong there, so substituting it would replace an honest NaN with a confident wrong
        coordinate."""
        separation = np.hypot(events['actor_x_frame'] - events['ball_x_frame'],
                              events['actor_y_frame'] - events['ball_y_frame'])
        limit = events['event'].map(self.far_threshold_m).fillna(self.default_far_m)

        is_possession = events['event'].isin(self.action_events)
        is_has_actor = events['actor_x_frame'].notna()
        is_regular = events['period'].isin([1, 2])

        is_ball_missing = events['ball_x_frame'].isna()

        is_ball_estimated = events['is_ball_visible_frame'] == False

        is_broken = is_possession & is_has_actor & (is_ball_missing | (is_ball_estimated & (separation > limit)))
        is_fixed = is_broken & is_regular

        events['ball_x_frame_fixed'] = np.where(is_fixed, events['actor_x_frame'], events['ball_x_frame'])
        events['ball_y_frame_fixed'] = np.where(is_fixed, events['actor_y_frame'], events['ball_y_frame'])
        events['is_ball_fixed'] = is_fixed
        events['is_ball_broken_unfixed'] = is_broken & ~is_regular

        return events

    def _aerial_duels(self, events: pd.DataFrame) -> pd.DataFrame:
        """The touch made IN the duel: the duel and the touch are one event.

        By time, not by a list of events: a list flags a foot pass 5 s after the duel too.
        Example: AERIAL_DUEL, PASS 0.03 s later, HEAD -> True; AERIAL_DUEL, CARRY 2 s later -> False.

        The condition
            | (events['player_id'] == events['home_duel_player_id'].shift())
            | (events['player_id'] == events['away_duel_player_id'].shift())
        is not correct as NaN in player_id means that nobody touches the ball.
        """
        is_aerial_action = (
                (events['event'].shift() == 'AERIAL_DUEL')
                & (events['player_id'] == events['player_id'].shift())
                & (events['period'] == events['period'].shift())
                & ((events['event_time'] - events['event_time'].shift()) <= self.duel_touch_max_seconds)
        )
        events['is_aerial'] = is_aerial_action

        return events

    def _ground_duels(self, events: pd.DataFrame) -> pd.DataFrame:
        """The touch made IN the fifty-fifty, by time as in _aerial_duels.

        Without the time rule 259 of 908 flagged rows came later than 0.2 s after the duel: ordinary play.
        Example: FIFTY_FIFTY, PASS 0.1 s later -> True; FIFTY_FIFTY, CARRY 1.5 s later -> False.
        """
        is_ground_action = (
                (events['event'].shift() == 'FIFTY_FIFTY')
                & (events['player_id'] == events['player_id'].shift())
                & (events['period'] == events['period'].shift())
                & ((events['event_time'] - events['event_time'].shift()) <= self.duel_touch_max_seconds)
        )
        events['is_ground'] = is_ground_action

        return events

    def _control_states(self, events: pd.DataFrame) -> pd.DataFrame:
        """"""
        events['is_control'] = (events['event'].isin(self.control_states)
                                & (events['is_aerial'] == False)
                                & (events['is_ground'] == False))

        return events

    @staticmethod
    def _score_state(events: pd.DataFrame) -> pd.DataFrame:
        """"""

        is_home_goal = (events['event'] == 'HOME_GOAL').astype(int)
        is_away_goal = (events['event'] == 'AWAY_GOAL').astype(int)

        events['home_goals'] = is_home_goal.groupby(events['game_id']).cumsum() - is_home_goal
        events['away_goals'] = is_away_goal.groupby(events['game_id']).cumsum() - is_away_goal

        return events

    @staticmethod
    def _players_number_state(events: pd.DataFrame) -> pd.DataFrame:
        """Players on pitch. PLAYER_OFF removes a player; he returns either via PLAYER_ON (came back
        himself) or via the SUBSTITUTION naming him in player_off_id (replaced while off). A
        SUBSTITUTION of a player who is on the pitch is a plain swap and neutral. A red card is a
        PLAYER_OFF with neither, so the count stays down.

        Side comes from the row itself: _substitutions resolves it from the roster, so the
        off_pitch fallback is only needed where that lookup found nothing.

        is_home is a nullable boolean, so iteration yields np.bool_ / pd.NA rather than the
        Python singletons — an `is True` test silently never matches and both counters stay
        pinned at 11. Compare by value, and let a row with no resolved side move neither.
        """
        home_numbers, away_numbers = [], []
        home_number = away_number = 11
        off_pitch, current_game_id = {}, None

        for game_id, is_home, event, player_off_id, player_id in zip(
                events['game_id'], events['is_home'], events['event'],
                events['player_off_id'], events['player_id']):

            if game_id != current_game_id:
                home_number = away_number = 11
                off_pitch, current_game_id = {}, game_id

            delta, side = 0, is_home
            if event == 'PLAYER_OFF':
                delta, off_pitch[player_off_id] = -1, is_home
            elif event == 'PLAYER_ON':
                delta, side = 1, off_pitch.pop(player_id, is_home)
            elif event == 'SUBSTITUTION' and player_off_id in off_pitch:
                delta, side = 1, off_pitch.pop(player_off_id)

            if delta and not pd.isna(side):
                if bool(side):
                    home_number += delta
                else:
                    away_number += delta

            home_numbers.append(home_number)
            away_numbers.append(away_number)

        events['home_players_number'] = home_numbers
        events['away_players_number'] = away_numbers

        return events

    def _statsbomb_actor_vote(self, events: pd.DataFrame) -> pd.DataFrame:
        """New actor where StatsBomb and the tracking agree against PFF, flags where nobody wins (PffStatsBombLabels.actor_vote).

        Before _passes_preprocessing: a target recovered from the next row takes the corrected actor.
        Example: PFF Perisic PASS, StatsBomb Kramaric, Kramaric 1.2 m from the ball -> player_id = Kramaric.
        """
        # the first pass: no vote yet (PffStatsBombLabels.actor_vote reads these events); a vote of an earlier build
        # would replace the actors before the vote and it would find nothing to replace
        if not self.is_vote or not Path(config.data['pff']['sb_actor_vote']).exists():
            events['is_sb_actor_replaced'] = False
            events['is_actor_disputed'] = False
            events['is_target_disputed'] = False

            return events

        vote = pd.read_feather(config.data['pff']['sb_actor_vote'])

        events = events.merge(vote[['game_id', 'event_id', 'sb_actor_id', 'is_actor_disputed', 'is_target_disputed']],
                              on=['game_id', 'event_id'], how='left', validate='many_to_one')

        events['is_sb_actor_replaced'] = events['sb_actor_id'].notna()
        events['player_id'] = events['sb_actor_id'].fillna(events['player_id']).astype(events['player_id'].dtype)

        names = events[['game_id', 'player_id', 'player']].dropna().drop_duplicates(['game_id', 'player_id'])
        names = dict(zip(zip(names['game_id'], names['player_id']), names['player']))

        events.loc[events['is_sb_actor_replaced'], 'player'] = [
            names.get((g, p)) for g, p in events.loc[events['is_sb_actor_replaced'], ['game_id', 'player_id']].to_numpy()]

        events['is_actor_disputed'] = events['is_actor_disputed'] == True
        events['is_target_disputed'] = events['is_target_disputed'] == True

        print(f"StatsBomb vote: actor replaced {int(events['is_sb_actor_replaced'].sum()):,}, "
              f"actor disputed {int(events['is_actor_disputed'].sum()):,}, "
              f"target disputed {int(events['is_target_disputed'].sum()):,}")

        return events.drop(columns=['sb_actor_id'])

    def _passes_preprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """Coalesce cross fields into pass fields, recover a missing pass target from the next row.

        Runs before _actor_target_receiver_players, otherwise a recovered id has no coordinates
        and the pass stays censored. Precedence: aerial duel, teammate's shot, complete pass.
        Example: PASS (no target) -> teammate's SHOT -> target = the shooter.
        """
        events['pass_outcome'] = np.where(events['pass_outcome'].notna(), events['pass_outcome'], events['cross_outcome'])
        events['pass_type'] = np.where(events['pass_type'].notna(), events['pass_type'], events['cross_type'])

        events = events.drop(columns=['cross_outcome', 'cross_type'])

        is_same_block = ((events['game_id'].shift(-1) == events['game_id'])
                         & (events['period'].shift(-1) == events['period']))

        # nullable boolean: NA means the side is unknown, never a match
        is_home = (events['is_home'] == True).fillna(False)
        is_away = (events['is_home'] == False).fillna(False)
        is_next_same_side = (events['is_home'].shift(-1) == events['is_home']).fillna(False) & is_same_block

        is_untargeted = events['event'].isin(self.passes) & events['target_player_id'].isna()
        next_event = events['event'].shift(-1)

        is_to_duel = is_untargeted & is_same_block & (next_event == 'AERIAL_DUEL')
        is_to_shot = is_untargeted & is_next_same_side & (next_event == 'SHOT')
        is_complete = is_untargeted & is_next_same_side & (events['pass_outcome'] == 'COMPLETE')

        masks = [is_to_duel & is_home, is_to_duel & is_away, is_to_shot, is_complete]

        values = [events['home_duel_player_id'].shift(-1), events['away_duel_player_id'].shift(-1),
                  events['player_id'].shift(-1), events['player_id'].shift(-1)]

        events['target_player_id'] = np.select(masks, values, default=events['target_player_id'])

        return events

    def _postprocessing(self, events: pd.DataFrame) -> pd.DataFrame:
        """Coalesce FIRST_TOUCH reception fields into event-level columns, union
        defender/blocker ids, drop action rows with unresolved parity, select schema."""

        # On FIRST_TOUCH the reception IS the event — no distribution, so body_part /
        # ball_height are empty (verified: 0 of 47,339 populated). Fill from first_touch_*
        # so these columns mean "body part / ball height involved in this event" everywhere.
        # The is_first_touch & .isna() guard is load-bearing: never fill on distributions.
        is_first_touch = events['event'].str.endswith('FIRST_TOUCH', na=False)

        events['body_part'] = np.where(is_first_touch & events['body_part'].isna(),
                                       events['first_touch_body_part'], events['body_part'])

        events['ball_height'] = np.where(is_first_touch & events['ball_height'].isna(),
                                         events['first_touch_height'], events['ball_height'])

        # Same for pressure: 0 of 47,339 FIRST_TOUCH rows carry pressure_type, the info
        # lives only in first_touch_pressure_*.
        events['pressure_type'] = np.where(is_first_touch & events['pressure_type'].isna(),
                                           events['first_touch_pressure'], events['pressure_type'])

        events['pressure_player_id'] = np.where(is_first_touch & events['pressure_player_id'].isna(),
                                                events['first_touch_pressure_player_id'], events['pressure_player_id'])

        # now recoverable via a within-possession lag on the coalesced columns
        events = events.drop(columns=['first_touch_body_part', 'first_touch_height',
                                      'first_touch_pressure', 'first_touch_pressure_player_id'])

        # defender_player_id: defender on outcome "D" (interception). blocker_player_id:
        # defender on outcome "B" (blocked), also on blocked clearances and shots.
        # Mutually exclusive per row, so coalesce.
        assert not (events['defender_player_id'].notna()
                    & events['blocker_player_id'].notna()).any(), 'defender/blocker overlap'

        events['defender_id'] = events['defender_player_id'].fillna(events['blocker_player_id'])

        events = events.drop(columns=['defender_player_id', 'blocker_player_id'])

        # Parity is NaN on ~5% of rows, almost all legitimately: whistles, ball-out,
        # substitutions, period ends and duels have no acting team, so is_home is null.
        # Those stay — they mark pauses and possession changes, and dropping them would
        # splice episodes across a stoppage in the downstream shift-based geometry. Only
        # ACTION rows without a sign are a defect: their *_norm columns are all NaN.
        is_unresolved = events['attack_sign'].isna()
        is_action_unresolved = is_unresolved & events['event'].isin(self.action_events)

        assert is_action_unresolved.sum() < 50, (
            f'unresolved attack sign on action rows: {is_action_unresolved.sum()} '
            f'{events.loc[is_action_unresolved, "event"].value_counts().to_dict()}'
        )

        events = events[~is_action_unresolved]

        events = events.loc[:, self.output_columns].reset_index(drop=True)

        return events

    def transform(self):
        events = pd.read_feather(config.data['pff']['events'], columns=self.input_columns)
        frames = pd.read_feather(config.data['pff']['frames'], columns=self.frames_columns)
        rosters = pd.read_feather(config.data['pff']['rosters'], columns=self.rosters_columns)

        attack_sides = pd.read_feather(config.data['pff']['attack_sides'], columns=self.attack_sides_columns)

        events = self._parse_game_events(events)
        events = self._parse_possession_events(events)
        events = self._parse_initial_touch(events)
        events = self._parse_fouls(events)
        events = self._parse_grades(events)
        events = self._parse_ball(events)
        events = self._parse_event_frames(events)

        events = self._drop_periods_without_tracking_data(events, frames)
        events = self._sort_events(events)

        events = self._apply_labels_to_events(events)
        events = self._values_preprocessing(events)
        events = self._add_readable_period_clock(events)
        events = self._substitutions(events, rosters)

        # before _actor_target_receiver_players: a null side resolves the actor
        # against the opposing team's list
        events = self._fix_missing_team(events)
        events = self._home_team_preprocessing(events)

        # the duel's touch first: _drop_one_touch then sees the game event without it
        events = self._drop_touch_before_aerial_duel(events)
        events = self._drop_one_touch(events)
        events = self._drop_simultaneous_actions(events)

        # PFF actor against StatsBomb and the tracking: before the target recovery and the lookups
        events = self._statsbomb_actor_vote(events)

        # before the tracking lookups: a recovered target needs its coordinates
        events = self._passes_preprocessing(events)

        events = self._actor_target_receiver_players(events)

        # video_time_ms is created here and consumed by the lagged read below
        events = self._merge_event_frames(events, frames)
        events = self._lagged_ball_height(events, frames)

        events = self._merge_tracking_players(events, rosters)
        events = self._fix_ball_coordinates(events)

        events = self._attack_sign(events, attack_sides)
        events = self._normalize_coordinates(events)

        # stops the run if a game-period is mirrored: shots and crosses from the own half
        self._check_attack_direction(events)

        events = self._aerial_duels(events)
        events = self._ground_duels(events)
        events = self._control_states(events)
        events = self._score_state(events)
        events = self._players_number_state(events)

        events = self._postprocessing(events)

        save_feather(events, config.data['pff']['preprocessed_events'], compression_level=3)

        return events


