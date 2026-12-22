"""
Constant mappings for PFF FC coded columns (per Event Data Specification v2.5).

Each constant is a dict of code -> human-readable label, written in
CONSTANT_STYLE (e.g. "First half kick off" -> "FIRST_HALF_KICK_OFF").
Constants only: no functions, no dependencies.
"""

GAME_EVENT_TYPE = {
    "FIRSTKICKOFF": "FIRST_HALF_KICK_OFF",
    "SECONDKICKOFF": "SECOND_HALF_KICK_OFF",
    "THIRDKICKOFF": "FIRST_HALF_OF_EXTRA_TIME",
    "FOURTHKICKOFF": "SECOND_HALF_OF_EXTRA_TIME",
    "FOUL": "ADDITIONAL_FOUL",
    "END": "END_OF_HALF_OR_GAME",
    # "G": "BALL_HITS_WOODWORK_OR_CORNER_FLAG_AND_COMES_BACK_INTO_PLAY",
    "G": "BALL_HITS_WOODWORK_OR_CORNER_FLAG",
    "OFF": "PLAYER_OFF",
    "ON": "PLAYER_ON",
    "OTB": "BALL_POSSESSION",
    "OUT": "BALL_OUT_OF_PLAY",
    "SUB": "SUBSTITUTION",
}

POSSESSION_EVENT_TYPE = {
    "BC": "CARRY",
    "CH": "CHALLENGE",
    "CL": "CLEARANCE",
    "CR": "CROSS",
    "FO": "FOUL",
    "IT": "FIRST_TOUCH",
    "PA": "PASS",
    "RE": "REBOUND",
    "SH": "SHOT",
    "TC": "TOUCH",
}



SETPIECE_TYPE = {
    "C": "CORNER_KICK",
    "D": "DROP_BALL",
    "F": "FREE_KICK",
    "G": "GOAL_KICK",
    "K": "KICKOFF",
    "O": "OPEN_PLAY",
    "P": "PENALTY",
    "T": "THROW_IN",
}

END_TYPE = {
    "1": "END_OF_FIRST_HALF",
    "2": "END_OF_SECOND_HALF",
    "FIRST": "END_OF_FIRST_HALF",
    "SECOND": "END_OF_SECOND_HALF",
    "F": "END_OF_FIRST_HALF_OF_EXTRA_TIME",
    "G": "END_OF_GAME",
}

OUT_TYPE = {
    "A": "AWAY_SCORE",
    "H": "HOME_SCORE",
    "T": "OUT_OF_TOUCH",
    "W": "WHISTLE",
}

SUB_TYPE = {
    "H": "HEAD_INJURY",
    "S": "STANDARD",
}

PLAYER_OFF_TYPE = {
    "E": "EQUIPMENT",
    "I": "INJURY",
    "M": "MISCELLANEOUS",
    "R": "RED_CARD",
}

BODY_TYPE = {
    # This dataset uses L/R/TWOHANDS where the spec lists LF/RF/2H.
    "L": "LEFT_FOOT",
    "R": "RIGHT_FOOT",
    "TWOHANDS": "TWO_HANDS",
    "2H": "TWO_HANDS",
    "BA": "BACK",
    "BO": "BOTTOM",
    "CA": "TWO_HAND_CATCH",
    "CH": "CHEST",
    "HE": "HEAD",
    "LA": "LEFT_ARM",
    "LB": "LEFT_BACK_HEEL",
    "LC": "LEFT_SHOULDER",
    "LF": "LEFT_FOOT",
    "LH": "LEFT_HAND",
    "LK": "LEFT_KNEE",
    "LS": "LEFT_SHIN",
    "LT": "LEFT_THIGH",
    "PA": "TWO_HAND_PALM",
    "PU": "TWO_HAND_PUNCH",
    "RA": "RIGHT_ARM",
    "RB": "RIGHT_BACK_HEEL",
    "RC": "RIGHT_SHOULDER",
    "RF": "RIGHT_FOOT",
    "RH": "RIGHT_HAND",
    "RK": "RIGHT_KNEE",
    "RS": "RIGHT_SHIN",
    "RT": "RIGHT_THIGH",
    "VM": "VIDEO_MISSING",
}

HEIGHT_TYPE = {
    "A": "ABOVE_HEAD",
    "G": "ON_THE_GROUND",
    "H": "BETWEEN_WAIST_AND_HEAD",
    "L": "BETWEEN_GROUND_AND_WAIST",
    "M": "VIDEO_MISSING",
    "V": "HALF_VOLLEY",
}

FACING_TYPE = {
    "B": "BACK_TO_GOAL",
    "G": "GOAL",
    "L": "LATERAL",
}

INITIAL_TOUCH_TYPE = {
    "B": "HARD_TO_CONTROL_BUT_BAD",
    "G": "HARD_TO_CONTROL_AND_GOOD",
    "M": "MISCONTROL",
    "P": "PLUS",
    "S": "STANDARD",
}

INITIAL_PRESSURE_TYPE = {
    "A": "ATTEMPTED_PRESSURE",
    "L": "PASSING_LANE_PRESSURE",
    "N": "NO_PRESSURE",
    "P": "PLAYER_PRESSURED",
}

PRESSURE_TYPE = INITIAL_PRESSURE_TYPE  # same options, applies to events instead

PASS_TYPE = {
    "B": "CUTBACK",
    "C": "CREATES_CONTEST",
    "F": "FLICK_ON",
    "H": "LONG_THROW_TO_BOX",
    "O": "OVER_THE_TOP",
    "S": "STANDARD_PASS",
    "T": "THROUGH_BALL",
    "W": "SWITCH",
}

PASS_OUTCOME_TYPE = {
    "B": "BLOCKED",
    "C": "COMPLETE",
    "D": "DEFENSIVE_INTERCEPTION",
    "G": "INADVERTENT_SHOT_AT_OWN_GOAL",
    "I": "INADVERTENT_SHOT_AT_GOAL",
    "O": "OUT_OF_PLAY",
    "S": "STOPPAGE",
}

CROSS_TYPE = {
    "D": "DRILLED",
    "F": "FLOATED",
    "I": "INSWINGER",
    "O": "OUTSWINGER",
    "P": "PLACED",
}

CROSS_ZONE_TYPE = {
    "C": "CENTRAL",
    "N": "NEAR_POST",
    "S": "SIX_YARD_BOX",
    "F": "FAR_POST",
}

CROSS_OUTCOME_TYPE = {
    "B": "BLOCKED",
    "C": "COMPLETE",
    "D": "DEFENSIVE_INTERCEPTION",
    "I": "INADVERTENT_SHOT_AT_GOAL",
    "O": "OUT_OF_PLAY",
    "S": "STOPPAGE",
    "U": "OUT_OF_PLAY",  # present in raw_data, not in spec; assumed out of play
}

ACCURACY_TYPE = {
    "A": "AWAY_FROM_DEFENDER",
    "C": "CHECKS_MOVEMENT",
    "E": "LEADS_INTO_CHALLENGE",
    "H": "HEAVY",
    "I": "IN_STRIDE",
    "L": "LIGHT",
    "P": "PRECISE",
    "R": "REDIRECTS",
    "S": "STANDARD",
}

INCOMPLETION_REASON_TYPE = {
    "BH": "BEHIND",
    "BL": "BLOCKED",
    "CA": "CAUGHT",
    "CO": "DEFENSIVE_CONTACT",
    "DC": "DEFENSIVE_CHALLENGE",
    "DF": "DEFLECTED",
    "DI": "DEFENDER_INTERCEPTION",
    "FO": "FOUL",
    "HI": "HIGH",
    "HO": "HIT_OFFICIAL",
    "IF": "IN_FRONT",
    "LB": "RECEIVER_LETS_BALL_RUN",
    "MC": "MISCOMMUNICATION",
    "MH": "MISS_HIT",
    "PS": "PASSER_SLIPPED",
    "RB": "RECEIVER_DIDNT_COME_BACK_TO_BALL",
    "RF": "RECEIVER_SLIPPED",
    "RM": "RECEIVER_MISSES_BALL",
    "RS": "RECEIVER_STOPPED",
    "RW": "REFEREE_IN_WAY",
    "SP": "SPECULATIVE",
    "UH": "UNDERHIT",
    "VM": "VIDEO_MISSING",
    'DB': 'DB' # no info in documentation
}

LINES_BROKEN_TYPE = {
    "A": "ATTACK",
    "AD": "ATTACK_AND_DEFENSE",
    "AM": "ATTACK_AND_MIDFIELD",
    "AMD": "ATTACK_MIDFIELD_AND_DEFENSE",
    "D": "DEFENSE",
    "M": "MIDFIELD",
    "MD": "MIDFIELD_AND_DEFENSE",
}

BODY_MOVEMENT_TYPE = {
    "AG": "AWAY_FROM_GOAL",
    "LA": "LATERALLY",
    "ST": "STATIC",
    "TG": "MOVING_TOWARDS_GOAL",
}

SHOT_TYPE = {
    "S": "STANDARD",  # present in raw_data, not in spec list; plain shot
    "B": "BICYCLE",
    "D": "DIVING",
    "F": "SIDE_FOOT",
    "I": "SLIDING",
    "L": "LOB",
    "O": "OUTSIDE_FOOT",
    "V": "VOLLEY",
}

SHOT_NATURE_TYPE = {
    "A": "PLACEMENT",
    "F": "FLICK",
    "P": "POWER",
    "T": "TOE_PUNT",
}

SHOT_HEIGHT_TYPE = {
    "BOTTOMTHIRD": "BOTTOM_THIRD",
    "MIDDLETHIRD": "MIDDLE_THIRD",
    "TOPTHIRD": "TOP_THIRD",
    "C": "CROSS_BAR",
    "F": "FAILS_TO_REACH",
    "G": "GROUND",
    "N": "NARROWLY_OVER_THE_CROSS_BAR",
    "O": "OVER",
    "U": "NARROWLY_UNDER_THE_CROSS_BAR",
}

SHOT_OUTCOME_TYPE = {
    "B": "BLOCK_ON_TARGET",
    "C": "BLOCK_OFF_TARGET",
    "F": "SAVE_OFF_TARGET",
    "G": "GOAL",
    "L": "GOALLINE_CLEARANCE",
    "O": "OFF_TARGET",
    "S": "SAVE_ON_TARGET",
}

SAVE_REBOUND_TYPE = {
    "CB": "CROSSBAR",
    "GL": "BEHIND_THE_GOAL_LEFT",
    "GR": "BEHIND_THE_GOAL_RIGHT",
    "HL": "BEHIND_THE_GOAL_LEFT_AND_HIGH",
    "HR": "BEHIND_THE_GOAL_LEFT_AND_RIGHT",
    "L6": "LEFT_SIX_YARD_BOX",
    "LA": "INTO_LEFT_AREA",
    "LO": "OUT_OF_BOX_LEFT",
    "LP": "LEFT_POST",
    "M6": "MIDDLE_SIX_YARD_BOX",
    "MA": "INTO_THE_MIDDLE_AREA",
    "MO": "OUT_OF_BOX_MIDDLE",
    "OC": "OVER_CROSSBAR",
    "R6": "RIGHT_SIX_YARD_BOX",
    "RA": "INTO_RIGHT_AREA",
    "RO": "OUT_OF_BOX_RIGHT",
    "RP": "RIGHT_POST",
}

CLEARANCE_OUTCOME_TYPE = {
    "A": "INADVERTENT_SHOT_AT_GOAL",
    "B": "BLOCKED",
    "D": "INADVERTENT_SHOT_AT_OWN_GOAL",
    "E": "DELIBERATE_TO_OPPOSITION",
    "O": "OUT_OF_PLAY",
    "P": "PLAYER",
    "S": "STOPPAGE",
    "U": "DELIBERATE_TO_TOUCH",
}

CHALLENGE_TYPE = {
    "FIFTY": "FIFTY_FIFTY",
    "A": "AERIAL_DUEL",
    "B": "TACKLE_FROM_BEHIND",
    "D": "DRIBBLE",
    "G": "GOALKEEPER_SMOTHERS_BALL",
    "H": "SHIELDING",
    "K": "HAND_TACKLE_BY_GOALKEEPER",
    "L": "SLIDE_TACKLE",
    "S": "SHOULDER_TO_SHOULDER",
    "T": "STANDING_TACKLE",
}

DRIBBLE_TYPE = {
    "B": "BETWEEN_TWO_DEFENDERS",
    "I": "INSIDE",
    "K": "KNOCKS_IN_FRONT",
    "O": "OUTSIDE",
    "T": "TRICK",
}

TACKLE_ATTEMPT_TYPE = {
    "D": "DELIBERATE_FOUL",
    "F": "NO_TACKLE_FAKE_ATTEMPT",
    "G": "DEFENDER_ATTEMPTS_TO_WIN_THE_BALL",
    "T": "NO_TACKLE_ATTEMPT",
}

TRICK_TYPE = {
    "C": "CRUIJFF_TURN",
    "D": "DRAG_BACK",
    "E": "ELASTICO",
    "F": "FLICK_OVER",
    "N": "NUTMEG",
    "O": "OTHER",
    "R": "ROULETTE",
    "S": "STEP_OVER",
    "U": "DUMMY",
}

CHALLENGE_OUTCOME_TYPE = {
    "B": "DISTRIBUTION_DISRUPTED",
    "C": "FORCES_CARRIER_OUT_OF_PLAY",
    "D": "DISTRIBUTES_BALL",
    "F": "FOUL",
    "I": "SHIELDS_IN_PLAY",
    "K": "KEEPS_BALL_WITH_CONTACT",
    "L": "ROLLS",
    "M": "BEATS_MAN_LOSES_BALL",
    "N": "KEEPS_BALL_WITHOUT_BEATING_MAN",
    "O": "BALL_OUT_OF_PLAY",
    "P": "PLAYER",
    "R": "RETAIN",
    "S": "SHIELDS_OUT_OF_PLAY",
}

CARRY_TYPE = {
    "B": "LINE_BREAK",
    "C": "CHANGE_OF_DIRECTION",
    "D": "DRIVE_WITH_INTENT",
}

BALL_CARRY_OUTCOME = {
    "C": "LEADS_INTO_CHALLENGE",
    "L": "BALL_LOSS",
    "R": "RETAINS",
    "S": "STOPPAGE",
}

CARRY_INTENT = {
    "B": "BREAK_LINE",
    "C": "CREATE_SPACE",
    "E": "ESCAPE_PRESSURE",
}

TOUCH_TYPE = {
    "C": "FAILED_CROSS",
    "D": "DELIBERATE_HANDBALL",
    "F": "FAILED_RECEPTION",  # FAILED_TRAP
    "G": "FAILED_CATCH",
    "H": "HEAVY_TOUCH",
    "L": "FAILED_CLEARANCE",
    "P": "FAILED_PASS",
    "S": "FAILED_SHOT",
    "T": "TAKE_OVER",
}

TOUCH_OUTCOME_TYPE = {
    "A": "INADVERTENT_SHOT_AT_GOAL",
    "C": "CHALLENGE",
    "D": "INADVERTENT_SHOT_AT_OWN_GOAL",
    "O": "OUT_OF_PLAY",
    "P": "PLAYER",
    "R": "RETAIN",
}

ORIGINATE_TYPE = {
    "C": "CORNER_FLAG",
    "M": "MISCELLANEOUS",
    "P": "PLAYER",
    "W": "WOODWORK",
}

REBOUND_OUTCOME_TYPE = {
    "A": "INADVERTENT_SHOT_AT_GOAL",
    "D": "INADVERTENT_SHOT_AT_OWN_GOAL",
    "P": "PLAYER",
    "T": "OUT_OF_TOUCH",
    "R": "RETAIN",  # present in raw_data, not in spec; assumed retain
}

MISSED_TOUCH_TYPE = {
    "C": "MISSED_CROSS",
    "D": "DUMMY",
    "I": "MISSED_INTERCEPTION",
    "L": "MISSED_CLEARANCE",
    "M": "MISSED_TOUCH",
    "O": "FAILED_SHOT",
    "P": "FAILED_PASS",
    "S": "SLIP",
}

OPPORTUNITY_TYPE = {
    "C": "CHANCE_CREATED",
    "D": "DANGEROUS_POSITION",
    "H": "HALF_CHANCE",
    "N": "NEGATIVE_CHANCE_CREATED",
    "P": "NEGATIVE_DANGEROUS_POSITION",
    "S": 'S' # no info in documentation
}

BETTER_OPTION_TYPE = {
    "B": "BALL_CARRY",
    "C": "CROSS",
    "H": "HOLD",
    "L": "CLEARANCE",
    "O": "CONTINUE",
    "P": "PASS",
    "S": "SHOT",
}

FOUL_TYPE = {
    "A": "ADVANTAGE",
    "I": "INFRINGEMENT",
    "M": "MISSED_INFRINGEMENT",
}

OFFENSE_TYPE = {
    "D": "DISSENT",
    "F": "OFF_THE_BALL",
    "H": "HANDBALL",
    "N": "ON_THE_BALL",
    "O": "OFFSIDE",
    "T": "TECHNICAL",
    "V": "DIVE",
}

FOUL_OUTCOME_TYPE = {
    "F": "NO_FOUL",
    "N": "NO_WARNING",
    "R": "RED_CARD",
    "S": "SECOND_YELLOW_CARD",
    "W": "WARNING",
    "Y": "YELLOW_CARD",
}

VAR_REASON_TYPE = {
    "I": "MISSED_INFRINGEMENT",
    "O": "OVERTURN_INFRINGEMENT",
}

# Maps a parsed (snake_case, possibly prefixed) column name to the
# dictionary of code -> label that applies to it.
COLUMN_LABEL_MAPS = {
    "game_event": GAME_EVENT_TYPE,
    "setpiece_type": SETPIECE_TYPE,
    "end_type": END_TYPE,
    "out_type": OUT_TYPE,
    # "sub_type": SUB_TYPE,
    "player_off_reason": PLAYER_OFF_TYPE,
    "first_touch_body_part": BODY_TYPE,
    "first_touch_height": HEIGHT_TYPE,
    # "it_facing_type": FACING_TYPE,
    "first_touch_difficulty": INITIAL_TOUCH_TYPE,
    "first_touch_pressure": INITIAL_PRESSURE_TYPE,
    "event": POSSESSION_EVENT_TYPE,
    "ball_height": HEIGHT_TYPE,
    "body_part": BODY_TYPE,
    "ball_peak_height_after": HEIGHT_TYPE,
    "pass_type": PASS_TYPE,
    "pass_outcome": PASS_OUTCOME_TYPE,
    "cross_type": CROSS_TYPE,
    # "cross_zone_type": CROSS_ZONE_TYPE,
    "cross_outcome": CROSS_OUTCOME_TYPE,
    "target_facing": FACING_TYPE,
    "receiver_facing": FACING_TYPE,
    "accuracy_type": ACCURACY_TYPE,
    "incompletion_reason": INCOMPLETION_REASON_TYPE,
    "second_incompletion_reason": INCOMPLETION_REASON_TYPE,
    "line_breaking_type": LINES_BROKEN_TYPE,
    "shot_body_movement_type": BODY_MOVEMENT_TYPE,
    "shot_type": SHOT_TYPE,
    "shot_nature_type": SHOT_NATURE_TYPE,
    "shot_goalline_height": SHOT_HEIGHT_TYPE,
    "save_height": SHOT_HEIGHT_TYPE,
    "shot_outcome": SHOT_OUTCOME_TYPE,
    "save_rebound_type": SAVE_REBOUND_TYPE,
    "keeper_beaten_touch_body_part": BODY_TYPE,
    "clearance_outcome": CLEARANCE_OUTCOME_TYPE,
    "challenge_type": CHALLENGE_TYPE,
    "dribble_type": DRIBBLE_TYPE,
    "tackle_attempt_type": TACKLE_ATTEMPT_TYPE,
    "trick_type": TRICK_TYPE,
    "challenge_outcome": CHALLENGE_OUTCOME_TYPE,
    "carry_type": CARRY_TYPE,
    "carry_outcome": BALL_CARRY_OUTCOME,
    "carry_intent": CARRY_INTENT,
    "touch_type": TOUCH_TYPE,
    "touch_outcome": TOUCH_OUTCOME_TYPE,
    # "originate_type": ORIGINATE_TYPE,
    "rebound_outcome": REBOUND_OUTCOME_TYPE,
    "missed_touch_type": MISSED_TOUCH_TYPE,
    "pressure_type": PRESSURE_TYPE,
    "created_opportunity": OPPORTUNITY_TYPE,
    "better_action_option": BETTER_OPTION_TYPE,
    "foul_type": FOUL_TYPE,
    # "foul_on_field_offense_type": OFFENSE_TYPE,
    "foul_final_offense_type": OFFENSE_TYPE,
    # "foul_on_field_foul_outcome_type": FOUL_OUTCOME_TYPE,
    "foul_punishment": FOUL_OUTCOME_TYPE,
    "foul_var_reason": VAR_REASON_TYPE,
}