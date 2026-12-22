"""The checks of the dataset before the training, the last step of run_dataset.sh: a failed one stops the run."""
import numpy as np
import pandas as pd

INTENTIONS = ['PASS', 'CARRY', 'CLEARANCE', 'SHOT']
RESTARTS = ['is_corner', 'is_free_kick', 'is_kickoff', 'is_goal_kick', 'is_throw_in']
NOT_DECISIONS = ['DuelRecoveryPass', 'DuelInterceptionPass', 'PenaltyShot', 'InjuryClearance', 'ThrowInFailed', 'FoulWon']

# the longest carry and pass, m
MAX_CARRY, MAX_PASS = 80, 90

SHARES = {'PASS': (0.50, 0.60), 'CARRY': (0.37, 0.48), 'CLEARANCE': (0.01, 0.04), 'SHOT': (0.008, 0.02)}


def check(is_ok: bool, message: str):
    print(f"{'ok    ' if is_ok else 'FAILED'} {message}")

    assert is_ok, message


def check_rare(is_odd: pd.Series, max_share: float, message: str):
    """An odd case may happen, but rarely."""
    check(is_odd.mean() <= max_share, f'{message}: {is_odd.sum():,} ({is_odd.mean():.2%}, at most {max_share:.2%})')


def check_decisions(decisions: pd.DataFrame):
    lower = decisions.loc[decisions['is_carry_lower']]
    is_failed_dribble = (lower['sb_event'] == 'Dribble') & (lower['intention'] == 'CARRY')

    check(decisions['intention'].isin(INTENTIONS).all(), 'decisions: four intentions')
    check(~decisions['sb_event'].isin(NOT_DECISIONS).any(), 'decisions: no duel pass, penalty, foul won')
    check(is_failed_dribble.all(), 'decisions: the lower bound on failed dribbles only')


def check_rows(rows: pd.DataFrame):
    is_twice = rows.duplicated(['game_id', 'window_frame_id', 'player_id'], keep=False)
    is_sb_alone = rows['event'].astype(str).str.startswith('SB_')

    check(rows['intention_id'].is_unique, f'rows: unique intention_id ({len(rows):,})')
    check(rows['intention'].isin(INTENTIONS).all(), 'rows: four intentions')
    check(rows['window_frame_id'].notna().all(), 'rows: a frame on every row')
    check(rows['actor_source'].isin(['pff', '360']).all(), 'rows: the actor by PFF or 360')

    check_rare(is_twice, 0.0005, 'rows: one player twice on one frame')
    check_rare(is_sb_alone, 0.08, 'rows: StatsBomb alone')


def check_carries(rows: pd.DataFrame):
    is_carry = rows['intention'] == 'CARRY'
    is_lower = rows['is_carry_target_lower'].astype(bool)

    carries = rows.loc[is_carry & ~rows['is_carry_target_censored'].astype(bool)]
    dx = carries['carry_target_delta_x']
    length = np.hypot(dx, carries['carry_target_delta_y'])

    known_share = len(carries) / is_carry.sum()
    zero_share = (length < 0.1).mean()

    check(np.isfinite(length).all(), 'carry: the point is finite')
    check(length.max() <= MAX_CARRY, f'carry: the longest {length.max():.1f} m, at most {MAX_CARRY}')
    check(is_carry[is_lower].all(), 'carry: the lower bound on carries only')
    check(known_share > 0.9, f'carry: the point on {known_share:.1%} of the carries')
    check(0.03 <= zero_share <= 0.15, f'carry: no length on {zero_share:.1%}')

    check_rare(length > 40, 0.005, 'carry: longer than 40 m')
    check_rare(dx < -30, 0.001, 'carry: back more than 30 m')
    check_rare(dx < -15, 0.01, 'carry: back more than 15 m')


def check_passes(rows: pd.DataFrame):
    is_pass = rows['intention'] == 'PASS'

    passes = rows.loc[is_pass & ~rows['is_pass_target_censored'].astype(bool)]
    dx = passes['pass_target_delta_x']
    length = np.hypot(dx, passes['pass_target_delta_y'])

    known_share = len(passes) / is_pass.sum()
    receiver_share = rows.loc[is_pass, 'sb_receiver_id'].notna().mean()

    check(np.isfinite(length).all(), 'pass: the point is finite')
    check(length.max() <= MAX_PASS, f'pass: the longest {length.max():.1f} m, at most {MAX_PASS}')
    check(known_share > 0.97, f'pass: the point on {known_share:.1%} of the passes')
    check(receiver_share > 0.85, f'pass: the StatsBomb receiver on {receiver_share:.1%}')

    check_rare(length < 2, 0.01, 'pass: shorter than 2 m')
    check_rare(length > 60, 0.01, 'pass: longer than 60 m')
    check_rare(dx < -50, 0.002, 'pass: back more than 50 m')
    check_rare(rows['sb_receiver_id'] == rows['player_id'], 0.0002, 'pass: the receiver is the actor')


def check_context(rows: pd.DataFrame):
    """What was before the decision: the incoming pass, the previous action, the previous ball."""
    is_ball_known = rows['is_prev_ball_known'] == 1
    ball_distance = np.hypot(rows['prev_ball_dx'], rows['prev_ball_dy'])[is_ball_known]

    heights = rows[['in_ground', 'in_low', 'in_high']].sum(axis=1)
    is_team_wrong = (rows['is_prev_same_player'] == 1) & (rows['is_prev_same_team'] == 0)

    check(is_ball_known.mean() >= 0.95, f'context: the previous ball known on {is_ball_known.mean():.1%}')
    check((ball_distance <= 130).all(), 'context: the previous ball within 130 m')
    check((heights <= rows['is_incoming']).all(), 'context: one height of an incoming pass')
    check((rows['prev_action_time'].dropna() >= 0).all(), 'context: the previous action not in the future')
    check(~is_team_wrong.any(), 'context: the same player is of the same team')

    check_rare(rows['prev_action_time'] > 120, 0.002, 'context: the previous action over 2 min ago')


def check_restarts(rows: pd.DataFrame):
    restarts_number = rows[RESTARTS].sum(axis=1)
    is_open_play = rows['is_open_play'].astype(bool)

    masked = rows.loc[rows['is_masked_restart'].astype(bool)]
    pass_share = (masked['intention'] == 'PASS').mean()

    check((restarts_number <= 1).all(), 'restarts: one flag at most')
    check(((restarts_number == 0) == is_open_play).all(), 'restarts: no flag in open play only')
    check(pass_share > 0.98, f'restarts: the masked ones are passes ({pass_share:.1%})')


def check_shares(rows: pd.DataFrame):
    shares = rows['intention'].value_counts(normalize=True)

    for intention, (low, high) in SHARES.items():
        share = shares.get(intention, 0)
        check(low <= share <= high, f'shares: {intention} {share:.1%} in [{low:.1%}, {high:.1%}]')


def check_games(rows: pd.DataFrame):
    """A game far off the others is a broken clock, swap or pairing."""
    is_carry = rows['intention'] == 'CARRY'
    is_sb_alone = rows['event'].astype(str).str.startswith('SB_')

    sizes = rows.groupby('game_id').size()
    carry = is_carry.groupby(rows['game_id']).mean()
    sb_alone = is_sb_alone.groupby(rows['game_id']).mean()

    check(sizes.between(1000, 2600).all(), f'games: {sizes.min()}-{sizes.max()} rows a game')
    check(carry.between(0.30, 0.55).all(), f'games: the carry share {carry.min():.1%}-{carry.max():.1%}')
    check((sb_alone < 0.15).all(), f'games: StatsBomb alone at most {sb_alone.max():.1%} of a game')


decisions = pd.read_feather('data/pff/sb_decisions.feather')
intentions = pd.read_feather('data/pff/intentions_sb.feather')

check_decisions(decisions)
check_rows(intentions)
check_carries(intentions)
check_passes(intentions)
check_context(intentions)
check_restarts(intentions)
check_shares(intentions)
check_games(intentions)

print('all checks passed')
