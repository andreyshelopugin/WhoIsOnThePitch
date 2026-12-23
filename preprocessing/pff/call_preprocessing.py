"""PFF from the raw files to the intentions, after run_statsbomb.sh.

Every step overwrites its own output. FROM=<stage> or FROM=<step> starts there, a stage off in STAGES is skipped.
"""
import os
import shutil
import time

import pandas as pd

from config import config
from preprocessing.merge.labels import PffStatsBombLabels
from preprocessing.merge.matching import PffStatsBombMatching
from preprocessing.merge.positions import PffStatsBombPositions
from preprocessing.merge.statsbomb_360_fix import StatsBomb360Fix
from preprocessing.pff.events import EventsPreprocessing
from preprocessing.pff.intentions import IntentionPreprocessor
from preprocessing.pff.parse_data import ParseJsons
from preprocessing.pff.pass_lead import PassLead
from preprocessing.pff.tracking import CoordinatesPreprocessing
from preprocessing.pff.tracking_consistency import TrackingConsistency

# the four stages, a stage off here is skipped whole
STAGES = {
    'tracking': True,
    'events': True,
    'intentions': True,
    'statsbomb_360_fix': True,
}


def parse_json():
    """The raw json of the events, the meta and the rosters into tables."""
    ParseJsons().transform()


def parse_tracking():
    """The raw tracking, one file per game."""
    tracking = CoordinatesPreprocessing()

    tracking.parse_json_files()
    tracking.parse_frames()


def velocities():
    """The velocities of the players."""
    CoordinatesPreprocessing().build_preprocessed_players()


def attack_sides():
    """Which way every team attacks in every period."""
    CoordinatesPreprocessing().build_attack_sides()


def events_before_vote():
    """The events the first time: the vote of StatsBomb reads them."""
    EventsPreprocessing(is_vote=False).transform()


def sb_pass_matching():
    """The passes of PFF paired with StatsBomb, the names of the players, the clocks."""
    matching = PffStatsBombMatching()

    matching.pass_matching()
    matching.names_fix()
    matching.clock()


def tracking_consistency():
    """The games with broken tracking."""
    TrackingConsistency().transform()


def sb_actor_vote():
    """Who was on the ball where PFF and StatsBomb disagree."""
    PffStatsBombLabels().actor_vote()


def events_with_vote():
    """The events the second time, with the actors of the vote."""
    EventsPreprocessing().transform()


def sb_sequence_match():
    """What StatsBomb has for the passes of PFF left without a pair."""
    PffStatsBombMatching().sequence_match()


def pass_lead():
    """How far ahead of the receiver a pass is played."""
    PassLead().transform()


def carry_cap():
    """Where a long carry is cut."""
    IntentionPreprocessor().carry_cap()


def sb_clearances():
    """The passes of PFF that are clearances in StatsBomb."""
    PffStatsBombLabels().clearances()


def sb_event_flags():
    """The flags of StatsBomb on the events, a miscontrol for example."""
    PffStatsBombLabels().event_flags()


def raw_intentions_path() -> str:
    """The intentions as built: StatsBomb360Fix writes over intentions.feather."""
    return str(config.data['pff']['intentions']).replace('.feather', '_raw.feather')


def build_intentions():
    """The table of the intentions and its copy before the fixes."""
    IntentionPreprocessor().transform()

    shutil.copyfile(config.data['pff']['intentions'], raw_intentions_path())


def sb_checks():
    """The actors and the receivers against StatsBomb, on the intentions as built."""
    shutil.copyfile(raw_intentions_path(), config.data['pff']['intentions'])
    os.makedirs('experiments/results', exist_ok=True)

    positions = PffStatsBombPositions()
    positions.passes_check()
    positions.actions_check()

    PffStatsBombLabels().receiver_relabels()


def fix_first():
    """The fix without the opponents and the keepers: they are checked on its frames."""
    fix = StatsBomb360Fix()
    fix.opponent_swaps_path = fix.keeper_moves_path = 'data/pff/none.feather'

    fix.transform()


def opponents_and_keepers():
    """The swapped opponents and the misplaced keepers, on the fixed frames."""
    positions = PffStatsBombPositions()

    positions.opponents_check()
    positions.keepers_check()


def fix_final():
    """The fix again, with the opponents and the keepers."""
    StatsBomb360Fix().transform()


stages = {
    'tracking': [parse_json, parse_tracking, velocities, attack_sides],

    'events': [events_before_vote, sb_pass_matching, tracking_consistency, sb_actor_vote, events_with_vote],

    'intentions': [sb_sequence_match, pass_lead, carry_cap, sb_clearances, sb_event_flags, build_intentions],

    'statsbomb_360_fix': [sb_checks, fix_first, opponents_and_keepers, fix_final],
}

assert set(STAGES) == set(stages), 'STAGES and stages disagree'

# FROM=<stage> or FROM=<step>: start there, the ones before it are built already
steps = [(stage, step.__name__, step) for stage, part in stages.items() for step in part]
start = [i for i, (stage, name, _) in enumerate(steps) if os.environ.get('FROM') in (stage, name)][0] if os.environ.get('FROM') else 0

minutes = {}
for stage, name, step in steps[start:]:
    if not STAGES[stage]:
        print(f'\nSTAGE {stage} {name}: skipped')
        continue

    print(f'\nSTAGE {stage} {name}')

    start = time.time()
    step()
    minutes[name] = round((time.time() - start) / 60, 1)

    print(f'STAGE {stage} {name}: done in {minutes[name]} min')

print('\nminutes by step:')
print(pd.Series(minutes).to_string())
