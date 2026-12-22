"""PFF from the raw files to the intentions, after the StatsBomb step (run_statsbomb.sh).

raw json -> tracking per game -> velocities -> attack sides -> events -> the passes paired with StatsBomb, the names,
the clocks -> tracking consistency -> StatsBomb actor vote -> events again, with the vote -> the sequence match
-> pass lead -> carry cap -> StatsBomb clearances -> StatsBomb event flags -> intentions -> the checks against StatsBomb
and its 360 -> the receiver relabels -> StatsBomb360Fix -> the opponents and the keepers against StatsBomb -> StatsBomb360Fix
again, with them (the two checks read the fixed frames).
The events go twice: the vote reads the events, the events read the vote (the first time without it).
Four stages: tracking, events, intentions, statsbomb_360_fix. A stage is switched off in STAGES, FROM=<stage> or
FROM=<step> starts there; every step overwrites its own output.
"""
import os
import shutil
import time

import pandas as pd

from config import config
from preprocessing.pff.pass_lead import PassLead
from preprocessing.merge.statsbomb_360_fix import StatsBomb360Fix
from preprocessing.pff.intentions import IntentionPreprocessor
from preprocessing.merge.labels import PffStatsBombLabels
from preprocessing.merge.matching import PffStatsBombMatching
from preprocessing.merge.positions import PffStatsBombPositions
from preprocessing.pff.tracking_consistency import TrackingConsistency
from preprocessing.pff.events import EventsPreprocessing
from preprocessing.pff.parse_data import ParseJsons
from preprocessing.pff.tracking import CoordinatesPreprocessing

# the four stages, a stage off here is skipped whole
STAGES = {
    'tracking': True,
    'events': True,
    'intentions': True,
    'statsbomb_360_fix': True,
}


def parse_tracking() -> None:
    tracking = CoordinatesPreprocessing()
    tracking.parse_json_files()
    tracking.parse_frames()


def sb_pass_matching() -> None:
    matching = PffStatsBombMatching()
    matching.pass_matching()
    matching.names_fix()
    matching.clock()


def raw_intentions_path() -> str:
    """The intentions as built, before StatsBomb360Fix, which writes over intentions.feather."""
    return str(config.data['pff']['intentions']).replace('.feather', '_raw.feather')


def build_intentions() -> None:
    IntentionPreprocessor().transform()
    shutil.copyfile(config.data['pff']['intentions'], raw_intentions_path())


def sb_checks() -> None:
    # the checks read the intentions as built: after an earlier fix they would find everything on its place
    shutil.copyfile(raw_intentions_path(), config.data['pff']['intentions'])
    os.makedirs('experiments/results', exist_ok=True)
    positions = PffStatsBombPositions()
    positions.passes_check()
    positions.actions_check()
    PffStatsBombLabels().receiver_relabels()


def fix_first() -> None:
    fix = StatsBomb360Fix()
    # the opponents and the keepers are checked on the frames of this pass, without them
    fix.opponent_swaps_path = fix.keeper_moves_path = 'data/pff/none.feather'
    fix.transform()


def opponents_and_keepers() -> None:
    positions = PffStatsBombPositions()
    positions.opponents_check(is_write_swaps=True)
    positions.keepers_check(is_write_moves=True)


stages = {
    # raw json -> tracking per game -> velocities -> attack sides
    'tracking': {
        'parse_json': lambda: ParseJsons().transform(),
        'parse_tracking': parse_tracking,
        'velocities': lambda: CoordinatesPreprocessing().build_preprocessed_players(),
        'attack_sides': lambda: CoordinatesPreprocessing().build_attack_sides(),
    },
    # the events twice: the vote reads the events without a vote, the events read the vote
    'events': {
        'events_before_vote': lambda: EventsPreprocessing(is_vote=False).transform(),
        'sb_pass_matching': sb_pass_matching,
        'tracking_consistency': lambda: TrackingConsistency().transform(),
        'sb_actor_vote': lambda: PffStatsBombLabels().actor_vote(),
        'events_with_vote': lambda: EventsPreprocessing().transform(),
    },
    # the targets and the rows: the pass lead, the carry cap, the StatsBomb labels
    'intentions': {
        'sb_sequence_match': lambda: PffStatsBombMatching().sequence_match(),
        'pass_lead': lambda: PassLead().transform(),
        'carry_cap': lambda: IntentionPreprocessor().carry_cap(),
        'sb_clearances': lambda: PffStatsBombLabels().clearances(),
        'sb_event_flags': lambda: PffStatsBombLabels().event_flags(),
        'build_intentions': build_intentions,
    },
    # who stands where in the PFF frames, against StatsBomb and its 360: the fix twice, the opponents and the keepers
    # are checked on the fixed frames
    'statsbomb_360_fix': {
        'sb_checks': sb_checks,
        'fix_first': fix_first,
        'opponents_and_keepers': opponents_and_keepers,
        'fix_final': lambda: StatsBomb360Fix().transform(),
    },
}

assert set(STAGES) == set(stages), 'STAGES and stages disagree'

# FROM=<stage> or FROM=<step>: start there, the ones before it are built already
steps = [(stage, name, step) for stage, part in stages.items() for name, step in part.items()]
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
