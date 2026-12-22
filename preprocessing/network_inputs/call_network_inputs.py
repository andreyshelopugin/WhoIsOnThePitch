"""The inputs of the network from the intentions and the StatsBomb events, after run_statsbomb.sh and run_pff.sh.

The decisions of StatsBomb -> the players on the pitch -> the swapped tracks undone -> the actor by the 360 frames -> the
labels -> the tracking history -> the pass point -> the possession. FROM=<step> starts there, every step overwrites its own
output. Out: data/pff/intentions_sb.feather, data/pff/tracking_history_sb/ and data/pff/sb_possession.feather.
"""
import os
import time

from preprocessing.network_inputs.decisions import StatsBombDecisions
from preprocessing.network_inputs.labels import StatsBombLabels
from preprocessing.network_inputs.tracking_history import TrackingHistory
from preprocessing.network_inputs.tracks import StatsBombTracks

steps = {
    'decisions': lambda: StatsBombDecisions().decisions(),
    'players_number': lambda: StatsBombDecisions().players_number(),
    'swaps': lambda: StatsBombTracks().swaps(),
    'actor_360': lambda: StatsBombTracks().actor_360(),
    'relabel': lambda: StatsBombLabels().relabel(),
    'tracking_history': lambda: TrackingHistory().transform(),
    'pass_target': lambda: StatsBombLabels().pass_target(),
    'possession': lambda: StatsBombDecisions().possession(),
}

names = list(steps)
for name in names[names.index(os.environ.get('FROM') or names[0]):]:
    print(f'\nSTEP {name}', flush=True)
    start = time.time()
    steps[name]()
    print(f'STEP {name}: done in {(time.time() - start) / 60:.1f} min', flush=True)
