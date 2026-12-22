"""The permutation test of the paper: two players trade their descriptors, the saved final models predict with both tables.

SWAP=113,3870 (Giroud and Mbappé), SEEDS=1,2,3. No training, no game is predicted by a model that trained on it.
"""
import os

import pandas as pd

from network.late_fusion_net import LateFusionNet
from utils.functions import save_feather

first, second = [int(player) for player in os.environ.get('SWAP', '113,3870').split(',')]

for seed in os.environ.get('SEEDS', '1,2,3').split(','):
    parts = []

    for fold in range(5):
        model = LateFusionNet('final', seed=int(seed), fold=fold)
        model.load_saved()

        real = model.players_table

        swapped = real.copy()
        swapped.loc[[first, second], model.player_columns] = real.loc[[second, first], model.player_columns].to_numpy()

        # the fold's own games and the test games
        for split in ('eval', 'test'):
            for is_swapped, table in ((False, real), (True, swapped)):
                model.players_table = table
                _, predictions = model.evaluate(model.load(split))

                parts.append(predictions.assign(fold=fold, split=split, is_swapped=is_swapped))

        print(f'seed {seed} fold {fold}: done', flush=True)

    save_feather(pd.concat(parts, ignore_index=True), f'data/pff/experiments/swap_{first}_{second}_seed{seed}.feather')
