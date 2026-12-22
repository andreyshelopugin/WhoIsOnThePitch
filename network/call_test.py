"""The 10 test games from the saved fold models of call_cv.py, no training: the mean of the 5 models of a seed.

SEEDS (default 1,2,3), NAMES (default final,base). Writes data/pff/experiments/{name}_test_seed{seed}.feather.
"""
import os

import pandas as pd

from network.late_fusion_net import LateFusionNet
from utils.functions import save_feather

for seed in os.environ.get('SEEDS', '1,2,3').split(','):
    for name in os.environ.get('NAMES', 'final,base').split(','):
        parts = []
        for fold in range(5):
            model = LateFusionNet(name, seed=int(seed), fold=fold)
            model.load_saved()
            if fold == 0:
                test = model.load('test')
            metrics, predictions = model.evaluate(test)
            print(f'{name} seed {seed} fold {fold}: '
                  + ', '.join(f'{metric} {value:.4f}' for metric, value in metrics.items()), flush=True)
            parts.append(predictions.drop(columns='top_receiver_id').sort_values('intention_id', ignore_index=True))

        # the probabilities and the losses: the mean of the 5 models; the first receiver: of the model of fold 0
        result = pd.concat(parts).groupby('intention_id').mean().reset_index()
        result['is_receiver_top1'] = parts[0]['is_receiver_top1']
        save_feather(result, f'data/pff/experiments/{name}_test_seed{seed}.feather')
