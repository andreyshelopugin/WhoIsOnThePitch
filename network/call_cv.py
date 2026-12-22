"""The cross validation of the paper: 5 folds by game on the 44 games, the model and the predictions saved by fold.

SEEDS (default 1,2,3), NAMES (default final,base; the ablations: no_style,no_air,no_epv), VARIANT (default causal_v, last
seen; visible or point for the off-camera players of the main table), FOLDS (default 0,1,2,3,4), GAMES=2 and EPOCHS=1 for a
short check.
"""
import os

from network.late_fusion_net import LateFusionNet

games_number = int(os.environ['GAMES']) if os.environ.get('GAMES') else None

for seed in os.environ.get('SEEDS', '1,2,3').split(','):
    for name in os.environ.get('NAMES', 'final,base').split(','):
        for fold in os.environ.get('FOLDS', '0,1,2,3,4').split(','):
            LateFusionNet(name, os.environ.get('VARIANT', 'causal_v'), int(seed), int(fold), games_number).fit()
