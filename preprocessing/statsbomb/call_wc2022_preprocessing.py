"""The full sb_preprocessor on the 2022 World Cup: matches, indexes, raw json -> feather, events and coords fixes.

Run download_wc2022.py first. The output is the usual data/preprocessed_events.feather and friends; the PFF step
matches its passes to PFF. One process is enough for 64 games.
"""
import os

from config import config
from sb_preprocessor import StatsBomb

if __name__ == '__main__':
    for path in [config.statsbomb['events'], config.statsbomb['coords'], os.path.dirname(config.statsbomb['matches'])]:
        os.makedirs(path, exist_ok=True)

    StatsBomb(is_matches_preprocessing=True, is_new_raw_data=True, is_update_indexes=True).preprocessing()
