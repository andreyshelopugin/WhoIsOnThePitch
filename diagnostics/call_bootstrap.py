"""The paired bootstrap by game: two models against each other, on the cross validation or on the test.

MODE=cv (default): the out-of-fold predictions of run_cv.sh; MODE=test: the predictions of run_test.sh. NAMES (default
base,final): the second against the first, NAMES=final,no_style for an ablation. Every row is the mean over the seeds
(SEEDS, default 1,2,3) of its loss, the difference second - first is resampled by game (2,000 draws; 4,000 on the test).
Seen / unseen: the actor played in the training games of his fold (the test: in any of the 44 games).
Prints a line a head: the difference, its 95% interval and the games where the second model is better.
"""
import os

import numpy as np
import pandas as pd

MODE = os.environ.get('MODE', 'cv')
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3').split(',')]
DRAWS = 2000 if MODE == 'cv' else 4000
NAMES = os.environ.get('NAMES', 'base,final').split(',')
COLUMNS = ['intention_nll', 'receiver_nll', 'height_nll', 'pass_point_nll', 'carry_point_error_m']
PROBABILITY = {'PASS': 'p_pass', 'CARRY': 'p_carry', 'SHOT': 'p_shot', 'CLEARANCE': 'p_clearance'}

intentions = pd.read_feather('data/pff/intentions_sb.feather',
                             columns=['intention_id', 'intention', 'player_id', 'game_id'])


def losses(predictions: pd.DataFrame) -> pd.DataFrame:
    predictions = predictions.merge(intentions[['intention_id', 'intention', 'player_id']], on='intention_id', validate='one_to_one')
    chosen = np.array([predictions.at[i, PROBABILITY[t]] for i, t in zip(predictions.index, predictions['intention'])])
    predictions['intention_nll'] = pd.Series(-np.log(np.clip(chosen, 1e-12, None)),
                                             index=predictions.index).where(predictions['is_intention'].astype(bool))
    predictions['receiver_nll'] = -np.log(np.clip(predictions['p_receiver'], 1e-12, None))
    return predictions


def seed_rows(name: str, seed: int) -> pd.DataFrame:
    folder = 'data/pff/experiments'
    if MODE == 'test':
        return pd.read_feather(f'{folder}/{name}_test_seed{seed}.feather')

    return pd.concat([pd.read_feather(f'{folder}/{name}_causal_v_fold{fold}_seed{seed}.feather').assign(fold=fold)
                      for fold in range(5)])


def load(name: str) -> pd.DataFrame:
    parts = [losses(seed_rows(name, seed)).set_index('intention_id') for seed in SEEDS]
    rows = parts[0].copy()
    for column in COLUMNS:
        rows[column] = pd.concat([part[column] for part in parts], axis=1).mean(axis=1, skipna=False)
    return rows


first, second = load(NAMES[0]), load(NAMES[1])
rows = first.join(second[COLUMNS], lsuffix='_a', rsuffix='_b', how='inner')

split = pd.read_csv('config/split_games.csv')
games = np.array(sorted(split.loc[split['split'].isin(['train', 'eval']), 'game_id']))
if MODE == 'test':
    seen = set(intentions.loc[intentions['game_id'].isin(games), 'player_id'])
    rows['seen'] = rows['player_id'].isin(seen)
else:
    # the folds of run_cv.sh: the 44 games shuffled once, the k-th game in fold k % 5
    order = games[np.random.default_rng(0).permutation(len(games))]
    fold_of = {game: k % 5 for k, game in enumerate(order)}
    played = intentions.loc[intentions['game_id'].isin(games)].assign(fold=lambda d: d['game_id'].map(fold_of))
    seen = {k: set(played.loc[played['fold'] != k, 'player_id']) for k in range(5)}
    rows['seen'] = [player in seen[fold] for player, fold in zip(rows['player_id'], rows['fold'])]

rng = np.random.default_rng(0)


def bootstrap(column: str, mask: pd.Series) -> str:
    data = rows.loc[mask & rows[column + '_a'].notna() & rows[column + '_b'].notna()]
    by_game = data.groupby('game_id').agg(a=(column + '_a', 'sum'), b=(column + '_b', 'sum'), n=(column + '_a', 'size'))
    estimate = (by_game['b'].sum() - by_game['a'].sum()) / by_game['n'].sum()
    draws = []
    for _ in range(DRAWS):
        sample = by_game.iloc[rng.integers(0, len(by_game), len(by_game))]
        draws.append((sample['b'].sum() - sample['a'].sum()) / sample['n'].sum())
    low, high = np.percentile(draws, [2.5, 97.5])
    better = ((by_game['b'] - by_game['a']) < 0).sum()
    return (f'{estimate:+.4f} [{low:+.4f}, {high:+.4f}] better in {better}/{len(by_game)}, '
            f'{NAMES[0]} {data[column + "_a"].mean():.4f} {NAMES[1]} {data[column + "_b"].mean():.4f}')


print(f'{MODE}, seeds {SEEDS}: {len(rows):,} rows, unseen actors {1 - rows["seen"].mean():.1%}')
for column in COLUMNS:
    print(f'{column:20s} all:    {bootstrap(column, rows["seen"] | ~rows["seen"])}')
    print(f'{"":20s} seen:   {bootstrap(column, rows["seen"])}')
    print(f'{"":20s} unseen: {bootstrap(column, ~rows["seen"])}')
