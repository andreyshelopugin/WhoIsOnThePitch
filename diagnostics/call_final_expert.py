"""The forecasts of the final against the analyst's annotation, Section 7.4 of the paper: the verdicts, the AUC, the top 20.

The annotation is analyst_final_annotation.csv in the root. Run after run_test.sh.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FINAL = 10517
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2').split(',')]
TOP = int(os.environ.get('TOP', 20))

ACTIONS = ['PASS', 'CARRY', 'SHOT', 'CLEARANCE']
COLUMNS = ['p_pass', 'p_carry', 'p_shot', 'p_clearance']


def read_forecasts(name: str) -> pd.DataFrame:
    """The forecasts of the final, the mean over the seeds."""
    parts = [pd.read_feather(f'data/pff/experiments/{name}_test_seed{seed}.feather') for seed in SEEDS]

    rows = pd.concat(parts)
    rows = rows.loc[(rows['game_id'] == FINAL) & rows['is_intention'].astype(bool)]

    return rows.groupby('intention_id')[COLUMNS + ['is_receiver_top1']].mean()


def read_annotation() -> pd.DataFrame:
    labels = pd.read_csv('analyst_final_annotation.csv')

    labels = labels.rename(columns={'better_receiver_jersey': 'better_receiver',
                                    'better_carry_direction': 'better_direction'})

    # some rows have only a comment
    labels = labels.dropna(subset=['better_action'])
    labels['better_action'] = labels['better_action'].str.upper()

    return labels


def add_annotation(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict on the same action of the player in the same second, else on his first action of this second."""
    labels = read_annotation()
    rows['action'] = rows['event'].str.lower().str.replace('_', ' ')

    moment = ['period', 'minute', 'second', 'player']
    verdict = ['better_action', 'better_receiver', 'better_direction']

    exact, nearest = [rows[keys].merge(labels.drop_duplicates(keys)[keys + verdict], on=keys, how='left', validate='m:1')
                      for keys in (moment + ['action'], moment)]

    is_exact = exact['better_action'].notna()
    rows[verdict] = exact[verdict].where(is_exact, nearest[verdict]).to_numpy()

    return rows


def read_decisions() -> pd.DataFrame:
    """The decisions of the final, the forecasts of both networks, the annotation."""
    intentions = pd.read_feather('data/pff/intentions_sb.feather',
                                 columns=['intention_id', 'game_id', 'period', 'minute', 'second', 'player', 'event',
                                          'intention'])

    final, base = read_forecasts('final'), read_forecasts('base')

    rows = (final
            .join(base[COLUMNS], lsuffix='_final', rsuffix='_base')
            .reset_index()
            .merge(intentions, on='intention_id', how='left', validate='1:1'))

    assert (rows['game_id'] == FINAL).all(), 'the forecasts are of another build of intentions_sb: run_test.sh again'

    return add_annotation(rows)


def add_verdict(rows: pd.DataFrame) -> pd.DataFrame:
    """Example: a pass, better_action NONE, better_receiver 10 -> another receiver."""
    better, intention = rows['better_action'], rows['intention']

    is_missing = better.isna()
    is_other_action = (better != 'NONE') & (better != intention)
    is_other_receiver = (intention == 'PASS') & ((better == 'PASS') | rows['better_receiver'].notna())
    is_other_direction = (intention == 'CARRY') & ((better == 'CARRY') | rows['better_direction'].notna())

    # the first true mask wins
    masks = [is_missing, is_other_action, is_other_receiver, is_other_direction]
    values = ['', 'another action', 'another receiver', 'another direction']

    rows['verdict'] = np.select(masks, values, default='agrees')

    return rows


def add_chosen(rows: pd.DataFrame) -> pd.DataFrame:
    """The probability of the action the player chose and what the descriptors add to it."""
    chosen = rows['intention'].map({action: i for i, action in enumerate(ACTIONS)}).to_numpy()
    index = np.arange(len(rows))

    p_final = rows[[f'{column}_final' for column in COLUMNS]].to_numpy()
    p_base = rows[[f'{column}_base' for column in COLUMNS]].to_numpy()

    rows['p_chosen'] = p_final[index, chosen]
    rows['gain'] = p_final[index, chosen] - p_base[index, chosen]
    rows['first_action'] = np.array(ACTIONS)[p_final.argmax(axis=1)]

    return rows


def print_verdicts(rows: pd.DataFrame):
    table = rows.groupby(['intention', 'verdict']).agg(n=('p_chosen', 'size'),
                                                       p=('p_chosen', 'mean'),
                                                       top_receiver=('is_receiver_top1', 'mean'))

    # only a pass has a receiver
    table['top_receiver'] = np.where(table.index.get_level_values('intention') == 'PASS', table['top_receiver'], np.nan)

    print("\nThe analyst's verdicts\n")
    print(table.round(2).to_string(na_rep='-'))


def print_agreement(rows: pd.DataFrame):
    others = rows.loc[rows['verdict'] == 'another action']
    both = rows.loc[rows['verdict'].isin(['agrees', 'another action'])]

    auc = roc_auc_score(both['verdict'] == 'agrees', both['p_chosen'])
    first = (others['first_action'] == others['better_action']).sum()

    print(f'\nAUC, agrees against another action: {auc:.2f}')
    print(f"The model ranks the analyst's action first: {first} of {len(others)}")


def print_top(rows: pd.DataFrame):
    probabilities = [f'{column}_{name}' for name in ('base', 'final') for column in COLUMNS]

    top = rows.sort_values('gain', ascending=False).head(TOP).copy()
    top[probabilities] = (100 * top[probabilities]).round(1)

    print(f'\nThe top {TOP} decisions by what the descriptors add to the chosen action\n')
    print(top[['period', 'minute', 'player'] + probabilities + ['intention', 'better_action']].to_string(index=False))


decisions = add_chosen(add_verdict(read_decisions()))

# the paper compares the passes and the carries
annotated = decisions.loc[(decisions['verdict'] != '') & decisions['intention'].isin(['PASS', 'CARRY'])]

print_verdicts(annotated)
print_agreement(annotated)
print_top(decisions)
