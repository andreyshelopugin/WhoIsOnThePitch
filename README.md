# Who Is on the Pitch Matters

Code of the paper *Who Is on the Pitch Matters: Skill-Aware Intention Forecasting from Broadcast Tracking in Soccer*
(Shelopugin, Klem, Vasyukhin). The network forecasts what the player on the ball does next (pass, carry, shot or
clearance), to whom he passes, how high, and where the pass and the carry end, from broadcast tracking of the 2022
World Cup and descriptors of the players built from their club football.

What is here: the whole path from the raw files of the providers to the numbers of the paper. PFF FC tracking is matched
to the StatsBomb open data event by event, the errors of both are fixed, the network is trained by cross-validation with
and without the player descriptors, and the scripts of the tables compare the two.

## Quick start

With the PFF files in `raw_data/pff/` (see Data):

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash run_statsbomb.sh                 # the StatsBomb open data
bash run_pff.sh                       # the PFF events and tracking, matched to StatsBomb
bash run_dataset.sh                   # the inputs of the network
GAMES=2 EPOCHS=1 SEEDS=1 FOLDS=0 NAMES=base bash run_cv.sh    # a short check that the training runs
NAMES=base bash run_cv.sh             # the network without the player descriptors
```

The final model needs the table of player descriptors too, which we cannot distribute.

## Data

No data is in this repository: get it from the providers.

- **PFF FC** tracking and events of the 2022 World Cup: request access at
  [PFF FC](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data). Put the files in `raw_data/pff/`:
  `events/`, `meta/`, `rosters/` (json) and `tracking/zip/` (`<game_id>.jsonl.bz2`).
- **StatsBomb** open data of the 2022 World Cup (events, lineups, 360 frames): `run_statsbomb.sh` downloads it from
  [statsbomb/open-data](https://github.com/statsbomb/open-data) into `preprocessing/statsbomb/raw_data/`. Use of the data is subject
  to the StatsBomb user agreement.
- **Player descriptors**: `data/players_info.feather`, one row per player of the tournament, and
  `data/metrics/player_style_2020_2021.feather` (the carry share), built from licensed event data of the club seasons
  before the World Cup. They are not distributed. Without them the whole dataset and the model without descriptors
  (`NAMES=base`) can be rebuilt, the goalkeepers are then taken from the PFF rosters; to train the final model, put
  tables of your own there, with the columns that `_players_table` in `network/late_fusion_net.py` reads. The eight
  descriptors of the final model are `eb_dribble`, `carry_share`, `pass_loss_per_pass` (style), `aerial_rating`,
  `height`, `eb_off_aerial_duels` (air), `eb_pass_reward` and `eb_carry_reward` (value of passes and carries), as
  defined in the paper.

The StatsBomb open data is provided by StatsBomb (Hudl StatsBomb); when you publish work that uses it, credit
StatsBomb and show its logo as the user agreement asks. PFF FC asks to be tagged @PFF_FC on social media.

## Setup

Python 3.14 and the versions of `requirements.txt`. The network runs on Apple MPS, CUDA or the CPU, picked in this order
(`DEVICE=cpu` to choose).

## Steps

Every step writes only to `data/`, `preprocessing/statsbomb/data/`, `experiments/`, `saved_models/` and `logs/`; a step
overwrites its own outputs. The times are for a MacBook Air (M-series).

| step | script | what it does | time |
|---|---|---|---|
| 1 | `run_statsbomb.sh` | downloads the StatsBomb open data and preprocesses it (`preprocessing/statsbomb/sb_preprocessor.py`) | 5 min |
| 2 | `run_pff.sh` | parses the PFF json and tracking, velocities, attack sides, events; pairs PFF with StatsBomb (passes, names, clocks); the StatsBomb vote on the actor; the intentions; the fixes of the actor, receiver, opponents and keepers by StatsBomb and its 360 frames | 1 h |
| 3 | `run_dataset.sh` | the decisions of StatsBomb on the PFF tracking, the players on the pitch, swapped tracks, the actor from 360, the labels, the tracking history of every decision, the pass point, the possession, the checks | 30 min |
| 4 | `run_cv.sh` | 5-fold cross-validation on the 44 training games, the final model and the base without players (`SEEDS`, default `1,2,3`) | 3.5 h a seed |
| 5 | `run_test.sh` | the 10 test games from the saved fold models | minutes |

`FROM=<stage>` in step 2 starts at that stage: `tracking`, `events`, `intentions` or `statsbomb_360_fix`, or at one of their steps (listed in `preprocessing/pff/call_preprocessing.py`).
`FROM=<step>` in step 3 does the same with the steps of `preprocessing/network_inputs/call_network_inputs.py`.

The other models of the paper are step 4 with parameters:

| command | what it trains |
|---|---|
| `NAMES=base VARIANT=visible bash run_cv.sh` | the off-camera players masked |
| `NAMES=base VARIANT=point bash run_cv.sh` | the off-camera players at the estimates of the provider |
| `NAMES=no_style,no_air,no_epv bash run_cv.sh` | the final model without one block of descriptors |

After steps 4 and 5 (from the root, with `PYTHONPATH=.`):

| script | what it gives | needs |
|---|---|---|
| `diagnostics/call_bootstrap.py` | the final model against the base, with the intervals of a bootstrap by game (`MODE=cv` or `MODE=test`, `SEEDS=1,2,3`); `NAMES=final,no_style` for an ablation | steps 4, 5 |
| `diagnostics/call_swap_players.py` | the permutation test, Giroud and Mbappé | step 4, the descriptors |
| `diagnostics/call_final_expert.py` | the forecasts of the final against the analyst | step 5, the annotation |

## Layout

- `preprocessing/statsbomb/`: the StatsBomb preprocessor, self-contained (step 1).
- `preprocessing/pff/`: the PFF side: the json and tracking parsers, the events, the intentions, the pass lead and the
  carry cap; `call_preprocessing.py` runs step 2.
- `preprocessing/merge/`: PFF joined with StatsBomb: the pass pairs, the player names, the clocks, the sequence of
  events, the vote on the actor, and the checks of the actors, receivers, opponents and keepers that feed the fix
  (`statsbomb_360_fix.py`). Run by step 2.
- `preprocessing/network_inputs/`: the inputs of the network (step 3): the decisions, the players on the pitch and the
  possession (`decisions.py`), the tracks (`tracks.py`), the labels and the pass point (`labels.py`), the tracking history.
- `network/`: the network (`late_fusion_actor_net.py`), its data and training (`late_fusion_net.py`), the descriptor table
  (`players_info.py`) and the scripts of steps 4 and 5.
- `diagnostics/`: the checks of the dataset, the permutation test, the comparison with the analyst's
  annotation of the final (the annotation is not distributed) and the bootstrap of the paper.
- `config/params.yml`: the paths; `config/split_games.csv`: the split of the 54 usable matches into training,
  evaluation and test.

## Reproducibility

Rebuilt from the raw data in this repository, the inputs of the model agree with those of the first build of the paper
on all but a few dozen of the 95,276 decisions. Training on the GPU of a laptop is
not deterministic, so the same seed gives somewhat different weights and the size of an effect varies from run to run;
the paper pools several runs (see its Reproducibility paragraph).

## Citation

```
@article{shelopugin2026who,
  title   = {Who Is on the Pitch Matters: Skill-Aware Intention Forecasting from Broadcast Tracking in Soccer},
  author  = {Shelopugin, Andrei and Klem, Kirill and Vasyukhin, Nikita},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code is under the MIT License (`LICENSE`). It does not cover the data: PFF FC and StatsBomb have their own terms.
