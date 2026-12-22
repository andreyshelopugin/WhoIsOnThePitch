#!/bin/bash
# Step 1. StatsBomb: the open data of the 2022 World Cup (events, lineups, 360) is downloaded into preprocessing/statsbomb/raw_data/
# and preprocessed into preprocessing/statsbomb/data/ (preprocessed_events.feather, preprocessed_coords.feather).
set -eo pipefail
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
ROOT="$PWD"
cd preprocessing/statsbomb
# the local config.py first, then utils of the repository root
export PYTHONPATH="$PWD:$ROOT"
$PY -u download_wc2022.py
$PY -u call_wc2022_preprocessing.py
