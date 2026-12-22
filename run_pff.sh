#!/bin/bash
# Step 2. PFF: the events and the tracking of the 2022 World Cup (raw_data/pff/, see the README) are preprocessed
# into data/pff/ (the events, the tracks, the attack sides, the intentions).
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
.venv/bin/python -u preprocessing/pff/call_preprocessing.py
