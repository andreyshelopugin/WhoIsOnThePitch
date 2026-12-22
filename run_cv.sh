#!/bin/bash
# Step 4. The cross validation of the paper: SEEDS, NAMES, FOLDS, see network/call_cv.py. ~3.5 h a seed on a laptop.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
.venv/bin/python -u network/call_cv.py 2>&1 | tee -a logs/cv.log
