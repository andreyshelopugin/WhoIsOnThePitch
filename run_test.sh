#!/bin/bash
# Step 5. The test games from the fold models of run_cv.sh, no training: minutes.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
.venv/bin/python -u network/call_test.py 2>&1 | tee -a logs/test.log
