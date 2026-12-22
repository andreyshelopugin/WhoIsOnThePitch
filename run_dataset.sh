#!/bin/bash
# Step 3. The inputs of the network and their checks, see preprocessing/network_inputs/call_network_inputs.py.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
.venv/bin/python -u preprocessing/network_inputs/call_network_inputs.py 2>&1 | tee logs/dataset.log
.venv/bin/python -u diagnostics/call_sb_dataset_checks.py 2>&1 | tee -a logs/dataset.log
