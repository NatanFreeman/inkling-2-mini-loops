#!/usr/bin/env bash
# On the HP: one tranche of SWE-bench Verified through mini-swe-agent 2.4.6 against the served model (D38).
# usage: run.sh <slice, e.g. 0:50> <workers>   (instances in the dataset's order shuffled by the harness's fixed seed)
set -euo pipefail
cd ~/inkling/bench
export MSWEA_GLOBAL_CONFIG_DIR=~/inkling/bench/config MSWEA_SILENT_STARTUP=1 MSWEA_COST_TRACKING=ignore_errors
mkdir -p config out
pgrep -f "kv_proxy.py 8111" >/dev/null || (setsid nohup python3 ~/inkling/repo/tests/bench/kv_proxy.py 8111 https://127.0.0.1:8100 ~/inkling/tls/tls.crt > proxy.log 2>&1 < /dev/null &)
sleep 1
venv/bin/mini-extra swebench --subset "$HOME/inkling/data/SWE-bench_Verified" --split test --shuffle --slice "$1" --workers "$2" \
  -c swebench.yaml -c ~/inkling/repo/tests/bench/inkling.yaml -o out/verified
