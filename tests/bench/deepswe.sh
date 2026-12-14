#!/usr/bin/env bash
# DeepSWE through Harbor with the Pi agent (v0.83.0) against the served model (D38).
# usage: deepswe.sh <job name> <n concurrent> [task names...]   (none: every task of DEEPSWE_TASKS)
# DEEPSWE_TASKS: the tasks directory, default ~/inkling/data/DeepSWE/tasks. Harbor's -p takes one path (a second
# replaces the first), so tasks are chosen by name with -i.
set -uo pipefail
# Run as a systemd user service (the user lingers), not as a child of the calling shell: a run left in an agent or login
# session's scope is SIGKILLed when that session ends, and two runs died so (2026-12-01, D68). DEEPSWE_IN_UNIT marks the
# second call, inside the unit.
if [ -z "${DEEPSWE_IN_UNIT:-}" ]; then
  [ $# -ge 2 ] || { echo "usage: deepswe.sh <job name> <n concurrent> [task names...]" >&2; exit 2; }
  mkdir -p ~/inkling/logs
  systemd-run --user --unit="deepswe-$1" --collect -p KillMode=mixed -p TimeoutStopSec=600 \
    -E DEEPSWE_IN_UNIT=1 -E DEEPSWE_TASKS="${DEEPSWE_TASKS:-}" -E DEEPSWE_AGENT="${DEEPSWE_AGENT:-}" \
    -p StandardOutput="append:$HOME/inkling/logs/deepswe-$1.log" -p StandardError="append:$HOME/inkling/logs/deepswe-$1.log" \
    bash "$(readlink -f "$0")" "$@" || exit 1
  echo "started: systemctl --user status deepswe-$1; log ~/inkling/logs/deepswe-$1.log"
  exit 0
fi
# A trial killed before its teardown (a reboot, a stopped run) leaves its compose network; Docker's address pools hold
# about 30, after which every new trial fails at once ("all predefined address pools have been fully subnetted",
# 2026-12-02: 102 of 106). Empty trial networks are removed before a run starts.
for n in $(docker network ls --format '{{.Name}}' | grep '__env_default$'); do
  [ "$(docker network inspect -f '{{len .Containers}}' "$n")" = 0 ] && docker network rm "$n" >/dev/null
done
[ -n "${DEEPSWE_TASKS:-}" ] || unset DEEPSWE_TASKS
[ -n "${DEEPSWE_AGENT:-}" ] || unset DEEPSWE_AGENT
cd ~/inkling/bench
ss -ltn | grep -q "172.17.0.1:8112" || bash ~/inkling/repo/tests/bench/start_pi_proxy.sh
sleep 1
JOB=$1; N=$2; shift 2
PATHS=(-p "${DEEPSWE_TASKS:-$HOME/inkling/data/DeepSWE/tasks}"); for t in "$@"; do PATHS+=(-i "$(basename "$t")"); done
# With PiInImage or PiInkling (the fat set), the tasks agent/deepswe-on-fat/excluded.txt lists are left out (D63).
if [ "${DEEPSWE_AGENT:-PiOffline}" != PiOffline ]; then
  for t in $(grep -v '^#' ~/inkling/repo/agent/deepswe-on-fat/excluded.txt | cut -f1); do PATHS+=(-x "$t"); done
fi
export INKLING_KEY=none
export PYTHONPATH=~/inkling/repo/tests/bench
# DEEPSWE_AGENT: PiOffline (Pi mounted from the bundle; DeepSWE's own images), PiInImage (the fat image's Pi, D62) or PiInkling (it patched, D64).
AGENT=${DEEPSWE_AGENT:-PiOffline}
# On the fat set the agent has no time limit (the owner, 2026-11-29; D65): DeepSWE's 5,400 s times 1,000 (62 days).
# The verifier keeps DeepSWE's own limit, and no task file changes.
UNLIMITED=()
[ "$AGENT" != PiOffline ] && UNLIMITED=(--agent-timeout-multiplier 1000)
MOUNT=()
[ "$AGENT" = PiOffline ] && MOUNT=(--mounts-json "[{\"type\": \"bind\", \"source\": \"$HOME/inkling/bench/pi-bundle\", \"target\": \"/opt/pi\", \"read_only\": true}]")
~/inkling/harborvenv/bin/harbor run "${PATHS[@]}" -a "inkling_pi:$AGENT" -m openai/inkling-2-mini "${MOUNT[@]}" \
  --ak version=0.83.0 --ak context_window=131072 --ak max_output_tokens=32768 \
  --base-url http://172.17.0.1:8112/v1 --api-format openai_chat_completions --api-key-name INKLING_KEY \
  "${UNLIMITED[@]}" -e docker -n "$N" --job-name "$JOB" -o ~/inkling/bench/harbor-jobs --yes
