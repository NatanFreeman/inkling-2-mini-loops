#!/usr/bin/env bash
# Run a command on the HP in the official vLLM 0.34.0 image with the workspace's vllm shadowing the installed one.
# Usage (on the HP): dev_run.sh [docker run args...] -- <command...>
set -euo pipefail
DARGS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do DARGS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
mkdir -p ~/inkling/cache
exec docker run --rm --gpus device=0 -e NVIDIA_VISIBLE_DEVICES=0 --memory 24g --memory-swap 24g --shm-size 4g \
  --ulimit core=0 -v ~/inkling/work/vllm:/src:ro -v ~/inkling/models:/models:ro -v ~/inkling/repo:/repo \
  -v ~/inkling/cache:/root/.cache -e PYTHONPATH=/src -e HF_HUB_OFFLINE=1 -w /repo "${DARGS[@]}" \
  --entrypoint bash vllm/vllm-openai:v0.34.0 -c "$*"
