#!/usr/bin/env bash
# Attention at agent length (D10 at 90,112 tokens). Run on the HP with the GPU free (the server stopped):
#     bash ~/inkling/repo/tests/parity/long_context.sh
# vLLM prefills one 90,112-token prompt in 2,048-token chunks, as served (`vllm_capture.py make`, the served renderer,
# effort high), keeping each chosen visit's normalized q/k/v inputs and its attention output; the reference
# (transformers 5.24.1's Inkling2Loop attention, query-blocked by `ref_attn_blocked.py`, in its bf16 mode) is run on
# the same inputs, and the two outputs compared position by position. Only attention reaches across the context (the
# experts and MLPs are per token, the short convs see 3 tokens back), so the eight global visits are the ones length
# can change: layer 5, layer 11 and 17 on each of their three passes, layer 23. Two visits a capture keep a run's
# host memory near 5 GB (each visit's inputs are about 1.2 GB at this length). The 12,288-token run (evidence, "Long
# context and log scaling") put the global visits 0.33-0.49 % from the fp32 oracle.
set -euo pipefail
N=${N:-90112}
OUT=${OUT:-$HOME/inkling/data/longctx}
mkdir -p "$OUT"
cd ~/inkling
if docker ps --format '{{.Names}}' | grep -qx -e inkling; then
  echo "a server holds the GPU; stop it first" >&2
  exit 1
fi
PY=/src:/root/.cache/tml-renderers-0.5.0
: > "$OUT/report.txt"
for pair in 5,11 17,23 29,35 41,47; do
  make=""
  [ -f "$OUT/ids.pt" ] || make="make $N"
  bash repo/tools/dev_run.sh -v "$OUT":/data -e PYTHONPATH=$PY -e CAPTURE_VISITS=0 -e CAPTURE_ATTN=1 \
    -e CAPTURE_ATTN_VISITS=$pair -e LOGLINES=2950 -e MAXLEN=98304 -e MNBT=2048 -- \
    "cd /repo/tests/parity && python3 vllm_capture.py /data/ids.pt /data/v$pair.pt $make 2>&1 | tail -2"
  bash repo/tools/dev_run.sh -v "$OUT":/data -e BLOCKED=1 -e BLOCK=${BLOCK:-64} -- \
    "cd /repo/tests/parity && PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity:$PY python3 ref_attn.py /data/v$pair.pt bf16 2>&1 | grep -vE 'causal_conv1d|^W1'" \
    | tee -a "$OUT/report.txt"
  rm -f "$OUT/v$pair.pt"
done
echo LONG-CONTEXT-DONE
