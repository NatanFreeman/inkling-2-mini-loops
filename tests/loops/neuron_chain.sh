#!/bin/bash
# Neuron chain (2026-12-09): wait for loop-variants -> score (1,536 neurons) -> train_mask (2 epochs) -> probe.py
# neurons (top-k off by score, and the learned mask) on the held-out loop contexts. Each stage resumes on retry.
D=$HOME/inkling/data/loops
log() { echo "$(date -Iseconds) neuron-chain: $*" | tee -a $D/train/neuron_chain.log; }
gpu_free() { ! docker ps --format '{{.Names}}' | grep -qE '^(loop-|train-)'; }
while systemctl --user is-active -q loop-variants || ! gpu_free; do sleep 60; done
log "GPU free; smoke tests (1 loop + 1 clean item)"
rm -rf $D/train/scores-smoke.json $D/train/mask-smoke
$D/train/run.sh train-score-smoke score /data/train/targets /data/train/scores-smoke.json 1 && [ -s $D/train/scores-smoke.json ] || { log "score smoke failed"; exit 1; }
$D/train/run.sh train-mask-smoke train_mask /data/train/targets /data/train/mask-smoke 1 1e-2 0.02 1 && [ -f $D/train/mask-smoke/scales-epoch1.json ] || { log "mask smoke failed"; exit 1; }
log "smoke tests passed; scoring"
for t in 1 2 3; do
  [ -s $D/train/scores.json ] && break
  $D/train/run.sh train-score score /data/train/targets /data/train/scores.json || log "score failed (try $t)"; sleep 20
done
[ -s $D/train/scores.json ] || { log "no scores"; exit 1; }
log "scores done"
for t in 1 2 3 4; do
  [ -f $D/train/mask1/scales-epoch2.json ] && break
  $D/train/run.sh train-mask train_mask /data/train/targets /data/train/mask1 2 1e-2 0.02 || log "mask failed (try $t)"; sleep 20
done
[ -f $D/train/mask1/scales-epoch2.json ] || { log "mask did not finish"; exit 1; }
log "mask done"
cp ${INKLING_REPO:-$HOME/inking-mini-good}/tests/loops/probe.py $D/edit/probe.py
grep -q 'mode == "neurons"' $D/edit/probe.py || { log "probe.py has no neurons mode"; exit 1; }
for t in 1 2; do
  docker run --rm --name loop-neurons --userns=host --gpus device=0 --memory 48g --memory-swap 48g --shm-size 4g -e NSAMPLES=32 -e SCORES=/data/train/scores.json -e MASKS=/data/train/mask1/scales-epoch1.json,/data/train/mask1/scales-epoch2.json --entrypoint bash -v $HOME/inkling/models/Inkling-2-Mini:/model:ro -v $D:/data inkling-2-mini-vllm:a24a5cf80a7e954a -c "cd /data/edit && python3 probe.py neurons /data/edit/neurons.jsonl" >> $D/edit/neurons.log 2>&1 && break
  log "neurons eval failed (try $t)"; sleep 30
done
log "neurons eval finished: $(grep -c neuron_ctx $D/edit/neurons.jsonl 2>/dev/null) conditions"
