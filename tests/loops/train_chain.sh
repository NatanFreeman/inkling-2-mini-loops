#!/bin/bash
# Loop study chain (2026-12-08): mining screen to completion -> training targets -> training (3 epochs) -> held-out
# evaluation in vLLM. Each stage resumes, so a crash (the GPU watchdog's Xid 8 hit the sweep five times) is retried.
D=$HOME/inkling/data/loops
log() { echo "$(date -Iseconds) chain: $*" | tee -a $D/train/chain.log; }
want=121   # 11 sweep prompts + 80 loop-task contexts + 30 others
count() { python3 -c "
import json
s=set()
for l in open('$D/edit/mine.jsonl'):
    r=json.loads(l)
    if 'base_ids' in r: s.add(r['mine'])
print(len(s))"; }
mine_unit() {
  systemd-run --user --unit loop-mine --collect bash -c "/usr/bin/docker run --rm --name loop-mine --userns=host --gpus device=0 --memory 48g --memory-swap 48g --shm-size 4g --entrypoint bash -v $HOME/inkling/models/Inkling-2-Mini:/model:ro -v $D:/data inkling-2-mini-vllm:a24a5cf80a7e954a -c 'cd /data/edit && python3 probe.py mine /data/edit/mine.jsonl' >> $D/edit/mine.log 2>&1"
}
tries=0
while [ "$(count)" -lt $want ]; do
  if ! systemctl --user is-active -q loop-mine; then
    tries=$((tries+1)); [ $tries -gt 4 ] && { log "mining stopped at $(count)/$want after 4 restarts; giving up"; exit 1; }
    log "mining not running at $(count)/$want; restarting (try $tries)"; sleep 20; mine_unit
  fi
  sleep 60
done
log "mining done: $(count) contexts"
# the last context is counted before the mining container exits: wait for it to release the GPU
while systemctl --user is-active -q loop-mine || docker ps --format '{{.Names}}' | grep -qx loop-mine; do sleep 20; done
sleep 10
for t in 1 2 3; do $D/train/run.sh train-targets targets /data/train/targets /data && break; log "targets failed (try $t)"; sleep 30; done
n=$(ls $D/train/targets 2>/dev/null | wc -l)
[ "$n" -ge 20 ] && ! grep -q Traceback <(tail -50 $D/train/train-targets.log) || { log "targets incomplete ($n files)"; exit 1; }
log "targets done: $(ls $D/train/targets | wc -l) items"
for t in 1 2 3 4; do $D/train/run.sh train-run train /data/train/targets /data/train/run1 3 3e-5 && break; log "training failed (try $t)"; sleep 30; done
[ -f $D/train/run1/offsets-epoch3.pt ] && [ "$(grep -c '"step"' $D/train/run1/train.jsonl)" -ge 100 ] || { log "training did not finish"; exit 1; }
log "training done"
for t in 1 2; do
  docker run --rm --name loop-evaltrain --userns=host --gpus device=0 --memory 48g --memory-swap 48g --shm-size 4g -e OFFSETS=/data/train/run1/offsets-epoch3.pt --entrypoint bash -v $HOME/inkling/models/Inkling-2-Mini:/model:ro -v $D:/data inkling-2-mini-vllm:a24a5cf80a7e954a -c "cd /data/edit && python3 probe.py evaltrain /data/edit/evaltrain.jsonl" >> $D/edit/evaltrain.log 2>&1 && break
  log "evaltrain failed (try $t)"; sleep 30
done
log "evaltrain finished: $(grep -c evaltrain $D/edit/evaltrain.jsonl 2>/dev/null) rows"
