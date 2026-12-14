#!/usr/bin/env bash
# On the HP: the statistics with a CPU tier (a 4 GiB one on the RTX 5090), judged as EDK reads them, before and after
# traffic whose KV the tier stores (the bit-exact load is tests/parity/cpu_tier.py's).
set -euo pipefail
cd ~/inkling/repo
docker rm -f inkling-tier >/dev/null 2>&1 || true
docker run -d --name inkling-tier --gpus device=0 --network host --memory 24g --shm-size 8g \
  -v ~/inkling/work/vllm:/src:ro -v ~/inkling/models:/models:ro -v ~/inkling/cache:/root/.cache \
  -e PYTHONPATH=/src -e INKLING_BUILD=0000000000000000 -e INKLING_PLAN=rtx-5090-tier-test -e HF_HUB_OFFLINE=1 \
  --entrypoint vllm vllm/vllm-openai:v0.34.0 serve /models/Inkling-2-Mini --served-model-name inkling-2-mini \
  --host 127.0.0.1 --port 8200 --max-model-len 16384 --max-num-batched-tokens 2048 --max-num-seqs 4 \
  --gpu-memory-utilization 0.88 --enable-prefix-caching --kv-offloading-size 4 --kv-offloading-backend native \
  --limit-mm-per-prompt '{"image": 0}' --disable-uvicorn-access-log >/dev/null
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8200/health >/dev/null && break; sleep 5; done
python3 tests/probe/lb_stats_probe.py http://127.0.0.1:8200 $HOME/inkling/tls/tls.crt 2>&1 | tail -6
python3 - <<'PY'
import json, urllib.request
def post(b):
    r = urllib.request.Request("http://127.0.0.1:8200/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
long = "Summarize: " + " ".join(f"item {i} has value {i * 7 % 13}." for i in range(700))
for k in range(2):
    post({"model": "inkling-2-mini", "kv_scope": f"tier-{k}", "cache_salt": "s", "max_tokens": 4,
          "messages": [{"role": "user", "content": long}]})
    import time; time.sleep(2)
doc = json.loads(urllib.request.urlopen("http://127.0.0.1:8200/v1/load_balancer/stats?schema_version=7", timeout=10).read())
print("tier:", json.dumps(doc["kv_cache"]["cpu"], separators=(",", ":")))
print("capacity cpu:", doc["capacity"]["cpu_full_context_seqs_total"], [(r["tokens"], r["cpu_total"], r["cpu_empty"]) for r in doc["capacity"]["by_length"]][:3])
PY
python3 tests/probe/lb_stats_probe.py http://127.0.0.1:8200 $HOME/inkling/tls/tls.crt 2>&1 | tail -2
docker rm -f inkling-tier >/dev/null
