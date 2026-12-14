#!/usr/bin/env bash
# On the HP: (re)start the server container from the image tag given, hardened as the reference runs Muse
# (read-only root, tmpfs caches, no capabilities, no core, a memory cap, TLS), published on 127.0.0.1:8100 only.
set -euo pipefail
T=$1
docker rm -f inkling >/dev/null 2>&1 || true
docker run -d --name inkling --gpus device=0 -e NVIDIA_VISIBLE_DEVICES=0 --memory 32g --memory-swap 32g \
  --shm-size 2g --ulimit core=0:0 --log-driver local --log-opt max-size=100m --read-only \
  --tmpfs /tmp:rw,exec,size=4g --tmpfs /cache:rw,exec,size=4g --cap-drop ALL --security-opt no-new-privileges \
  -v "$HOME/inkling/tls:/run/inkling-tls:ro" -v "$HOME/inkling/models/Inkling-2-Mini:/model:ro" \
  -p 127.0.0.1:8100:6873 "inkling-2-mini-vllm:$T" >/dev/null
for i in $(seq 1 90); do
  if curl -sf --max-time 5 --cacert ~/inkling/tls/tls.crt https://127.0.0.1:8100/health >/dev/null; then
    echo "healthy after $((i * 10))s"; exit 0; fi
  docker ps -q --filter name=inkling | grep -q . || { echo exited; docker logs inkling 2>&1 | tail -5; exit 1; }
  sleep 10
done
echo "not healthy after 900s"; exit 1
