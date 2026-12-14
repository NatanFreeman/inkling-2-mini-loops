#!/usr/bin/env bash
# (Re)start the bridge proxy for agents in task containers: 172.17.0.1:8112, request log ~/inkling/bench/requests-pi.jsonl.
cd ~/inkling/bench
PID=$(ss -ltnp 2>/dev/null | awk '$4=="172.17.0.1:8112"' | grep -o 'pid=[0-9]*' | cut -d= -f2)
systemctl --user stop inkling-pi-proxy 2>/dev/null
PID=$(ss -ltnp 2>/dev/null | awk '$4=="172.17.0.1:8112"' | grep -o 'pid=[0-9]*' | cut -d= -f2)
[ -n "$PID" ] && kill "$PID" && sleep 1
# A systemd user service (the user lingers), never a child of the shell that started it: a process left in a login or
# agent session's scope is killed with it when that session ends (two DeepSWE runs died so, 2026-12-01).
systemd-run --user --unit=inkling-pi-proxy --collect -E KEEP_CUT="${KEEP_CUT:-}" -p Restart=on-failure -p WorkingDirectory=$HOME/inkling/bench \
  -p StandardOutput=append:$HOME/inkling/bench/proxy-pi.log -p StandardError=append:$HOME/inkling/bench/proxy-pi.log \
  python3 $HOME/inkling/repo/tests/bench/kv_proxy.py 8112 https://127.0.0.1:8100 $HOME/inkling/tls/tls.crt 172.17.0.1 \
  $HOME/inkling/bench/requests-pi.jsonl >/dev/null
sleep 2
ss -ltn | grep -q "172.17.0.1:8112" && echo "proxy up"
