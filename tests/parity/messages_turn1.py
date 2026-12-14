"""Ask the live server for one Messages turn (thinking enabled) and keep its answer and system prompt, for
debug_messages_render.py.

    python3 messages_turn1.py https://127.0.0.1:8100 <ca.crt> <turn1.json> <system.txt>
"""
import json
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
SYSTEM = "You are a coding agent. " + " ".join(f"Rule {i}: be exact about item {i}." for i in range(300))
body = {"model": "inkling-2-mini", "kv_scope": f"dbg-{time.time()}", "cache_salt": f"dbg-{time.time()}",
        "system": SYSTEM, "max_tokens": 1400, "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "Name a color."}]}
req = urllib.request.Request(BASE + "/v1/messages", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, context=CTX, timeout=600).read())
json.dump(r, open(sys.argv[3], "w"))
open(sys.argv[4], "w").write(SYSTEM)
print(r["usage"], [b["type"] for b in r["content"]])
