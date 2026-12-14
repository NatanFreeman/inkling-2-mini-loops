"""One chat turn (thinking at the default effort) from the live server, with the token IDs it was given and
generated (return_token_ids), for debug_turn_tokens.py.

    python3 chat_turn1_ids.py https://127.0.0.1:8100 <ca.crt> <out.json> [tools]
"""
import json
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
SYSTEM = "You are a coding agent. " + " ".join(f"Rule {i}: be exact about item {i}." for i in range(300))
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
with_tools = len(sys.argv) > 4 and sys.argv[4] == "tools"
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Open main.py with the tool." if with_tools else "Name a color."}]
body = {"model": "inkling-2-mini", "kv_scope": f"dbg-{time.time()}", "cache_salt": f"dbg-{time.time()}",
        "messages": msgs, "max_tokens": 600, "temperature": 0, "return_token_ids": True}
if with_tools:
    body["tools"] = TOOLS
req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, context=CTX, timeout=600).read())
json.dump({"request": body, "response": r}, open(sys.argv[3], "w"))
c = r["choices"][0]
print(r["usage"], len(r.get("prompt_token_ids") or []), len(c.get("token_ids") or []), c["finish_reason"])
