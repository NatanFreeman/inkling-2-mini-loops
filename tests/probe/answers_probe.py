"""What answers say (D33, D34): a refused request's 400 repeats nothing the caller sent (ref patch 65), and a
Messages request that does not ask for thinking gets the answer alone, full and streamed (ref D10).

    python3 answers_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
SECRET = "zq7-private-marker"


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}{': ' + detail if detail else ''}")


chat = {"model": "inkling-2-mini", "kv_scope": f"answers-{time.time()}", "messages": [{"role": "user", "content": "Hi"}]}
msgs = {"model": "inkling-2-mini", "kv_scope": f"answers-m-{time.time()}", "max_tokens": 64,
        "messages": [{"role": "user", "content": "Hi"}]}
for name, path, body in (
    ("chat max_tokens a string", "/v1/chat/completions", {**chat, "max_tokens": f"{SECRET}-300"}),
    ("chat logit_bias a caller's key", "/v1/chat/completions", {**chat, "logit_bias": {f"{SECRET}": "x"}}),
    ("chat content a mapping", "/v1/chat/completions",
     {**chat, "messages": [{"role": "user", "content": {"text": SECRET}}]}),
    ("chat content parts that are strings", "/v1/chat/completions",
     {**chat, "messages": [{"role": "user", "content": [SECRET, SECRET]}]}),
    ("chat reasoning_effort a caller's word", "/v1/chat/completions", {**chat, "reasoning_effort": SECRET}),
    ("messages max_tokens a string", "/v1/messages", {**msgs, "max_tokens": f"{SECRET}-300"}),
    ("messages temperature a string", "/v1/messages", {**msgs, "temperature": SECRET}),
    ("completions prompt a mapping", "/v1/completions",
     {"model": "inkling-2-mini", "kv_scope": f"answers-c-{time.time()}", "prompt": {SECRET: SECRET}}),
):
    status, text = post(path, body)
    check(f"400 without the input: {name}", status == 400 and SECRET not in text,
          f"{status}, {json.loads(text).get('error', {}).get('message', '')[:160]!r}" if status == 400 else f"{status}")

status, text = post("/v1/messages", {**msgs, "max_tokens": 400})
r = json.loads(text)
types = [b["type"] for b in r.get("content", [])]
check("messages without thinking: the answer alone", status == 200 and "thinking" not in types and types[:1] == ["text"],
      f"blocks {types}, usage {r.get('usage')}")

status, text = post("/v1/messages", {**msgs, "max_tokens": 400, "stream": True})
events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
starts = [e["content_block"]["type"] for e in events if e.get("type") == "content_block_start"]
deltas = {e["delta"]["type"] for e in events if e.get("type") == "content_block_delta"}
check("messages streamed without thinking: no thinking block", status == 200 and "thinking" not in starts
      and "thinking_delta" not in deltas and starts[:1] == ["text"], f"blocks {starts}, deltas {sorted(deltas)}")

status, text = post("/v1/messages", {**msgs, "max_tokens": 1400, "thinking": {"type": "enabled", "budget_tokens": 1024}})
types = [b["type"] for b in json.loads(text).get("content", [])]
check("messages with thinking enabled: thinking returned", status == 200 and types[:1] == ["thinking"], f"blocks {types}")
print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
