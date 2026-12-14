"""Which of a finished turn's blocks a following request reads from the prefix cache (live server).

    python3 debug_decode_reuse.py https://127.0.0.1:8100 <ca.crt>

Turn 1 is a chat request (its prompt and generated token IDs returned); each following request is a completions
request of token IDs under the same cache_salt: turn 1's prompt and output and then new tokens, cut at several
lengths. The cached count of each says which blocks turn 1 left for reuse."""
import json
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
SYSTEM = "You are a coding agent. " + " ".join(f"Rule {i}: be exact about item {i}." for i in range(300))
salt = f"reuse-{time.time()}"


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
        return json.loads(r.read())


n = iter(range(10**6))
for user, mt in (("Name a color.", 600), ("Count from 1 to 400, one number per line.", 1500)):
    r = post("/v1/chat/completions", {"model": "inkling-2-mini", "kv_scope": f"r{next(n)}", "cache_salt": salt,
                                      "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                      "max_tokens": mt, "temperature": 0, "return_token_ids": True})
    p, g = r["prompt_token_ids"], r["choices"][0]["token_ids"]
    print(f"turn 1: {len(p)} prompt + {len(g)} generated, created {r['usage']['prompt_tokens_details']}")
    full = p + g
    extra = p[100:300]  # new tokens after turn 1
    for cut in (len(p), len(p) + 64, len(p) + 128, len(p) + 256, len(full)):
        if cut > len(full):
            continue
        rr = post("/v1/completions", {"model": "inkling-2-mini", "kv_scope": f"r{next(n)}", "cache_salt": salt,
                                      "prompt": full[:cut] + extra, "max_tokens": 1, "temperature": 0})
        d = rr["usage"]["prompt_tokens_details"]
        print(f"  first {cut} of turn 1 (+{len(extra)} new): cached {d['cached_tokens']}, created {d.get('created_cache_tokens')}"
              f" (turn 1 computed {len(full) - 1} -> {(min(cut, len(full) - 1)) // 64 * 64} reusable)")
