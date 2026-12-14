"""Speeds of the served plan (standard library only): one stream's decode, a long prompt's prefill (time to first
token), and decode under concurrency.

    python3 bench.py https://127.0.0.1:8100 <ca.crt> [concurrency...]
"""
import concurrent.futures as cf
import json
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
LEVELS = [int(x) for x in sys.argv[3:]] or [1, 4, 8]
_n = iter(range(10**6))


def stream(content, max_tokens, salt):
    body = {"model": "inkling-2-mini", "kv_scope": f"bench-{next(_n)}", "cache_salt": salt, "max_tokens": max_tokens,
            "ignore_eos": True, "temperature": 1.0, "stream": True, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": content}], "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    tokens = prompt = 0
    with urllib.request.urlopen(req, context=CTX, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                tokens = ev["usage"]["completion_tokens"]
                prompt = ev["usage"]["prompt_tokens"]
            elif first is None and ev.get("choices"):
                first = time.monotonic()
    return first - t0, time.monotonic() - first, tokens, prompt


out = {}
ttft, dec, toks, _ = stream("Write a long story about a lighthouse.", 512, "b1")
out["decode_1_stream_tok_s"] = round(toks / dec, 1)
long = "Summarize: " + " ".join(f"record {i}: value {i * 37 % 1009}, status {'ok' if i % 7 else 'late'}."
                                 for i in range(1800))
ttft, dec, toks, ptoks = stream(long, 16, f"b2-{time.time()}")
out["prefill_prompt_tokens"] = ptoks
out["prefill_ttft_s"] = round(ttft, 2)
out["prefill_tok_s"] = round(ptoks / ttft)
for c in LEVELS:
    with cf.ThreadPoolExecutor(c) as ex:
        t0 = time.monotonic()
        res = list(ex.map(lambda i: stream(f"Write a long essay on topic {i}.", 256, f"c{i}-{time.time()}"),
                          range(c)))
        wall = time.monotonic() - t0
    out[f"decode_{c}_streams_total_tok_s"] = round(sum(r[2] for r in res) / wall, 1)
print(json.dumps(out, indent=1))
