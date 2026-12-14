"""What a long prompt's prefill does to the requests beside it (the reference's trial T3, D69; here D51): one stream
decodes; a long prompt arrives (the same length is first timed alone); a short request arrives while the long one prefills. Printed: the decoder's gaps
between tokens alone and during the prefill, the long prompt's time to its first token, the short request's.

    python3 prefill_beside.py https://127.0.0.1:8100 <ca.crt> [long-prompt entries, default 5600 (~94,000 tokens)]
"""
import json
import os
import random
import ssl
import statistics
import sys
import threading
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
ENTRIES = int(sys.argv[3]) if len(sys.argv) > 3 else 5600
CTX = ssl.create_default_context(cafile=CA)
RUN = random.randrange(10**9)


def stream(content, max_tokens, name, out):
    body = {"model": "inkling-2-mini", "kv_scope": f"beside-{RUN}-{name}", "cache_salt": f"beside-{RUN}", "max_tokens": max_tokens,
            "ignore_eos": True, "temperature": 1.0, "stream": True, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": content}], "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out["sent"] = time.monotonic()
    out["at"] = []
    with urllib.request.urlopen(req, context=CTX, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                out["prompt"] = ev["usage"]["prompt_tokens"]
            elif ev.get("choices"):
                out["at"].append(time.monotonic())


def gaps(times, start, end):
    inside = [t for t in times if start <= t <= end]
    return [b - a for a, b in zip(inside, inside[1:])]


def said(g):
    if not g:
        return "no tokens"
    g = sorted(g)
    return f"median {statistics.median(g) * 1000:.0f} ms, 95th {g[int(len(g) * 0.95)] * 1000:.0f} ms, longest {g[-1] * 1000:.0f} ms ({len(g)} gaps)"


long_text = f"Run {RUN}. Summarize the following log. " + " ".join(
    f"entry {i}: node-{(i + RUN) % 97} reported {i * 31 % 1000} ms at step {i * 7 % 513}." for i in range(ENTRIES))
decoder, long, short, alone_first = {}, {}, {}, {}
stream(long_text.replace("Run ", "Alone ", 1), 8, "alone", alone_first)  # no cached prefix shared with the one below
print(f"a prompt of {alone_first['prompt']} tokens alone, its first token: {alone_first['at'][0] - alone_first['sent']:.2f} s", flush=True)
time.sleep(2)
threads = [threading.Thread(target=stream, args=("Write a very long story about a lighthouse keeper.", 6000, "decoder", decoder))]
threads[0].start()
time.sleep(5)
threads.append(threading.Thread(target=stream, args=(long_text, 8, "long", long)))
threads[1].start()
time.sleep(2)
threads.append(threading.Thread(target=stream, args=(f"Run {RUN}. Say hello.", 8, "short", short)))
threads[2].start()
threads[1].join()
threads[2].join()
long_first, short_first = long["at"][0], short["at"][0]
time.sleep(3)
end = time.monotonic()
alone = gaps(decoder["at"], decoder["at"][0] + 1, long["sent"])
beside = gaps(decoder["at"], long["sent"] + 0.2, long_first)
after = gaps(decoder["at"], max(long["at"][-1], short["at"][-1]) + 0.5, end)
print(f"the decoder alone: {said(alone)}")
print(f"the decoder beside the prefill of {long['prompt']} tokens: {said(beside)}")
print(f"the decoder after it: {said(after)}")
print(f"the long prompt's first token: {long_first - long['sent']:.2f} s")
print(f"the short request's first token ({short['prompt']} tokens, sent 2 s into the prefill): {short_first - short['sent']:.2f} s")
if alone and beside:
    print(f"gap beside / gap alone (medians): {statistics.median(beside) / statistics.median(alone):.1f}")
sys.stdout.flush()
os._exit(0)  # the decoder's stream is left; the server ends it
