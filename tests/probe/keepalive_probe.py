"""SSE keep-alives over a long prefill (D27): a ~100,000-token prompt streamed; the gaps between the bytes the
client receives, and the keep-alive comments before the first token.

    python3 keepalive_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
text = "Summarize the following log. " + " ".join(
    f"entry {i}: node-{i % 97} reported {i * 31 % 1000} ms at step {i * 7 % 513}." for i in range(5600))
body = {"model": "inkling-2-mini", "kv_scope": f"keepalive-{time.time()}", "max_tokens": 8, "stream": True,
        "reasoning_effort": "none", "messages": [{"role": "user", "content": text}],
        "stream_options": {"include_usage": True}}
req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
t0 = last = time.monotonic()
gaps, keepalives_before_first, first, prompt = [], 0, None, 0
with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
    for line in r:
        now = time.monotonic()
        if line.strip():
            gaps.append(now - last)
            last = now
        if line.startswith(b": keep-alive") and first is None:
            keepalives_before_first += 1
        elif line.startswith(b"data: ") and first is None and b'"choices":[{' in line:
            first = now - t0
        if line.startswith(b"data: {") and b'"usage"' in line:
            u = json.loads(line[6:]).get("usage")
            if u:
                prompt = u["prompt_tokens"]
ok = max(gaps) < 6.5 and keepalives_before_first >= 1
print(f"{'ok  ' if ok else 'FAIL'} prompt {prompt} tokens, first token after {first:.1f} s, "
      f"{keepalives_before_first} keep-alives before it, largest silence {max(gaps):.1f} s")
sys.exit(0 if ok else 1)
