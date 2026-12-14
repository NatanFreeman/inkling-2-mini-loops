"""Context authority over the wire (D28): the counts a refused prompt carries, as an agent reads them to fold its
context. Uses /tokenize to build a prompt of an exact length.

    python3 context_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
WINDOW = 131072
n = iter(range(100))


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=900) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def messages(words):
    return [{"role": "user", "content": " ".join(["alpha"] * words)}]


def count(words):
    s, r = post("/tokenize", {"model": "inkling-2-mini", "messages": messages(words)})
    return r["count"]


base = count(1000)
per = count(2000) - base  # tokens a thousand more words add
words = 1000 + (WINDOW - base) * 1000 // per
while count(words) < WINDOW:
    words += 1
while count(words) > WINDOW:
    words -= 1
exact = count(words)
ok = []
for label, w, extra, expect in (("fills the window, output unset", words, {}, (WINDOW, None)),
                                ("over the window", words + 200, {}, None),
                                ("output allowance does not fit", words - 400, {"max_tokens": 1000}, None)):
    s, r = post("/v1/chat/completions", {"model": "inkling-2-mini", "kv_scope": f"ctx-{next(n)}",
                                         "messages": messages(w), **extra})
    cl = (r.get("error") or {}).get("context_length") if isinstance(r, dict) else None
    good = s == 400 and cl is not None and cl["window"] == WINDOW and cl["count_is_exact"] in (True, False)
    if expect:
        good = good and cl["prompt_tokens"] == exact and cl["requested_output_tokens"] is None
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} {label}: {s} {cl}")
print(f"{sum(ok)}/{len(ok)} passed (prompt of exactly {exact} tokens)")
sys.exit(0 if all(ok) else 1)
