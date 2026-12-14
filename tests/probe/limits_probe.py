"""The model runner's list limits, refused as the request is made (D48): one request of 2,000 logit-bias entries ended
the engine for everyone on vLLM 0.34.0. Each oversized list must be a 400, and the server must answer the next request.

    python3 limits_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)


def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=120) as r:
            return r.status, r.read()[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200]
    except Exception as e:  # noqa: BLE001
        return repr(e)[:80], b""


BASE_BODY = {"model": "inkling-2-mini", "max_tokens": 4, "reasoning_effort": "none",
             "messages": [{"role": "user", "content": "hi"}]}
CASES = {
    "logit_bias of 2,000 tokens": {"logit_bias": {str(i): 1 for i in range(1000, 3000)}},
    "allowed_token_ids of 2,000": {"allowed_token_ids": list(range(1000, 3000))},
    "300 stop_token_ids with min_tokens": {"stop_token_ids": list(range(1000, 1300)), "min_tokens": 2},
    "5,000 bad_words": {"bad_words": [f"w{i}" for i in range(5000)]},
}


def main():
    ok = []
    for name, extra in CASES.items():
        status, body = post({**BASE_BODY, "kv_scope": f"lim-{time.time()}", **extra})
        after, _ = post({**BASE_BODY, "kv_scope": f"after-{time.time()}"})
        good = status == 400 and after == 200
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {status} {body[:110]!r}; the next request {after}")
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
