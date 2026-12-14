"""kv_scope over the wire (D19): required, one request in flight per line of work (cache_salt + kv_scope), 409 for
a second, another salt's same ID not blocked, the refusal quoting nothing the caller sent.

    python3 kv_scope_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import concurrent.futures as cf
import json
import ssl
import sys
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)


def post(body, path="/v1/chat/completions"):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def body(scope=None, salt=None, n=400):
    b = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Write the numbers 1 to 60, one per line."}],
         "max_tokens": n, "temperature": 0, "reasoning_effort": "none"}
    if scope is not None:
        b["kv_scope"] = scope
    if salt is not None:
        b["cache_salt"] = salt
    return b


ok = []
s, r = post(body())
ok.append(s == 400 and "kv_scope" in r); print("missing kv_scope ->", s, str(r)[:140])
s, r = post(body(scope="agent-A-secret-name", n=8))
ok.append(s == 200); print("with kv_scope ->", s)
with cf.ThreadPoolExecutor(3) as ex:
    a = ex.submit(post, {**body(scope="agent-B", salt="salt-1", n=1500), "ignore_eos": True})
    import time; time.sleep(1.5)
    b = ex.submit(post, body(scope="agent-B", salt="salt-1", n=8))
    c = ex.submit(post, body(scope="agent-B", salt="salt-2", n=8))
    sa, ra = a.result(); sb, rb = b.result(); sc, rc = c.result()
ok.append(sa == 200 and sb == 409 and "agent-B" not in str(rb) and sc == 200)
print("concurrent same line ->", sa, sb, str(rb)[:120], "| other salt ->", sc)
s, r = post({**body(scope="agent-C", n=8), "session_id": "something-else"})
ok.append(s == 400); print("differing session_id ->", s, str(r)[:100])
s, r = post(body(scope="agent-D", salt="", n=8))
ok.append(s == 200); print("empty cache_salt ->", s)
print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
