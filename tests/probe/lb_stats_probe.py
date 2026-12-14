"""The load-balancer statistics as EDK's load balancer reads them (D20): each served schema fetched and judged by
`serve/image/lb_stats_reader.py` (the reference's Python model of EDK's poller: the schema file, the invariants,
the model's name, the sequence, the form), the refusals of a wrong `schema_version`, and reads within EDK's time.

    python3 lb_stats_probe.py https://127.0.0.1:8100 <ca.crt>      (needs jsonschema-free Python 3.10+)
"""
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "serve", "image"))
import lb_stats_reader as reader  # noqa: E402

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
SCHEMAS = reader.schemas_in(os.path.join(os.path.dirname(__file__), "..", "..", "serve"))


def get(path):
    t = time.monotonic()
    try:
        with urllib.request.urlopen(BASE + path, context=CTX, timeout=10) as r:
            return r.status, r.read(), time.monotonic() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.monotonic() - t


ok = []
for _ in range(20):
    s, body, _ = get("/v1/load_balancer/stats")
    if s == 200:
        break
    time.sleep(1)
for path in ("/v1/load_balancer/stats", "/load_balancer/stats", "/load"):
    for query, version in (("", 6), ("?schema_version=6", 6), ("?schema_version=7", 7), ("?schema_version=8", 8)):
        judge = reader.Judge(SCHEMAS, "inkling-2-mini")
        verdicts = []
        for _ in range(3):
            s, body, took = get(path + query)
            verdict = judge.read(body) if s == 200 else f"status {s}"
            verdicts.append(verdict)
            if verdict is not None:
                doc = json.loads(body) if s == 200 else None
                if doc is not None and verdict and verdict[0] == reader.REFUSED:
                    print("    refusals:", reader.refusals(doc, SCHEMAS[doc["schema_version"]])[:6])
            time.sleep(0.3)
        good = all(v is None for v in verdicts) and json.loads(body)["schema_version"] == version and took < 2.0
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {path}{query}: schema {json.loads(body).get('schema_version') if s == 200 else '-'}, "
              f"{verdicts}, {took * 1000:.0f} ms")
for bad in ("?schema_version=5", "?schema_version=07", "?schema_version=", "?schema_version=7&schema_version=7"):
    s, body, _ = get("/v1/load_balancer/stats" + bad)
    ok.append(s == 400)
    print(f"{'ok  ' if s == 400 else 'FAIL'} {bad} -> {s}")
s, body, _ = get("/v1/load_balancer/stats?schema_version=7")
doc = json.loads(body)
print("geometry:", json.dumps(doc["kv_cache"]["gpu"], separators=(",", ":"))[:400])
print("capacity:", [(r["tokens"], r["blocks"], r["gpu_total"], r["gpu_free"]) for r in doc["capacity"]["by_length"]])
print(f"{sum(ok)}/{len(ok)} passed before kinds")


def kinds_while_running():
    """Lines stated as an agent and its subagent, both running: the directory names them so, EDK's reader accepts."""
    import concurrent.futures as cf

    def post(body):
        req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    long = {"model": "inkling-2-mini", "max_tokens": 1200, "ignore_eos": True, "reasoning_effort": "none",
            "cache_salt": "kinds", "messages": [{"role": "user", "content": "Count to 400."}]}
    bad = post({**long, "max_tokens": 4, "kv_scope": "k-bad", "kv_scope_kind": "subagent"})
    with cf.ThreadPoolExecutor(2) as ex:
        a = ex.submit(post, {**long, "kv_scope": "k-root", "kv_scope_kind": "agent"})
        b = ex.submit(post, {**long, "kv_scope": "k-child", "kv_scope_kind": "subagent", "kv_scope_parent": "k-root"})
        time.sleep(3)
        s, body, _ = get("/v1/load_balancer/stats?schema_version=7")
        doc = json.loads(body)
        verdict = reader.Judge(SCHEMAS, "inkling-2-mini").read(body)
        a.result(), b.result()
    import hashlib

    entries = list(doc["scopes"]["directory"].values())
    kinds = sorted(e["kind"] for e in entries)
    child = [e for e in entries if e["kind"] == "subagent"]
    root = hashlib.sha256(b"k-root").hexdigest()
    good = (bad == 400 and verdict is None and "agent" in kinds and len(child) == 1 and child[0]["parent"] == root
            and doc["scopes"]["directory"].get(root, {}).get("kind") == "agent")
    print(f"{'ok  ' if good else 'FAIL'} kinds while running: subagent without parent -> {bad}; kinds {kinds}; "
          f"verdict {verdict}; agent counts {doc['scopes']['kinds']['agent']}")
    return good


ok.append(kinds_while_running())


def lines_at_rest():
    """Lines at rest (patch 17 retains a finished turn): named by the SHA-256 of their kv_scope, as EDK looks them
    up; retained_gpu, holding blocks, resumable at exactly the turn's last aligned position; one kv_scope under two
    salts listed once (the line holding more KV), the other unlisted; free blocks with a hash counted as cached."""
    import hashlib

    def digest(scope):
        return hashlib.sha256(scope.encode()).hexdigest()

    def post(body):
        req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
            return json.loads(r.read())

    tag = f"{time.time()}"
    text = " ".join(f"fact {i}: the value of item {i} is {i * 7}." for i in range(250))
    base = {"model": "inkling-2-mini", "temperature": 0, "reasoning_effort": "none", "ignore_eos": True}
    rest = post({**base, "kv_scope": f"rest-{tag}", "cache_salt": f"a-{tag}", "max_tokens": 150,
                 "messages": [{"role": "user", "content": text}]})
    small = post({**base, "kv_scope": f"two-{tag}", "cache_salt": f"b-{tag}", "max_tokens": 80,
                  "messages": [{"role": "user", "content": "Say hi."}]})
    large = post({**base, "kv_scope": f"two-{tag}", "cache_salt": f"c-{tag}", "max_tokens": 150,
                  "messages": [{"role": "user", "content": text}]})
    s, body, _ = get("/v1/load_balancer/stats?schema_version=7")
    doc = json.loads(body)
    verdict = reader.Judge(SCHEMAS, "inkling-2-mini").read(body)
    directory, scopes = doc["scopes"]["directory"], doc["scopes"]
    e = directory.get(digest(f"rest-{tag}"), {})
    u = rest["usage"]
    expected = (u["prompt_tokens"] + u["completion_tokens"] - 1) // 64 * 64
    two = directory.get(digest(f"two-{tag}"), {})
    ul = large["usage"]
    blocks = doc["kv_cache"]["gpu"]["blocks"]
    checks = {
        "reader accepts": verdict is None,
        "keys are kv_scope digests": all(len(k) == 64 for k in directory) and bool(e),
        "retained_gpu": e.get("state") == "retained_gpu",
        "holds blocks": e.get("gpu_retained_blocks", 0) > 0,
        f"resumable {expected}": e.get("gpu_resumable_tokens") == expected,
        "one entry for two salts, the larger": two.get("gpu_resumable_tokens") ==
        (ul["prompt_tokens"] + ul["completion_tokens"] - 1) // 64 * 64,
        "the other unlisted": scopes["unlisted"]["retained_gpu"] >= 1 and scopes["directory_truncated"] is True,
        "retained blocks counted": blocks["retained"] > 0 and scopes["gpu"]["retained_scopes"] >= 2,
        "cached blocks counted": blocks["other_cached"] + blocks["retained"] > 100,
    }
    good = all(checks.values())
    print(f"{'ok  ' if good else 'FAIL'} lines at rest: {[k for k, v in checks.items() if not v] or 'all'}; "
          f"entry {json.dumps({k: e.get(k) for k in ('state', 'gpu_retained_blocks', 'gpu_retained_tokens', 'gpu_resumable_tokens')})}; "
          f"blocks {blocks}; small turn {small['usage']['prompt_tokens']}+{small['usage']['completion_tokens']}")
    return good


ok.append(lines_at_rest())
print(f"{sum(ok)}/{len(ok)} passed with kinds and lines at rest")
sys.exit(0 if all(ok) else 1)
