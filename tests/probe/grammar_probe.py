"""Heavy grammars, and whether one caller's grammar holds up the server (the reference's patches 55, 61, 81, 92, 93).

    python3 grammar_probe.py https://127.0.0.1:8100 <ca.crt>

For each case: the request with the grammar is sent, and a plain short request is sent 1 s later, on its own
connection. Reported: the grammar request's status and time, and the plain request's time. A case passes when the
grammar request is answered (any HTTP status: 200, or a 4xx/5xx refusal) within CASE_LIMIT seconds, the plain request
is answered 200 within PLAIN_LIMIT, and a third request after both is answered 200: the server is still serving.
"""
import concurrent.futures as cf
import json
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
PLAIN_LIMIT = 20.0
CASE_LIMIT = 120.0


def post(body, timeout=600):
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
            r.read()
            return r.status, time.monotonic() - t
    except urllib.error.HTTPError as e:
        e.read()
        return e.code, time.monotonic() - t
    except Exception as e:  # noqa: BLE001
        return repr(e)[:60], time.monotonic() - t


def chat(n, **kw):
    return {"model": "inkling-2-mini", "kv_scope": f"grammar-{n}-{time.time()}", "max_tokens": 8,
            "reasoning_effort": "none", "messages": [{"role": "user", "content": "Say hi."}], **kw}


def nested(depth):
    s = {"type": "string"}
    for i in range(depth):
        s = {"type": "object", "properties": {f"k{i}": s, f"j{i}": s}, "required": [f"k{i}"]}
    return s


CASES = {
    "regex nested quantifiers": {"structured_outputs": {"regex": "(a+)+(b+)+(c+)+" * 40 + "$"}},
    "regex long alternation": {"structured_outputs": {"regex": "(" + "|".join(f"w{i}x{i * 7}" for i in range(20000)) + ")"}},
    "regex counted repetition": {"structured_outputs": {"regex": "(a{1,1000}){1,1000}"}},
    "json enum of 100k": {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "string", "enum": [f"value-{i}" for i in range(100000)]}}}},
    "json nested 24 deep, two keys each": {"response_format": {"type": "json_schema", "json_schema": {
        "name": "x", "schema": nested(24)}}},
    "json pattern nested quantifiers": {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "string", "pattern": "^((a+)+(b+)+){30}$"}}}},
    "json minLength huge": {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "string", "minLength": 50000, "maxLength": 100000}}}},
    "grammar deep recursion": {"structured_outputs": {"grammar": "root ::= " + " ".join(f"r{i}" for i in range(3000)) + "\n"
                                                      + "\n".join(f'r{i} ::= "a" | "b" r{i}' for i in range(3000))}},
    "200 tools, strict": {"tools": [{"type": "function", "function": {"name": f"tool_{i}", "strict": True, "parameters": nested(6)}}
                                    for i in range(200)], "tool_choice": "required"},
}


def streamed_refusal():
    """A streamed request whose grammar is refused is answered with the refusal's HTTP status, before any of the
    stream (D44): never a 200 followed by an error event."""
    body = chat("stream", stream=True, structured_outputs={"regex": "(unclosed["})
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=120) as r:
            return r.status, r.read()[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200]


def main():
    ok = []
    status, head = streamed_refusal()
    ok.append(status == 400)
    print(f"{'ok  ' if status == 400 else 'FAIL'} a streamed request with a bad regex: {status} {head[:120]!r}", flush=True)
    for n, (name, extra) in enumerate(CASES.items()):
        with cf.ThreadPoolExecutor(2) as ex:
            heavy = ex.submit(post, chat(n, **extra), CASE_LIMIT + 60)
            time.sleep(1.0)
            plain = ex.submit(post, chat(f"p{n}"), 600)
            (hs, ht), (ps, pt) = heavy.result(), plain.result()
        after, _ = post(chat(f"a{n}"), 120)
        good = isinstance(hs, int) and ht < CASE_LIMIT and ps == 200 and pt < PLAIN_LIMIT and after == 200
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {hs} in {ht:.1f} s; a plain request beside it {ps} in {pt:.1f} s; "
              f"one after {after}", flush=True)
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
