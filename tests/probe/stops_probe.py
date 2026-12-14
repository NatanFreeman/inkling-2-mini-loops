"""A caller's stops end a turn only in its visible answer (D52): a stop token id or stop string that turns up while the
model thinks, or inside a tool call, ends nothing; in the answer it ends the turn, finish `stop`, and is named.

    python3 stops_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
WORD = " the"
ASK = "Explain in four sentences what the linker does with the object files of the program."


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def chat(name, **extra):
    body = {"model": "inkling-2-mini", "kv_scope": f"stops-{name}-{time.time()}", "max_tokens": 1500, "temperature": 0,
            "reasoning_effort": "high", "messages": [{"role": "user", "content": ASK}], **extra}
    status, answer = post("/v1/chat/completions", body)
    if status != 200:
        return status, None, None, None, None
    c = answer["choices"][0]
    m = c["message"]
    return status, c["finish_reason"], c.get("stop_reason"), m.get("reasoning") or m.get("reasoning_content") or "", m.get("content") or ""


def main():
    _, tok = post("/tokenize", {"model": "inkling-2-mini", "prompt": WORD, "add_special_tokens": False})
    ids = tok["tokens"]
    assert len(ids) == 1, ids
    stop_id = ids[0]
    ok = []
    status, finish, reason, thinking, content = chat("plain")
    good = status == 200 and finish == "stop" and WORD in thinking and WORD in content
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} no stops: {status} finish {finish}; the word is in the thinking "
          f"({len(thinking)} chars) and in the answer ({len(content)} chars)")
    for name, extra, want in (("stop_token_ids", {"stop_token_ids": [stop_id]}, stop_id), ("stop string", {"stop": [WORD]}, WORD)):
        status, finish, reason, thinking, content = chat(name.split()[0], **extra)
        good = (status == 200 and finish == "stop" and reason == want and WORD in (thinking or "")
                and len(content or "") > 0 and WORD not in content)
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {status} finish {finish} stop_reason {reason!r}; thinking "
              f"{len(thinking or '')} chars {'with' if WORD in (thinking or '') else 'without'} the word; answer "
              f"{len(content or '')} chars, cut before the word: {WORD not in (content or '')}")
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
