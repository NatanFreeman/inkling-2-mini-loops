"""An answer cut inside a tool call by its length ends `length` with no call and no error (D26, D60): a full response
and a stream, on Chat Completions, at every cut from the call's first token to its last but one. Before patch 42 each
of these was a 500 ("the model wrote a tool call that is not complete JSON"), which a client retries without end when
the cut is the window's.

    python3 cut_call_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a command.",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                          "required": ["command"]}}}]
WHOLE = None
BODY = {"model": "inkling-2-mini", "tools": TOOLS, "reasoning_effort": "none", "temperature": 0,
        "messages": [{"role": "user", "content": "Run `ls -la /tmp` with the bash tool. Call the tool at once, say nothing."}]}


def post(extra):
    body = {**BODY, "kv_scope": f"cut-{time.time()}", **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def main():
    status, text = post({"max_tokens": 400, "stream": True, "return_token_ids": True})
    frames = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
    count, first_call, finish = 0, None, None
    for f in frames:
        for c in f.get("choices", []):
            if (c.get("delta") or {}).get("tool_calls") and first_call is None:
                first_call = count
            count += len(c.get("token_ids") or [])
            finish = c.get("finish_reason") or finish
    whole = status == 200 and finish == "tool_calls" and first_call is not None
    print(f"{'ok  ' if whole else 'FAIL'} the whole answer: {status}, finish {finish}, {count} tokens, the call named by token {first_call}")
    if not whole:
        print("0/1 passed")
        sys.exit(1)
    global WHOLE
    _, text = post({"max_tokens": 400})
    WHOLE = json.loads(text)["choices"][0]["message"]["tool_calls"][0]["function"]
    cuts = list(range(max(1, first_call - 3), count))
    bad = []
    for cut in cuts:
        status, text = post({"max_tokens": cut})
        full = None
        if status == 200:
            choice = json.loads(text)["choices"][0]
            calls = choice["message"].get("tool_calls") or []
            # A call whose JSON was whole before the cut (only the end of its message is missing) is the whole call.
            whole_call = [c["function"] for c in calls] == [WHOLE]
            full = (choice["finish_reason"], bool(calls) and not whole_call)
        status2, text2 = post({"max_tokens": cut, "stream": True})
        frames = [json.loads(line[6:]) for line in text2.splitlines() if line.startswith("data: {")]
        errors = [f for f in frames if "error" in f]
        finishes = [c["finish_reason"] for f in frames for c in f.get("choices", []) if c.get("finish_reason")]
        if not (full == ("length", False) and status2 == 200 and not errors and finishes == ["length"]):
            bad.append((cut, status, full, status2, len(errors), finishes))
    good = not bad
    print(f"{'ok  ' if good else 'FAIL'} cut at each of {len(cuts)} lengths from token {cuts[0]} to {cuts[-1]}: a full response and a "
          f"stream each end `length` with no call (or the whole call, where its JSON was complete) and no error" + ("" if good else f"; not so at {bad[:4]}"))
    after, text = post({"max_tokens": 400})
    good2 = after == 200 and bool(json.loads(text)["choices"][0]["message"].get("tool_calls"))
    print(f"{'ok  ' if good2 else 'FAIL'} the whole call after them: {after}")
    ok = [whole, good, good2]
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
