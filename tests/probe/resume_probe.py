"""An answer that was cut goes on (D53), as EDK's load balancer asks: a streamed answer is read whole; then, as if its
server had stopped after some of its frames, the same request is sent with `edk_resume` (the build, the prompt's hash,
the ids so far frame by frame, the hash of what the frames said, the answer's id and creation time). The server must go
on under the same id with no role frame, no token repeated or lost, and a usage that counts the whole answer; and it
must refuse (422 `resume_mismatch`) an answer it cannot show to be the one the client has.

    python3 resume_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import hashlib
import json
import ssl
import struct
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
PREFIX = '"choices":[{"index":0,"delta":'
DECODER = json.JSONDecoder()
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]


def get(path):
    with urllib.request.urlopen(BASE + path, context=CTX, timeout=60) as r:
        return json.loads(r.read())


def stream(body):
    """(status, frames) of a streamed request: each frame as (its text, its parsed JSON)."""
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
            frames = []
            for line in r:
                line = line.decode().rstrip("\n")
                if line.startswith("data: ") and line != "data: [DONE]":
                    frames.append((line[6:], json.loads(line[6:])))
            return r.status, frames
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def delta_text(text):
    start = text.index(PREFIX) + len(PREFIX)
    _, end = DECODER.raw_decode(text, start)
    return text[start:end]


def body_of(name, content, **extra):
    return {"model": "inkling-2-mini", "kv_scope": f"resume-{name}-{time.time()}", "cache_salt": f"resume-{name}",
            "max_tokens": 700, "temperature": 0, "stream": True, "return_token_ids": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": content}], **extra}


def member(release, frames, keep):
    """`edk_resume` for an answer whose client has its first `keep` choice frames."""
    kept = [f for f in frames if f[1].get("choices")][:keep]
    first = kept[0][1]
    prompt = first["prompt_token_ids"]
    sent = hashlib.sha256()
    ids, steps = [], []
    for text, frame in kept:
        sent.update(delta_text(text).encode() + b"\n")
        got = frame["choices"][0].get("token_ids") or []
        ids += got
        steps.append(len(got))
    return {"release": release, "prompt_sha256": hashlib.sha256(struct.pack(f"<{len(prompt)}I", *prompt)).hexdigest(),
            "token_ids": ids, "steps": steps, "sent_sha256": sent.hexdigest(), "id": first["id"], "created": first["created"]}


def parts(frames):
    """What an answer's frames say, joined: its ids, reasoning, content, tool calls (name and arguments by index)."""
    ids, reasoning, content, calls, finish, usage = [], "", "", {}, None, None
    for _, frame in frames:
        usage = frame.get("usage") or usage
        for choice in frame.get("choices") or []:
            ids += choice.get("token_ids") or []
            delta = choice.get("delta") or {}
            reasoning += delta.get("reasoning") or delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(call["index"], {"id": None, "name": "", "arguments": ""})
                slot["id"] = call.get("id") or slot["id"]
                fn = call.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    return ids, reasoning, content, calls, finish, usage


def main():
    release = get("/load?schema_version=7")["server"]["bundle"]
    ok = []
    cases = (("answer", "Explain in three sentences what a linker does.", {}),
             ("tool call", "Read the file src/main.c with the tool, then say what you will look for in it.", {"tools": TOOLS}))
    for name, content, extra in cases:
        body = body_of(name.split()[0], content, **extra)
        status, whole = stream(body)
        if status != 200:
            print(f"FAIL {name}: the first try {status} {str(whole)[:200]}")
            ok.append(False)
            continue
        w_ids, w_reasoning, w_content, w_calls, w_finish, w_usage = parts(whole)
        choice_frames = [f for f in whole if f[1].get("choices")]
        n = len(choice_frames)
        print(f"     {name}: the whole answer {len(w_ids)} tokens in {n} frames, finish {w_finish}, "
              f"{len(w_reasoning)} chars of reasoning, {len(w_content)} of answer, {len(w_calls)} tool calls")
        for cut_name, keep in (("after the role frame", 1), ("early", max(2, n // 8)), ("midway", n // 2), ("late", n - 3)):
            edk = member(release, whole, keep)
            status, rest = stream({**body, "edk_resume": edk})
            if status != 200:
                print(f"FAIL {name}, cut {cut_name}: {status} {str(rest)[:300]}")
                ok.append(False)
                continue
            joined = choice_frames[:keep] + rest
            ids, reasoning, content, calls, finish, usage = parts(joined)
            r_first = rest[0][1]
            same_id = all(f[1]["id"] == edk["id"] and f[1]["created"] == edk["created"] for f in rest)
            no_role = not any((c.get("delta") or {}).get("role") for _, f in rest for c in f.get("choices") or [])
            new_ids = ids[len(edk["token_ids"]):]
            agree = next((k for k, (a, b) in enumerate(zip(new_ids, w_ids[len(edk["token_ids"]):])) if a != b),
                         min(len(new_ids), len(w_ids) - len(edk["token_ids"])))
            exact = ids == w_ids
            counted = usage is not None and usage["completion_tokens"] == len(ids)
            calls_ok = all(c["id"] and c["name"] and json.loads(c["arguments"]) is not None for c in calls.values())
            same_calls = [c["id"] for c in calls.values()][:len(w_calls)] == [c["id"] for c in w_calls.values()][:len(calls)]
            good = (same_id and no_role and counted and finish in ("stop", "tool_calls", "length") and calls_ok and same_calls
                    and "prompt_token_ids" not in r_first and len(new_ids) > 0)
            ok.append(good)
            print(f"{'ok  ' if good else 'FAIL'} {name}, cut {cut_name} ({len(edk['token_ids'])} tokens kept): went on "
                  f"{len(new_ids)} tokens, finish {finish}; the same answer as uncut: {exact} (first {agree} new tokens agree); "
                  f"same id and created {same_id}, no role frame {no_role}, usage counts the whole answer {counted} "
                  f"({usage and usage['completion_tokens']}), tool calls whole and ids as the first try's {calls_ok and same_calls}")
        # Refusals: each a 422 of type resume_mismatch, and the server answers the next request.
        base = member(release, whole, n // 2)
        wrong_hash = {**base, "sent_sha256": "0" * 64}
        wrong_build = {**base, "release": "another-build"}
        moved = {**base, "token_ids": base["token_ids"][:-1] + [base["token_ids"][-1] ^ 1]}
        other_prompt = {**body, "messages": [{"role": "user", "content": content + " Briefly."}]}
        for what, req in (("another frame hash", {**body, "edk_resume": wrong_hash}), ("another build", {**body, "edk_resume": wrong_build}),
                          ("one id changed", {**body, "edk_resume": moved}), ("another prompt", {**other_prompt, "edk_resume": base}),
                          ("not a stream", {**body, "stream": False, "stream_options": None, "edk_resume": base})):
            status, answer = stream(req)
            err = answer.get("error", {}) if isinstance(answer, dict) else {}
            good = status == 422 and err.get("type") == "resume_mismatch"
            ok.append(good)
            print(f"{'ok  ' if good else 'FAIL'} {name}, refused for {what}: {status} {err.get('type')}")
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
