"""An agent's turn round-trips from the cache (the reference's "every API round-trips an agent's turn exactly"):
turn 1 is answered (reasoning, text, a tool call); turn 2 sends turn 1 back as the API returned it and a new
message; its cached tokens must be exactly what turn 1 computed (its prompt and output but the last sampled token)
down to the hybrid's 64-token alignment: the renderer writes back exactly the tokens the model generated, and
kv_scope retention (patch 17) keeps every sliding-window group's window at that position. Run on an idle server
(under memory pressure a retained turn may be evicted, and the hit is then shorter by design).

    python3 turns_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
BLOCK = 64
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
SYSTEM = "You are a coding agent. " + " ".join(f"Rule {i}: be exact about item {i}." for i in range(300))


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=CTX, timeout=600) as r:
        return json.loads(r.read())


ok = []
salt = f"turns-{time.time()}"

# Chat Completions, with a tool call and its result.
scope = f"chat-{time.time()}"
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Open main.py with the tool."}]
r1 = post("/v1/chat/completions", {"model": "inkling-2-mini", "kv_scope": scope, "cache_salt": salt, "messages": msgs,
                                   "tools": TOOLS, "max_tokens": 600, "temperature": 0})
m = r1["choices"][0]["message"]
p1, o1 = r1["usage"]["prompt_tokens"], r1["usage"]["completion_tokens"]
back = {"role": "assistant", "content": m.get("content"), "tool_calls": m.get("tool_calls"),
        "reasoning_content": m.get("reasoning") or m.get("reasoning_content")}
msgs2 = msgs + [back]
if m.get("tool_calls"):
    msgs2.append({"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "print('hello')"})
else:
    msgs2.append({"role": "user", "content": "Go on."})
r2 = post("/v1/chat/completions", {"model": "inkling-2-mini", "kv_scope": scope, "cache_salt": salt, "messages": msgs2,
                                   "tools": TOOLS, "max_tokens": 64, "temperature": 0})
cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
floor = (p1 + o1 - 1) // BLOCK * BLOCK
good = cached == floor
ok.append(good)
print(f"{'ok  ' if good else 'FAIL'} chat: turn 1 {p1}+{o1} tokens ({'tool call' if m.get('tool_calls') else 'text'}); "
      f"turn 2 {r2['usage']['prompt_tokens']} tokens, {cached} cached ({floor} expected)")

# Responses, with reasoning carried back through its output items.
scope = f"resp-{time.time()}"
inp = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Name three prime numbers."}]
r1 = post("/v1/responses", {"model": "inkling-2-mini", "kv_scope": scope, "cache_salt": salt, "input": inp,
                            "max_output_tokens": 400, "temperature": 0})
p1, o1 = r1["usage"]["input_tokens"], r1["usage"]["output_tokens"]
inp2 = inp + r1["output"] + [{"role": "user", "content": "And three more."}]
r2 = post("/v1/responses", {"model": "inkling-2-mini", "kv_scope": scope, "cache_salt": salt, "input": inp2,
                            "max_output_tokens": 32, "temperature": 0})
cached = r2["usage"]["input_tokens_details"]["cached_tokens"]
floor = (p1 + o1 - 1) // BLOCK * BLOCK
good = cached == floor
ok.append(good)
print(f"{'ok  ' if good else 'FAIL'} responses: turn 1 {p1}+{o1}; turn 2 {r2['usage']['input_tokens']}, {cached} cached "
      f"({floor} expected)")

# Messages, thinking on, the thinking block sent back.
scope = f"msg-{time.time()}"
mm = [{"role": "user", "content": "Name a color."}]
body = {"model": "inkling-2-mini", "kv_scope": scope, "cache_salt": salt, "system": SYSTEM, "max_tokens": 1400,
        "thinking": {"type": "enabled", "budget_tokens": 1024}, "messages": mm}
r1 = post("/v1/messages", body)
# Messages splits a prompt into input_tokens (neither read nor written), cache_creation_input_tokens (written to the
# cache) and cache_read_input_tokens (read): the whole prompt is their sum.
u1 = r1["usage"]
p1 = u1["input_tokens"] + (u1.get("cache_creation_input_tokens") or 0) + (u1.get("cache_read_input_tokens") or 0)
o1 = u1["output_tokens"]
mm2 = mm + [{"role": "assistant", "content": r1["content"]}, {"role": "user", "content": "Another."}]
r2 = post("/v1/messages", {**body, "messages": mm2, "max_tokens": 1100})
u2 = r2["usage"]
cached = u2.get("cache_read_input_tokens") or 0
p2 = u2["input_tokens"] + (u2.get("cache_creation_input_tokens") or 0) + cached
counted = post("/v1/messages/count_tokens", {"model": "inkling-2-mini", "system": SYSTEM, "messages": mm2,
                                             "thinking": body["thinking"]})["input_tokens"]
floor = (p1 + o1 - 1) // BLOCK * BLOCK
good = cached == floor and p2 == counted
ok.append(good)
print(f"{'ok  ' if good else 'FAIL'} messages: turn 1 {p1}+{o1}; turn 2 {p2} tokens ({counted} counted), {cached} read "
      f"from cache ({floor} expected)")
print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
