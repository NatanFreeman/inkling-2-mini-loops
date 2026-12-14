"""A live probe of the server's API over TLS (standard library only): what an agent client meets.

    python3 api_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import base64
import io
import json
import ssl
import sys
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
MODEL = "inkling-2-mini"
results = []


SCOPE = iter(range(1 << 30))


def post(path, body, stream=False, timeout=600):
    body = {**body, "kv_scope": f"api-probe-{next(SCOPE)}"}
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, (raw if stream else json.loads(raw))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


def png_b64(w=120, h=80):
    # A minimal PNG: a red left half and a blue right half, made without PIL.
    import struct
    import zlib
    rows = b"".join(b"\x00" + b"".join((b"\xff\x00\x00" if x < w // 2 else b"\x00\x00\xff") for x in range(w))
                    for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]

s, r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "What is 17*23? Reply with the number only."}],
                                     "max_tokens": 600, "temperature": 0, "reasoning_effort": "low"})
msg = r["choices"][0]["message"] if s == 200 else {}
check("chat: an answer and its reasoning, apart", s == 200 and "391" in (msg.get("content") or "")
      and bool(msg.get("reasoning") or msg.get("reasoning_content")),
      f"status {s}, content {str(msg.get('content'))[:60]!r}, reasoning {len(str(msg.get('reasoning') or msg.get('reasoning_content') or ''))} chars")
check("chat: usage counts", s == 200 and r["usage"]["prompt_tokens"] > 0 and r["usage"]["completion_tokens"] > 0)

s, r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
                                     "tools": TOOLS, "max_tokens": 800, "temperature": 0})
calls = r["choices"][0]["message"].get("tool_calls") if s == 200 else None
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
check("tools: a call parsed with its arguments", bool(calls) and calls[0]["function"]["name"] == "get_weather"
      and args.get("city", "").lower().startswith("paris"), f"status {s}, calls {calls}")
check("tools: finish_reason tool_calls", s == 200 and r["choices"][0]["finish_reason"] == "tool_calls",
      r["choices"][0]["finish_reason"] if s == 200 else str(r)[:100])

if calls:
    follow = [{"role": "user", "content": "What's the weather in Paris? Use the tool."},
              {"role": "assistant", "content": None, "tool_calls": calls,
               "reasoning_content": r["choices"][0]["message"].get("reasoning") or ""},
              {"role": "tool", "tool_call_id": calls[0]["id"], "content": "18C, light rain"}]
    s2, r2 = post("/v1/chat/completions", {"model": MODEL, "messages": follow, "tools": TOOLS, "max_tokens": 800,
                                           "temperature": 0})
    c2 = r2["choices"][0]["message"].get("content") if s2 == 200 else ""
    check("tools: the result read back into an answer", s2 == 200 and "18" in (c2 or ""), repr((c2 or "")[:80]))

bad = []
for n in range(4, 21, 2):
    s, r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "Weather in Oslo? Use the tool."}],
                                         "tools": TOOLS, "max_tokens": n, "temperature": 0, "reasoning_effort": "none"})
    if s != 200:
        bad.append((n, s))
        continue
    ch = r["choices"][0]
    for c in ch["message"].get("tool_calls") or []:
        try:
            if not isinstance(json.loads(c["function"]["arguments"]), dict):
                bad.append((n, "args not an object"))
        except ValueError:
            bad.append((n, "broken args"))
check("tools: a call cut by max_tokens is never a broken call (4-20 tokens)", not bad, str(bad))

s, raw = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "Count from 1 to 5."}],
                                       "max_tokens": 400, "temperature": 0, "stream": True,
                                       "stream_options": {"include_usage": True}}, stream=True)
events = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
text = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
check("stream: deltas, [DONE] and usage", s == 200 and raw.rstrip().endswith("data: [DONE]") and "5" in text
      and any(e.get("usage") for e in events), f"{len(events)} events, text {text[:40]!r}")

s, r = post("/v1/chat/completions", {"model": MODEL, "max_tokens": 600, "temperature": 0, "messages": [
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}},
                                 {"type": "text", "text": "What two colours does this image show? Answer in two words."}]}]})
c = (r["choices"][0]["message"].get("content") or "").lower() if s == 200 else ""
check("image: read from a data URL", s == 200 and "red" in c and "blue" in c, repr(c[:80]))

s, r = post("/v1/chat/completions", {"model": MODEL, "max_tokens": 50, "messages": [
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://10.255.255.1/x.png"}},
                                 {"type": "text", "text": "hi"}]}]}, timeout=60)
check("image: a URL is refused, not fetched", s == 400, f"status {s} {str(r)[:120]}")

s, r = post("/v1/responses", {"model": MODEL, "input": "Name one prime number above 100. Number only.",
                              "max_output_tokens": 600, "reasoning": {"effort": "low"}})
out = [o for o in r.get("output", [])] if s == 200 else []
txt = " ".join(c.get("text", "") for o in out if o.get("type") == "message" for c in o.get("content", []))
check("responses: an answer", s == 200 and any(ch.isdigit() for ch in txt), f"status {s} {txt[:60]!r}")

s, r = post("/v1/messages", {"model": MODEL, "max_tokens": 600, "messages": [{"role": "user", "content": "Say hello."}]})
check("messages: an answer", s == 200 and r.get("content") and r["content"][-1].get("type") == "text",
      f"status {s} {str(r)[:120]}")

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
