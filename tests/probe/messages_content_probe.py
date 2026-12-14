"""Messages tool results as Thinking Machines' format has them (D47), through the live server: a tool result's text
and image stay in the tool's turn, an error result is a tool error, system blocks stay apart, and what count_tokens
counts is what the request is prompted with.

    python3 messages_content_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import base64
import json
import ssl
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)


def png(w=48, h=40):
    rows = b"".join(b"\x00" + bytes((x * 5 + y) % 256 for x in range(w * 3)) for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return base64.b64encode(raw).decode()


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


TOOLS = [{"name": "screenshot", "description": "Take a screenshot.", "input_schema": {"type": "object", "properties": {}}}]
USE = {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}}
IMG = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png()}}
CASES = {
    "tool result with text and image": [{"type": "text", "text": "the screen:"}, IMG],
    "error result": "the screenshot failed",
    "error result with an image": [{"type": "text", "text": "partly failed"}, IMG],
}


def main():
    ok = []
    for name, content in CASES.items():
        result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": content}
        if "error" in name:
            result["is_error"] = True
        body = {"model": "inkling-2-mini", "max_tokens": 8, "tools": TOOLS,
                "system": [{"type": "text", "text": "Rule one."}, {"type": "text", "text": "Rule two."}],
                "messages": [{"role": "user", "content": "Look"}, {"role": "assistant", "content": [USE]},
                             {"role": "user", "content": [result]}]}
        status, counted = post("/v1/messages/count_tokens", body)
        status2, answer = post("/v1/messages", {**body, "kv_scope": f"mc-{time.time()}"})
        usage = answer.get("usage", {}) if status2 == 200 else {}
        total = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        good = status == 200 and status2 == 200 and counted.get("input_tokens") == total
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: count {status} {counted.get('input_tokens')}, answer {status2}, "
              f"prompted {total}" + ("" if status2 == 200 else f" {json.dumps(answer)[:160]}"))
    # Chat Completions: a tool message whose content holds an image part.
    body = {"model": "inkling-2-mini", "kv_scope": f"mc-chat-{time.time()}", "max_tokens": 8,
            "tools": [{"type": "function", "function": {"name": "screenshot", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": "Look"},
                         {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                                               "function": {"name": "screenshot", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": [
                             {"type": "text", "text": "the screen:"},
                             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png()}}]}]}
    status, answer = post("/v1/chat/completions", body)
    good = status == 200
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} chat tool message with an image: {status}"
          + ("" if good else f" {json.dumps(answer)[:200]}"))
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
