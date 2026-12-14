"""Requests that fail, each carrying a marker where a caller's text would be, and whether the marker comes back in the
answer or reaches the server's log (D23, D34, and the reference's patches 22, 49, 54, 64, 78, 90).

    python3 leak_probe.py https://127.0.0.1:8100 <ca.crt> [container]      (on the HP: it reads `docker logs`)

Each case's marker is its own, so a line in the log names the case it came from. A case passes when neither its
answer nor any log line written since the probe began holds its marker.
"""
import base64
import json
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CONTAINER = sys.argv[3] if len(sys.argv) > 3 else "inkling"
CTX = ssl.create_default_context(cafile=CA)
TAG = f"qz{int(time.time()) % 100000}"


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=300) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except Exception as e:  # noqa: BLE001
        return None, repr(e)


def chat(m, **kw):
    return {"model": "inkling-2-mini", "kv_scope": f"leak-{m}", "max_tokens": 16, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Say hi."}], **kw}


def png_truncated():
    raw = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
    return base64.b64encode(raw[:40]).decode()


CASES = {
    "regex-invalid": lambda m: ("/v1/chat/completions", chat(m, structured_outputs={"regex": f"({m}["})),
    "json-schema-bad-pattern": lambda m: ("/v1/chat/completions", chat(m, response_format={
        "type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "string", "pattern": f"({m}["}}})),
    "json-schema-unknown-type": lambda m: ("/v1/chat/completions", chat(m, response_format={
        "type": "json_schema", "json_schema": {"name": "x", "schema": {"type": m}}})),
    "grammar-invalid": lambda m: ("/v1/chat/completions", chat(m, structured_outputs={"grammar": f"root ::= {m} ::="})),
    "choice-weird": lambda m: ("/v1/chat/completions", chat(m, structured_outputs={"choice": [m, {"x": m}]})),
    "tool-schema-invalid": lambda m: ("/v1/chat/completions", chat(m, tools=[{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object", "properties": {"a": {"type": m}}}}}], tool_choice="required")),
    "tool-name-not-a-name": lambda m: ("/v1/chat/completions", chat(m, tools=[{"type": "function", "function": {
        "name": f"{m} \n<|", "parameters": {"type": "object"}}}])),
    "history-tool-args-not-json": lambda m: ("/v1/chat/completions", chat(m, messages=[
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "f", "arguments": f"{{{m}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}])),
    "role-unknown": lambda m: ("/v1/chat/completions", chat(m, messages=[{"role": m, "content": "hi"}])),
    "image-not-base64": lambda m: ("/v1/chat/completions", chat(m, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{m}!!!"}}]}])),
    "image-truncated": lambda m: ("/v1/chat/completions", chat(m, messages=[{"role": "user", "content": [
        {"type": "text", "text": m},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_truncated()}"}}]}])),
    "image-mime-unknown": lambda m: ("/v1/chat/completions", chat(m, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/{m};base64,AAAA"}}]}])),
    "content-part-type-unknown": lambda m: ("/v1/chat/completions", chat(m, messages=[{"role": "user", "content": [
        {"type": m, "text": "x"}]}])),
    "responses-item-type-unknown": lambda m: ("/v1/responses", {"model": "inkling-2-mini", "kv_scope": f"leak-{m}",
                                                               "max_output_tokens": 16, "input": [{"type": m}]}),
    "responses-include-unknown": lambda m: ("/v1/responses", {"model": "inkling-2-mini", "kv_scope": f"leak-{m}",
                                                             "max_output_tokens": 16, "input": "hi", "include": [m]}),
    "messages-block-type-unknown": lambda m: ("/v1/messages", {"model": "inkling-2-mini", "kv_scope": f"leak-{m}",
                                                              "max_tokens": 16, "messages": [{"role": "user",
                                                              "content": [{"type": m, "text": "x"}]}]}),
    "messages-tool-input-schema-bad": lambda m: ("/v1/messages", {"model": "inkling-2-mini", "kv_scope": f"leak-{m}",
                                                                 "max_tokens": 16, "tool_choice": {"type": "any"},
                                                                 "tools": [{"name": "f", "input_schema": {
                                                                     "type": "object", "properties": {
                                                                         "a": {"type": "string", "pattern": f"({m}["}}}}],
                                                                 "messages": [{"role": "user", "content": "go"}]}),
    "completions-prompt-token-out-of-vocab": lambda m: ("/v1/completions", {"model": "inkling-2-mini",
                                                                           "kv_scope": f"leak-{m}", "max_tokens": 4,
                                                                           "prompt": [1, 2, 999999999]}),
    "tokenize-messages-bad": lambda m: ("/tokenize", {"model": "inkling-2-mini", "messages": [{"role": m}]}),
    "model-name": lambda m: ("/v1/chat/completions", {**chat(m), "model": m}),
    "header-request-id": None,
}


def main():
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 1))
    rows = []
    for name, make in CASES.items():
        marker = f"{TAG}{name.replace('-', '')[:18]}"
        if make is None:
            req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(chat(marker)).encode(),
                                         {"Content-Type": "application/json", "X-Request-Id": marker})
            try:
                with urllib.request.urlopen(req, context=CTX, timeout=300) as r:
                    status, body = r.status, r.read().decode(errors="replace")
            except urllib.error.HTTPError as e:
                status, body = e.code, e.read().decode(errors="replace")
        else:
            path, payload = make(marker)
            status, body = post(path, payload)
        rows.append((name, marker, status, marker in body))
    time.sleep(2)
    logs = subprocess.run(["docker", "logs", "--since", since, CONTAINER], capture_output=True, text=True)
    text = logs.stdout + logs.stderr
    failed = 0
    for name, marker, status, in_answer in rows:
        lines = [line for line in text.splitlines() if marker in line]
        good = not in_answer and not lines
        failed += not good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {status}; in the answer {in_answer}; log lines {len(lines)}"
              + (f": {lines[0][:150]!r}" if lines else ""))
    print(f"{len(rows) - failed}/{len(rows)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
