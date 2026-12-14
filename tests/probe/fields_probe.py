"""Refused fields over the wire (D22): each a 400 naming the field, never its value; a request without them served."""
import json
import ssl
import sys
import urllib.error
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
n = iter(range(1000))


def post(path, extra):
    body = {"model": "inkling-2-mini", "kv_scope": f"fields-{next(n)}", "max_tokens": 4, **extra}
    if path == "/v1/chat/completions" and "messages" not in body:
        body["messages"] = [{"role": "user", "content": "hi"}]
    if path == "/v1/responses":
        body.pop("max_tokens")
        body["input"] = "hi"
        body["max_output_tokens"] = 16
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=300) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


SECRET = "VALUE-THE-CALLER-WROTE"
cases = [
    ("/v1/chat/completions", {"chat_template": SECRET}, "chat_template"),
    ("/v1/chat/completions", {"chat_template_kwargs": {"enable_thinking": SECRET}}, "chat_template_kwargs"),
    ("/v1/chat/completions", {"continue_final_message": True, "add_generation_prompt": False,
                              "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": SECRET}]},
     "continue_final_message"),
    ("/v1/chat/completions", {"prompt_logprobs": 1}, "prompt_logprobs"),
    ("/v1/chat/completions", {"priority": 5}, "priority"),
    ("/v1/chat/completions", {"kv_transfer_params": {"x": SECRET}}, "kv_transfer_params"),
    ("/v1/responses", {"previous_response_id": SECRET}, "previous_response_id"),
    ("/v1/responses", {"background": True}, "background"),
]
ok = []
for path, extra, field in cases:
    s, body = post(path, extra)
    good = s == 400 and (field in body or field.replace("_", " ").capitalize() in body) and SECRET not in body
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} {path} {field} -> {s} {body[:110]}")
s, body = post("/v1/chat/completions", {"chat_template_kwargs": {"reasoning_effort": "low"}})
ok.append(s == 200)
print(f"{'ok  ' if s == 200 else 'FAIL'} reasoning_effort through chat_template_kwargs -> {s}")
print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
