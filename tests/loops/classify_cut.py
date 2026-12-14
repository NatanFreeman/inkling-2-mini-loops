"""Sample a saved cut body once on the live server (seed 5000, 3,000 tokens) and say whether it falls into a
degenerate repetition (4-gram repeat share > 0.5 over the reply). Usage: python3 classify_cut.py <cut json>..."""
import json, ssl, sys, urllib.request
ctx = ssl.create_default_context(cafile=__import__("os").path.expanduser(__import__("os").environ.get("INKLING_TLS_CA", "~/inkling/tls/tls.crt")))
def rep4(t):
    w = t.split(); g = [tuple(w[j:j + 4]) for j in range(len(w) - 3)]; S = set(); r = 0
    for x in g: r += x in S; S.add(x)
    return r / max(1, len(g))
for f in sys.argv[1:]:
    b = json.load(open(f)); b.pop("store", None); b.pop("stream_options", None)
    b.update(stream=False, max_completion_tokens=3000, seed=5000, kv_scope=b.get("kv_scope", "c") + "-cls")
    r = urllib.request.Request("https://127.0.0.1:8100/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(r, context=ctx, timeout=1200))["choices"][0]
    t = (c["message"].get("reasoning") or "") + (c["message"].get("content") or "")
    print(f.split("/")[-1][:45], c["finish_reason"], "rep4 %.2f" % rep4(t), repr(t[-80:]), flush=True)
