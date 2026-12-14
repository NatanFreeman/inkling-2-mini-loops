"""After the collection run: the loop-prompt set and a loop-free context set, as token ids from the live server.

    python3 build_sets.py      (server on https://127.0.0.1:8100; reads tally.json and cut/*.json)

prompts-multi.json  every distinct loop prompt in tally.json (plus the two rebuilt scriggo prompts already there)
clean.json          one cut body per task that is NOT a loop and whose conversation text is itself loop-free (4-gram
                    repeat share < 0.2 over its last 20,000 characters), at most 8: real agent contexts for the cost
"""
import glob, hashlib, json, ssl, urllib.request
CTX = ssl.create_default_context(cafile=__import__("os").path.expanduser(__import__("os").environ.get("INKLING_TLS_CA", "~/inkling/tls/tls.crt")))

def rep4(t):
    w = t.split(); g = [tuple(w[j:j + 4]) for j in range(len(w) - 3)]; s = set(); r = 0
    for x in g: r += x in s; s.add(x)
    return r / max(1, len(g))

def ids(body, tag):
    b = dict(body); b.pop("store", None); b.pop("stream_options", None)
    b.update(stream=False, max_completion_tokens=1, return_token_ids=True, kv_scope="sets-" + tag)
    r = urllib.request.Request("https://127.0.0.1:8100/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, context=CTX, timeout=900))["prompt_token_ids"]

def task_of(body):
    u = [m for m in body["messages"] if m["role"] == "user"][0]["content"]
    u = u if isinstance(u, str) else u[0]["text"]
    i = u.find("## Goal")
    return (u[i + 8:i + 70] if i >= 0 else u[:60]).strip()

def text_of(body):
    out = []
    for m in body["messages"]:
        c = m.get("content")
        if isinstance(c, str): out.append(c)
        elif isinstance(c, list): out += [p.get("text", "") for p in c if isinstance(p, dict)]
        if m.get("reasoning"): out.append(m["reasoning"])
    return "\n".join(out)

tally = json.load(open("tally.json"))
loop_files = {p.split(" ")[0] for v in tally.values() for p in v["prompts"] if p.startswith("cut/")}
multi = json.load(open("prompts-multi.json"))
seen = {hashlib.sha256(json.dumps(v["prompt_ids"]).encode()).hexdigest() for v in multi.values()}
for task, v in tally.items():
    for n, p in enumerate(x for x in v["prompts"] if x.startswith("cut/")):
        f = p.split(" ")[0]
        pid = ids(json.load(open(f)), f"{task[:20]}-{n}")
        h = hashlib.sha256(json.dumps(pid).encode()).hexdigest()
        if h in seen: continue
        seen.add(h); multi[f"{task[:24]}-{n}"] = {"prompt_ids": pid, "source": f}
        print("loop prompt", task, len(pid), flush=True)
json.dump(multi, open("prompts-multi.json", "w"))

clean, tasks = {}, set()
for f in sorted(glob.glob("cut/*.json")):
    if f in loop_files: continue
    b = json.load(open(f)); t = task_of(b)
    if t in tasks or any(t[:15] in k for k in tally): continue
    if rep4(text_of(b)[-20000:]) >= 0.2: continue
    tasks.add(t); clean[t[:40]] = {"prompt_ids": ids(b, "clean"), "source": f}
    print("clean", t[:40], len(clean[t[:40]]["prompt_ids"]), flush=True)
    if len(clean) >= 8: break
json.dump(clean, open("clean.json", "w"))
print(len(multi), "loop prompts;", len(clean), "clean contexts")
