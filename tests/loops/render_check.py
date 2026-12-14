import json, glob, sys
sys.path.insert(0, "/w")
from mine_build import render
P = json.load(open("/data/prompts-multi.json"))
T = json.load(open("/data/tally.json"))
ok = bad = 0
for k, v in P.items():
    src = v.get("source") or v.get("cut") or ""
    f = glob.glob("/data/cut/" + src.split("/")[-1]) if src else []
    if not f: continue
    b = json.load(open(f[0])); b = b.get("body", b)
    for x in ("stream", "stream_options", "store"): b.pop(x, None)
    ids = render(b)
    same = ids == v["prompt_ids"]; ok += same; bad += not same
    print(k, len(ids), len(v["prompt_ids"]), "SAME" if same else "DIFF", flush=True)
print("same", ok, "diff", bad)
