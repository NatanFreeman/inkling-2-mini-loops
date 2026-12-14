"""Early-drift measures on sampled replies (2026-12-11): per edit and context, from probe.py cand with EVALS (sample ids
saved). Per sample: loop (the owner's rule: a 3-8-token unit 6 times in a row), near-loop (the same unit 3 times in a
row), rep4 (share of 4-grams already seen in the reply) and ' — the ' per 600 tokens (the valibot slide's marker).
Usage (in the vLLM image, for the tokenizer): python3 drift_stats.py /data/edit/drift.jsonl"""
import json, sys
from collections import defaultdict
from transformers import AutoTokenizer

def run_of(t, copies):
    for L in range(3, 9):
        for j in range(0, len(t) - copies * L + 1):
            if all(t[j:j + L] == t[j + k * L:j + (k + 1) * L] for k in range(1, copies)):
                return True
    return False

def rep4(t):
    g = [tuple(t[j:j + 4]) for j in range(len(t) - 3)]
    seen, n = set(), 0
    for x in g:
        n += x in seen; seen.add(x)
    return n / max(1, len(g))

tok = AutoTokenizer.from_pretrained("/model")
acc = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "ids" not in r: continue
    for t in r["ids"]:
        s = tok.decode(t)
        a = acc[r["cand"]]
        a["loop"].append(run_of(t, 6)); a["near"].append(run_of(t, 3)); a["rep4"].append(rep4(t))
        a["the"].append(s.count(" — the ") * 600 / max(1, len(t)))
        acc[(r["cand"], r["ctx_key"])]["the"].append(a["the"][-1])
        acc[(r["cand"], r["ctx_key"])]["near"].append(a["near"][-1])
m = lambda x: sum(x) / max(1, len(x))
print("%-40s %6s %6s %6s %8s %5s" % ("edit", "loop", "near", "rep4", "the/600", "n"))
for k, a in acc.items():
    if isinstance(k, str):
        print("%-40s %5.1f%% %5.1f%% %6.3f %8.2f %5d" % (k, 100 * m(a["loop"]), 100 * m(a["near"]), m(a["rep4"]), m(a["the"]), len(a["loop"])))
print("\nper context: ' — the ' per 600 tokens / near-loop share")
keys = sorted({k[1] for k in acc if isinstance(k, tuple)}, key=lambda k: int(k.split("#")[1]))
eds = [k for k in acc if isinstance(k, str)]
for c in keys:
    print("%-6s" % c.split("#")[1], "  ".join("%6.2f/%3.0f%%" % (m(acc[(e, c)]["the"]), 100 * m(acc[(e, c)]["near"])) for e in eds))
