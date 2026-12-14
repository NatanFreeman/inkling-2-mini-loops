"""Ablate parts of the served Inkling 2 Mini on a real loop prompt and measure what it does.

Metrics, teacher-forced in one prefill each (prefix caching off, so an edit reaches every position):
  loop  mean log-prob of the looping reply's tokens 12..199 (the repetition once entered; lower = edit breaks it)
  ok    mean log-prob of a non-looping reply to the same prompt (seed 1001: reasoning, then a tool call)
  ctx   mean log-prob of the prompt's last 4,000 tokens (ordinary agent context: tool output, code)
Edits are set by EDIT = {(layer, pass, "attn"|"mlp"): scale, ...} and applied in the forward hooks.
"""
import json, os, sys, time
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from vllm.models.inkling2.nvidia import model as M, moe as MOE

EDIT = {}
init = M.Inkling2DecoderLayer.__init__
def __init__(self, config, layer_id, *a, **k):
    init(self, config, layer_id, *a, **k)
    self._lid = layer_id; self.mlp._lid = layer_id
M.Inkling2DecoderLayer.__init__ = __init__
attention = M.Inkling2DecoderLayer.attention
def _attention(self, positions, inputs, tau, out=None, pass_idx=0):
    r = attention(self, positions, inputs, tau, out=out, pass_idx=pass_idx)
    s = EDIT.get((self._lid, pass_idx, "attn"))
    return r if s is None else r * s
M.Inkling2DecoderLayer.attention = _attention
moe_forward = MOE.Inkling2MoE.forward
def _moe(self, x, *a, pass_idx=0, **k):
    r = moe_forward(self, x, *a, pass_idx=pass_idx, **k)
    s = EDIT.get((self._lid, pass_idx, "mlp"))
    return r if s is None else r * s
MOE.Inkling2MoE.forward = _moe

# Head edits: HEAD = {(layer, pass): {head: scale}}, applied to the attention's gated per-head output before wo.
HEAD = {}
from vllm.models.inkling2.nvidia import attention as A
afwd = A.Inkling2Attention.forward
def _afwd(self, positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0):
    h = HEAD.get((getattr(self, "_lid", -1), pass_idx))
    if not h:
        return afwd(self, positions, x_q, x_k, x_v, tau, out, pass_idx)
    W = self.wo_ud.weight
    scale = torch.ones(self.num_heads, device=W.device, dtype=W.dtype)
    for k, v in h.items():
        scale[k] = v
    orig = W.data.clone()
    W.data.mul_(scale.repeat_interleave(self.head_dim)[None, :])
    try:
        return afwd(self, positions, x_q, x_k, x_v, tau, out, pass_idx)
    finally:
        W.data.copy_(orig)
A.Inkling2Attention.forward = _afwd
init2 = M.Inkling2DecoderLayer.__init__
ATTN = {}
def __init2__(self, config, layer_id, *a, **k):
    init2(self, config, layer_id, *a, **k)
    self.attn._lid = layer_id
    ATTN[layer_id] = self.attn
M.Inkling2DecoderLayer.__init__ = __init2__

from vllm import LLM, SamplingParams
seqs = json.load(open("/data/edit/seqs.json"))
P = seqs["prompt"]
llm = LLM(model="/model", max_model_len=100000, enforce_eager=True, enable_prefix_caching=True, max_num_seqs=8,
          max_num_batched_tokens=1024, long_prefill_token_threshold=640, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0})
SP = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)

def fresh():
    llm.reset_prefix_cache()

def score(cont, lo, hi, ctx=False):
    fresh()
    ids = P + cont
    o = llm.generate([{"prompt_token_ids": ids}], SP, use_tqdm=False)[0]
    lp = [next(iter(d.values())).logprob if d else None for d in o.prompt_logprobs]
    g = lp[len(P):]
    r = {"cont": sum(g[lo:hi]) / (hi - lo)}
    if ctx:
        c = lp[len(P) - 4000:len(P)]
        r["ctx"] = sum(c) / len(c)
    return r

def metrics():
    a = score(seqs["loop"], 12, 200, ctx=True)
    b = score(seqs["ok1"], 0, len(seqs["ok1"]))
    return {"loop": a["cont"], "ctx": a["ctx"], "ok": b["cont"]}

# Resume: rows already in the output file (a restart after a crash or a change of plan) are reused, not re-measured.
# Only full mode's rows (the ones with "rates") are reused; the log-prob baseline below is written once per file.
prior, had_base = {}, False
if os.path.exists(sys.argv[2]):
    for line in open(sys.argv[2]):
        row = json.loads(line)
        if "rates" in row: prior[row["edit"]] = row
        elif row.get("edit") == "base": had_base = True
out = open(sys.argv[2], "a")
mode = sys.argv[1]
t = time.time(); base = metrics(); print("base", base, "%.0fs" % (time.time() - t), flush=True)
if not had_base: out.write(json.dumps({"edit": "base", **base}) + "\n"); out.flush()
def is_loop(t):
    for L in range(3, 9):
        for j in range(0, len(t) - 6 * L):
            if all(t[j:j + L] == t[j + k * L:j + (k + 1) * L] for k in range(1, 6)):
                return True
    return False

def rep4(t):
    """Share of 4-grams that occurred earlier in the same continuation (0: none repeated)."""
    g = [tuple(t[j:j + 4]) for j in range(len(t) - 3)]
    seen, rep = set(), 0
    for x in g:
        rep += x in seen; seen.add(x)
    return rep / max(1, len(g))

def loop_rate(n=32, maxt=400, prompt=None, seed=7):
    """Sample n continuations of the prompt (temperature 1, the maker's) and count those that fall into a
    degenerate repetition within maxt tokens: some 3-to-8-token sequence repeated 6 times in a row."""
    sp = SamplingParams(n=n, max_tokens=maxt, temperature=1.0, seed=seed, detokenize=False)
    fresh()
    o = llm.generate([{"prompt_token_ids": prompt or P}], sp, use_tqdm=False)[0]
    ts = [list(c.token_ids) for c in o.outputs]
    return sum(map(is_loop, ts)) / n, sum(rep4(t) > 0.3 for t in ts) / n

if mode == "rate":
    plans = json.loads(sys.argv[3])
    for name, edit in plans:
        EDIT.clear()
        for i, p, kind, s_ in edit: EDIT[(i, p, kind)] = s_
        r = loop_rate(); m = metrics()
        sp = SamplingParams(n=4, max_tokens=150, temperature=1.0, seed=11)
        o = llm.generate([{"prompt_token_ids": P}], sp, use_tqdm=False)[0]
        for c in o.outputs: print("   sample: loop=%d rep4=%.2f" % (is_loop(list(c.token_ids)), rep4(list(c.token_ids))), repr(c.text[:160]), flush=True)
        EDIT.clear()
        print(name, "loop_rate", r, {k: round(v, 3) for k, v in m.items()}, flush=True)
        out.write(json.dumps({"edit": name, "rate": r, **m}) + "\n"); out.flush()
if mode == "transfer":
    prompts = json.load(open("/data/prompts.json"))
    plans = json.loads(sys.argv[3])
    for key, v in prompts.items():
        for name, edit in plans:
            EDIT.clear()
            for i, p, kind, s_ in edit: EDIT[(i, p, kind)] = s_
            r = loop_rate(n=16, maxt=600, prompt=v["prompt_ids"]); EDIT.clear()
            print(key, len(v["prompt_ids"]), name, "loop_rate", r, flush=True)
            out.write(json.dumps({"prompt": key, "edit": name, "rate": r}) + "\n"); out.flush()
def ctx_cost(prompt):
    fresh()
    o = llm.generate([{"prompt_token_ids": prompt}], SP, use_tqdm=False)[0]
    lp = [next(iter(d.values())).logprob if d else None for d in o.prompt_logprobs]
    c = lp[len(prompt) - 4000:]
    return sum(c) / len(c)

if mode == "full":
    # The study's sweep on the whole loop-prompt set (owner, 2026-12-04): (1) base loop rate per prompt (64 samples,
    # 600 tokens, same seeds everywhere); prompts under 30 % are dropped; (2) each layer's attention and MoE off on all
    # passes (the loop core's passes together, since a weight change acts on all of them), 48 conditions; (3) the four
    # 6-head groups of every attention layer that cut the mean loop rate by 10 points or more in (2), on all passes;
    # (4) the best single group and the best two groups together. Cost of every condition: the change in mean
    # log-probability of the last 4,000 tokens of each loop-free agent context in clean.json (negative = harm).
    prompts = json.load(open("/data/prompts-multi.json"))
    clean = json.load(open("/data/clean.json"))
    N, T = 64, 600
    # The layer screen (48 conditions) uses 32 samples of 400 tokens, about a quarter of the cost: every loop seen so
    # far set in within 20-200 tokens. Head groups, combinations and the base use the full 64 x 600.
    # Each prompt's rate is saved to partial.jsonl as soon as it is measured, so a crash (the GPU watchdog hung the
    # sweep three times, Xid 8) loses one prompt, not a whole condition. Seeds are per request, so a resumed prompt
    # gives the same rate it would have given.
    part_path = os.path.join(os.path.dirname(sys.argv[2]), "partial.jsonl")
    part = {}
    if os.path.exists(part_path):
        for line in open(part_path):
            row = json.loads(line); part[(row["edit"], row["prompt"], row["n"], row["t"])] = row["rate"]
    part_out = open(part_path, "a")
    def rates(n=N, t=T, name=None):
        r = {}
        for k, v in kept.items():
            if (name, k, n, t) in part:
                r[k] = part[(name, k, n, t)]; continue
            r[k] = loop_rate(n=n, maxt=t, prompt=v["prompt_ids"])[0]
            if name:
                part_out.write(json.dumps({"edit": name, "prompt": k, "n": n, "t": t, "rate": r[k]}) + "\n"); part_out.flush()
        return r
    def cost(base_ctx):
        return sum(ctx_cost(v["prompt_ids"]) - base_ctx[k] for k, v in clean.items()) / len(clean)
    # Head groups and combinations use NH samples. The owner's rule (2026-12-04): if the sweep will clearly take more
    # than 36 hours, head groups drop to 48. Measured on 2026-12-05: the 48-condition screen alone is ~35 h (about 44 min
    # a condition), and a head group at 64 x 600 is ~108 min, so NH = 48.
    NH = 48
    def record(name, r, c):
        if callable(r):
            if name in prior:
                print(name, "(resumed)", flush=True); return prior[name]["mean"]
            r, c = r(), c()
        m = sum(r.values()) / len(r)
        print(name, "mean %.3f" % m, "cost %+.4f" % c, {k[:14]: round(v, 2) for k, v in r.items()}, flush=True)
        out.write(json.dumps({"edit": name, "rates": r, "mean": m, "cost": c}) + "\n"); out.flush()
        return m
    EDIT.clear(); HEAD.clear()
    if "base-all" in prior:
        base_all = prior["base-all"]["rates"]
    else:
        base_all = {k: loop_rate(n=N, maxt=T, prompt=v["prompt_ids"])[0] for k, v in prompts.items()}
        out.write(json.dumps({"edit": "base-all", "rates": base_all}) + "\n"); out.flush()
    kept = {k: prompts[k] for k, r in base_all.items() if r >= 0.3}
    print("base rates", base_all, "kept", list(kept), flush=True)
    base_ctx = {k: ctx_cost(v["prompt_ids"]) for k, v in clean.items()}
    zero = lambda: 0.0
    base_mean = record("base", lambda: {k: base_all[k] for k in kept}, zero)
    screen_mean = record("base-screen", lambda: rates(32, 400), zero)
    layer_gain = {}
    for L in range(24):
        for kind in ("attn", "mlp"):
            EDIT.clear()
            for p_ in ((0, 1, 2) if 6 <= L < 18 else (0,)):
                EDIT[(L, p_, kind)] = 0.0
            m = record(f"L{L}-{kind}", lambda: rates(32, 400), lambda: cost(base_ctx)); EDIT.clear()
            if kind == "attn": layer_gain[L] = screen_mean - m
    groups = []
    for L in sorted(layer_gain, key=lambda L: -layer_gain[L]):
        if layer_gain[L] < 0.10: break
        for g in range(0, 24, 6):
            hs = [(L, h) for h in range(g, g + 6)]
            HEAD.clear()
            for p_ in ((0, 1, 2) if 6 <= L < 18 else (0,)):
                for _, h in hs: HEAD.setdefault((L, p_), {})[h] = 0.0
            name = f"L{L}h{g}-{g + 5}"
            m = record(name, lambda: rates(NH, name=name), lambda: cost(base_ctx)); HEAD.clear()
            groups.append((base_mean - m, f"L{L}h{g}-{g + 5}", hs))
    groups.sort(key=lambda x: -x[0])
    for combo in (groups[:1], groups[:2]):
        if not combo: continue
        HEAD.clear()
        for _, _, hs in combo:
            for L, h in hs:
                for p_ in ((0, 1, 2) if 6 <= L < 18 else (0,)): HEAD.setdefault((L, p_), {})[h] = 0.0
        name = "+".join(n for _, n, _ in combo)
        record(name, lambda: rates(NH, name=name), lambda: cost(base_ctx)); HEAD.clear()

if mode == "multi":
    # Cross-task test: base loop rate (64 samples, 600 tokens) per prompt; for prompts looping >= 30 %, the loop rate
    # with each head group off on all passes and with the combined set, and the cost on each prompt's last 4,000 tokens.
    prompts = json.load(open("/data/prompts-multi.json"))
    groups = [(f"L{L}h{g}-{g + 5}", [(L, h) for h in range(g, g + 6)]) for L in (16, 17) for g in range(0, 24, 6)]
    groups.append(("combined", [(17, h) for h in range(0, 6)] + [(17, h) for h in range(12, 18)] + [(16, h) for h in range(12, 18)]))
    def set_heads(hs):
        HEAD.clear()
        for p_ in (0, 1, 2):
            for L, h in hs: HEAD.setdefault((L, p_), {})[h] = 0.0
    for key, v in prompts.items():
        ids = v["prompt_ids"]
        HEAD.clear()
        rate = loop_rate(n=64, maxt=600, prompt=ids); c0 = ctx_cost(ids)
        print(key, len(ids), "base", rate, "ctx %.4f" % c0, flush=True)
        out.write(json.dumps({"prompt": key, "edit": "base", "rate": rate, "ctx": c0}) + "\n"); out.flush()
        if rate[0] < 0.3:
            continue
        for name, hs in groups:
            set_heads(hs)
            r = loop_rate(n=64, maxt=600, prompt=ids); c = ctx_cost(ids); HEAD.clear()
            print(key, name, r, "dctx %+.4f" % (c - c0), flush=True)
            out.write(json.dumps({"prompt": key, "edit": name, "rate": r, "ctx": c}) + "\n"); out.flush()

if mode == "groups":
    # 8 groups of 6 heads (L16 heads 0-5, 6-11, ...; then L17), off on pass 3 only and on all passes; the loop rate
    # over 32 samples and the cost on the prompt's last 4,000 tokens.
    groups = [(L, list(range(g, g + 6))) for L in (16, 17) for g in range(0, 24, 6)]
    for L, heads in groups:
        for passes, tag in (((2,), "p3"), ((0, 1, 2), "all")):
            HEAD.clear()
            for p_ in passes: HEAD[(L, p_)] = {h: 0.0 for h in heads}
            r = loop_rate(); a = score(seqs["loop"], 12, 200, ctx=True); HEAD.clear()
            print(L, heads[0], tag, "rate", r, "ctx %.4f" % a["ctx"], flush=True)
            out.write(json.dumps({"edit": [L, heads[0], tag], "rate": r, "ctx": a["ctx"]}) + "\n"); out.flush()
if mode == "heads2":
    # Each head of L16 and L17 off, on pass 3 only and on all passes (what a weight change does), one at a time.
    # Cheap screen: the looping reply's log-prob (loop) and the prompt's last 4,000 tokens (ctx).
    for L in (16, 17):
        for h in range(24):
            for passes, tag in (((2,), "p3"), ((0, 1, 2), "all")):
                HEAD.clear()
                for p_ in passes: HEAD[(L, p_)] = {h: 0.0}
                a = score(seqs["loop"], 12, 200, ctx=True); HEAD.clear()
                print(L, h, tag, "loop %.4f ctx %.4f" % (a["cont"], a["ctx"]), flush=True)
                out.write(json.dumps({"edit": [L, h, tag], "loop": a["cont"], "ctx": a["ctx"]}) + "\n"); out.flush()
if mode == "heads":
    L = int(sys.argv[3])
    for h in range(24):
        HEAD.clear(); HEAD[(L, 0)] = {h: 0.0}
        m = metrics(); HEAD.clear()
        print(L, "head", h, {k: round(v, 3) for k, v in m.items()}, flush=True)
        out.write(json.dumps({"edit": [L, 0, "head", h], **m}) + "\n"); out.flush()
if mode == "sweep":
    visits = [(i, 0) for i in range(6)] + [(i, p) for p in range(3) for i in range(6, 18)] + [(i, 0) for i in range(18, 24)]
    for (i, p) in visits:
        for kind in ("attn", "mlp"):
            EDIT.clear(); EDIT[(i, p, kind)] = 0.0
            m = metrics(); EDIT.clear()
            print(i, p, kind, {k: round(v, 3) for k, v in m.items()}, flush=True)
            out.write(json.dumps({"edit": [i, p, kind, 0.0], **m}) + "\n"); out.flush()

if mode == "sanity":
    # Cost check (after the sweep): per-context cost of L0-attn and L0-mlp, as the sweep measures it, and a destructive
    # control (every layer's attention off on every pass), which must come out strongly negative. Each context also
    # gets its baseline twice, to show whether the baseline itself is repeatable.
    clean = json.load(open("/data/clean.json"))
    allp = lambda L: (0, 1, 2) if 6 <= L < 18 else (0,)
    conds = [("L0-attn", {(0, 0, "attn"): 0.0}), ("L0-mlp", {(0, 0, "mlp"): 0.0}),
             ("all-attn", {(L, p_, "attn"): 0.0 for L in range(24) for p_ in allp(L)})]
    EDIT.clear(); HEAD.clear()
    b1 = {k: ctx_cost(v["prompt_ids"]) for k, v in clean.items()}
    b2 = {k: ctx_cost(v["prompt_ids"]) for k, v in clean.items()}
    for k in clean: print("base", k[:30], "%.4f %.4f" % (b1[k], b2[k]), flush=True)
    out.write(json.dumps({"sanity": "base", "b1": b1, "b2": b2}) + "\n"); out.flush()
    for name, e in conds:
        EDIT.clear(); EDIT.update(e)
        c = {k: ctx_cost(v["prompt_ids"]) - b1[k] for k, v in clean.items()}; EDIT.clear()
        print(name, "mean %+.4f" % (sum(c.values()) / len(c)), {k[:12]: round(v, 3) for k, v in c.items()}, flush=True)
        out.write(json.dumps({"sanity": name, "per_ctx": c, "mean": sum(c.values()) / len(c)}) + "\n"); out.flush()

if mode == "inspect":
    # What the best pair (L17 + L23 heads 12-17 off, on all passes) writes on the loop prompts, before it is used as a
    # training target (2026-12-08): per kept prompt, 8 samples of 600 tokens from the unmodified model and from the
    # heads-off one, with their text; then the mid-loop test: one of the unmodified model's looping samples cut after
    # the third copy of its repeat, continued 8 times for 300 tokens by each model. Do the heads off break a loop that
    # is already in the context, or only keep one from starting?
    prompts = json.load(open("/data/prompts-multi.json"))
    base_all = next(json.loads(l) for l in open("/data/edit/full.jsonl") if '"base-all"' in l)["rates"]
    kept = [k for k, r in base_all.items() if r >= 0.3]
    # CUT_COPIES: where the mid-loop prefix ends (3: after the third copy; 1: after the first, where a training label
    # would start). ONLY: a comma list of prompts; with it, the heads-off samples from the reply's start are skipped.
    copies = int(os.environ.get("CUT_COPIES", "3"))
    only = os.environ.get("ONLY")
    if only: kept = [k for k in kept if k in only.split(",")]
    tok = llm.get_tokenizer()
    allp = lambda L: (0, 1, 2) if 6 <= L < 18 else (0,)
    OFF = {}
    for L in (17, 23):
        for p_ in allp(L): OFF[(L, p_)] = {h: 0.0 for h in range(12, 18)}
    def onset(t):
        for j in range(0, len(t)):
            for L in range(3, 9):
                if j + 6 * L <= len(t) and all(t[j:j + L] == t[j + k * L:j + (k + 1) * L] for k in range(1, 6)):
                    return j, L
        return None
    def sample(ids, heads, n, maxt):
        HEAD.clear(); HEAD.update(heads); fresh()
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(n=n, max_tokens=maxt, temperature=1.0, seed=7),
                         use_tqdm=False)[0]
        HEAD.clear()
        return [{"text": c.text, "ids": list(c.token_ids), "loop": is_loop(list(c.token_ids)),
                 "rep4": rep4(list(c.token_ids)), "finish": c.finish_reason} for c in o.outputs]
    EDIT.clear()
    for key in kept:
        ids = prompts[key]["prompt_ids"]
        t0 = time.time()
        rec = {"inspect": key, "tail": tok.decode(ids[-400:])}
        rec["base"] = sample(ids, {}, 8, 600)
        rec["off"] = [] if only else sample(ids, OFF, 8, 600)
        rec["cut_copies"] = copies
        looped = next((s for s in rec["base"] if onset(s["ids"])), None)
        if looped:
            j, L = onset(looped["ids"])
            pre = looped["ids"][:j + copies * L]
            rec["mid_prefix"] = tok.decode(pre[-120:])
            rec["mid_base"] = sample(ids + pre, {}, 8, 300)
            rec["mid_off"] = sample(ids + pre, OFF, 8, 300)
        for s in [x for k in ("base", "off", "mid_base", "mid_off") for x in rec.get(k, [])]: s.pop("ids")
        cnt = lambda k: sum(s["loop"] for s in rec.get(k, []))
        print(key, "base %d/8 off %d/8 mid_base %d/8 mid_off %d/8 %.0fs" % (cnt("base"), cnt("off"), cnt("mid_base"),
              cnt("mid_off"), time.time() - t0), flush=True)
        out.write(json.dumps(rec) + "\n"); out.flush()

if mode == "mine":
    # Mining screen (2026-12-08): every context in /data/mine/mined.json (mine_build.py: turns of the DeepSWE run,
    # rendered as served) sampled 8 times for 300 tokens at temperature 1 by the unmodified model; where 2 or more of
    # the 8 loop, the same with L17 + L23 heads 12-17 off, to see whether the pair cuts it there too. Resumes: contexts
    # already in the output file are skipped.
    # Order (2026-12-08, to reach training sooner): the sweep's prompts (prompts-multi.json, the strongest loops),
    # then the contexts of the 7 tasks that looped, then at most OTHER (30) of the rest (they serve as contexts where
    # nothing may change), chosen by a hash of the key.
    import hashlib
    mined = {}
    multi = json.load(open("/data/prompts-multi.json"))
    allm = json.load(open("/data/mine/mined.json"))
    mined.update(multi)
    mined.update({k: v for k, v in allm.items() if v["loop_task"]})
    rest = sorted((k for k, v in allm.items() if not v["loop_task"]), key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    mined.update({k: allm[k] for k in rest[:int(os.environ.get("OTHER", "30"))]})
    # MINED=<file> (2026-12-10, held-out screen): only that file's contexts (held/mined.json: 24 more turns each of
    # the two held-out tasks), same sampling.
    if os.environ.get("MINED"):
        mined = json.load(open(os.environ["MINED"]))
    # The samples' token ids are kept too (training data); records written before that (no "base_ids") are redone.
    done = set()
    if os.path.exists(sys.argv[2]):
        for line in open(sys.argv[2]):
            r = json.loads(line)
            if "mine" in r and "base_ids" in r: done.add(r["mine"])
    allp = lambda L: (0, 1, 2) if 6 <= L < 18 else (0,)
    OFF = {(L, p_): {h: 0.0 for h in range(12, 18)} for L in (17, 23) for p_ in allp(L)}
    def loops(ids, heads):
        HEAD.clear(); HEAD.update(heads); fresh()
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(n=8, max_tokens=300, temperature=1.0, seed=7,
                         detokenize=False), use_tqdm=False)[0]
        HEAD.clear()
        ids_ = [list(c.token_ids) for c in o.outputs]
        return sum(is_loop(t) for t in ids_), ids_
    EDIT.clear()
    for key, v in mined.items():
        if key in done: continue
        t0 = time.time()
        b, b_ids = loops(v["prompt_ids"], {})
        rec = {"mine": key, "task": v.get("task", key), "loop_task": v.get("loop_task", True),
               "len": len(v["prompt_ids"]), "base": b, "base_ids": b_ids}
        if b >= 2: rec["off"], rec["off_ids"] = loops(v["prompt_ids"], OFF)
        print(key, len(v["prompt_ids"]), "base %d/8" % b, ("off %d/8" % rec["off"]) if "off" in rec else "",
              "%.0fs" % (time.time() - t0), flush=True)
        out.write(json.dumps(rec) + "\n"); out.flush()

if mode == "evaltrain":
    # Trained offsets (train_heads.py export, OFFSETS=<offsets-*.pt>) against the unmodified model and the heads-off
    # edit (2026-12-08): loop rate (16 samples, 600 tokens, seed 7 in every condition) on every context of the
    # held-out tasks that looped on 2+ of 8 in the mining screen, and the cost on clean.json (change in mean
    # log-probability of each context's last 4,000 tokens). The offsets go into vLLM's fused weights (qkvr rows,
    # wo_ud columns); each slice is first checked equal to the checkpoint slice the training started from.
    import hashlib
    HOLD = ("oxvg-structural-selector-preservation", "valibot-recursive-schema-composition")
    offs = torch.load(os.environ["OFFSETS"], weights_only=False)
    ORIG = {}
    def set_trained(on):
        for o in offs:
            a = ATTN[o["layer"]]
            W = (a.qkvr if o["param"] == "qkvr" else a.wo_ud).weight
            sl = (slice(*o["rows"]), slice(None)) if "rows" in o else (slice(None), slice(*o["cols"]))
            key = (o["layer"], o["param"], tuple(o.get("rows", o.get("cols"))))
            if key not in ORIG:
                ORIG[key] = W.data[sl].clone()
                assert torch.equal(ORIG[key].cpu(), o["base"]), ("vLLM slice differs from the checkpoint's", key)
            W.data[sl] = (ORIG[key].float() + o["delta"].to(W.device)).to(W.dtype) if on else ORIG[key]
    allp = lambda L: (0, 1, 2) if 6 <= L < 18 else (0,)
    OFF = {(L, p_): {h: 0.0 for h in range(12, 18)} for L in (17, 23) for p_ in allp(L)}
    ctx = dict(json.load(open("/data/mine/mined.json"))); ctx.update(json.load(open("/data/prompts-multi.json")))
    recs = {}
    for line in open("/data/edit/mine.jsonl"):
        r = json.loads(line)
        if "base_ids" in r: recs[r["mine"]] = r
    def task(k, r):
        if r["task"] != k: return r["task"]
        return next((t for t in HOLD if t.startswith(k[:-2])), k)
    evals = [k for k, r in recs.items() if task(k, r) in HOLD and r["base"] >= 2]
    clean = json.load(open("/data/clean.json"))
    conds = (("base", False, {}), ("heads-off", False, OFF), ("trained", True, {}))
    print("held-out loop contexts:", evals, flush=True)
    for name, on, heads in conds:
        set_trained(on); HEAD.clear(); HEAD.update(heads)
        for k in evals:
            r, r4 = loop_rate(n=16, maxt=600, prompt=ctx[k]["prompt_ids"])
            print(name, k, "loop %.3f" % r, flush=True)
            out.write(json.dumps({"evaltrain": k, "cond": name, "rate": r, "rep4": r4}) + "\n"); out.flush()
        c = {k: ctx_cost(v["prompt_ids"]) for k, v in clean.items()}
        print(name, "ctx", {k[:20]: round(v, 4) for k, v in c.items()}, flush=True)
        out.write(json.dumps({"evaltrain_ctx": name, "ctx": c}) + "\n"); out.flush()
        HEAD.clear()
    set_trained(False)

if mode == "variants":
    # Hand-made adapters from the trained offsets (OFFSETS=<offsets.pt>, 2026-12-09). The trained change is
    # orthogonal to "head off" (cosine ~0 on every head's output columns), so the variants are: the change scaled,
    # the change cut to its top-k singular directions per piece, and the change with heads 12-17 of L17/L23 scaled
    # down. Each: loop rate on the held-out loop contexts (32 x 600, seed 7) and the cost on clean.json (mean
    # log-prob change of each context's last 4,000 tokens; the size of the change is the cost).
    HOLD = ("oxvg-structural-selector-preservation", "valibot-recursive-schema-composition")
    offs = torch.load(os.environ["OFFSETS"], weights_only=False)
    NS = int(os.environ.get("NSAMPLES", "32"))
    ORIG = {}
    def slot(o):
        a = ATTN[o["layer"]]
        W = (a.qkvr if o["param"] == "qkvr" else a.wo_ud).weight
        sl = (slice(*o["rows"]), slice(None)) if "rows" in o else (slice(None), slice(*o["cols"]))
        key = (o["layer"], o["param"], tuple(o.get("rows", o.get("cols"))))
        if key not in ORIG:
            ORIG[key] = W.data[sl].clone()
            assert torch.equal(ORIG[key].cpu(), o["base"]), ("vLLM slice differs from the checkpoint's", key)
        return W, sl, key
    def topk(d, k):
        U, S, Vh = torch.linalg.svd(d.float().cuda(), full_matrices=False)
        k = min(k, S.numel())
        return (U[:, :k] * S[:k]) @ Vh[:k]
    def apply(f):
        for o in offs:
            W, sl, key = slot(o)
            W.data[sl] = ORIG[key] if f is None else (ORIG[key].float() + f(o["delta"]).to(W.device)).to(W.dtype)
    allp = lambda L: (0, 1, 2) if 6 <= L < 18 else (0,)
    heads = lambda s: {(L, p_): {h: s for h in range(12, 18)} for L in (17, 23) for p_ in allp(L)}
    conds = [("base", None, {}), ("heads-off", None, heads(0.0)), ("trained", lambda d: d, {}),
             ("trained x0.5", lambda d: 0.5 * d, {}), ("trained x1.5", lambda d: 1.5 * d, {}),
             ("trained x2", lambda d: 2.0 * d, {}),
             ("trained top8", lambda d: topk(d, 8), {}), ("trained top32", lambda d: topk(d, 32), {}),
             ("heads x0.5", None, heads(0.5)), ("trained + heads x0.5", lambda d: d, heads(0.5))]
    only = os.environ.get("ONLY")
    if only: conds = [c for c in conds if c[0] in only.split(",")]
    ctx = dict(json.load(open("/data/mine/mined.json"))); ctx.update(json.load(open("/data/prompts-multi.json")))
    recs = {}
    for line in open("/data/edit/mine.jsonl"):
        r = json.loads(line)
        if "base_ids" in r: recs[r["mine"]] = r
    def task(k, r):
        if r["task"] != k: return r["task"]
        return next((t for t in HOLD if t.startswith(k[:-2])), k)
    evals = [k for k, r in recs.items() if task(k, r) in HOLD and r["base"] >= 2]
    clean = json.load(open("/data/clean.json"))
    done = set()
    if os.path.exists(sys.argv[2]):
        for line in open(sys.argv[2]):
            r = json.loads(line)
            if "variant_ctx" in r: done.add(r["variant_ctx"])
    print("held-out loop contexts:", evals, "samples", NS, flush=True)
    for name, f, hd in conds:
        if name in done: print(name, "(resumed)", flush=True); continue
        apply(f); HEAD.clear(); HEAD.update(hd)
        for k in evals:
            r, r4 = loop_rate(n=NS, maxt=600, prompt=ctx[k]["prompt_ids"])
            print(name, k, "loop %.3f" % r, flush=True)
            out.write(json.dumps({"variant": name, "ctx_key": k, "rate": r, "rep4": r4, "n": NS}) + "\n"); out.flush()
        c = {k: ctx_cost(v["prompt_ids"]) for k, v in clean.items()}
        print(name, "ctx", {k[:20]: round(v, 4) for k, v in c.items()}, flush=True)
        out.write(json.dumps({"variant_ctx": name, "ctx": c}) + "\n"); out.flush()
        HEAD.clear()
    apply(None)

if mode == "neurons":
    # Neuron edits (2026-12-09): a neuron is one column of wo_ud in heads 12-17 of L17/L23 (cols 1536-2303).
    # Conditions: from SCORES (train_heads.py score) the top-k neurons by loop attribution turned off, and by loop
    # attribution over clean sensitivity; from MASKS (comma-separated scales-*.json, train_heads.py train_mask) the
    # learned scales. Loop rate on the held-out loop contexts (NSAMPLES x 600, seed 7) and cost on clean.json.
    HOLD = ("oxvg-structural-selector-preservation", "valibot-recursive-schema-composition")
    NS = int(os.environ.get("NSAMPLES", "32"))
    C0, C1 = 12 * 128, 18 * 128
    ORIG = {L: ATTN[L].wo_ud.weight.data[:, C0:C1].clone() for L in (17, 23)}
    def apply(sc):
        for L in (17, 23):
            W = ATTN[L].wo_ud.weight
            s = torch.ones(C1 - C0, device=W.device) if sc is None else torch.tensor(sc[str(L)], device=W.device)
            W.data[:, C0:C1] = (ORIG[L].float() * s[None, :]).to(W.dtype)
    conds = [("base", None)]
    if os.environ.get("SCORES"):
        S = json.load(open(os.environ["SCORES"]))
        idx = [(L, j) for L in (17, 23) for j in range(C1 - C0)]
        loop = torch.tensor([S["loop"][str(L)][j] for L, j in idx])
        csq = torch.tensor([S["clean_sq"][str(L)][j] for L, j in idx])
        ranks = {"loop": loop.argsort(descending=True), "ratio": (loop / (csq.sqrt() + 1e-9 + csq.sqrt().median())).argsort(descending=True)}
        for rk, order in ranks.items():
            for k in (16, 64, 256):
                sc = {"17": [1.0] * (C1 - C0), "23": [1.0] * (C1 - C0)}
                for i in order[:k].tolist():
                    L, j = idx[i]; sc[str(L)][j] = 0.0
                conds.append((f"{rk} top{k} off", sc))
    for m in [x for x in os.environ.get("MASKS", "").split(",") if x]:
        conds.append(("mask " + os.path.basename(m), json.load(open(m))))
    ctx = dict(json.load(open("/data/mine/mined.json"))); ctx.update(json.load(open("/data/prompts-multi.json")))
    recs = {}
    for line in open("/data/edit/mine.jsonl"):
        r = json.loads(line)
        if "base_ids" in r: recs[r["mine"]] = r
    def task(k, r):
        if r["task"] != k: return r["task"]
        return next((t for t in HOLD if t.startswith(k[:-2])), k)
    evals = [k for k, r in recs.items() if task(k, r) in HOLD and r["base"] >= 2]
    clean = json.load(open("/data/clean.json"))
    done = set()
    if os.path.exists(sys.argv[2]):
        for line in open(sys.argv[2]):
            r = json.loads(line)
            if "neuron_ctx" in r: done.add(r["neuron_ctx"])
    print("held-out loop contexts:", evals, "samples", NS, "conditions", [c[0] for c in conds], flush=True)
    for name, sc in conds:
        if name in done: print(name, "(resumed)", flush=True); continue
        apply(sc); HEAD.clear()
        for k in evals:
            r, r4 = loop_rate(n=NS, maxt=600, prompt=ctx[k]["prompt_ids"])
            print(name, k, "loop %.3f" % r, flush=True)
            out.write(json.dumps({"neuron": name, "ctx_key": k, "rate": r, "rep4": r4, "n": NS}) + "\n"); out.flush()
        c = {k: ctx_cost(v["prompt_ids"]) for k, v in clean.items()}
        print(name, "ctx", {k[:20]: round(v, 4) for k, v in c.items()}, flush=True)
        out.write(json.dumps({"neuron_ctx": name, "ctx": c}) + "\n"); out.flush()
    apply(None)

if mode == "cand":
    # Candidate edits on the widened held-out set (2026-12-10). Eval contexts: the 2 held-out sweep prompts plus every
    # context of held/screen.jsonl (24 more turns each of the two held-out tasks) that looped on 2+ of 8; NSAMPLES x
    # 600 each, seed 7. Edits combine: the trained offsets (OFFSETS, scaled by `t`), neurons from SCORES (top-k by loop
    # attribution or loop/clean ratio, set to scale `ns`; applied to the wo_ud columns after the offsets, so 0 means
    # fully off) and heads 12-17 of L17/L23 scaled by `h` (forward hook). Cost on clean.json as everywhere.
    HOLD = ("oxvg-structural-selector-preservation", "valibot-recursive-schema-composition")
    NS = int(os.environ.get("NSAMPLES", "32"))
    C0, C1 = 12 * 128, 18 * 128
    offs = torch.load(os.environ["OFFSETS"], weights_only=False)
    ORIG = {}
    for o in offs:
        a = ATTN[o["layer"]]
        W = (a.qkvr if o["param"] == "qkvr" else a.wo_ud).weight
        sl = (slice(*o["rows"]), slice(None)) if "rows" in o else (slice(None), slice(*o["cols"]))
        key = (o["layer"], o["param"], tuple(o.get("rows", o.get("cols"))))
        o["_W"], o["_sl"] = W, sl
        if key not in ORIG:
            ORIG[key] = W.data[sl].clone()
            assert torch.equal(ORIG[key].cpu(), o["base"]), ("vLLM slice differs from the checkpoint's", key)
        o["_key"] = key
    ORIGN = {L: ATTN[L].wo_ud.weight.data[:, C0:C1].clone() for L in (17, 23)}
    S = json.load(open(os.environ["SCORES"]))
    idx = [(L, j) for L in (17, 23) for j in range(C1 - C0)]
    loop = torch.tensor([S["loop"][str(L)][j] for L, j in idx])
    csq = torch.tensor([S["clean_sq"][str(L)][j] for L, j in idx])
    ranks = {"loop": loop.argsort(descending=True),
             "ratio": (loop / (csq.sqrt() + 1e-9 + csq.sqrt().median())).argsort(descending=True)}
    def apply(t=0.0, rank=None, k=0, ns=1.0):
        for L in (17, 23):
            ATTN[L].wo_ud.weight.data[:, C0:C1] = ORIGN[L]
        for o in offs:
            o["_W"].data[o["_sl"]] = ORIG[o["_key"]]
        if t:
            for o in offs:
                o["_W"].data[o["_sl"]] = (ORIG[o["_key"]].float() + t * o["delta"].to(o["_W"].device)).to(o["_W"].dtype)
        if k:
            sc = {17: torch.ones(C1 - C0), 23: torch.ones(C1 - C0)}
            for i in ranks[rank][:k].tolist():
                L, j = idx[i]; sc[L][j] = ns
            for L in (17, 23):
                W = ATTN[L].wo_ud.weight
                W.data[:, C0:C1] = (W.data[:, C0:C1].float() * sc[L].to(W.device)[None, :]).to(W.dtype)
    allp = lambda L: (0, 1, 2) if 6 <= L < 18 else (0,)
    heads = lambda s: {} if s == 1.0 else {(L, p_): {h: s for h in range(12, 18)} for L in (17, 23) for p_ in allp(L)}
    # (name, trained scale, rank, k, neuron scale, head scale)
    conds = [("base", 0, None, 0, 1, 1), ("trained + heads x0.5", 1, None, 0, 1, 0.5), ("trained", 1, None, 0, 1, 1),
             ("loop top16 off", 0, "loop", 16, 0, 1), ("trained + loop top16 off", 1, "loop", 16, 0, 1),
             ("trained + loop top16 x0.5", 1, "loop", 16, 0.5, 1), ("trained + ratio top16 off", 1, "ratio", 16, 0, 1),
             ("loop top64 x0.5", 0, "loop", 64, 0.5, 1),
             ("trained + heads x0.5 + loop top16 off", 1, "loop", 16, 0, 0.5)]
    only = os.environ.get("ONLY")
    if only: conds = [c for c in conds if c[0] in only.split(";")]
    ctx = dict(json.load(open("/data/mine/mined.json"))); ctx.update(json.load(open("/data/prompts-multi.json")))
    recs = {}
    for line in open("/data/edit/mine.jsonl"):
        r = json.loads(line)
        if "base_ids" in r: recs[r["mine"]] = r
    def task(k, r):
        if r["task"] != k: return r["task"]
        return next((t for t in HOLD if t.startswith(k[:-2])), k)
    evals = [k for k, r in recs.items() if task(k, r) in HOLD and r["base"] >= 2]
    ctx.update(json.load(open("/data/held/mined.json")))
    for line in open("/data/held/screen.jsonl"):
        r = json.loads(line)
        if "base_ids" in r and r["base"] >= 2: evals.append(r["mine"])
    # EVALS=<key,...> (2026-12-10, drift test): these contexts instead (valibot turns 34-116, before any loop), every
    # sample's token ids saved ("ids"), and no cost (already measured per edit).
    drift = bool(os.environ.get("EVALS"))
    if drift: evals = os.environ["EVALS"].split(",")
    clean = {} if drift else json.load(open("/data/clean.json"))
    done, part = set(), set()
    if os.path.exists(sys.argv[2]):
        for line in open(sys.argv[2]):
            r = json.loads(line)
            if "cand_ctx" in r: done.add(r["cand_ctx"])
            if "cand" in r: part.add((r["cand"], r["ctx_key"]))
    print("held-out loop contexts:", len(evals), evals, "samples", NS, "conditions", [c[0] for c in conds], flush=True)
    for name, t, rank, k, ns, h in conds:
        if name in done: print(name, "(resumed)", flush=True); continue
        apply(t, rank, k, ns); HEAD.clear(); HEAD.update(heads(h))
        for key in evals:
            if (name, key) in part: continue
            if drift:
                fresh()
                o = llm.generate([{"prompt_token_ids": ctx[key]["prompt_ids"]}], SamplingParams(
                    n=NS, max_tokens=600, temperature=1.0, seed=7, detokenize=False), use_tqdm=False)[0]
                ts = [list(c.token_ids) for c in o.outputs]
                r = sum(map(is_loop, ts)) / NS
                print(name, key, "loop %.3f" % r, flush=True)
                out.write(json.dumps({"cand": name, "ctx_key": key, "rate": r, "n": NS, "ids": ts}) + "\n"); out.flush()
                continue
            r, r4 = loop_rate(n=NS, maxt=600, prompt=ctx[key]["prompt_ids"])
            print(name, key, "loop %.3f" % r, flush=True)
            out.write(json.dumps({"cand": name, "ctx_key": key, "rate": r, "rep4": r4, "n": NS}) + "\n"); out.flush()
        c = {kk: ctx_cost(v["prompt_ids"]) for kk, v in clean.items()}
        print(name, "ctx", {kk[:20]: round(v, 4) for kk, v in c.items()}, flush=True)
        out.write(json.dumps({"cand_ctx": name, "ctx": c}) + "\n"); out.flush()
        HEAD.clear()
    apply()
