"""What resuming at a finished turn's output does to the numbers (live server; patch 17).

    python3 decode_kv_reuse.py https://127.0.0.1:8100 <ca.crt> [conversations]

Since patch 17 an agent's next turn resumes from the KV its previous turn wrote while decoding (one token a step),
where it used to compute those tokens again in a prefill. Both are the model's forward over the same tokens; they
differ only in which kernels and batch shapes computed the KV of the earlier turn's output (the decode path is
itself proven as exact as one prefill at every position, docs/evidence.md). This measures the difference at the
next turn, for each conversation:

  A  turn 2 resumed from turn 1's cache (same salt: hit = what turn 1 computed, aligned)
  B  turn 2 computed whole (a new salt: no hit)
  B' turn 2 computed whole again (another new salt): B's own repeatability
  C  turn 2 resumed at the same position as A, from turn 1's tokens computed by a prefill (a new salt, turn 1's
     prompt and output sent once as a prompt first): the same split as A with the earlier KV prefilled, so A vs C is
     decode-written against prefill-written KV alone, and C vs B is what splitting a prefill there does (the noise
     floor of a schedule vLLM already serves, prefix-cache hits at prompt ends)

each as greedy generation of N tokens with the top-20 logprobs of every token. Reported: the hit, whether the
greedy tokens agree, and for the first token (the same context in all three) the largest |logprob| difference
over the top 20 and the KL between the renormalised top-20 distributions.
"""
import json
import math
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
N_CONV = int(sys.argv[3]) if len(sys.argv) > 3 else 6
CTX = ssl.create_default_context(cafile=CA)
N = 32
TOPICS = ["Explain how a heat pump works.", "Write a Python function that merges two sorted lists, then test it.",
          "List the planets with one fact each.", "Plan a three-day trip to Kyoto.",
          "Prove that the square root of 2 is irrational.", "Describe the TCP handshake.",
          "Summarize the causes of the French Revolution.", "Refactor: def f(x): return x*2 if x>0 else -x*2"]


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=CTX, timeout=900) as r:
        return json.loads(r.read())


def complete(ids, salt, scope):
    r = post("/v1/completions", {"model": "inkling-2-mini", "kv_scope": scope, "cache_salt": salt, "prompt": ids,
                                 "max_tokens": N, "temperature": 0, "logprobs": 20, "return_token_ids": True})
    c = r["choices"][0]
    return c["token_ids"], c["logprobs"]["top_logprobs"], r["usage"]["prompt_tokens_details"]["cached_tokens"]


def compare(top_a, top_b):
    keys = set(top_a) & set(top_b)
    dmax = max(abs(top_a[k] - top_b[k]) for k in keys)
    za = sum(math.exp(v) for v in top_a.values())
    zb = sum(math.exp(v) for v in top_b.values())
    kl = sum(math.exp(top_a[k]) / za * ((top_a[k] - math.log(za)) - (top_b[k] - math.log(zb))) for k in keys)
    return dmax, kl, len(keys)


rows = []
for i in range(N_CONV):
    salt = f"dk-{i}-{time.time()}"
    msgs = [{"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": TOPICS[i % len(TOPICS)]}]
    r1 = post("/v1/chat/completions", {"model": "inkling-2-mini", "kv_scope": f"dk{i}", "cache_salt": salt,
                                       "messages": msgs, "max_tokens": 300 + 157 * i, "temperature": 0.7,
                                       "return_token_ids": True})
    p, g = r1["prompt_token_ids"], r1["choices"][0]["token_ids"]
    turn2 = p + g + p[-40:]  # a next turn: turn 1, then new tokens
    a_tok, a_top, a_hit = complete(turn2, salt, f"dk{i}")
    b_tok, b_top, b_hit = complete(turn2, f"{salt}-fresh", f"dk{i}b")
    c_tok, c_top, c_hit = complete(turn2, f"{salt}-fresh2", f"dk{i}c")
    complete(p + g, f"{salt}-prefill", f"dk{i}d")
    d_tok, d_top, d_hit = complete(turn2, f"{salt}-prefill", f"dk{i}d")
    dmax, kl, k = compare(a_top[0], b_top[0])
    dmax_bb, kl_bb, _ = compare(b_top[0], c_top[0])
    dmax_ac, kl_ac, _ = compare(a_top[0], d_top[0])
    dmax_cb, kl_cb, _ = compare(d_top[0], b_top[0])
    agree_cb = next((j for j, (x, y) in enumerate(zip(d_tok, b_tok)) if x != y), None)
    agree_ac = next((j for j, (x, y) in enumerate(zip(a_tok, d_tok)) if x != y), None)
    agree = sum(x == y for x, y in zip(a_tok, b_tok))
    first_diff = next((j for j, (x, y) in enumerate(zip(a_tok, b_tok)) if x != y), None)
    rows.append({"turn1": f"{len(p)}+{len(g)}", "hit": a_hit, "expected_hit": (len(p) + len(g) - 1) // 64 * 64,
                 "fresh_hits": [b_hit, c_hit], "greedy_agree": f"{agree}/{N}", "first_divergence": first_diff,
                 "B_vs_B'_tokens_equal": b_tok == c_tok, "first_token_max_dlogprob": dmax,
                 "first_token_kl_top20": kl, "top20_shared": k, "B_vs_B'_max_dlogprob": dmax_bb,
                 "B_vs_B'_kl": kl_bb, "C_hit": d_hit, "A_vs_C_max_dlogprob": dmax_ac, "A_vs_C_kl": kl_ac,
                 "A_vs_C_first_divergence": agree_ac, "C_vs_B_max_dlogprob": dmax_cb, "C_vs_B_kl": kl_cb,
                 "C_vs_B_first_divergence": agree_cb})
    print(json.dumps(rows[-1]))
print(json.dumps({"conversations": len(rows),
                  "hits_exact": sum(r["hit"] == r["expected_hit"] for r in rows),
                  "max_first_token_dlogprob": max(r["first_token_max_dlogprob"] for r in rows),
                  "max_first_token_kl": max(r["first_token_kl_top20"] for r in rows),
                  "greedy_32_identical": sum(r["first_divergence"] is None for r in rows),
                  "max_A_vs_C_dlogprob": max(r["A_vs_C_max_dlogprob"] for r in rows),
                  "max_A_vs_C_kl": max(r["A_vs_C_kl"] for r in rows),
                  "max_C_vs_B_dlogprob": max(r["C_vs_B_max_dlogprob"] for r in rows),
                  "max_C_vs_B_kl": max(r["C_vs_B_kl"] for r in rows),
                  "C_vs_B_greedy_32_identical": sum(r["C_vs_B_first_divergence"] is None for r in rows),
                  "A_vs_C_greedy_32_identical": sum(r["A_vs_C_first_divergence"] is None for r in rows)}))
