"""Does the engine compute one function whatever the schedule? The training forward is one pass over the whole
sequence; serving computes the same positions by single prefill, chunked prefill and decode, alone or batched.

    python3 consistency.py <ids.pt> <out.json> main      (1, 2, 4 in one engine)
    python3 consistency.py <ids.pt> <out.json> chunked   (3, in a process of its own; then the report)

1. Greedy decode of 48 tokens after the prompt, with each step's top-20 logprobs.
2. One prefill of prompt + those tokens (max_num_batched_tokens 4096): prompt logprobs, top-20.
3. The same prefill in 256-token chunks.
4. The prompt decoded alongside three other requests.
Reports, against (2): the chosen tokens' logprob differences, top-1 agreement and whether logprobs are bitwise equal.
"""
import gc
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

K = 20


def lp_table(entries):
    return [None if e is None else {int(t): float(v.logprob) for t, v in e.items()} for e in entries]


def make(mnbt):
    from vllm import LLM
    return LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.92, enforce_eager=True,
               max_num_seqs=4, max_num_batched_tokens=mnbt, enable_prefix_caching=False,
               limit_mm_per_prompt={"image": 0})


def free(llm):
    from vllm.distributed import cleanup_dist_env_and_memory
    del llm
    gc.collect()
    cleanup_dist_env_and_memory()


def main():
    from vllm import SamplingParams
    ids = torch.load(sys.argv[1])["ids"].tolist()
    out, phase = sys.argv[2], sys.argv[3]
    if phase == "main":
        res = {}
        llm = make(4096)
        gen = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=48, temperature=0, logprobs=K,
                                                                      ignore_eos=True))[0].outputs[0]
        toks = list(gen.token_ids)
        res["decode"] = lp_table(gen.logprobs)
        pre = llm.generate([{"prompt_token_ids": ids + toks}],
                           SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=K))[0]
        res["prefill"] = lp_table(pre.prompt_logprobs)
        others = [ids[:700] + ids[1500:1900], ids[300:1800], ids[:1200]]
        batch = llm.generate([{"prompt_token_ids": p} for p in [ids] + others],
                             SamplingParams(max_tokens=48, temperature=0, logprobs=K, ignore_eos=True))
        res["batched"] = lp_table(batch[0].outputs[0].logprobs)
        res["batched_tokens"] = list(batch[0].outputs[0].token_ids)
        res["tokens"] = toks
        json.dump(res, open(out, "w"))
        return
    res = json.load(open(out))
    res = {k: ([None if e is None else {int(t): v for t, v in e.items()} for e in val]
               if k in ("decode", "prefill", "batched", "chunked") else val) for k, val in res.items()}
    toks = res["tokens"]
    full = ids + toks
    llm = make(256)
    pre = llm.generate([{"prompt_token_ids": full}], SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=K))[0]
    res["chunked"] = lp_table(pre.prompt_logprobs)
    n = len(ids)
    report = {}
    ref = res["prefill"]
    for name in ("decode", "batched", "chunked"):
        diffs, top1, bitwise = [], 0, 0
        for step in range(len(toks)):
            a = res[name][step] if name in ("decode", "batched") else res[name][n + step]
            b = ref[n + step]
            tok = toks[step]
            if name == "batched" and res["batched_tokens"][step] != tok:
                report[f"{name}_first_token_divergence"] = step
                break
            diffs.append(abs(a[tok] - b[tok]))
            top1 += max(a, key=a.get) == max(b, key=b.get)
            bitwise += a == b
        report[name] = {"steps": len(diffs), "max_abs_logprob_diff": max(diffs, default=0),
                        "mean": sum(diffs) / max(1, len(diffs)), "top1_agree": top1 / max(1, len(diffs)),
                        "bitwise_equal_steps": bitwise}
    a, b = res["chunked"], ref
    d = [abs(a[i][t] - b[i][t]) for i, t in enumerate(full) if i > 0 and a[i] and b[i] and t in a[i] and t in b[i]]
    report["chunked_prompt_positions"] = {"positions": len(d), "max_abs": max(d), "mean": sum(d) / len(d),
                                          "bitwise_equal": sum(x == 0 for x in d)}
    print(json.dumps(report, indent=1))
    json.dump({"report": report, **res}, open(out, "w"))


if __name__ == "__main__":
    main()
