"""The served configuration against the verified one, bit for bit.

    python3 served_paths.py <ids.pt> <out.json> graphs|eager|cached|split

graphs/eager: greedy decode of 48 tokens with top-20 logprobs, with CUDA graphs (the served mode) or eagerly.
cached: prefix caching on; the first 1,536 tokens are sent alone, then the whole prompt, decoding 24 tokens (it
  resumes from the cache: its KV and conv states; vLLM skips the cache for a request that asks for prompt
  logprobs, so the comparison is on what is decoded).
split: prefix caching off; the whole prompt prefilled as two forwards split where the cached run resumed, then the
  same 24 tokens decoded.
`report` compares graphs with eager and cached with split: the same kernels on the same splits must give the same
bits, so any difference is state the cache or the graphs did not carry.
"""
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

K = 20


def table(entries):
    return [None if e is None else {str(t): float(v.logprob) for t, v in e.items()} for e in entries]


def main():
    ids_path, out, mode = sys.argv[1:4]
    if mode == "report":
        r = json.load(open(out))
        rep = {}
        if "graphs" in r and "eager" in r:
            g, e = r["graphs"], r["eager"]
            same_tokens = g["tokens"] == e["tokens"]
            steps = [i for i, (a, b) in enumerate(zip(g["logprobs"], e["logprobs"])) if a != b]
            rep["graphs_vs_eager"] = {"same_tokens": same_tokens, "steps": len(g["tokens"]),
                                      "steps_not_bitwise": len(steps), "first": steps[:5]}
        if "cached" in r and "split" in r:
            c, s = r["cached"], r["split"]
            diff = [i for i, (a, b) in enumerate(zip(c["logprobs"], s["logprobs"])) if a != b]
            rep["cached_vs_split"] = {"num_cached_tokens": c["num_cached_tokens"],
                                      "same_tokens": c["tokens"] == s["tokens"], "steps": len(c["tokens"]),
                                      "steps_not_bitwise": len(diff), "first": diff[:5]}
        print(json.dumps(rep, indent=1))
        return
    from vllm import LLM, SamplingParams
    ids = torch.load(ids_path)["ids"].tolist()
    res = json.load(open(out)) if os.path.exists(out) else {}
    if mode in ("graphs", "eager"):
        llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.92,
                  enforce_eager=mode == "eager", max_num_seqs=4, max_num_batched_tokens=2048,
                  enable_prefix_caching=False, limit_mm_per_prompt={"image": 0})
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=48, temperature=0, logprobs=K,
                                                                    ignore_eos=True))[0].outputs[0]
        res[mode] = {"tokens": list(o.token_ids), "logprobs": table(o.logprobs)}
    elif mode == "cached":
        llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.92,
                  enforce_eager=True, max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=True,
                  limit_mm_per_prompt={"image": 0})
        llm.generate([{"prompt_token_ids": ids[:1536]}], SamplingParams(max_tokens=1, temperature=0))
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=24, temperature=0, logprobs=K,
                                                                    ignore_eos=True))[0]
        res["cached"] = {"num_cached_tokens": o.num_cached_tokens, "tokens": list(o.outputs[0].token_ids),
                         "logprobs": table(o.outputs[0].logprobs)}
        print("num_cached_tokens", o.num_cached_tokens)
    elif mode == "split":
        hit = res["cached"]["num_cached_tokens"]
        assert hit > 0, "the cached run hit nothing"
        llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.92,
                  enforce_eager=True, max_num_seqs=4, max_num_batched_tokens=hit, enable_prefix_caching=False,
                  limit_mm_per_prompt={"image": 0})
        assert len(ids) - hit <= hit
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=24, temperature=0, logprobs=K,
                                                                    ignore_eos=True))[0]
        res["split"] = {"tokens": list(o.outputs[0].token_ids), "logprobs": table(o.outputs[0].logprobs)}
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
