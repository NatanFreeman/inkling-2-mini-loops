"""The CPU KV tier (the B200's, D21) against the GPU, bit for bit, on the RTX 5090 with a small tier.

    python3 cpu_tier.py <ids.pt> <out.json> tier|split|report

tier: vLLM's native CPU offloading (4 GiB), prefix caching on: the first 1,536 tokens alone (their KV stored to the
  tier), the GPU's prefix cache emptied (the tier kept), then the whole prompt decoding 24 tokens: whatever hits now
  hits in the CPU tier and is loaded back to the GPU.
split: no tier, no prefix caching; the whole prompt prefilled as two forwards split where the tier's hit ended, then
  the same 24 tokens decoded.
The same kernels on the same splits must give the same bits: a difference is state the tier did not carry exactly
(any of Inkling's groups: full attention, the sliding windows, the conv states, each loop pass's).
"""
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

K = 20


def table(entries):
    return [None if e is None else {str(t): float(v.logprob) for t, v in e.items()} for e in entries]


def main():
    ids_path, out, mode = sys.argv[1:4]
    res = json.load(open(out)) if os.path.exists(out) else {}
    if mode == "report":
        t, s = res["tier"], res["split"]
        diff = [i for i, (a, b) in enumerate(zip(t["logprobs"], s["logprobs"])) if a != b]
        print(json.dumps({"num_cached_tokens": t["num_cached_tokens"], "same_tokens": t["tokens"] == s["tokens"],
                          "steps": len(t["tokens"]), "steps_not_bitwise": len(diff), "first": diff[:5]}, indent=1))
        sys.exit(0 if not diff and t["tokens"] == s["tokens"] and t["num_cached_tokens"] > 0 else 1)
    from vllm import LLM, SamplingParams
    ids = torch.load(ids_path)["ids"].tolist()
    sp = SamplingParams(max_tokens=24, temperature=0, logprobs=K, ignore_eos=True)
    if mode == "tier":
        llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.88,
                  enforce_eager=True, max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=True,
                  kv_offloading_size=4, kv_offloading_backend="native", limit_mm_per_prompt={"image": 0})
        llm.generate([{"prompt_token_ids": ids[:1536]}], SamplingParams(max_tokens=1, temperature=0))
        # The stores are asynchronous: a few short steps let them complete before the GPU's cache is emptied.
        for _ in range(4):
            llm.generate([{"prompt_token_ids": [200001, 200008, 13]}], SamplingParams(max_tokens=2, temperature=0))
            time.sleep(0.5)
        assert llm.reset_prefix_cache(reset_connector=False), "the GPU's prefix cache was not emptied"
        o = llm.generate([{"prompt_token_ids": ids}], sp)[0]
        res["tier"] = {"num_cached_tokens": o.num_cached_tokens, "tokens": list(o.outputs[0].token_ids),
                       "logprobs": table(o.outputs[0].logprobs)}
        print("num_cached_tokens", o.num_cached_tokens)
    elif mode == "split":
        hit = res["tier"]["num_cached_tokens"]
        assert hit > 0, "the tier hit nothing"
        llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.88,
                  enforce_eager=True, max_num_seqs=4, max_num_batched_tokens=hit, enable_prefix_caching=False,
                  limit_mm_per_prompt={"image": 0})
        assert len(ids) - hit <= hit
        o = llm.generate([{"prompt_token_ids": ids}], sp)[0]
        res["split"] = {"tokens": list(o.outputs[0].token_ids), "logprobs": table(o.outputs[0].logprobs)}
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
