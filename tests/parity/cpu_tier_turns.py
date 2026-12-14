"""What the CPU tier (the B200's, D21, D36) resumes of a finished turn, and whether it resumes it bit for bit.

    python3 cpu_tier_turns.py            (on the HP, in the dev container, the GPU free; --shm-size 8g)

For several turn shapes (a prompt of P tokens, G generated):
  A  under salt A: turn 1; its stores let finish; the GPU's prefix cache emptied (the tier kept); turn 2 (turn 1's
     prompt and output and new tokens) resumes from the tier;
  B  under salt B: turn 1 again (greedy: the same tokens, the same bits); turn 2 at once resumes from the GPU's cache.
Reported: each turn 2's hit against floor((P + G - 1) / 64) * 64, the turn's last aligned position (patch 17 makes the
GPU resume there; this says whether the tier does), and whether A's 16 greedy tokens and their top-20 logprobs equal
B's bit for bit: the tier carried every group's state (full attention, the 1,024-token windows, the conv states, each
loop pass's) exactly as the GPU held it.
"""
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def table(entries):
    return [None if e is None else {str(t): float(v.logprob) for t, v in e.items()} for e in entries]


def main():
    from vllm import LLM, SamplingParams

    llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.88, enforce_eager=True,
              max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=True, kv_offloading_size=4,
              kv_offloading_backend="native", limit_mm_per_prompt={"image": 0})
    tok = llm.get_tokenizer()
    text = " ".join(f"Record {i}: the value of item {i} is {i * 37 % 1009}." for i in range(900))
    base = tok.encode(text)
    sp2 = SamplingParams(max_tokens=16, temperature=0, logprobs=20, ignore_eos=True)
    rows = []
    for n, (p, g) in enumerate(((1000, 300), (1500, 129), (2048, 700), (1234, 64), (960, 2))):
        prompt = [200001 + n % 3] + base[n * 7: n * 7 + p - 1]
        res = {}
        for salt in ("A", "B"):
            key = f"{salt}-{n}-{time.time()}"
            o1 = llm.generate([{"prompt_token_ids": prompt, "cache_salt": key}],
                              SamplingParams(max_tokens=g, temperature=0, ignore_eos=True))[0]
            out = list(o1.outputs[0].token_ids)
            turn2 = prompt + out + base[3000:3040]
            if salt == "A":
                for _ in range(4):
                    llm.generate([{"prompt_token_ids": [200001, 200008, 13 + n], "cache_salt": key + "x"}],
                                 SamplingParams(max_tokens=2, temperature=0))
                    time.sleep(0.5)
                assert llm.reset_prefix_cache(reset_connector=False), "the GPU's prefix cache was not emptied"
            o2 = llm.generate([{"prompt_token_ids": turn2, "cache_salt": key}], sp2)[0]
            res[salt] = {"out": out, "hit": o2.num_cached_tokens, "tokens": list(o2.outputs[0].token_ids),
                         "logprobs": table(o2.outputs[0].logprobs)}
        a, b = res["A"], res["B"]
        row = {"prompt": p, "generated": len(a["out"]), "turn_end": (p + len(a["out"]) - 1) // 64 * 64,
               "prompt_end": (p - 1) // 64 * 64, "tier_hit": a["hit"], "gpu_hit": b["hit"],
               "same_turn1": a["out"] == b["out"], "tokens_equal": a["tokens"] == b["tokens"],
               "logprobs_bitwise": a["logprobs"] == b["logprobs"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps({"turns": len(rows),
                      "tier_resumed_to_turn_end": sum(r["tier_hit"] == r["turn_end"] for r in rows),
                      "gpu_resumed_to_turn_end": sum(r["gpu_hit"] == r["turn_end"] for r in rows),
                      "bitwise": sum(r["logprobs_bitwise"] and r["tokens_equal"] for r in rows)}))


if __name__ == "__main__":
    main()
