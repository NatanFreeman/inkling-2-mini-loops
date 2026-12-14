"""Load Inkling-2-Mini in the workspace vLLM and generate greedily (dev smoke test)."""
import os, sys, time
from vllm import LLM, SamplingParams

eager = os.environ.get("EAGER", "1") == "1"
t = time.time()
llm = LLM(model="/models/Inkling-2-Mini", max_model_len=int(os.environ.get("MAXLEN", 8192)),
          gpu_memory_utilization=float(os.environ.get("GPU_UTIL", 0.85)), enforce_eager=eager,
          max_num_seqs=4, max_num_batched_tokens=int(os.environ.get("MNBT", 2048)), limit_mm_per_prompt={"image": 0}, enable_prefix_caching=False)
print(f"load {time.time()-t:.1f}s", flush=True)
msgs = [[{"role": "user", "content": "What is 84 * 3 / 2? Answer briefly."}]]
sp = SamplingParams(temperature=0.0, max_tokens=int(os.environ.get("MAXTOK", 200)))
t = time.time()
out = llm.chat(msgs, sp, chat_template_kwargs={"reasoning_effort": "low"})
for o in out:
    print(repr(o.prompt[-200:]) if o.prompt else None)
    print("TOKENS", list(o.outputs[0].token_ids)[:80])
    print("TEXT", repr(o.outputs[0].text))
print(f"gen {time.time()-t:.1f}s")
