"""How the native CPU tier stores Inkling's groups: each group's chunk geometry, and the chunks one prompt takes."""
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch


def main():
    from vllm import LLM, SamplingParams
    ids = torch.load(sys.argv[1])["ids"].tolist()
    llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.88, enforce_eager=True,
              max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=True, kv_offloading_size=4,
              kv_offloading_backend="native", limit_mm_per_prompt={"image": 0})
    core = llm.llm_engine.engine_core.engine_core
    sched = core.scheduler
    conn = sched.connector
    cs = getattr(conn, "connector_scheduler", None)
    print("connector", type(conn).__name__, "scheduler side", type(cs).__name__)

    cfg = getattr(cs, "config", None)
    for g in []:
        print("group", {k: getattr(g, k) for k in vars(g) if not k.startswith("_")} if hasattr(g, "__dict__") else g)
    mgr = getattr(cs, "manager", None)
    print("manager", type(mgr).__name__, "chunks", mgr._num_chunks, "free", mgr._get_num_free_chunks())
    for n in (1536, 1024):
        llm.generate([{"prompt_token_ids": ids[:n]}], SamplingParams(max_tokens=1, temperature=0))
        for _ in range(3):
            llm.generate([{"prompt_token_ids": [200001, 200008, 13]}], SamplingParams(max_tokens=2))
            time.sleep(0.5)
        print(f"after {n}-token prompt: free {mgr._get_num_free_chunks()} used {mgr._num_chunks - mgr._get_num_free_chunks()} "
              f"evictable {mgr._num_evictable_cache_chunks} pending {mgr._num_write_pending_chunks}")


if __name__ == "__main__":
    main()
