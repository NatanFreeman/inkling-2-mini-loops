"""Why does a prefix not hit? Logs each spec group's answer in the hybrid coordinator's hit search."""
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch


def main():
    from vllm.v1.core import kv_cache_coordinator as kc
    orig = kc.HybridKVCacheCoordinator.find_longest_cache_hit

    def logged(self, block_hashes, max_cache_hit_length):
        print(f"[hit] {len(block_hashes)} hashes (hash block {self.hash_block_size}, scheduler block "
              f"{self.scheduler_block_size}, partial {self.enable_partial_hash_hits}), max {max_cache_hit_length}")
        for spec, group_ids, manager_cls, _ in self.attention_groups:
            m = self.single_type_managers[group_ids[0]]
            blocks, n = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes, max_length=max_cache_hit_length, kv_cache_group_ids=group_ids,
                block_pool=m.block_pool, kv_cache_spec=spec, drop_eagle_block=False,
                alignment_tokens=self._cache_hit_alignment_tokens, dcp_world_size=m.dcp_world_size,
                pcp_world_size=m.pcp_world_size)
            print(f"[hit]   {type(spec).__name__} window={getattr(spec, 'sliding_window', None)} "
                  f"block={spec.block_size} groups={len(group_ids)} -> {n}")
        r = orig(self, block_hashes, max_cache_hit_length)
        print(f"[hit] reconciled {r[1]}")
        return r

    kc.HybridKVCacheCoordinator.find_longest_cache_hit = logged
    from vllm import LLM, SamplingParams
    ids = torch.load(sys.argv[1])["ids"].tolist()
    llm = LLM(model="/models/Inkling-2-Mini", max_model_len=4096, gpu_memory_utilization=0.92, enforce_eager=True,
              max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0})
    llm.generate([{"prompt_token_ids": ids[:1536]}], SamplingParams(max_tokens=1, temperature=0))
    o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0))[0]
    print("num_cached_tokens", o.num_cached_tokens)


if __name__ == "__main__":
    main()
