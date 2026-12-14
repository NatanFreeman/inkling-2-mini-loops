# SPDX-License-Identifier: Apache-2.0
"""kv_scope retention (vllm/v1/core/kv_scope_retention.py) on Inkling 2's cache geometry.

The manager is vLLM's own KVCacheManager; requests are driven as the scheduler drives them (a prefill, then one token a
step, the last sampled token never computed). Every block's content is simulated: which request wrote which token
positions into it. A hit is correct only if every block it serves holds, for its index, the KV of exactly the tokens
the new request has there."""

from __future__ import annotations

import random

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request, RequestStatus

FULL, SWA, CONV = 64, 64, 16  # block sizes: full attention, the 1,024-token windows, the conv states
HASH_BLOCK = 16


def group(names: list[str], block_size: int, manager_config) -> KVCacheGroup:
    spec = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    return KVCacheGroup(dict.fromkeys(names, spec), manager_config, block_size)


def config(num_blocks: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        # As the server runs: vLLM's default (CacheConfig), sparse sliding-window retention.
        prefix_cache_retention_interval=0,
        kv_cache_groups=[
            group(["global"], FULL, FullAttentionManager.config()),
            group(["local"], SWA, SlidingWindowManager.config(sliding_window=1024)),
            group(["conv"], CONV, SlidingWindowManager.config(sliding_window=4)),
            group(["local.pass1"], SWA, SlidingWindowManager.config(sliding_window=1024)),
            group(["conv.pass1"], CONV, SlidingWindowManager.config(sliding_window=4)),
        ],
    )


class Sim:
    def __init__(self, retention: bool = True, num_blocks: int = 6000):
        init_none_hash(sha256)
        self.m = KVCacheManager(
            config(num_blocks), max_model_len=1 << 17, scheduler_block_size=64, hash_block_size=HASH_BLOCK
        )
        if not retention:
            self.m.retention = None
            for manager in self.m.coordinator.single_type_managers:
                manager.on_blocks_releasing = manager.on_blocks_released = None
        self.hasher = get_request_block_hasher(HASH_BLOCK, sha256)
        # (group, block_id) -> {position: prefix hash of the KV written there}
        self.content: dict[tuple[int, int], dict[int, int]] = {}
        self.prefix: dict[str, list[int]] = {}
        self.n = 0

    def request(self, tokens: list[int], scope: str | None, salt: str = "s") -> Request:
        self.n += 1
        params = SamplingParams(max_tokens=1 << 16)
        params.update_from_generation_config({}, eos_token_id=None)
        return Request(
            request_id=f"r{self.n}",
            prompt_token_ids=list(tokens),
            sampling_params=params,
            pooling_params=None,
            cache_salt=salt,
            block_hasher=self.hasher,
            session_id=scope,
        )

    def _prefix(self, req: Request) -> list[int]:
        """ph[t]: a hash of tokens 0..t, what the KV at position t depends on."""
        ph = self.prefix.setdefault(req.request_id, [])
        ids = req.all_token_ids
        while len(ph) < len(ids):
            ph.append(hash((ph[-1] if ph else 0, ids[len(ph)])))
        return ph

    def _write(self, req: Request, start: int, end: int) -> None:
        ph = self._prefix(req)
        for g, manager in enumerate(self.m.coordinator.single_type_managers):
            bs = manager.block_size
            blocks = manager.req_to_blocks[req.request_id]
            for t in range(start, end):
                block = blocks[t // bs]
                assert not block.is_null, f"group {g} token {t} has no block"
                self.content.setdefault((g, block.block_id), {})[t] = ph[t]

    def _held(self, req: Request) -> dict[int, set[int]]:
        return {
            g: {b.block_id for b in m.req_to_blocks.get(req.request_id, ()) if not b.is_null}
            for g, m in enumerate(self.m.coordinator.single_type_managers)
        }

    def _fresh(self, req: Request, before: dict[int, set[int]], hit: dict[int, set[int]]) -> None:
        """A block newly allocated to a request (not one it held, not a hit) holds nothing it can serve."""
        for g, ids in self._held(req).items():
            for block_id in ids - before.get(g, set()) - hit.get(g, set()):
                self.content.pop((g, block_id), None)

    def check_hit(self, req: Request, blocks, num_hit: int) -> None:
        ph = self._prefix(req)
        for g, group_blocks in enumerate(blocks.blocks):
            bs = self.m.coordinator.single_type_managers[g].block_size
            for i, block in enumerate(group_blocks):
                if block.is_null:
                    continue
                assert (i + 1) * bs <= num_hit
                written = self.content.get((g, block.block_id), {})
                for t in range(i * bs, (i + 1) * bs):
                    assert written.get(t) == ph[t], f"group {g} block {i} position {t}: not this prefix's KV"
        # Every group serves what a resumed forward reads: all of full attention, each window's tail.
        for g, manager in enumerate(self.m.coordinator.single_type_managers):
            group_blocks = blocks.blocks[g]
            bs = manager.block_size
            if num_hit == 0:
                continue
            window = getattr(manager.manager_config.params, "sliding_window", None)
            first = 0 if window is None else max(0, num_hit - (window - 1)) // bs
            for i in range(first, num_hit // bs):
                assert not group_blocks[i].is_null, f"group {g} block {i} missing at hit {num_hit}"

    def run(self, req: Request, output: list[int], chunk: int = 1024) -> int:
        """Admit, prefill in chunks, decode ``output`` (the last token never computed), finish. Returns the hit."""
        blocks, num_hit, _ = self.m.get_computed_blocks(req)
        self.check_hit(req, blocks, num_hit)
        hit_ids = {g: {b.block_id for b in bl if not b.is_null} for g, bl in enumerate(blocks.blocks)}
        req.num_computed_tokens = 0
        first = True
        while req.num_computed_tokens < req.num_prompt_tokens:
            before = self._held(req)
            if first:
                n = min(chunk, req.num_prompt_tokens - num_hit)
                assert self.m.allocate_slots(req, n, num_hit, blocks) is not None
                req.num_computed_tokens = num_hit
                first = False
            else:
                n = min(chunk, req.num_prompt_tokens - req.num_computed_tokens)
                assert self.m.allocate_slots(req, n) is not None
            self._fresh(req, before, hit_ids)
            self._write(req, req.num_computed_tokens, req.num_computed_tokens + n)
            req.num_computed_tokens += n
        for token in output:
            req.append_output_token_ids(token)
            if token is output[-1]:
                break
            before = self._held(req)
            assert self.m.allocate_slots(req, 1) is not None
            self._fresh(req, before, hit_ids)
            self._write(req, req.num_computed_tokens, req.num_computed_tokens + 1)
            req.num_computed_tokens += 1
        req.status = RequestStatus.FINISHED_STOPPED
        self.m.free(req)
        return num_hit


def tokens(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1000, 50000) for _ in range(n)]


@pytest.mark.parametrize("seed", range(40))
def test_next_turn_resumes_at_the_last_aligned_position(seed: int) -> None:
    rng = random.Random(seed)
    for retention in (True, False):
        sim = Sim(retention)
        rng2 = random.Random(seed)
        p = rng2.choice([rng2.randrange(70, 3000), 64 * rng2.randrange(2, 40)])
        g = rng2.choice([rng2.randrange(1, 2000), 64 * rng2.randrange(1, 20) + rng2.choice([-1, 0, 1, 3, 4, 63])])
        g = max(g, 1)
        prompt, out = tokens(rng2, p), tokens(rng2, g)
        sim.run(sim.request(prompt, "line"), out)
        computed = p + g - 1
        turn2 = prompt + out + tokens(rng2, 37)
        hit = sim.run(sim.request(turn2, "line"), tokens(rng2, 5))
        if retention:
            assert hit == computed // 64 * 64, (p, g, hit)
        else:
            # Without retention vLLM main keeps a prompt's windows to its end, a block-aligned end included (0.34.0
            # stopped one block short of it): never past what the prompt itself computed.
            assert hit <= p // 64 * 64, (p, g, hit)


def test_concurrent_lines_under_pressure() -> None:
    """Many lines of work, turns interleaved in a small pool: every hit is correct content, the queue stays whole,
    and a line's next turn resumes at its last aligned position whenever its blocks survived."""
    rng = random.Random(7)
    sim = Sim(num_blocks=1500)
    lines = {f"line{i}": tokens(rng, rng.randrange(100, 2500)) for i in range(12)}
    resumed = 0
    for _ in range(80):
        scope = rng.choice(list(lines))
        history = lines[scope]
        out = tokens(rng, rng.randrange(1, 700))
        hit = sim.run(sim.request(history, scope), out)
        if hit == (len(history) - 1) // 64 * 64:
            resumed += 1
        lines[scope] = history + out + tokens(rng, rng.randrange(5, 200))
        pool = sim.m.block_pool
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    assert resumed > 0
    retention = sim.m.retention
    assert not retention.tails and not retention.kept and not retention.admitted


@pytest.mark.parametrize("seed", range(40))
def test_nothing_unreachable_is_hashed_or_retained(seed: int) -> None:
    """After one turn, every sliding-window block in the line's retained context is in a window a hit can end at (the
    prompt's replay boundary or the turn's last aligned position); a sliding-window block holding a hash outside them
    (a tail kept while the turn might have ended at an earlier boundary) is ahead of every retained block in the free
    queue, to be reused first."""
    rng = random.Random(seed)
    sim = Sim()
    p = rng.choice([rng.randrange(70, 3000), 64 * rng.randrange(2, 40)])
    g = max(1, rng.choice([rng.randrange(1, 2000), 64 * rng.randrange(1, 20) + rng.choice([-1, 0, 1, 3, 4, 63])]))
    sim.run(sim.request(tokens(rng, p), "line"), tokens(rng, g))
    managers = sim.m.coordinator.single_type_managers
    retention = sim.m.retention

    def reachable(group: int, index: int) -> bool:
        manager = managers[group]
        return any(index in retention._window(manager, b) for b in (p - 1, p + g - 1))

    windows = {m.kv_cache_group_id for m in retention.windows}
    queue, position, block = sim.m.block_pool.free_block_queue, {}, None
    block = queue.fake_free_list_head.next_free_block
    while block is not None and block is not queue.fake_free_list_tail:
        position[block.block_id] = len(position)
        block = block.next_free_block
    retained = {block.block_id for block, _ in retention.records["line"]}
    first_retained = min(position[i] for i in retained)
    for block in sim.m.block_pool.blocks:
        if block.block_hash is None:
            continue
        group = int.from_bytes(block.block_hash[-4:], "big")
        if group in windows:
            index = block.block_hash_num_tokens // managers[group].block_size - 1
            if not reachable(group, index):
                assert block.block_id not in retained
                assert position[block.block_id] < first_retained, f"group {group} block {index} not demoted ({p}, {g})"
    for block, block_hash in retention.records["line"]:
        group = int.from_bytes(block_hash[-4:], "big")
        if group in windows:
            index = block.block_hash_num_tokens // managers[group].block_size - 1
            assert reachable(group, index), f"group {group} block {index} retained, unreachable ({p}, {g})"
