"""Per-position view of a teacher-forced comparison: each position's error over all layer visits, by its offset in
its chunk and by prompt/decode, so that a fault at schedule boundaries (conv or KV state handed between forwards)
shows where an average would hide it.

    python3 compare_positions.py <vllm.pt> <ref.pt> <chunk> [<num_prompt_tokens>]
"""
import sys

import torch


def main():
    a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
    chunk = int(sys.argv[3])
    n_prompt = int(sys.argv[4]) if len(sys.argv) > 4 else None
    ahs = a["hidden_states"]
    bhs = b["hidden_states"][1:] if len(b["hidden_states"]) == 49 else b["hidden_states"]
    err = torch.stack([((x.double() - y.double()).norm(dim=-1) / y.double().norm(dim=-1)) for x, y in zip(ahs, bhs)])
    per_pos = err.mean(0)  # mean over visits
    T = per_pos.shape[0]
    t = torch.arange(T)
    print(f"positions {T}, forwards {a.get('forwards')}, mean {per_pos.mean():.3e}")
    off = t % chunk
    for lo, hi in ((0, 1), (1, 4), (4, 16), (16, chunk)):
        m = (off >= lo) & (off < hi) & ((t < n_prompt) if n_prompt else torch.ones_like(t, dtype=torch.bool))
        if m.any():
            print(f"  prompt offset in chunk [{lo},{hi}): {int(m.sum()):5d} positions, mean {per_pos[m].mean():.3e} "
                  f"max {per_pos[m].max():.3e}")
    if n_prompt:
        d = t >= n_prompt
        print(f"  decode positions: {int(d.sum())}, mean {per_pos[d].mean():.3e} max {per_pos[d].max():.3e}")
        p = (t < n_prompt) & (t >= n_prompt - 256)
        print(f"  last 256 prompt positions: mean {per_pos[p].mean():.3e} max {per_pos[p].max():.3e}")
    worst = per_pos.topk(8)
    print("  worst positions:", [(int(i), round(float(v), 4)) for v, i in zip(worst.values, worst.indices)])


if __name__ == "__main__":
    main()
