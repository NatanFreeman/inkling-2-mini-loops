"""Teacher-forced attention: the reference attention module of each layer visit on vLLM's own normalized q/k/v
inputs for that visit, against vLLM's attention output (the gated output projection, before the short conv).

    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity python3 ref_attn.py <vllm.pt> <mode bf16|oracle>
"""
import sys

import torch

from ref_attn_blocked import attention_blocked
from ref_model import load_reference

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")


import os
BLOCKED = os.environ.get("BLOCKED") == "1"
CHECK_BLOCKED = os.environ.get("CHECK_BLOCKED") == "1"
BLOCK = int(os.environ.get("BLOCK", "512"))  # queries a block; 128 keeps a 90,000-token visit's scores near 1 GB
# Error by position range: below 8,192 (no log scaling), then doubling ranges to the prompt's end.
EDGES = (0, 8192, 16384, 32768, 65536, 131072)


def main():
    cap = torch.load(sys.argv[1])
    mode = sys.argv[2]
    dtype = torch.float32 if mode == "oracle" else torch.bfloat16
    model, cfg = load_reference(dtype, exact_functions=mode == "oracle", round_bf16=mode != "oracle")
    if BLOCKED:
        # Only each visit's attention is run: the rest of the model (its experts most of the GPU) waits on the CPU, so a
        # 90,000-token visit's q/k/v and scores fit.
        model.cpu()
        torch.cuda.empty_cache()
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance
    T = next(x for x in cap["attn"] if x is not None)[1].shape[0]
    emb = torch.zeros(1, T, cfg.hidden_size, dtype=dtype, device="cuda")
    pos = torch.arange(T, device="cuda")[None]
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos}
    if BLOCKED and not CHECK_BLOCKED:
        masks = rel = {"full_attention": None, "sliding_attention": None}
    else:
        masks = {"full_attention": create_causal_mask(**mk),
                 "sliding_attention": create_sliding_window_causal_mask(**mk)}
        rel = {"full_attention": get_relative_distance(emb, None, is_sliding=False),
               "sliding_attention": get_relative_distance(emb, None, is_sliding=True)}
    order = cap["visit_order"]
    print(f"{'visit':>5} {'layer':>9} {'relL2':>10} {'maxabs':>10} {'bf16eq':>8} {'|v|rms':>9}")
    worst = 0.0
    for v, ((L, p), item) in enumerate(zip(order, cap["attn"])):
        if item is None:
            continue
        inputs, vout = item
        layer = model.model.layers[L]
        kind = layer.attention_type
        xs = [t.to("cuda", dtype)[None] for t in inputs]
        q, k, vv = (xs * 3)[:3] if len(xs) == 1 else xs
        with torch.no_grad():
            if BLOCKED:
                layer.self_attn.cuda()
                out = attention_blocked(layer.self_attn, q, k, vv, pos, block=BLOCK)
                layer.self_attn.cpu()
            else:
                out, _ = layer.self_attn(hidden_states=q, key_hidden_states=k, value_hidden_states=vv,
                                         attention_mask=masks[kind], relative_distance=rel[kind], conv_mask=None,
                                         cache=None, position_ids=pos)
            if CHECK_BLOCKED:
                ref, _ = layer.self_attn(hidden_states=q, key_hidden_states=k, value_hidden_states=vv,
                                         attention_mask=masks[kind], relative_distance=rel[kind], conv_mask=None,
                                         cache=None, position_ids=pos)
                blk = attention_blocked(layer.self_attn, q, k, vv, pos)
                print(f"      blocked vs module: relL2 {((blk - ref).norm() / ref.norm()).item():.3e}")
        b = out[0].double().cpu()
        del xs, q, k, vv, out
        torch.cuda.empty_cache()
        a = vout.double()
        rl = ((a - b).norm() / b.norm()).item()
        worst = max(worst, rl)
        eq = (a.to(torch.bfloat16) == b.to(torch.bfloat16)).double().mean().item()
        print(f"{v:5d} {str((L, p)):>9} {rl:10.3e} {(a - b).abs().max().item():10.3e} {eq:8.4f} "
              f"{a.pow(2).mean().sqrt().item():9.4f}", flush=True)
        if T > 8192:
            e = (a - b).norm(dim=-1) / b.norm(dim=-1)
            ranges = [(lo, min(hi, T)) for lo, hi in zip(EDGES, EDGES[1:]) if lo < T]
            print("      by position: " + "  ".join(f"[{lo},{hi}) mean {e[lo:hi].mean():.3e} max {e[lo:hi].max():.3e}"
                                                    for lo, hi in ranges))
    print(f"worst relL2 {worst:.3e}")


if __name__ == "__main__":
    main()
