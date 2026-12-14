"""transformers 5.24.1's Inkling2Loop attention forward, written out with the queries in blocks so that long prompts
fit: the same modules (projections, short convs, L2 clips, log scale, relative position bias, sinks, gated output)
in the same order, with the bias, mask and scores formed per query block. `check()` holds it to the module itself.
"""
import torch
import torch.nn.functional as F


def attention_blocked(attn, x_q, x_k, x_v, position_ids, block=512):
    """`attn` an Inkling2Loop{Sliding,Full}Attention; x_* (1, T, D); returns (1, T, D) as attn.forward does."""
    T = x_q.shape[1]
    q = attn.q_proj(x_q, position_ids)                                   # (1, H, T, d)
    k = attn.k_proj(x_k, cache=None, conv_mask=None, position_ids=position_ids)
    v = attn.v_proj(x_v, cache=None, conv_mask=None, position_ids=position_ids)
    groups = attn.num_key_value_groups
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    rpb = attn.relative_position_bias
    rel = rpb.linear(x_q).view(*x_q.shape[:-1], rpb.num_heads, -1)
    rel = rpb.norm(rel, position_ids)
    # (1, T, H, d_rel); each block's relative logits (rel @ proj, row by row) are formed in the loop, so a long
    # prompt never holds the whole (1, H, T, R) tensor (2.7 GB at 55,000 tokens).
    sinks = attn.sink_proj(x_q).transpose(1, 2).unsqueeze(-1)            # (1, H, T, 1)
    window = attn.sliding_window
    out = torch.empty(1, attn.num_heads, T, v.shape[-1], dtype=q.dtype, device=q.device)
    kv_pos = torch.arange(T, device=q.device)
    for a in range(0, T, block):
        b = min(T, a + block)
        qpos = torch.arange(a, b, device=q.device)
        dist = qpos[:, None] - kv_pos[None, :]                           # (Tq, T)
        scores = torch.matmul(q[:, :, a:b], k.transpose(2, 3)) * attn.scaling
        gather = dist.clamp(0, rpb.rel_extent - 1).expand(1, attn.num_heads, -1, -1)
        bias = (rel[:, a:b] @ rpb.proj).transpose(1, 2).gather(-1, gather)
        bias = bias.masked_fill((dist < 0) | (dist >= rpb.rel_extent), 0.0)
        scores = scores + bias
        allowed = dist >= 0
        if window is not None:
            allowed &= dist < window
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        comb = torch.cat([scores, sinks[:, :, a:b]], dim=-1).float()
        probs = F.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
        out[:, :, a:b] = torch.matmul(probs, v)
    out = out.transpose(1, 2).reshape(1, T, -1).contiguous()
    return attn.o_proj(out, x_q)
