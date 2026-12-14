"""Training L17 + L23 heads 12-17 against loops, in PyTorch on the reference model (2026-12-08).

Run in the server's image, transformers 5.24.1 (the reference) first on the path:
    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity:/repo/tests/likelihood python3 train_heads.py check \
        <mined.json> <out.json>

The model is the parity reference (`tests/parity/ref_model.py`: transformers' Inkling2Loop with the checkpoint's
weights), with three changes so that a 50-95k-token context and a batch of replies fit and train on one 32 GB GPU:
  - experts (`FastExperts`): the checkpoint's quantized weights dequantized per expert to bf16 (exact: e2m1 or e4m3
    times a block scale fits bf16) and multiplied in bf16; activations quantized as declared by TML's own kernels
    (NVFP4 fouroversix_mae per token, or MXFP8), with a straight-through gradient. QATExperts evaluates the same
    operands in fp64; the difference is the GEMMs' accumulation and rounding.
  - attention (`attn_forward`): queries in blocks against keys in two kinds of range: those at least `rel_extent`
    back (no position bias, never masked: plain dot products) and the near ones (bias, causal mask, window), so a
    block never forms the whole (T, T) bias. Keys and values of earlier tokens come from a `PrefixCache`, which also
    holds the short convolutions' last inputs; the context runs once without gradients in chunks into the cache,
    then replies run as a batch with gradients against it.
  - trainable: fp32 offsets on heads 12-17 of L17 and L23 only (query rows, output gate rows, output projection
    columns, sink rows, relative-position rows); every other weight is frozen. L17's offsets act in all three passes
    (the loop layers share weights). MODE "off" is the training target: those heads' output projection columns 0,
    the edit the sweep chose (probe.py's OFF).

check: (1) TML's quantization kernels against qat.py's specification; (2) cached + chunked against one whole forward;
(3) this path against the reference (QATExperts, `ref_attn_blocked`); (4) gradients reach only the offsets; (5) time
and peak memory of the context and of reply batches on the longest mined context.
"""
from __future__ import annotations

import json
import math
import sys
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from qat import dequant_mxfp8_weight, dequant_nvfp4_weight, mxfp8_dequant_act, nvfp4_dequant_act
from ref_model import load_reference

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

LAYERS, HEADS, HD, DREL = (17, 23), range(12, 18), 128, 16
MODE = {"m": "student"}          # "student" (offsets on), "base" (checkpoint weights), "off" (target: heads off)
IMPL = {"ref": False, "ref_attn": False, "ref_moe": False, "ckpt": True, "score_bytes": 256 << 20}
BF = torch.bfloat16


# ---------------------------------------------------------------- experts

def _kernels():
    try:
        from vllm.models.inkling2.nvidia.ops.mxfp8 import mxfp8_quantize
        from vllm.models.inkling2.nvidia.ops.nvfp4 import nvfp4_quantize
        return nvfp4_quantize, mxfp8_quantize
    except Exception as e:  # noqa: BLE001
        print("TML kernels unavailable, quantizing with qat.py:", repr(e), flush=True)
        return None, None


NVFP4_Q, MXFP8_Q = _kernels()


def quant_act(x: torch.Tensor, nvfp4: bool):
    """Rows of bf16 `x` quantized as declared -> (bf16 values without the per-row factor, per-row factor or None).
    NVFP4: e2m1 * e4m3 block scale (exact in bf16), factor amax / 1536. MXFP8: e4m3 * 2^e (exact in bf16)."""
    if nvfp4:
        if NVFP4_Q is None:
            amax = x.float().abs().amax(-1)
            return (nvfp4_dequant_act(x.float(), torch.float32) / (amax / 1536.0)[:, None]).to(BF), amax / 1536.0
        v, s, amax = NVFP4_Q(x.contiguous())
        return dequant_nvfp4_weight(v, s, BF), amax / 1536.0
    if MXFP8_Q is None:
        return mxfp8_dequant_act(x.float(), torch.float32).to(BF), None
    v, s = MXFP8_Q(x.contiguous())
    return dequant_mxfp8_weight(v, s, BF), None


class QLinear(torch.autograd.Function):
    """One expert GEMM: (q @ W^T) * scale in fp32, q the quantized input without its per-row factor (bf16, exact),
    W the expert's dequantized weight, scale = per-row factor * outer scale. The product is formed in fp32 (TF32 off)
    and rounded by the caller once, as QATExperts rounds the exact product once: the experts' activations are
    quantized again downstream (e2m1 has one mantissa bit), so an extra bf16 rounding here would flip codes and
    grow through the layers. Backward: straight through the quantization (q * factor taken as x), so
    dx = dy @ W * outer; W is dequantized again rather than kept."""

    @staticmethod
    def forward(ctx, x, q, scale, experts, name, e):
        ctx.experts, ctx.name, ctx.e = experts, name, e
        return (q.float() @ experts.weight(name, e).float().T) * scale

    @staticmethod
    def backward(ctx, dy):
        dx = None
        if ctx.needs_input_grad[0]:
            W = ctx.experts.weight(ctx.name, ctx.e)
            dx = ((dy * ctx.experts.outer[ctx.name][ctx.e]).to(BF) @ W).to(BF)
        return dx, None, None, None, None, None


class FastExperts(torch.nn.Module):
    def __init__(self, ref):
        super().__init__()
        self.ref = ref
        self.t, self.nvfp4 = ref.t, ref.nvfp4
        self.gate_cap, self.up_cap = ref.gate_cap, ref.up_cap
        E = ref.num_experts
        self.outer = {}
        for n in ("w13", "w2"):
            if self.nvfp4:
                den = self.t[f"{n}_weight_outer_scale_denominator"].float().reshape(())
                self.outer[n] = (self.t[f"{n}_weight_amax"].float().reshape(E) / den).tolist()
            else:
                self.outer[n] = [1.0] * E

    def weight(self, n, e):
        t = self.t
        if self.nvfp4:
            return dequant_nvfp4_weight(t[f"{n}_weight"][e], t[f"{n}_weight_scale"][e], BF)
        return dequant_mxfp8_weight(t[f"{n}_weight"][e], t[f"{n}_weight_scale"][e], BF)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if IMPL["ref"] or IMPL["ref_moe"]:
            return self.ref(hidden_states, top_k_index, top_k_weights)
        x = hidden_states.to(BF).contiguous()
        T, H = x.shape
        k = top_k_index.shape[1]
        with torch.no_grad():
            xq, xf = quant_act(x, self.nvfp4)
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=len(self.outer["w13"])).tolist()
        downs, start = [], 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            f = order[start:start + c]
            start += c
            tok, slot = f // k, f % k
            o13 = self.outer["w13"][e]
            gu = QLinear.apply(x[tok], xq[tok], o13 if xf is None else xf[tok][:, None] * o13, self, "w13", e)
            gu = gu.to(BF)
            g, u = gu[:, 0::2].float(), gu[:, 1::2].float()   # the checkpoint interleaves gate and up rows
            y = ((self.gate_cap * torch.tanh(g / self.gate_cap)) * torch.sigmoid(g)) * (
                self.up_cap * torch.tanh(u / self.up_cap))
            y = (y * top_k_weights[tok, slot].float()[:, None]).to(BF).contiguous()
            with torch.no_grad():
                yq, yf = quant_act(y.detach(), self.nvfp4)
            o2 = self.outer["w2"][e]
            d = QLinear.apply(y, yq, o2 if yf is None else yf[:, None] * o2, self, "w2", e)
            downs.append(d.to(BF))
        sorted_out = torch.cat(downs, 0)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        out = sorted_out[inv].view(T, k, H).float().sum(1)    # deterministic (checkpoint recomputes it)
        return out.to(BF).to(hidden_states.dtype)


# ---------------------------------------------------------------- cache and attention

class PrefixCache:
    """Per layer visit (layer_idx + cache_offset): keys and values of the tokens so far (sliding layers: the last
    `window`), and the last inputs of each short convolution. `append`: calls add their tokens (batch 1, the
    context in chunks); otherwise the cache is read only (a batch of replies after the same context)."""

    def __init__(self, window):
        self.layers = [None] * 48   # the text model adds the loop copies only to a cache of 24 layers
        self.kv, self.conv, self.append, self.window = {}, {}, True, window

    def get_conv_state(self, layer_idx, state_idx=0):
        return None

    def is_recording_past(self, layer_idx):
        return False

    def update_conv_state(self, context, layer_idx, state_idx=0, conv_kernel_size=4, **kw):
        key = (layer_idx, state_idx)
        tail = self.conv.get(key)
        full = context if tail is None else torch.cat(
            [tail.to(context.dtype).expand(context.shape[0], -1, -1), context], -1)
        if self.append:
            self.conv[key] = full[..., -(conv_kernel_size - 1):].detach().clone()
        return full

    def add(self, L, k, v, start, sliding):
        if not self.append:
            return
        old = self.kv.get(L)
        K, V, s = (k, v, start) if old is None else (torch.cat([old[0], k], 2), torch.cat([old[1], v], 2), old[2])
        if sliding and K.shape[2] > self.window:
            s += K.shape[2] - self.window
            K, V = K[:, :, -self.window:].contiguous(), V[:, :, -self.window:].contiguous()
        self.kv[L] = (K.detach(), V.detach(), s)

    def nbytes(self):
        return sum(K.numel() * K.element_size() * 2 for K, _, _ in self.kv.values())


def _qk(qg, K):
    """qg (B, KVH, M, d) @ K (1 or B, KVH, n, d)^T without expanding a shared K over the batch."""
    if K.shape[0] == 1 and qg.shape[0] > 1:
        B, KVH, M, d = qg.shape
        x = qg.permute(1, 0, 2, 3).reshape(KVH, B * M, d) @ K[0].transpose(1, 2)
        return x.view(KVH, B, M, -1).permute(1, 0, 2, 3)
    return qg @ K.transpose(2, 3)


def _pv(p, V):
    if V.shape[0] == 1 and p.shape[0] > 1:
        B, KVH, M, n = p.shape
        x = p.permute(1, 0, 2, 3).reshape(KVH, B * M, n) @ V[0]
        return x.view(KVH, B, M, -1).permute(1, 0, 2, 3)
    return p @ V


def _block(attn, qmin, parts, qb, relb, sinkb):
    """One query block (positions qmin .. qmin + nq - 1) against every key range in `parts` [(K, V, start)]:
    `ref_attn_blocked`'s scores, bias, masks, sink and softmax, with the far keys (at least rel_extent back: bias 0,
    never masked in full attention, always masked in sliding) as plain dot products."""
    B, H, nq, d = qb.shape
    G = attn.num_key_value_groups
    KVH = H // G
    rpb = attn.relative_position_bias
    R, W = rpb.rel_extent, attn.sliding_window
    qmax = qmin + nq - 1
    qg = qb.reshape(B, KVH, G * nq, d)
    qpos = torch.arange(qmin, qmax + 1, device=qb.device)
    proj = None
    scores, values = [], []
    for K, V, s in parts:
        n = K.shape[2]
        nn_ = min(n, max(0, qmax - s + 1))           # keys at or before the last query
        nf = min(nn_, max(0, qmin - R - s + 1))      # keys at least R before the first query
        if W is None and nf > 0:
            sc = _qk(qg, K[:, :, :nf]) * attn.scaling
            scores.append(sc.reshape(B, H, nq, nf))
            values.append(V[:, :, :nf])
        if nn_ > nf:
            sc = (_qk(qg, K[:, :, nf:nn_]) * attn.scaling).reshape(B, H, nq, nn_ - nf)
            dist = qpos[:, None] - torch.arange(s + nf, s + nn_, device=qb.device)[None, :]
            if proj is None:
                proj = (relb @ rpb.proj).transpose(1, 2)                          # (B, H, nq, R)
            bias = proj.gather(-1, dist.clamp(0, R - 1).expand(B, H, -1, -1))
            sc = sc + bias.masked_fill((dist < 0) | (dist >= R), 0.0)
            allowed = dist >= 0
            if W is not None:
                allowed &= dist < W
            scores.append(sc.masked_fill(~allowed, torch.finfo(sc.dtype).min))
            values.append(V[:, :, nf:nn_])
    sizes = [x.shape[-1] for x in scores]
    probs = F.softmax(torch.cat(scores + [sinkb], -1).float(), -1)[..., :-1].to(qb.dtype)
    out = None
    for p, V in zip(probs.split(sizes, -1), values):
        # bf16 probabilities (as the reference), products and sum over the key ranges in fp32, one rounding: the
        # reference's single matmul over all keys accumulates in fp32 and rounds once.
        o = _pv(p.reshape(B, KVH, G * nq, -1).float(), V)
        out = o if out is None else out + o
    return out.reshape(B, H, nq, d).to(qb.dtype)


def attn_forward(self, hidden_states, key_hidden_states=None, value_hidden_states=None, attention_mask=None,
                 relative_distance=None, conv_mask=None, cache=None, cache_offset=0, position_ids=None, **kw):
    xk = hidden_states if key_hidden_states is None else key_hidden_states
    xv = hidden_states if value_hidden_states is None else value_hidden_states
    if IMPL["ref"] or IMPL["ref_attn"]:
        from ref_attn_blocked import attention_blocked
        return attention_blocked(self, hidden_states, xk, xv, position_ids, block=64), None
    B, T, _ = hidden_states.shape
    q = self.q_proj(hidden_states, position_ids)
    k = self.k_proj(xk, cache=cache, conv_mask=None, cache_offset=cache_offset, position_ids=position_ids)
    v = self.v_proj(xv, cache=cache, conv_mask=None, cache_offset=cache_offset, position_ids=position_ids)
    rpb = self.relative_position_bias
    rel = rpb.norm(rpb.linear(hidden_states).view(B, T, rpb.num_heads, -1), position_ids)
    sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
    L = self.layer_idx + cache_offset
    start = int(position_ids[0, 0])
    parts = []
    if cache is not None and L in cache.kv:
        parts.append(cache.kv[L])
    parts.append((k, v, start))
    parts_f = [(K_, V_.float(), s_) for K_, V_, s_ in parts]
    nkeys = sum(p[0].shape[2] for p in parts) if self.sliding_window is None else 2 * self.sliding_window
    bq = max(1, min(T, IMPL["score_bytes"] // (B * self.num_heads * nkeys * 4)))
    outs = []
    for a in range(0, T, bq):
        b = min(T, a + bq)
        fn = partial(_block, self, start + a, parts_f)
        args = (q[:, :, a:b], rel[:, a:b], sinks[:, :, a:b])
        grad = torch.is_grad_enabled() and (q.requires_grad or rel.requires_grad)
        outs.append(checkpoint(fn, *args, use_reentrant=False) if grad and IMPL["ckpt"] else fn(*args))
    out = torch.cat(outs, 2)
    if cache is not None:
        cache.add(L, k, v, start, self.sliding_window is not None)
    out = out.transpose(1, 2).reshape(B, T, -1)
    return self.o_proj(out, hidden_states), None


# ---------------------------------------------------------------- trainable offsets

class HeadOffset:
    """fp32 offset on a slice (rows or columns) of a frozen linear's weight, applied in MODE "student"."""

    def __init__(self, name, lin, rows=None, cols=None, off_zero=False):
        self.name, self.lin, self.rows, self.cols, self.off_zero = name, lin, rows, cols, off_zero
        W = lin.weight
        shape = (rows.stop - rows.start, W.shape[1]) if rows else (W.shape[0], cols.stop - cols.start)
        self.delta = torch.zeros(shape, dtype=torch.float32, device=W.device, requires_grad=True)
        lin.forward = self.forward

    def weight(self):
        W, m = self.lin.weight, MODE["m"]
        if m == "base" or (m == "off" and not self.off_zero):
            return W
        r, c = self.rows, self.cols
        if m == "off":
            piece = torch.zeros_like(W[r] if r else W[:, c])
        else:
            piece = ((W[r] if r else W[:, c]).float() + self.delta).to(W.dtype)
        if r:
            return torch.cat([W[:r.start], piece, W[r.stop:]], 0)
        return torch.cat([W[:, :c.start], piece, W[:, c.stop:]], 1)

    def forward(self, x):
        return F.linear(x, self.weight())


def add_offsets(model):
    offs = []
    h0, h1 = HEADS.start, HEADS.stop
    for L in LAYERS:
        a = model.model.layers[L].self_attn
        offs += [HeadOffset(f"L{L}.q", a.q_proj.linear, rows=slice(h0 * HD, h1 * HD)),
                 HeadOffset(f"L{L}.gate", a.o_proj.gate_proj, rows=slice(h0 * HD, h1 * HD)),
                 HeadOffset(f"L{L}.o", a.o_proj.linear, cols=slice(h0 * HD, h1 * HD), off_zero=True),
                 HeadOffset(f"L{L}.sink", a.sink_proj, rows=slice(h0, h1)),
                 HeadOffset(f"L{L}.rel", a.relative_position_bias.linear, rows=slice(h0 * DREL, h1 * DREL))]
    return offs


# ---------------------------------------------------------------- model

def _ckpt_forward(orig):
    def fwd(*a, **kw):
        if torch.is_grad_enabled() and IMPL["ckpt"]:
            return checkpoint(orig, *a, use_reentrant=False, **kw)
        return orig(*a, **kw)
    return fwd


def load():
    model, cfg = load_reference(BF, round_bf16=True, functions="torch")
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        layer.self_attn.forward = partial(attn_forward, layer.self_attn)
        layer.mlp.experts = FastExperts(layer.mlp.experts)
        layer.forward = _ckpt_forward(layer.forward)
    mm = model.model
    mm.message_input.forward = _ckpt_forward(mm.message_input.forward)
    mm.final_input.forward = _ckpt_forward(mm.final_input.forward)
    import transformers.models.inkling2_loop.modeling_inkling2_loop as m
    m.create_causal_mask = m.create_sliding_window_causal_mask = lambda **kw: None
    m.create_recurrent_attention_mask = lambda **kw: None
    m.get_relative_distance = lambda *a, **kw: None
    return model, cfg


def hidden(model, ids, start, cache):
    """Final hidden states (B, T, D) of `ids` (B, T) at positions start.., against and into `cache`."""
    pos = torch.arange(start, start + ids.shape[1], device=ids.device)[None]
    return model.model(input_ids=ids, position_ids=pos, cache=cache, use_cache=False).last_hidden_state


def prefill(model, ids, cfg, chunk=8192):
    """The context `ids` (list) into a new cache, in chunks, without gradients."""
    cache = PrefixCache(cfg.sliding_window_size)
    t = torch.tensor(ids, device="cuda")[None]
    with torch.no_grad():
        for a in range(0, t.shape[1], chunk):
            hidden(model, t[:, a:a + chunk], a, cache)
    cache.append = False
    return cache


def logprobs(model, h):
    return torch.log_softmax(model.logit_softcap(model.lm_head(h).float()), -1)


def topk_targets(model, h, k=32):
    """Per position of h (N, D): the top-k token ids, their logprobs and the logprob of everything else."""
    lp = logprobs(model, h)
    v, i = lp.topk(k, -1)
    rest = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-6))
    return i, v, rest


def kl_to(model, h, tgt, w):
    """sum_n w_n KL(target_n || model_n) over the target's top k and the rest, h (N, D); tgt = (ids, logprobs,
    rest logprob[, repeat token, unlikelihood weight]). Where an unlikelihood weight is given, that position adds
    u_n * -log(1 - model_n(repeat token)) (u > 0 only where the target itself would continue a repetition; w is 0
    there)."""
    i, v, rest = tgt[:3]
    lp = logprobs(model, h)
    ls = lp.gather(-1, i)
    ls_rest = torch.log1p(-ls.exp().sum(-1).clamp(max=1 - 1e-6))
    p, pr = v.float().exp(), rest.float().exp()
    kl = (p * (v.float() - ls)).sum(-1) + pr * (rest.float() - ls_rest)
    tot = (kl * w).sum()
    if len(tgt) > 3:
        rep, u = tgt[3], tgt[4]
        lr = lp.gather(-1, rep.clamp_min(0)[:, None])[:, 0].clamp(max=math.log(1 - 1e-6))
        tot = tot + (-torch.log1p(-lr.exp()) * u).sum()
    return tot


def chunked_loss(model, h, tgt, w, chunk=512):
    tot = 0.0
    for a in range(0, h.shape[0], chunk):
        sl = slice(a, a + chunk)
        part = tuple(x[sl] for x in tgt)
        if torch.is_grad_enabled():
            tot = tot + checkpoint(kl_to, model, h[sl], part, w[sl], use_reentrant=False)
        else:
            tot = tot + kl_to(model, h[sl], part, w[sl])
    return tot


# ---------------------------------------------------------------- check

def sync():
    torch.cuda.synchronize()
    return time.time()


def gib(x):
    return round(x / 2**30, 2)


def check(mined_path, out_path):
    rep = {}
    # (1) TML's kernels against qat.py's specification, on rows like the experts' inputs.
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(4096, 2304, device="cuda", generator=g) * torch.rand(4096, 1, device="cuda", generator=g) * 3
         ).to(BF)
    for name, nv in (("nvfp4", True), ("mxfp8", False)):
        q, f = quant_act(x, nv)
        mine = q.float() * (f[:, None] if f is not None else 1.0)
        spec = (nvfp4_dequant_act(x.float(), torch.float32) if nv else mxfp8_dequant_act(x.float(), torch.float32))
        rep[f"kernel_vs_spec_{name}"] = {"mismatch_frac": float((mine != spec).float().mean()),
                                         "max_abs": float((mine - spec).abs().max())}
    print(rep, flush=True)

    model, cfg = load()
    offs = add_offsets(model)
    print("loaded; GPU allocated", gib(torch.cuda.memory_allocated()), "GiB", flush=True)
    mined = json.load(open(mined_path))
    ctxs = sorted(mined.values(), key=lambda v: len(v["prompt_ids"]))
    ids = ctxs[len(ctxs) // 2]["prompt_ids"]
    MODE["m"] = "base"

    # (2) cached + chunked == one forward: 4096 tokens whole, against 3583 in chunks of 1000 then 512 as a batch of 2.
    n, p = 4096, 3583
    t = torch.tensor(ids[:n], device="cuda")[None]
    with torch.no_grad():
        whole = logprobs(model, hidden(model, t, 0, PrefixCache(cfg.sliding_window_size))[0, p:n - 1])
        cache = prefill(model, ids[:p], cfg, chunk=1000)
        rep2 = hidden(model, t[:, p:n - 1].expand(2, -1), p, cache)
        cached = logprobs(model, rep2[0])
        cached_b1 = logprobs(model, rep2[1])
    tgt = t[0, p + 1:n]

    def cmp(a, b):
        la, lb = a.gather(-1, tgt[:, None])[:, 0], b.gather(-1, tgt[:, None])[:, 0]
        kl = (a.exp() * (a - b)).sum(-1)
        return {"mean_abs_dlp": float((la - lb).abs().mean()), "max_abs_dlp": float((la - lb).abs().max()),
                "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
                "argmax_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean())}
    rep["cached_vs_whole"] = cmp(whole, cached)
    rep["batch_rows_equal"] = float((cached - cached_b1).abs().max())
    print("cached_vs_whole", rep["cached_vs_whole"], "batch rows max diff", rep["batch_rows_equal"], flush=True)

    # (3) this path against the reference (QATExperts in fp64, ref_attn_blocked), same 4096 tokens, no cache.
    IMPL["ref"] = True
    with torch.no_grad():
        t0 = sync()
        ref = logprobs(model, hidden(model, t, 0, None)[0, p:n - 1])
        rep["ref_seconds_4096"] = round(sync() - t0, 1)
    IMPL["ref"] = False
    rep["fast_vs_reference"] = cmp(ref, whole)
    print("fast_vs_reference", rep["fast_vs_reference"], flush=True)
    del whole, cached, cached_b1, ref, cache, rep2
    torch.cuda.empty_cache()

    # (4) + (5) on the longest mined context: context into the cache (three of them: target, base, student), then
    # replies of 600 tokens as batches, loss = KL to the target's top 32 per token, backward.
    ids = ctxs[-1]["prompt_ids"]
    rep["long_context_tokens"] = len(ids)
    R = 600
    reply = torch.tensor(ids[len(ids) // 2:len(ids) // 2 + R], device="cuda")   # stand-in reply tokens
    caches = {}
    for m in ("off", "base"):
        MODE["m"] = m
        torch.cuda.reset_peak_memory_stats()
        t0 = sync()
        caches[m] = prefill(model, ids[:-1], cfg)
        rep[f"prefill_{m}"] = {"seconds": round(sync() - t0, 1), "peak_gib": gib(torch.cuda.max_memory_allocated()),
                               "cache_gib": gib(caches[m].nbytes())}
        print(m, rep[f"prefill_{m}"], flush=True)
    inp = torch.cat([torch.tensor(ids[-1:], device="cuda"), reply[:-1]])
    with torch.no_grad():
        MODE["m"] = "off"
        h = hidden(model, inp[None], len(ids) - 1, caches.pop("off"))[0]
        tgt_off = topk_targets(model, h)
        MODE["m"] = "base"
        h = hidden(model, inp[None], len(ids) - 1, caches["base"])[0]
        rep["kl_off_vs_base_on_reply"] = float(chunked_loss(model, h, tgt_off, torch.ones(R, device="cuda")) / R)
    MODE["m"] = "student"
    cache = caches.pop("base")   # offsets are zero: the student's context cache is the base's
    rep["batches"] = {}
    for B in (1, 4, 8):
        for o in offs:
            o.delta.grad = None
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = sync()
            h = hidden(model, inp[None].expand(B, -1), len(ids) - 1, cache)
            t1 = sync()
            tg = tuple(x.repeat(B, *([1] * (x.dim() - 1))) for x in tgt_off)
            loss = chunked_loss(model, h.reshape(B * R, -1), tg, torch.ones(B * R, device="cuda")) / (B * R)
            loss.backward()
            t2 = sync()
            rep["batches"][B] = {"fwd_s": round(t1 - t0, 1), "loss_bwd_s": round(t2 - t1, 1),
                                 "peak_gib": gib(torch.cuda.max_memory_allocated()), "loss": float(loss),
                                 "grad_norm": {o.name: float(o.delta.grad.norm()) for o in offs}}
        except torch.OutOfMemoryError as e:
            rep["batches"][B] = {"oom": str(e)[:200]}
            h = loss = None
            torch.cuda.empty_cache()
        print(B, rep["batches"][B], flush=True)
        h = loss = None
    rep["frozen_params_with_grad"] = sum(p.grad is not None for p in model.parameters())
    json.dump(rep, open(out_path, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


def debug2(mined_path, n="2048"):
    """Per layer visit: relative difference of each visit's output, this path against the reference; and how far
    the reference moves from itself under a perturbation of rounding size (run twice; experts' sums in another
    order), to tell a bug (a jump at one visit) from amplification (growth from rounding level)."""
    n = int(n)
    model, cfg = load()
    mined = json.load(open(mined_path))
    ids = sorted(mined.values(), key=lambda v: len(v["prompt_ids"]))[len(mined) // 2]["prompt_ids"][:n]
    t = torch.tensor(ids, device="cuda")[None]
    MODE["m"] = "base"
    p = n // 2
    tgt = t[0, p + 1:n]
    outs = []
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda mod, a, kw_out, i=i: outs.append((i, kw_out.detach().float().clone()))
                                    if REC["on"] else None)

    def run(**flags):
        IMPL.update({"ref": False, "ref_attn": False, "ref_moe": False}); IMPL.update(flags)
        outs.clear()
        with torch.no_grad():
            lp = logprobs(model, hidden(model, t, 0, None)[0, p:n - 1])
        return lp, list(outs)

    def kl(a, b):
        la, lb = a.gather(-1, tgt[:, None])[:, 0], b.gather(-1, tgt[:, None])[:, 0]
        return "mean|dlp| %.4f meanKL %.5f maxKL %.3f" % (float((la - lb).abs().mean()),
                                                       float((a.exp() * (a - b)).sum(-1).mean()),
                                                       float((a.exp() * (a - b)).sum(-1).max()))

    def per_visit(x, y):
        return " ".join("%d:%.1e" % (i, float((a - b).norm() / a.norm())) for (i, a), (_, b) in zip(x, y))
    REC["on"] = True
    ref1, o_ref1 = run(ref=True)
    ref2, o_ref2 = run(ref=True)
    print("ref vs ref again   ", kl(ref1, ref2), flush=True)
    print("  per visit", per_visit(o_ref1, o_ref2), flush=True)
    del o_ref2
    ma, o_ma = run(ref_moe=True)
    print("ref vs my attn only", kl(ref1, ma), flush=True)
    print("  per visit", per_visit(o_ref1, o_ma), flush=True)
    del o_ma
    mm, o_mm = run(ref_attn=True)
    print("ref vs my moe only ", kl(ref1, mm), flush=True)
    print("  per visit", per_visit(o_ref1, o_mm), flush=True)
    del o_mm
    mine, o_mine = run()
    print("ref vs mine        ", kl(ref1, mine), flush=True)
    print("  per visit", per_visit(o_ref1, o_mine), flush=True)
    del o_mine
    REC["on"] = False
    IMPL["score_bytes"] = 128 << 20
    mine2, _ = run()
    print("mine vs mine (blocks halved)", kl(mine, mine2), flush=True)
    IMPL["score_bytes"] = 256 << 20


REC = {"on": False}


def debug3(mined_path):
    """The cache and the gradients, checked where the model's amplification of rounding cannot hide a bug:
    (1) per layer visit, the reply positions' outputs with the context cached in chunks against one whole forward
    (a wrong position, convolution tail or key range shows at the first visits as an O(1) difference; rounding
    shows as 1e-3); (2) QLinear's backward against the dense straight-through formula; (3) gradients with
    checkpointing on and off."""
    model, cfg = load()
    offs = add_offsets(model)
    mined = json.load(open(mined_path))
    ids = sorted(mined.values(), key=lambda v: len(v["prompt_ids"]))[len(mined) // 2]["prompt_ids"]
    MODE["m"] = "base"
    outs = []
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda mod, a, o, i=i: outs.append((i, o.detach().float().clone()))
                                    if REC["on"] else None)
    n, p = 3072, 2560
    t = torch.tensor(ids[:n], device="cuda")[None]
    with torch.no_grad():
        REC["on"] = True; outs.clear()
        hidden(model, t, 0, None)
        whole = [(i, o[:, p:]) for i, o in outs]
        REC["on"] = False
        cache = prefill(model, ids[:p], cfg, chunk=700)
        REC["on"] = True; outs.clear()
        hidden(model, t[:, p:].expand(2, -1), p, cache)
        cached = [(i, o[:1]) for i, o in outs]
        REC["on"] = False
    print("cache per visit (reply positions):", " ".join(
        "%d:%.1e" % (i, float((a - b).norm() / a.norm())) for (i, a), (_, b) in zip(whole, cached)), flush=True)
    print("  first reply position only:", " ".join(
        "%d:%.1e" % (i, float((a[:, :1] - b[:, :1]).norm() / a[:, :1].norm()))
        for (i, a), (_, b) in list(zip(whole, cached))[:8]), flush=True)
    del whole, cached, outs[:]

    # (2) QLinear backward
    ex = model.model.layers[3].mlp.experts
    x = (torch.randn(64, 2304, device="cuda") * 0.5).to(BF).requires_grad_(True)
    q, f = quant_act(x.detach(), ex.nvfp4)
    o13 = ex.outer["w13"][5]
    y = QLinear.apply(x, q, f[:, None] * o13, ex, "w13", 5)
    r = torch.randn_like(y)
    (y * r).sum().backward()
    W = ex.weight("w13", 5).float()
    expect = (r * o13) @ W
    print("QLinear dx rel err %.2e; forward vs dequantized x @ W^T rel err %.2e" % (
        float((x.grad.float() - expect).norm() / expect.norm()),
        float((y - (q.float() * f[:, None]) @ W.T * o13).norm() / y.norm())), flush=True)

    # (3) gradients with and without checkpointing: context 2560, two replies of 256
    reply = torch.tensor(ids[p:p + 256], device="cuda")
    MODE["m"] = "off"
    with torch.no_grad():
        c_off = prefill(model, ids[:p], cfg)
        h = hidden(model, reply[None], p, c_off)[0]
        tg = topk_targets(model, h)
    MODE["m"] = "student"
    c = prefill(model, ids[:p], cfg)
    grads = {}
    for ck in (True, False):
        IMPL["ckpt"] = ck
        for o in offs:
            o.delta.grad = None
        torch.cuda.reset_peak_memory_stats()
        h = hidden(model, reply[None].expand(2, -1), p, c)
        tg2 = tuple(x.repeat(2, *([1] * (x.dim() - 1))) for x in tg)
        loss = chunked_loss(model, h.reshape(512, -1), tg2, torch.ones(512, device="cuda")) / 512
        loss.backward()
        grads[ck] = [o.delta.grad.clone() for o in offs]
        print("ckpt", ck, "loss %.5f" % float(loss), "peak", gib(torch.cuda.max_memory_allocated()), flush=True)
    IMPL["ckpt"] = True
    for o, a, b in zip(offs, grads[True], grads[False]):
        print("  %-9s |g| %.3e  rel diff ckpt on/off %.1e" % (o.name, float(a.norm()),
                                                            float((a - b).norm() / a.norm())), flush=True)


def debug4(mined_path):
    """Per reply position: layer 0's attention and MLP outputs and the first visits, cached (batch 1 and 2) against
    whole; and gradients with checkpointing on and off on a small case."""
    model, cfg = load()
    offs = add_offsets(model)
    mined = json.load(open(mined_path))
    ids = sorted(mined.values(), key=lambda v: len(v["prompt_ids"]))[len(mined) // 2]["prompt_ids"]
    MODE["m"] = "base"
    rec = []
    L0 = model.model.layers[0]
    L0.self_attn.register_forward_hook(lambda m, a, o: rec.append(("attn0", o[0].detach().float().clone()))
                                       if REC["on"] else None)
    L0.mlp.register_forward_hook(lambda m, a, o: rec.append(("mlp0", o.detach().float().clone()))
                                 if REC["on"] else None)
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda m, a, o, i=i: rec.append((f"L{i}", o.detach().float().clone()))
                                    if REC["on"] else None)
    n, p = 3072, 2560
    t = torch.tensor(ids[:n], device="cuda")[None]

    def grab(fn):
        rec.clear(); REC["on"] = True
        with torch.no_grad():
            fn()
        REC["on"] = False
        return list(rec)[:10]
    whole = grab(lambda: hidden(model, t, 0, None))
    whole = [(k, o[:, p:]) for k, o in whole]
    with torch.no_grad():
        cache = prefill(model, ids[:p], cfg, chunk=700)
    for B in (1, 2):
        got = grab(lambda: hidden(model, t[:, p:].expand(B, -1), p, cache))
        print("batch", B, flush=True)
        for (k, a), (_, b) in zip(whole, got):
            b = b[:1]
            e = (a - b)[0].norm(dim=-1) / a[0].norm(dim=-1)
            print("  %-6s per position rel err: median %.1e  p99 %.1e  max %.1e at %d" % (
                k, float(e.median()), float(e.quantile(0.99)), float(e.max()), int(e.argmax())), flush=True)
    # blocks only: whole forward with the query blocks halved, same layer outputs
    IMPL["score_bytes"] = 128 << 20
    half = grab(lambda: hidden(model, t, 0, None))
    IMPL["score_bytes"] = 256 << 20
    print("whole, query blocks halved", flush=True)
    for (k, a), (_, b) in zip(whole, half):
        b = b[:, p:]
        e = (a - b)[0].norm(dim=-1) / a[0].norm(dim=-1)
        print("  %-6s per position rel err: median %.1e  p99 %.1e  max %.1e at %d" % (
            k, float(e.median()), float(e.quantile(0.99)), float(e.max()), int(e.argmax())), flush=True)
    del cache
    torch.cuda.empty_cache()
    p2 = 1024
    reply = torch.tensor(ids[p2:p2 + 64], device="cuda")
    MODE["m"] = "off"
    with torch.no_grad():
        h = hidden(model, reply[None], p2, prefill(model, ids[:p2], cfg))[0]
        tg = topk_targets(model, h)
    MODE["m"] = "student"
    c = prefill(model, ids[:p2], cfg)
    grads = {}
    for ck in (True, False):
        IMPL["ckpt"] = ck
        for o in offs:
            o.delta.grad = None
        h = hidden(model, reply[None], p2, c)
        loss = chunked_loss(model, h[0], tg, torch.ones(64, device="cuda")) / 64
        loss.backward()
        grads[ck] = [o.delta.grad.clone() for o in offs]
        print("ckpt", ck, "loss %.6f" % float(loss), flush=True)
    IMPL["ckpt"] = True
    for o, a, b in zip(offs, grads[True], grads[False]):
        print("  %-9s |g| %.3e  rel diff ckpt on/off %.1e" % (o.name, float(a.norm()),
                                                            float((a - b).norm() / a.norm())), flush=True)


# ---------------------------------------------------------------- data, targets, training

LOOP_TASKS = ("scriggo-method-declarations", "anko-default-function-arguments", "dynamodb-toolbox-lazy-recursive",
              "koota-query-predicates", "koota-pair-relation-tracking", "oxvg-structural-selector-preservation",
              "valibot-recursive-schema-composition")
HOLD = ("oxvg-structural-selector-preservation", "valibot-recursive-schema-composition")   # evaluation only
MAX_CLEAN, MAX_CLEAN_HELD, B_TRAIN = 40, 8, 4


def task_of(name):
    """Task of a mining record: mined contexts carry it; the sweep's prompts are named by a prefix of it."""
    stem = name[:-2] if name[-2:] in ("-0", "-1") else name
    for t in LOOP_TASKS:
        if t.startswith(stem):
            return t
    for t in LOOP_TASKS:
        if t.split("-")[0] == stem.split("-")[0]:
            return t
    return name


def repeat_positions(s, copies=6):
    """Positions i of s inside a degenerate repetition from its second copy on: s[i] == s[i - L] along a run that
    reaches `copies` copies of an L-token unit, L in 3..8 (probe.py's is_loop rule)."""
    pos, n = set(), len(s)
    for L in range(3, 9):
        i = L
        while i < n:
            if s[i] != s[i - L]:
                i += 1
                continue
            j = i
            while j < n and s[j] == s[j - L]:
                j += 1
            if j - i >= (copies - 1) * L:
                pos.update(range(i, j))
            i = j + 1
    return pos


def repeat_runs(s, copies=6):
    """As repeat_positions, with each position's run: {i: (first position of the run's second copy, unit L)}."""
    runs, n = {}, len(s)
    for L in range(3, 9):
        i = L
        while i < n:
            if s[i] != s[i - L]:
                i += 1
                continue
            j = i
            while j < n and s[j] == s[j - L]:
                j += 1
            if j - i >= (copies - 1) * L:
                for k in range(i, j):
                    runs.setdefault(k, (i, L))
            i = j + 1
    return runs


UL_W, UL_COPIES = 0.5, 2   # unlikelihood weight, and how many copies after a repetition's first it acts on


def build_items(data="/data"):
    """Training and evaluation items from the mining screens (probe.py mine: 8 samples of 300 tokens per context by
    the unmodified model, and 8 with the heads off where 2 or more of the first 8 looped).
      loop: the unmodified model loops on 2+ of 8 -> its 8 samples and the heads-off model's 8, target the heads-off
            model (with the repeat token removed where that target would itself continue a repetition);
      clean: 0 of 8 loop -> 4 of its samples, target the unmodified model (it must not change there);
    contexts with 1 of 8 are left out. Items of the HOLD tasks are evaluation only."""
    import hashlib
    import os
    ctx = dict(json.load(open(f"{data}/mine/mined.json")))
    ctx.update(json.load(open(f"{data}/prompts-multi.json")))
    recs = {}
    for f in (f"{data}/edit/mine.jsonl", f"{data}/edit/mine-multi.jsonl"):
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                if "base_ids" in r:
                    recs[r["mine"]] = r
    items, clean = [], []
    for key, r in recs.items():
        task = r["task"] if r["task"] != key else task_of(key)   # the sweep's prompts are named, not tagged
        it = {"key": key, "task": task, "held": task in HOLD, "prompt": ctx[key]["prompt_ids"], "base_loops": r["base"]}
        if r["base"] >= 2 and "off_ids" in r:
            it.update(role="loop", seqs=r["base_ids"] + r["off_ids"], off_loops=r["off"])
            items.append(it)
        elif r["base"] == 0:
            it.update(role="clean", seqs=r["base_ids"][:4])
            clean.append(it)
    clean.sort(key=lambda it: hashlib.sha256(it["key"].encode()).hexdigest())
    items += [it for it in clean if not it["held"]][:MAX_CLEAN] + [it for it in clean if it["held"]][:MAX_CLEAN_HELD]
    return items


def safe(key):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in key)


def pad_batch(seqs, first):
    """Inputs [first] + s[:-1] padded to the longest (the padding is after each reply: causal, so harmless), the
    targets s padded with 0, and per position 1/0 for real/padding."""
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), first, dtype=torch.long)
    tgt = torch.zeros((len(seqs), L), dtype=torch.long)
    w = torch.zeros((len(seqs), L))
    for r, s in enumerate(seqs):
        inp[r, 1:len(s)] = torch.tensor(s[:-1])
        if len(s) < L:
            inp[r, len(s):] = s[-1]
        tgt[r, :len(s)] = torch.tensor(s)
        w[r, :len(s)] = 1.0
    return inp.cuda(), tgt.cuda(), w.cuda()


def targets(out_dir, data="/data", limit="0"):
    """Per item: the target model's top 32 at every reply position (heads-off model for loop items, the unmodified
    one for clean items), and the repeat token where the target would continue a repetition. One file per item;
    existing files are skipped (resumes)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    items = build_items(data)
    if int(limit):   # a smoke test: the first `limit` loop items and `limit` clean ones
        items = [it for it in items if it["role"] == "loop"][:int(limit)] + \
                [it for it in items if it["role"] == "clean"][:int(limit)]
    print(len(items), "items:", sum(it["role"] == "loop" and not it["held"] for it in items), "loop train,",
          sum(it["role"] == "loop" and it["held"] for it in items), "loop held,",
          sum(it["role"] == "clean" and not it["held"] for it in items), "clean train,",
          sum(it["role"] == "clean" and it["held"] for it in items), "clean held", flush=True)
    model, cfg = load()
    for it in items:
        path = os.path.join(out_dir, safe(it["key"]) + ".pt")
        if os.path.exists(path):
            continue
        t0 = time.time()
        MODE["m"] = "off" if it["role"] == "loop" else "base"
        P = it["prompt"]
        cache = prefill(model, P[:-1], cfg)
        tg = {"ids": [], "lp": [], "rest": [], "rep": []}
        n_rep = n_masked = 0
        for a in range(0, len(it["seqs"]), B_TRAIN):
            seqs = it["seqs"][a:a + B_TRAIN]
            inp, _, _ = pad_batch(seqs, P[-1])
            with torch.no_grad():
                h = hidden(model, inp, len(P) - 1, cache)
            for r, s in enumerate(seqs):
                i, v, rest = topk_targets(model, h[r, :len(s)])
                rep = torch.full((len(s),), -1, dtype=torch.long)
                if it["role"] == "loop":
                    top1 = i[:, 0].cpu()
                    for p_ in repeat_positions(s):
                        n_rep += 1
                        if int(top1[p_]) == s[p_]:
                            rep[p_] = s[p_]
                            n_masked += 1
                tg["ids"].append(i.int().cpu()); tg["lp"].append(v.cpu()); tg["rest"].append(rest.cpu())
                tg["rep"].append(rep)
        del cache
        torch.save({k: v for k, v in it.items()} | tg | {"n_rep": n_rep, "n_masked": n_masked}, path)
        print(it["key"], it["role"], "held" if it["held"] else "train", len(P), "tokens,", len(it["seqs"]), "seqs,",
              "repeat positions %d, target continues the repeat at %d" % (n_rep, n_masked),
              "%.0fs" % (time.time() - t0), flush=True)


def loss_weights(d, rows, w):
    """(KL weights, unlikelihood weights) per position of the rows, from the real-position mask w (CPU)."""
    u = torch.zeros_like(w)
    for k, r in enumerate(rows):
        s, rep = d["seqs"][r], d["rep"][r]
        if (rep >= 0).any():
            runs = repeat_runs(s)
            for p_ in (rep >= 0).nonzero()[:, 0].tolist():
                w[k, p_] = 0.0
                start, unit = runs[p_]
                if p_ < start + UL_COPIES * unit:
                    u[k, p_] = UL_W
    return w, u


def item_loss(model, d, cache, rows, grad):
    """Mean over the rows' real positions of KL(target || student)."""
    seqs = [d["seqs"][r] for r in rows]
    inp, _, w = pad_batch(seqs, d["prompt"][-1])
    L = inp.shape[1]

    def padded(x, fill, dtype):
        out = torch.full((len(rows), L, *x[0].shape[1:]), fill, dtype=dtype)
        for k, r in enumerate(rows):
            out[k, :x[r].shape[0]] = x[r]
        return out.cuda().reshape(len(rows) * L, *x[0].shape[1:])
    # Per position: KL to the target (weight 1), except where the target would itself continue a repetition (rep
    # >= 0): there unlikelihood of the repeat token within the run's first UL_COPIES copies after the first, and
    # nothing deeper in (the heads-off target continues almost every deep repeat: no signal to copy there).
    w, u = loss_weights(d, rows, w.cpu())
    w, u = w.cuda(), u.cuda()
    tgt = (padded(d["ids"], 0, torch.long), padded(d["lp"], 0.0, torch.float32),
           padded(d["rest"], -30.0, torch.float32), padded(d["rep"], -1, torch.long), u.reshape(-1))
    with torch.set_grad_enabled(grad):
        h = hidden(model, inp, len(d["prompt"]) - 1, cache)
        loss = chunked_loss(model, h.reshape(len(rows) * L, -1), tgt, w.reshape(-1)) / (w.sum() + u.sum())
    return loss


def train(targets_dir, out_dir, epochs="3", lr="3e-5"):
    """The offsets trained on the items' targets: per item, the student's context into the cache (no gradient,
    current offsets), then its replies in batches of 4, one AdamW step each. State saved after every item
    (resumes); after every epoch the loss on the held-out items."""
    import glob
    import os
    import random
    os.makedirs(out_dir, exist_ok=True)
    model, cfg = load()
    offs = add_offsets(model)
    for o in offs:
        W = o.lin.weight
        sl = W[o.rows] if o.rows else W[:, o.cols]
        print("%-9s slice %s std %.4f" % (o.name, tuple(sl.shape), float(sl.float().std())), flush=True)
    opt = torch.optim.AdamW([o.delta for o in offs], lr=float(lr), betas=(0.9, 0.99), weight_decay=0.0)
    files = sorted(glob.glob(os.path.join(targets_dir, "*.pt")))
    meta = {f: torch.load(f, weights_only=False) for f in files}
    train_f = [f for f in files if not meta[f]["held"]]
    held_f = [f for f in files if meta[f]["held"]]
    state_path = os.path.join(out_dir, "state.pt")
    epoch, pos, step = 0, 0, 0
    if os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        for o in offs:
            o.delta.data.copy_(st["deltas"][o.name])
        opt.load_state_dict(st["opt"])
        epoch, pos, step = st["epoch"], st["pos"], st["step"]
        print("resumed at epoch", epoch, "item", pos, "step", step, flush=True)
    log = open(os.path.join(out_dir, "train.jsonl"), "a")

    def evaluate(tag):
        MODE["m"] = "student"
        res = {}
        for f in held_f:
            d = meta[f]
            cache = prefill(model, d["prompt"][:-1], cfg)
            tot = 0.0
            for a in range(0, len(d["seqs"]), B_TRAIN):
                tot += float(item_loss(model, d, cache, list(range(a, min(len(d["seqs"]), a + B_TRAIN))), False))
            res[d["key"]] = (d["role"], tot / math.ceil(len(d["seqs"]) / B_TRAIN))
            del cache
        for role in ("loop", "clean"):
            v = [x for r, x in res.values() if r == role]
            if v:
                print(tag, "held-out", role, "KL %.4f over %d items" % (sum(v) / len(v), len(v)), flush=True)
        log.write(json.dumps({"eval": tag, "step": step, "items": res}) + "\n"); log.flush()

    if epoch == 0 and pos == 0 and step == 0:
        evaluate("start")
    while epoch < int(epochs):
        order = list(train_f)
        random.Random(epoch).shuffle(order)
        while pos < len(order):
            d = meta[order[pos]]
            t0 = time.time()
            MODE["m"] = "student"
            cache = prefill(model, d["prompt"][:-1], cfg)
            t1 = time.time()
            rows = list(range(len(d["seqs"])))
            random.Random(step).shuffle(rows)
            for a in range(0, len(rows), B_TRAIN):
                opt.zero_grad(set_to_none=True)
                loss = item_loss(model, d, cache, rows[a:a + B_TRAIN], True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_([o.delta for o in offs], 1.0)
                opt.step()
                step += 1
                rec = {"step": step, "epoch": epoch, "key": d["key"], "role": d["role"], "loss": float(loss.detach()),
                       "grad_norm": float(gn), "delta_norm": {o.name: float(o.delta.norm()) for o in offs}}
                log.write(json.dumps(rec) + "\n"); log.flush()
            del cache
            pos += 1
            torch.save({"deltas": {o.name: o.delta.detach().cpu() for o in offs}, "opt": opt.state_dict(),
                        "epoch": epoch, "pos": pos, "step": step}, state_path)
            print("epoch %d item %d/%d step %d %-5s loss %.4f |delta| %.3f  prefill %.0fs total %.0fs %s" % (
                epoch, pos, len(order), step, d["role"], float(loss),
                math.sqrt(sum(float(o.delta.norm()) ** 2 for o in offs)), t1 - t0, time.time() - t0, d["key"]),
                flush=True)
        epoch, pos = epoch + 1, 0
        torch.save({"deltas": {o.name: o.delta.detach().cpu() for o in offs}, "opt": opt.state_dict(),
                    "epoch": epoch, "pos": pos, "step": step}, state_path)
        export(out_dir, model, offs, tag=f"epoch{epoch}")
        evaluate(f"epoch{epoch}")


# ---------------------------------------------------------------- neurons (2026-12-09)
# A neuron: one of the 128 outputs of a head, i.e. one column of o_proj.linear (vLLM: wo_ud). Heads 12-17 of L17 and
# L23 give 2 x 768 = 1,536. A per-column scale s on o_proj.linear's input (the gated attention output) equals scaling
# that weight column; at s = 1 the model is the checkpoint's, and d(loss)/ds_j is neuron j's activation times its
# gradient, summed over positions: the first-order change of turning it off is -d(loss)/ds_j.

NCOL = (HEADS.start * HD, HEADS.stop * HD)


class NeuronScales:
    def __init__(self, model, init=None):
        self.s = {}
        for L in LAYERS:
            lin = model.model.layers[L].self_attn.o_proj.linear
            n = NCOL[1] - NCOL[0]
            p = torch.ones(n, dtype=torch.float32, device=lin.weight.device) if init is None else \
                torch.tensor(init[str(L)], dtype=torch.float32, device=lin.weight.device)
            p.requires_grad_(True)
            self.s[L] = p
            lin.forward = partial(self._fwd, lin, p)

    @staticmethod
    def _fwd(lin, p, x):
        D = x.shape[-1]
        full = torch.cat([torch.ones(NCOL[0], device=x.device), p, torch.ones(D - NCOL[1], device=x.device)])
        return F.linear(x * full.to(x.dtype), lin.weight)

    def params(self):
        return [self.s[L] for L in LAYERS]

    def export(self):
        return {str(L): self.s[L].detach().cpu().tolist() for L in LAYERS}


def onset_weights(seqs):
    """Per reply, 1 at the repeat token positions within a repetition's first UL_COPIES copies after its first."""
    ws = []
    for s in seqs:
        w = torch.zeros(len(s))
        runs = repeat_runs(s)
        for p_, (start, unit) in runs.items():
            if p_ < start + UL_COPIES * unit:
                w[p_] = 1.0
        ws.append(w)
    return ws


def _tok_lp(model, h, t, w):
    return (logprobs(model, h).gather(-1, t[:, None])[:, 0] * w).sum()


def score(targets_dir, out_path, limit="0"):
    """Attribution of every neuron, on the unmodified model: (loop) d/ds of the summed log-probability of the repeat
    token at repetition onsets in the training loop items' looping replies (the unmodified model's own samples);
    (clean) d/ds of the summed log-probability of the clean items' replies, and per reply its square (Fisher-like,
    sign-free). Turning neuron j off changes them by about -grad_j. Held-out items are not used."""
    import glob
    import os
    model, cfg = load()
    ns = NeuronScales(model)
    files = sorted(glob.glob(os.path.join(targets_dir, "*.pt")))
    acc = {k: {L: torch.zeros(NCOL[1] - NCOL[0], device="cuda", dtype=torch.float64) for L in LAYERS}
           for k in ("loop", "clean", "clean_sq")}
    n = {"loop_pos": 0, "clean_tok": 0, "items": 0}
    if int(limit):   # smoke test: the first `limit` loop items and `limit` clean ones
        ms = {f: torch.load(f, weights_only=False) for f in files}
        files = [f for f in files if ms[f]["role"] == "loop" and not ms[f]["held"]][:int(limit)] + \
                [f for f in files if ms[f]["role"] == "clean" and not ms[f]["held"]][:int(limit)]
    for f in files:
        d = torch.load(f, weights_only=False)
        if d["held"]:
            continue
        t0 = time.time()
        P = d["prompt"]
        cache = prefill(model, P[:-1], cfg)
        if d["role"] == "loop":
            seqs = [s for s in d["seqs"][:8] if repeat_positions(s)]
        else:
            seqs = d["seqs"]
        bs = B_TRAIN if d["role"] == "loop" else 1      # clean: one reply per backward, for its squared gradient
        for a in range(0, len(seqs), bs):
            part = seqs[a:a + bs]
            inp, tgt, w = pad_batch(part, P[-1])
            if d["role"] == "loop":
                ow = onset_weights(part)
                w = torch.zeros_like(w)
                for r, x in enumerate(ow):
                    w[r, :len(x)] = x.cuda()
            for p in ns.params():
                p.grad = None
            with torch.enable_grad():
                h = hidden(model, inp, len(P) - 1, cache)
                hf, tf, wf = h.reshape(-1, h.shape[-1]), tgt.reshape(-1), w.reshape(-1)
                tot = 0.0
                for c0 in range(0, hf.shape[0], 512):
                    sl = slice(c0, c0 + 512)
                    if float(wf[sl].sum()) == 0:
                        continue
                    tot = tot + checkpoint(_tok_lp, model, hf[sl], tf[sl], wf[sl], use_reentrant=False)
                tot.backward()
            for L in LAYERS:
                g = ns.s[L].grad.double()
                if d["role"] == "loop":
                    acc["loop"][L] += g
                else:
                    acc["clean"][L] += g
                    acc["clean_sq"][L] += g ** 2
            n["loop_pos" if d["role"] == "loop" else "clean_tok"] += int(w.sum())
        del cache
        n["items"] += 1
        print(d["key"], d["role"], len(seqs), "replies %.0fs" % (time.time() - t0), flush=True)
    out = {k: {str(L): v[L].cpu().tolist() for L in LAYERS} for k, v in acc.items()} | {"n": n}
    json.dump(out, open(out_path, "w"))
    print("scores written:", n, flush=True)


def train_mask(targets_dir, out_dir, epochs="2", lr="1e-2", lam="0.02", limit="0"):
    """One scale per neuron (1,536), trained with run1's loss (KL to the heads-off model on loop items with onset
    unlikelihood, KL to the unmodified model on clean items) plus lam * mean |1 - s|, so that most stay at 1. Scales
    clamped to [0, 1.5] after each step. State saved after every item (resumes)."""
    import glob
    import os
    import random
    os.makedirs(out_dir, exist_ok=True)
    model, cfg = load()
    state_path = os.path.join(out_dir, "state.pt")
    st = torch.load(state_path, weights_only=False) if os.path.exists(state_path) else None
    ns = NeuronScales(model, st["scales"] if st else None)
    opt = torch.optim.Adam(ns.params(), lr=float(lr))
    epoch, pos, step = 0, 0, 0
    if st:
        opt.load_state_dict(st["opt"])
        epoch, pos, step = st["epoch"], st["pos"], st["step"]
        print("resumed at epoch", epoch, "item", pos, "step", step, flush=True)
    files = sorted(glob.glob(os.path.join(targets_dir, "*.pt")))
    meta = {f: torch.load(f, weights_only=False) for f in files}
    train_f = [f for f in files if not meta[f]["held"]]
    if int(limit):
        train_f = [f for f in train_f if meta[f]["role"] == "loop"][:int(limit)] + \
                  [f for f in train_f if meta[f]["role"] == "clean"][:int(limit)]
    log = open(os.path.join(out_dir, "train.jsonl"), "a")
    MODE["m"] = "base"
    lam = float(lam)

    def save():
        torch.save({"scales": ns.export(), "opt": opt.state_dict(), "epoch": epoch, "pos": pos, "step": step},
                   state_path)
    while epoch < int(epochs):
        order = list(train_f)
        random.Random(epoch).shuffle(order)
        while pos < len(order):
            d = meta[order[pos]]
            t0 = time.time()
            with torch.no_grad():
                cache = prefill(model, d["prompt"][:-1], cfg)
            rows = list(range(len(d["seqs"])))
            random.Random(step).shuffle(rows)
            for a in range(0, len(rows), B_TRAIN):
                opt.zero_grad(set_to_none=True)
                fit = item_loss(model, d, cache, rows[a:a + B_TRAIN], True)
                pen = lam * sum((1 - p).abs().mean() for p in ns.params()) / len(LAYERS)
                (fit + pen).backward()
                opt.step()
                with torch.no_grad():
                    for p in ns.params():
                        p.clamp_(0.0, 1.5)
                step += 1
                off = {str(L): int((ns.s[L] < 0.5).sum()) for L in LAYERS}
                log.write(json.dumps({"step": step, "epoch": epoch, "key": d["key"], "role": d["role"],
                                      "fit": float(fit.detach()), "pen": float(pen.detach()), "below_half": off})
                          + "\n"); log.flush()
            del cache
            pos += 1
            save()
            print("epoch %d item %d/%d step %d %-5s fit %.4f below 0.5: %s  %.0fs %s" % (
                epoch, pos, len(order), step, d["role"], float(fit), off, time.time() - t0, d["key"]), flush=True)
        epoch, pos = epoch + 1, 0
        save()
        json.dump(ns.export(), open(os.path.join(out_dir, f"scales-epoch{epoch}.json"), "w"))


def export(out_dir, model, offs, tag):
    """The offsets for probe.py (vLLM): per layer, each piece's rows or columns in vLLM's fused weights, the fp32
    offset and the checkpoint's own bf16 slice (probe.py checks it before adding)."""
    import os
    q, r = 24 * HD, 24 * DREL
    row0 = {"q": 0, "rel": q, "gate": q + r, "sink": q + r + q}     # qkvr = [q | r | gate | sink | k | v]
    out = []
    for o in offs:
        L, piece = o.name[1:].split(".")
        W = o.lin.weight
        base = (W[o.rows] if o.rows else W[:, o.cols]).detach().cpu()
        if piece == "o":
            out.append({"layer": int(L), "param": "wo_ud", "cols": [o.cols.start, o.cols.stop],
                        "delta": o.delta.detach().cpu(), "base": base})
        else:
            a = row0[piece] + o.rows.start
            out.append({"layer": int(L), "param": "qkvr", "rows": [a, a + o.rows.stop - o.rows.start],
                        "delta": o.delta.detach().cpu(), "base": base})
    torch.save(out, os.path.join(out_dir, f"offsets-{tag}.pt"))


if __name__ == "__main__":
    {"check": check, "debug2": debug2, "debug3": debug3, "debug4": debug4, "targets": targets,
     "train": train, "score": score, "train_mask": train_mask}[sys.argv[1]](*sys.argv[2:])
