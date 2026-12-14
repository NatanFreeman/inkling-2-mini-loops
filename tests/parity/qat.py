"""Reference quantizers and expert forward of Inkling-2-Mini's routed experts, in plain PyTorch.

The checkpoint's `hf_quant_config.json` declares the experts' numerics (D6):
  NVFP4 experts: weights e2m1 in 16-element blocks with e4m3 block scales and a per-expert outer scale
  `amax / outer_scale_denominator` ("amax_denominator"); activations quantized per token: amax per row, 16-element
  blocks, e4m3 scales, e2m1 values rounded to nearest, block scale chosen by "fouroversix_mae".
  MXFP8 experts: weights e4m3 with ue8m0 scales per 32 elements; activations MXFP8 (e4m3, ue8m0 per 32, nearest).

`nvfp4_qdq` is the fouroversix_mae rule written out op by op in fp32, in the order TML's kernel uses
(`vllm/models/inkling2/nvidia/ops/nvfp4.py`): it is the specification a kernel is tested against bit for bit, written
independently of the kernel (e2m1 rounding from the format's grid, e4m3 by torch's own cast). `order="library"`
evaluates the same rule in the order of the fouroversix library's PyTorch reference
(`fouroversix/quantize/pytorch/reference.py`), to measure how often the two orders choose differently.
"""
from __future__ import annotations

import torch

FP32_MAX = torch.finfo(torch.float32).max
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def f32(v: float) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.float32)


def e2m1_code(x: torch.Tensor) -> torch.Tensor:
    """e2m1 code (sign in bit 3) of fp32 `x`, rounded to nearest with ties to the even code and saturated to 6
    (PTX `cvt.rn.satfinite.e2m1x2.f32`). The midpoints of the grid and which neighbour each tie goes to follow from
    the grid alone: a tie goes to the code whose mantissa bit is 0."""
    a = x.abs()
    code = torch.zeros_like(a, dtype=torch.int32)
    # (upper bound, inclusive?) of codes 0..6; above the last is code 7 (6.0).
    bounds = ((0.25, True), (0.75, False), (1.25, True), (1.75, False), (2.5, True), (3.5, False), (5.0, True))
    done = torch.zeros_like(a, dtype=torch.bool)
    for c, (b, inclusive) in enumerate(bounds):
        hit = (a <= b) if inclusive else (a < b)
        code = torch.where(hit & ~done, torch.full_like(code, c), code)
        done |= hit
    code = torch.where(done, code, torch.full_like(code, 7))
    sign = (x.view(torch.int32) < 0).to(torch.int32)
    return code | (sign << 3)


def e2m1_value(code: torch.Tensor) -> torch.Tensor:
    return torch.tensor(E2M1_VALUES, dtype=torch.float32, device=code.device)[code.long()]


def pairwise_sum16(e: torch.Tensor) -> torch.Tensor:
    """Sum of the last dim (16) by adjacent pairs, then pairs of pairs: the order of `_block_error`."""
    while e.shape[-1] > 1:
        e = e[..., 0::2] + e[..., 1::2]
    return e[..., 0]


def nvfp4_qdq(x: torch.Tensor, order: str = "tml"):
    """fouroversix_mae NVFP4 of the rows of fp32 `x` [R, K] (K % 16 == 0), per-row amax.

    Returns (codes int32 [R, K], block scales fp32 [R, K/16] (e4m3 values), amax fp32 [R], choose4 bool [R, K/16]).
    The value a code stands for is `e2m1_value(code) * scale * (amax / 1536)`."""
    assert x.dtype == torch.float32 and x.shape[-1] % 16 == 0
    r, k = x.shape
    amax = x.abs().amax(-1)
    blocks = x.view(r, k // 16, 16)
    bmax = blocks.abs().amax(-1)
    if order == "tml":
        enc = torch.clamp(f32(1536.0).to(x.device) / amax, max=FP32_MAX)
        dec = f32(1.0).to(x.device) / enc
        outer = amax * f32(1.0 / 1536.0).to(x.device)
        s6 = torch.clamp(bmax * (enc[:, None] * f32(1.0 / 6.0).to(x.device)), max=448.0)
        s4 = torch.clamp(bmax * (enc[:, None] * f32(0.25).to(x.device)), max=448.0)
    elif order == "library":
        enc = f32(1536.0).to(x.device) / amax
        dec = f32(1.0).to(x.device) / enc
        outer = None
        s6 = torch.clamp((bmax / f32(6.0).to(x.device)) * enc[:, None], max=448.0)
        s4 = torch.clamp((bmax / f32(4.0).to(x.device)) * enc[:, None], max=448.0)
    else:
        raise ValueError(order)
    s6 = s6.to(torch.float8_e4m3fn).to(torch.float32)
    s4 = s4.to(torch.float8_e4m3fn).to(torch.float32)
    out = []
    for s in (s6, s4):
        inv = torch.clamp(f32(1.0).to(x.device) / (s * dec[:, None]), max=FP32_MAX)
        code = e2m1_code(blocks * inv[..., None])
        val = e2m1_value(code)
        if order == "tml":
            recon = (val * s[..., None]) * outer[:, None, None]
            err = pairwise_sum16((recon - blocks).abs())
        else:
            recon = ((val * s[..., None]) * amax[:, None, None]) / f32(1536.0).to(x.device)
            err = (recon - blocks).abs().sum(-1)
        out.append((code, err))
    (c6, e6), (c4, e4) = out
    choose4 = e4 < e6
    codes = torch.where(choose4[..., None], c4, c6).view(r, k)
    scales = torch.where(choose4, s4, s6)
    return codes, scales, amax, choose4


def nvfp4_dequant_act(x: torch.Tensor, dtype=torch.float64, order: str = "tml") -> torch.Tensor:
    """The values NVFP4 quantization of `x` [R, K] stands for, in `dtype` (the scales chosen in `order`)."""
    codes, scales, amax, _ = nvfp4_qdq(x, order)
    r, k = x.shape
    vals = e2m1_value(codes).view(r, k // 16, 16).to(dtype) * scales[..., None].to(dtype)
    return (vals.view(r, k) * (amax.to(dtype) / 1536.0)[:, None])


def mxfp8_qdq(x: torch.Tensor):
    """MXFP8 of the rows of fp32 `x` [R, K]: e4m3 values, ue8m0 scale per 32, the scale the power of two at or
    above amax/448 (`vllm/models/inkling2/nvidia/ops/mxfp8.py`, `_mxfp8_block`). Returns (values fp32, exponent)."""
    r, k = x.shape
    g = x.view(r, k // 32, 32)
    amax = g.abs().amax(-1)
    raw = amax * f32(1.0 / 448.0).to(x.device)
    bits = raw.view(torch.int32)
    exponent = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = torch.where(raw <= 2.0**-127, torch.zeros_like(exponent), torch.clamp(exponent, max=254))
    scale = torch.clamp((exponent << 23).view(torch.float32), min=2.0**-127)
    inverse = torch.where(exponent == 0, torch.full_like(scale, 2.0**127), f32(1.0).to(x.device) / scale)
    vals = torch.clamp(g * inverse[..., None], -448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    return vals.view(r, k), exponent


def mxfp8_dequant_act(x: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    vals, exponent = mxfp8_qdq(x)
    r, k = x.shape
    scale = torch.exp2(exponent.to(dtype) - 127)
    return (vals.view(r, k // 32, 32).to(dtype) * scale[..., None]).view(r, k)


def dequant_nvfp4_weight(codes_u8: torch.Tensor, scale_e4m3: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    """One expert's NVFP4 weight [N, K/2] uint8 (even element in the low nibble) and e4m3 block scales [N, K/16]
    -> e2m1 * block scale [N, K] in `dtype`, without the outer scale (exact in fp32 already)."""
    table = torch.tensor(E2M1_VALUES, dtype=dtype, device=codes_u8.device)
    c = codes_u8.long()
    vals = torch.stack((table[c & 0xF], table[c >> 4]), -1).flatten(-2)
    n, k = vals.shape
    return (vals.view(n, k // 16, 16) * scale_e4m3.to(dtype)[..., None]).view(n, k)


def dequant_mxfp8_weight(vals_e4m3: torch.Tensor, scale_u8: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    n, k = vals_e4m3.shape
    scale = torch.exp2(scale_u8.to(dtype) - 127)
    return (vals_e4m3.to(dtype).view(n, k // 32, 32) * scale[..., None]).view(n, k)


class QATExperts(torch.nn.Module):
    """Routed experts of one layer, computing what the checkpoint declares: the input quantized (NVFP4 per token
    or MXFP8), the weights as stored, each GEMM evaluated exactly in fp64 from the quantized operands and rounded once
    to bf16 (the GEMM kernels' output dtype), the softcapped SwiGLU in fp32 with the routing weight applied before the
    down projection's quantization (TML's dataflow, `swiglu_quantize`), its output rounded to bf16 and quantized,
    and the top-k outputs summed in fp64 and rounded to bf16 once.

    `exact_functions`: sigmoid and tanh evaluated in fp64 (the mathematical functions); else in fp32 by torch.
    `functions`: overrides it: "exact" (fp64), "torch" (fp32 by torch) or "tml" (TML's own Triton functions, the PTX
    approximations its kernel uses: `tests/likelihood/tml_act.py`).
    `act_order`: the NVFP4 activation scales chosen in TML's order ("tml") or the fouroversix library's ("library").
    `act_quant`: quantize the experts' activations as declared (True), or feed them unquantized (False: the
    likelihood study's calibration, D37 variant E).
    `gamma_after`: transformers' order instead (routing weight applied to the down projection's bf16 output).
    `round_bf16`: round the GEMM outputs, the activation before its quantization and the sum to bf16, as the
    kernels' output dtypes do; without it (the fp32 oracle) only the declared quantization rounds."""

    def __init__(self, tensors: dict, nvfp4: bool, gate_cap: float, up_cap: float, exact_functions=True,
                 gamma_after=False, round_bf16=True, functions: str | None = None, act_order: str = "tml",
                 act_quant: bool = True):
        super().__init__()
        self.t = tensors
        self.nvfp4 = nvfp4
        self.gate_cap, self.up_cap = gate_cap, up_cap
        self.exact_functions = exact_functions
        self.functions = functions or ("exact" if exact_functions else "torch")
        assert self.functions in ("exact", "torch", "tml"), self.functions
        self.act_order = act_order
        self.act_quant = act_quant
        self.gamma_after = gamma_after
        self.round_bf16 = round_bf16
        self.num_experts = tensors["w13_weight"].shape[0]

    def _weight(self, name: str, e: int) -> torch.Tensor:
        t = self.t
        if self.nvfp4:
            return dequant_nvfp4_weight(t[f"{name}_weight"][e], t[f"{name}_weight_scale"][e])
        return dequant_mxfp8_weight(t[f"{name}_weight"][e], t[f"{name}_weight_scale"][e])

    def _outer(self, name: str, e: int) -> float | torch.Tensor:
        if not self.nvfp4:
            return 1.0
        t = self.t
        return t[f"{name}_weight_amax"][e].double() / t[f"{name}_weight_outer_scale_denominator"].double().reshape(())

    def _act(self, x32: torch.Tensor) -> torch.Tensor:
        if not self.act_quant:
            return x32.double()
        return nvfp4_dequant_act(x32, order=self.act_order) if self.nvfp4 else mxfp8_dequant_act(x32)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        rnd = (lambda t: t.to(torch.bfloat16)) if self.round_bf16 else (lambda t: t)
        x = rnd(hidden_states)
        T, H = x.shape
        out = torch.zeros(T, H, dtype=torch.float64, device=x.device)
        for e in torch.unique(top_k_index).tolist():
            tok, slot = torch.where(top_k_index == e)
            a = self._act(x[tok].float())
            w13 = self._weight("w13", e)
            gate_up = rnd(a @ w13.T * self._outer("w13", e))
            gate, up = gate_up[:, 0::2], gate_up[:, 1::2]  # the checkpoint interleaves gate and up rows
            gamma = top_k_weights[tok, slot].float()
            if self.functions == "tml":
                from tml_act import tml_situ

                y = tml_situ(gate, up, None if self.gamma_after else gamma, self.gate_cap, self.up_cap)
            elif self.functions == "exact":
                g, u = gate.double(), up.double()
                y = (self.gate_cap * torch.tanh(g / self.gate_cap)) * torch.sigmoid(g) * (
                    self.up_cap * torch.tanh(u / self.up_cap))
                y = y if self.gamma_after else y * gamma.double()[:, None]
                y = y.to(torch.float32)
            else:
                g, u = gate.float(), up.float()
                y = ((self.gate_cap * torch.tanh(g / self.gate_cap)) * torch.sigmoid(g)) * (
                    self.up_cap * torch.tanh(u / self.up_cap))
                y = y if self.gamma_after else y * gamma[:, None]
            y = rnd(y).float()
            down = rnd(self._act(y) @ self._weight("w2", e).T * self._outer("w2", e)).double()
            if self.gamma_after:
                down = (down.float() * gamma[:, None]).double()
            out.index_add_(0, tok, down)
        return out.to(torch.bfloat16 if self.round_bf16 else torch.float32).to(hidden_states.dtype)
