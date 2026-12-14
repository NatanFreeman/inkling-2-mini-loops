"""TML's SwiGLU activation, elementwise, by TML's own Triton functions (D37 variant A).

`vllm/models/inkling2/nvidia/ops/activation.py` computes, per element of the experts' gate/up output (bf16):
    (((softcap(gate) * sigmoid(gate)) * softcap(up)) * gamma) -> bf16
with `sigmoid` by `ex2.approx.ftz` and `rcp.approx.ftz`, and `softcap(x) = cap * tanh.approx(x / cap)` (the division
by `_div_rn`). The PTX approximations have no PyTorch equivalent, so this kernel imports `_sigmoid_approx` and
`_softcap` from that module and applies them in the same order: the bits the served kernel computes before it
quantizes (gamma_after leaves gamma out, as variant B's order does).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from vllm.models.inkling2.nvidia.ops.activation import _sigmoid_approx, _softcap


@triton.jit
def _tml_situ_kernel(G, U, Gamma, Out, n, cols, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
                     WITH_GAMMA: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    gate = tl.load(G + offs, mask=mask, other=0.0)
    up = tl.load(U + offs, mask=mask, other=0.0)
    sigmoid = _sigmoid_approx(gate)
    gate = _softcap(gate, GATE_CAP)
    up = _softcap(up, UP_CAP)
    y = (gate * sigmoid) * up
    if WITH_GAMMA:
        gamma = tl.load(Gamma + offs // cols, mask=mask, other=0.0)
        y = y * gamma
    tl.store(Out + offs, y, mask=mask)


def tml_situ(gate: torch.Tensor, up: torch.Tensor, gamma: torch.Tensor | None, gate_cap: float,
             up_cap: float) -> torch.Tensor:
    """fp32 `[T, N]` of TML's activation of fp32 (bf16-valued) gate and up `[T, N]`, times gamma `[T]` if given."""
    gate, up = gate.float().contiguous(), up.float().contiguous()
    out = torch.empty_like(gate)
    n, cols = gate.numel(), gate.shape[-1]
    g = gamma.float().contiguous() if gamma is not None else gate
    block = 1024
    _tml_situ_kernel[(triton.cdiv(n, block),)](gate, up, g, out, n, cols, GATE_CAP=float(gate_cap),
                                               UP_CAP=float(up_cap), WITH_GAMMA=gamma is not None, BLOCK=block)
    return out
