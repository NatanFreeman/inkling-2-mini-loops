"""vLLM's activation quantizers against the specification in `qat.py`, bit for bit, on real activations (each
layer visit's MoE input from a vLLM capture) and on adversarial rows (ties at every e2m1 midpoint, zeros, a single
large outlier, denormal-range blocks). Also counts how often the fouroversix library's order of the same rule chooses
another block scale (evidence for D6, not a failure).

    python3 test_quantizers.py <vllm_moe.pt>      (in the vLLM environment)
"""
import sys

import torch

from qat import e2m1_code, mxfp8_qdq, nvfp4_qdq


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    lo, hi = (packed & 0xF).int(), (packed >> 4).int()
    return torch.stack((lo, hi), -1).flatten(-2)


def adversarial(k: int) -> torch.Tensor:
    rows = []
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 7.0])
    for s in (1.0, 2.0**-20, 3.0, 448.0, 1e-30):
        r = torch.zeros(k)
        r[: len(mids)] = mids * s
        r[16 : 16 + len(mids)] = -mids * s
        rows.append(r)
    rows.append(torch.zeros(k))
    r = torch.full((k,), 1e-3)
    r[5] = 1e4
    rows.append(r)
    g = torch.Generator().manual_seed(0)
    rows += list(torch.randn(64, k, generator=g) * torch.logspace(-8, 8, 64)[:, None])
    return torch.stack(rows).to(torch.bfloat16).float()


def main():
    from vllm.models.inkling2.nvidia.ops.mxfp8 import mxfp8_quantize
    from vllm.models.inkling2.nvidia.ops.nvfp4 import nvfp4_quantize

    cap = torch.load(sys.argv[1])
    xs = [x for x, _, _ in cap["moe"][:20]] + [adversarial(2304).to(torch.bfloat16)]
    n_rows = n_bad = 0
    lib_flips = blocks = 0
    for x in xs:
        x = x.cuda().contiguous()
        values, scales, amax = nvfp4_quantize(x)
        codes, s_ref, amax_ref, choose4 = nvfp4_qdq(x.float())
        got_codes = unpack_codes(values)
        got_scales = scales.float()
        if scales.shape != s_ref.shape:  # swizzled layouts are not row-major
            raise SystemExit(f"scale layout {tuple(scales.shape)} vs {tuple(s_ref.shape)}")
        bad = ~((got_codes == codes).all(-1) & (got_scales == s_ref).all(-1) & (amax == amax_ref))
        n_rows += x.shape[0]
        n_bad += int(bad.sum())
        _, _, _, choose4_lib = nvfp4_qdq(x.float(), order="library")
        lib_flips += int((choose4 != choose4_lib).sum())
        blocks += choose4.numel()
    print(f"nvfp4: {n_rows} rows, {n_bad} differ from the specification")
    print(f"nvfp4: library order chooses differently in {lib_flips} of {blocks} blocks "
          f"({lib_flips / blocks:.2e})")
    m_rows = m_bad = 0
    for x in xs:
        x = x.cuda().contiguous()
        q, e = mxfp8_quantize(x)
        v_ref, e_ref = mxfp8_qdq(x.float())
        bad = ~((q.float() == v_ref).all(-1) & (e.view(e_ref.shape[0], -1).int() == e_ref).all(-1)) \
            if e.dtype == torch.uint8 else torch.ones(x.shape[0], dtype=torch.bool)
        m_rows += x.shape[0]
        m_bad += int(bad.sum())
    print(f"mxfp8: {m_rows} rows, {m_bad} differ from the specification")
    sys.exit(1 if n_bad or m_bad else 0)


if __name__ == "__main__":
    main()
