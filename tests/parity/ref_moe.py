"""Teacher-forced MoE: the reference router and QAT experts of each layer visit on vLLM's own MoE input, against
vLLM's MoE output; and the router's expert choice against vLLM's.

    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity python3 ref_moe.py <vllm.pt> [exact|torch32] [gamma_after]
"""
import sys

import torch

from ref_model import load_reference

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def main():
    cap = torch.load(sys.argv[1])
    fn = sys.argv[2] if len(sys.argv) > 2 else "torch32"
    gamma_after = len(sys.argv) > 3 and sys.argv[3] == "gamma_after"
    model, cfg = load_reference(torch.bfloat16, exact_functions=fn == "exact", round_bf16=True,
                                gamma_after=gamma_after)
    order = cap["visit_order"]
    print(f"functions {fn}, gamma {'after' if gamma_after else 'inside'}")
    print(f"{'visit':>5} {'layer':>9} {'relL2':>10} {'bf16eq':>8} {'sel_eq':>8} {'|v|rms':>9}")
    tot = []
    for v, ((L, p), (x, vout, vids)) in enumerate(zip(order, cap["moe"])):
        mlp = model.model.layers[L].mlp
        with torch.no_grad():
            xx = x.cuda()
            _, weights, idx = mlp.gate(xx)
            out = mlp.experts(xx, idx, weights)
        sel = (idx.sort(-1).values.cpu() == vids.long().sort(-1).values).all(-1).double().mean().item()
        a, b = vout.double().cuda(), out.double()
        rl = ((a - b).norm() / b.norm()).item()
        eq = (a.to(torch.bfloat16) == b.to(torch.bfloat16)).double().mean().item()
        tot.append(rl)
        print(f"{v:5d} {str((L, p)):>9} {rl:10.3e} {eq:8.4f} {sel:8.4f} {a.pow(2).mean().sqrt().item():9.4f}",
              flush=True)
    print(f"mean relL2 {sum(tot) / len(tot):.3e} max {max(tot):.3e}")


if __name__ == "__main__":
    main()
