"""Compare two captures (vLLM, oracle, bf16 reference): per layer visit and on the logits.

    python3 compare.py <a.pt> <b.pt> [<c.pt> ...]   (the first is compared with each of the others)

Per visit: relative L2 error ||a - b|| / ||b||, the largest absolute difference, and the fraction of elements equal
once both are rounded to bf16. Logits: largest absolute difference, argmax agreement, and the KL divergence
KL(softmax(b) || softmax(a)) in nats, averaged over the positions.
"""
import sys

import torch


def load(p):
    d = torch.load(p)
    hs = d["hidden_states"]
    if len(hs) == 49:  # transformers records the embeddings first
        hs = hs[1:]
    return d, hs


def main():
    a_path, *others = sys.argv[1:]
    a, ahs = load(a_path)
    for b_path in others:
        b, bhs = load(b_path)
        print(f"== {a_path} vs {b_path}")
        order = a.get("visit_order") or b.get("visit_order") or [None] * len(ahs)
        print(f"{'visit':>5} {'layer':>9} {'relL2':>10} {'maxabs':>10} {'bf16eq':>8} {'|b|rms':>9}")
        for v, (x, y) in enumerate(zip(ahs, bhs)):
            x, y = x.double(), y.double()
            rel = ((x - y).norm() / y.norm()).item()
            eq = (x.to(torch.bfloat16) == y.to(torch.bfloat16)).double().mean().item()
            print(f"{v:5d} {str(order[v]):>9} {rel:10.3e} {(x - y).abs().max().item():10.3e} {eq:8.4f} "
                  f"{y.pow(2).mean().sqrt().item():9.3f}")
        la, lb = a["logits"].double(), b["logits"].double()
        if la.dim() == 3:
            la = la[0]
        if lb.dim() == 3:
            lb = lb[0]
        pa, pb = la.log_softmax(-1), lb.log_softmax(-1)
        kl = (pb.exp() * (pb - pa)).sum(-1)
        agree = (la.argmax(-1) == lb.argmax(-1)).double().mean().item()
        print(f"logits: maxabs {(la - lb).abs().max().item():.4e}  rms {(la - lb).pow(2).mean().sqrt().item():.4e}  "
              f"argmax agree {agree:.4f}  KL mean {kl.mean().item():.3e} max {kl.max().item():.3e}")


if __name__ == "__main__":
    main()
