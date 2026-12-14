"""Teacher-forced log-likelihood of the study's documents under one variant of the computation (D37).

    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity:/repo/tests/likelihood:/src \
        python3 score.py <docs.pt> <out dir> <variant> [max scored tokens] [source]

Variants (the reference harness, `tests/parity/ref_model.py` and `qat.py`, in its bf16 mode: transformers' bf16
graph, the experts in TML's dataflow with the declared quantization and bf16 kernel outputs; each variant flips one
switch from A):
  A  TML's computation: the experts' activation by TML's own Triton functions (`tml_act.py`), the routing weight
     before the down projection, the NVFP4 activation scales in TML's order, the activations quantized
  B  the routing weight after the down projection (transformers' order)
  C  exact tanh and sigmoid (fp64; the negative control)
  D  the NVFP4 activation scales in the fouroversix library's order
  E  the experts' activations not quantized (the calibration: what extra precision alone does)
Each document runs whole in one forward; the log-probability of each scored token given all before it is kept, in
fp64 from the fp32 logits. Written every 50 documents to <out dir>/<variant>.pt (resumed from there), with the
seconds spent.
"""
import os
import sys
import time

import torch

from ref_model import load_reference

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

VARIANTS = {
    "A": dict(functions="tml"),
    "B": dict(functions="tml", gamma_after=True),
    "C": dict(functions="exact"),
    "D": dict(functions="tml", act_order="library"),
    "E": dict(functions="tml", act_quant=False),
}


def block_attention(model, docs):
    """Every attention of the harness run a block of queries at a time (`ref_attn_blocked.attention_blocked`, the
    same modules in the same order): transformers' own forward holds every query-key pair's bias and scores at once,
    about 0.9 KB a pair, which a 2,300-token document already cannot have beside the weights on 32 GB. The shortest
    document is scored both ways first and the two are printed against each other."""
    from ref_attn_blocked import attention_blocked

    layers = [layer.self_attn for layer in model.model.layers]
    plain = [a.forward for a in layers]

    def blocked(attn):
        def forward(hidden_states, key_hidden_states=None, value_hidden_states=None, position_ids=None, **kwargs):
            k = hidden_states if key_hidden_states is None else key_hidden_states
            v = hidden_states if value_hidden_states is None else value_hidden_states
            return attention_blocked(attn, hidden_states, k, v, position_ids), None
        return forward

    def logp(d):
        ids = torch.tensor(d["ids"], device="cuda")[None]
        positions = torch.arange(d["start"] - 1, d["end"] - 1, device="cuda")
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()
        return torch.log_softmax(logits.double(), -1).gather(-1, ids[0, d["start"]:d["end"], None])[:, 0]

    short = min(docs, key=lambda d: len(d["ids"]))
    whole = logp(short)
    for a in layers:
        a.forward = blocked(a)
    parts = logp(short)
    print(f"attention in blocks against transformers' own, on a {len(short['ids'])}-token document: "
          f"{int((whole != parts).sum())} of {len(whole)} log-probabilities differ, by at most "
          f"{float((whole - parts).abs().max()):.3e} nats (mean {float(whole.mean()):.5f} against {float(parts.mean()):.5f})",
          flush=True)
    del plain


def main():
    docs_path, out_dir, variant = sys.argv[1:4]
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else None
    source = sys.argv[5] if len(sys.argv) > 5 else None
    docs = torch.load(docs_path)
    if source:
        docs = [d for d in docs if d["source"] == source]
    if budget:
        chosen, n = [], 0
        for d in docs:
            if n >= budget:
                break
            chosen.append(d)
            n += d["end"] - d["start"]
        docs = chosen
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{variant}.pt")
    res = torch.load(out_path) if os.path.exists(out_path) else {"variant": variant, "scores": {}, "seconds": 0.0}
    t0 = time.time()
    model, _ = load_reference(torch.bfloat16, round_bf16=True, **VARIANTS[variant])
    print(f"{variant}: loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB; "
          f"{len(docs)} documents, {sum(d['end'] - d['start'] for d in docs):,} scored tokens", flush=True)
    block_attention(model, docs)
    done = 0
    t = time.time()
    tokens = 0
    for d in docs:
        if d["id"] in res["scores"]:
            continue
        ids = torch.tensor(d["ids"], device="cuda")[None]
        positions = torch.arange(d["start"] - 1, d["end"] - 1, device="cuda")
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()
        lp = torch.log_softmax(logits.double(), -1)
        target = ids[0, d["start"]:d["end"]]
        res["scores"][d["id"]] = lp.gather(-1, target[:, None])[:, 0].cpu()
        del logits, lp
        torch.cuda.empty_cache()
        done += 1
        tokens += len(d["ids"])
        if done % 50 == 0:
            torch.cuda.synchronize()
            res["seconds"] += time.time() - t
            t = time.time()
            torch.save(res, out_path)
            print(f"{variant}: {len(res['scores'])} documents, {res['seconds']:.0f} s, "
                  f"{tokens / max(1e-9, res['seconds']):.0f} tokens/s this run", flush=True)
    torch.cuda.synchronize()
    res["seconds"] += time.time() - t
    torch.save(res, out_path)
    nll = -torch.cat(list(res["scores"].values())).mean().item()
    print(f"{variant}: {len(res['scores'])} documents scored, mean NLL {nll:.5f} nats/token, {res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
