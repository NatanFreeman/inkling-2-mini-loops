"""Paired comparison of two variants' log-likelihoods of the same documents (D37).

    python3 compare.py <docs.pt> <A.pt> <X.pt> [resamples]

Per token, delta = log p_X - log p_A (positive: X gives the gold text more probability). Reported for all documents
and for each half: the mean delta per scored token, its 95 % CI by bootstrap over documents (the documents are the
units: a document's tokens are not independent), the share of documents X wins, and each variant's mean NLL.
A variant "beats A" only where both halves' CIs lie above 0 and the gain exceeds what variant E (more precision,
not more faithfulness) gives; that judgement is made across runs, not here.
"""
import json
import sys

import torch


def summary(ids, a, x, resamples, gen):
    sums = torch.tensor([float((x[i] - a[i]).sum()) for i in ids], dtype=torch.float64)
    counts = torch.tensor([len(a[i]) for i in ids], dtype=torch.float64)
    mean = float(sums.sum() / counts.sum())
    idx = torch.randint(0, len(ids), (resamples, len(ids)), generator=gen)
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    nll_a = float(-torch.cat([a[i] for i in ids]).sum() / counts.sum())
    nll_x = float(-torch.cat([x[i] for i in ids]).sum() / counts.sum())
    return {"documents": len(ids), "tokens": int(counts.sum()), "mean_delta_nats_per_token": mean,
            "ci95": [lo, hi], "documents_x_better": float((sums > 0).double().mean()),
            "nll_a": nll_a, "nll_x": nll_x, "tokens_changed": int(sum(int((x[i] != a[i]).sum()) for i in ids))}


def main():
    docs = torch.load(sys.argv[1])
    a, x = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    resamples = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
    common = [d for d in docs if d["id"] in a["scores"] and d["id"] in x["scores"]]
    gen = torch.Generator().manual_seed(0)
    out = {"a": a["variant"], "x": x["variant"]}
    out["all"] = summary([d["id"] for d in common], a["scores"], x["scores"], resamples, gen)
    for h in (0, 1):
        out[f"half_{h}"] = summary([d["id"] for d in common if d["half"] == h], a["scores"], x["scores"], resamples,
                                   gen)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
