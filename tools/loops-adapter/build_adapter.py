"""Build the loop adapter from the trained offsets (run in the server image: needs torch and safetensors).

    python3 build_adapter.py <offsets.pt> <model dir> <out adapter.safetensors> [<scores.json> <k>]

The adapter holds the FINAL bf16 values of every slice it changes (not differences), so patching is a byte copy. The
variant is "trained + heads x0.5" (2026-12-09): run1 epoch 3's offsets on heads 12-17 of L17 and L23, and those heads'
output columns (wo_ud) halved. Halving a bf16 value is exact, so wo_ud's columns are bf16(base + delta) * 0.5, as
probe.py's variants mode applied them.

With <scores.json> <k> (loops2, 2026-12-11: "trained + heads x0.5 + loop top16 off"): also the k neurons with the
highest loop attribution in train_heads.py's scores (one wo_ud column each, heads 12-17 of L17/L23, ranked jointly over
both layers exactly as probe.py's cand mode ranks them) are set to 0 in the final values.

Each tensor is named "<checkpoint key>|rows|a|b" or "<checkpoint key>|cols|a|b". The metadata records, as JSON, the
original model file's SHA-256 and, per tensor, the SHA-256 of the slice's original bytes and of its new bytes.
"""
import hashlib
import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

offsets, model, out = sys.argv[1:4]
C0, C1 = 12 * 128, 18 * 128
OFF = {17: [], 23: []}
if len(sys.argv) > 4:
    S = json.load(open(sys.argv[4]))
    idx = [(L, j) for L in (17, 23) for j in range(C1 - C0)]
    loop = torch.tensor([S["loop"][str(L)][j] for L, j in idx])
    for i in loop.argsort(descending=True)[:int(sys.argv[5])].tolist():
        OFF[idx[i][0]].append(idx[i][1])
MODEL_FILE = "model-00001-of-00001.safetensors"
# probe.py/vLLM's fused rows -> the checkpoint's own tensors and rows
QKVR = {(1536, 2304): ("wq_du", 1536, 2304), (3264, 3360): ("wr_du", 192, 288),
        (4992, 5760): ("gate_attn", 1536, 2304), (6540, 6546): ("attn_sink_proj", 12, 18)}
HALF_HEADS = True


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


h = hashlib.sha256()
with open(f"{model}/{MODEL_FILE}", "rb") as f:
    for block in iter(lambda: f.read(64 << 20), b""):
        h.update(block)
base_sha = h.hexdigest()

src = safe_open(f"{model}/{MODEL_FILE}", "pt")
variant = "trained run1 epoch3 + heads 12-17 of L17/L23 x0.5"
if len(sys.argv) > 4:
    variant += " + top %s loop neurons off (columns %s)" % (sys.argv[5], json.dumps({L: sorted(v) for L, v in OFF.items()}))
tensors, meta = {}, {"variant": variant, "model_file": MODEL_FILE, "model_file_sha256": base_sha, "slices": {}}
for o in torch.load(offsets, weights_only=False):
    L = o["layer"]
    if o["param"] == "wo_ud":
        key, kind, a, b = f"model.llm.layers.{L}.attn.wo_ud.weight", "cols", *o["cols"]
        old = src.get_slice(key)[:, a:b]
    else:
        name, a, b = QKVR[tuple(o["rows"])]
        key, kind = f"model.llm.layers.{L}.attn.{name}.weight", "rows"
        old = src.get_slice(key)[a:b]
    assert torch.equal(old, o["base"]), ("the offsets were not trained on this model's slice", key)
    new = (old.float() + o["delta"].float()).to(torch.bfloat16)
    if kind == "cols" and HALF_HEADS:
        new = (new.float() * 0.5).to(torch.bfloat16)
    if kind == "cols" and OFF[L]:
        assert (a, b) == (C0, C1), ("neuron columns outside this slice", key, a, b)
        new[:, OFF[L]] = 0
    name = f"{key}|{kind}|{a}|{b}"
    tensors[name] = new.contiguous()
    meta["slices"][name] = {"key": key, "kind": kind, "start": a, "stop": b, "shape": list(new.shape),
                            "before_sha256": sha(old), "after_sha256": sha(new)}
    print(name, tuple(new.shape), "changed values %d of %d" % (int((new != old).sum()), new.numel()), flush=True)
save_file(tensors, out, metadata={"inkling_adapter": json.dumps(meta)})
print("wrote", out, flush=True)
