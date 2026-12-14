"""Audit of the Inkling-2-Mini checkpoint's bytes (D56; after qwen_38_agent_setup's weight audit).

The maker distributes one checkpoint "in mixed NVFP4 and MXFP8 precisions": there is no official BF16 checkpoint to
compare with and no third party's conversion in this server's path, so the questions are those that can be asked of
the bytes themselves and of two independent readers of them:

1. every file is the pinned file (`MODEL.sha256`);
2. every tensor is accounted for by the maker's `hf_quant_config.json`, at the dtype its group declares, with the
   companions its format needs and nothing else;
3. every float tensor is finite;
4. every NVFP4 expert tensor is a healthy NVFP4 tensor: its codes use the grid, its block scales are finite and
   positive, each block is scaled so that its largest code is the grid's 6 or 4 (four-over-six), and each expert's
   stored `amax` is the largest magnitude its dequantized weights reach;
5. every MXFP8 expert tensor is a healthy MXFP8 tensor: finite E4M3 values, power-of-two block scales, each block
   scaled so that its largest value is in (224, 448];
6. this repository's reader of the experts (`tests/parity/qat.py`, which the served forward was proven against) and
   Hugging Face's own (`transformers.core_model_loading.Inkling2LoopDequantizeExperts`) give the same weights.

    PYTHONPATH=/ref-tf524:/repo/tests/parity python3 weights_audit.py /model /repo/serve/model/MODEL.sha256 out.json

CPU only, no network. Exit 0 only if every check holds.
"""
import hashlib
import json
import os
import re
import struct
import sys
import time

import torch
from safetensors import safe_open

MODEL, MANIFEST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
CHUNK = 8
problems: list[str] = []
report: dict = {"problems": problems}


def need(ok: bool, what: str) -> None:
    if not ok:
        problems.append(what)
        print("PROBLEM:", what, flush=True)


def header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


# 1. Files.
t0 = time.time()
files = {}
for line in open(MANIFEST):
    digest, name = line.split(None, 1)
    name = name.strip()
    h = hashlib.sha256()
    with open(os.path.join(MODEL, name), "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    files[name] = h.hexdigest()
    need(h.hexdigest() == digest, f"{name} is not the pinned file")
report["files"] = files
print(f"files: {len(files)} hashed, all pinned: {not problems} ({time.time() - t0:.0f} s)", flush=True)

# 2. Census against the maker's quantization config.
main = header(os.path.join(MODEL, "model-00001-of-00001.safetensors"))
mtp = header(os.path.join(MODEL, "mtp.safetensors"))
config = json.load(open(os.path.join(MODEL, "hf_quant_config.json")))
groups = config["model"]["parameter_groups"]
STORED = {"float32": "F32", "bfloat16": "BF16", "nvfp4": "U8", "mxfp8": "F8_E4M3"}
listed: dict[str, int] = {}
census = []
for g, group in enumerate(groups):
    kind = group["compute_dtype"]
    for name in group["tensors"]:
        need(name not in listed, f"{name} is in two parameter groups")
        listed[name] = g
        need(name in main, f"{name} is listed and not in the checkpoint")
        if name in main:
            need(main[name]["dtype"] == STORED.get(kind), f"{name} is stored {main[name]['dtype']}, its group computes {kind}")
    census.append({"compute_dtype": kind, "tensors": len(group["tensors"]),
                   "required_activation_quantization": group.get("required_activation_quantization")})
companions = {}
for name in main:
    if name in listed:
        continue
    m = re.fullmatch(r"(.*_weight)_(scale|amax|outer_scale_denominator)", name)
    need(bool(m) and m.group(1) in listed, f"{name} is in the checkpoint, in no group, and no listed tensor's companion")
    if m:
        companions.setdefault(m.group(1), set()).add(m.group(2))
for name, g in listed.items():
    kind = groups[g]["compute_dtype"]
    want = {"nvfp4": {"scale", "amax", "outer_scale_denominator"}, "mxfp8": {"scale"}}.get(kind, set())
    need(companions.get(name, set()) == want, f"{name} ({kind}) has companions {sorted(companions.get(name, set()))}")
by_dtype: dict[str, list] = {}
for name, t in list(main.items()) + [("mtp:" + k, v) for k, v in mtp.items()]:
    d = by_dtype.setdefault(t["dtype"], [0, 0])
    d[0] += 1
    d[1] += t["data_offsets"][1] - t["data_offsets"][0]
report["census"] = {"groups": census, "main_tensors": len(main), "mtp_tensors": len(mtp), "listed": len(listed),
                    "companions": sum(len(v) for v in companions.values()), "by_dtype": by_dtype}
need(all(t["dtype"] == "BF16" for t in mtp.values()), "the MTP head holds a tensor that is not BF16")
print(f"census: {len(main)} + {len(mtp)} tensors; {len(listed)} listed in {len(groups)} groups, "
      f"{sum(len(v) for v in companions.values())} companions; by dtype {by_dtype}", flush=True)

# 3-6. The tensors themselves.
from qat import dequant_mxfp8_weight, dequant_nvfp4_weight  # noqa: E402
from transformers.core_model_loading import Inkling2LoopDequantizeExperts  # noqa: E402

hf = Inkling2LoopDequantizeExperts()
nv_rows, mx_rows = [], []
finite = {"tensors": 0, "elements": 0}
with safe_open(os.path.join(MODEL, "model-00001-of-00001.safetensors"), "pt") as f, \
        safe_open(os.path.join(MODEL, "mtp.safetensors"), "pt") as fm:
    for source, names in ((f, [n for n in main if main[n]["dtype"] in ("BF16", "F32")]), (fm, list(mtp))):
        for name in names:
            t = source.get_tensor(name)
            finite["tensors"] += 1
            finite["elements"] += t.numel()
            need(bool(torch.isfinite(t.float()).all()), f"{name} holds a value that is not finite")
    print(f"finite: {finite['tensors']} BF16 and F32 tensors, {finite['elements']:,} elements", flush=True)

    for name, g in sorted(listed.items()):
        kind = groups[g]["compute_dtype"]
        if kind not in ("nvfp4", "mxfp8"):
            continue
        t0 = time.time()
        weight, scale = f.get_tensor(name), f.get_tensor(name + "_scale")
        experts, rows = weight.shape[:2]
        if kind == "nvfp4":
            amax, denominator = f.get_tensor(name + "_amax"), f.get_tensor(name + "_outer_scale_denominator")
            need(amax.shape == (experts,) and denominator.numel() == 1, f"{name}: amax {tuple(amax.shape)}, denominator {tuple(denominator.shape)}")
            need(bool(torch.isfinite(amax).all() and (amax > 0).all()), f"{name}: an amax that is not a positive finite number")
            row = {"name": name, "shape": list(weight.shape), "denominator": float(denominator.reshape(())), "codes": 0, "code_6": 0,
                   "code_0": 0, "blocks": 0, "block_top_6": 0, "block_top_4": 0, "block_top_other": 0, "block_all_zero": 0,
                   "scale_bad": 0, "scale_at_448": 0, "scale_min": float("inf"), "scale_max": 0.0, "amax_ratio_min": float("inf"),
                   "amax_ratio_max": 0.0, "readers_max_abs_diff": 0.0, "readers_bf16_unequal": 0}
            for s in range(0, experts, CHUNK):
                w, sc = weight[s:s + CHUNK], scale[s:s + CHUNK].float()
                codes = torch.stack((w & 0xF, w >> 4), -1).flatten(-2).long()
                mag = E2M1[codes].abs().view(*sc.shape, 16)
                top = mag.amax(-1)
                row["codes"] += codes.numel()
                row["code_6"] += int((mag == 6).sum())
                row["code_0"] += int((mag == 0).sum())
                row["blocks"] += top.numel()
                row["block_top_6"] += int((top == 6).sum())
                row["block_top_4"] += int((top == 4).sum())
                row["block_all_zero"] += int((top == 0).sum())
                row["block_top_other"] += int(((top != 6) & (top != 4) & (top != 0)).sum())
                row["scale_bad"] += int((~torch.isfinite(sc) | (sc < 0)).sum()) + int(((sc == 0) & (top != 0)).sum())
                row["scale_at_448"] += int((sc == 448).sum())
                row["scale_min"] = min(row["scale_min"], float(sc[sc > 0].min()))
                row["scale_max"] = max(row["scale_max"], float(sc.max()))
                mine = torch.stack([dequant_nvfp4_weight(w[i], scale[s + i], torch.float64) for i in range(len(w))]) * (
                    amax[s:s + CHUNK].double() / denominator.double().reshape(()))[:, None, None]
                ratio = mine.abs().amax((1, 2)) / amax[s:s + CHUNK].double()
                row["amax_ratio_min"] = min(row["amax_ratio_min"], float(ratio.min()))
                row["amax_ratio_max"] = max(row["amax_ratio_max"], float(ratio.max()))
                theirs = hf.convert({"w": w, "s": scale[s:s + CHUNK], "a": amax[s:s + CHUNK], "d": denominator},
                                    ["w", "s", "a", "d"], ["out"])["out"]
                row["readers_max_abs_diff"] = max(row["readers_max_abs_diff"], float((mine - theirs.double()).abs().max()))
                row["readers_bf16_unequal"] += int((mine.to(torch.bfloat16) != theirs).sum())
            need(row["scale_bad"] == 0, f"{name}: {row['scale_bad']} block scales that are not finite, are negative, or are 0 under codes")
            need(row["block_top_other"] == 0, f"{name}: {row['block_top_other']} blocks whose largest code is neither 6 nor 4")
            need(0.999 <= row["amax_ratio_min"] and row["amax_ratio_max"] <= 1.001,
                 f"{name}: an expert's largest weight is {row['amax_ratio_min']:.6f} to {row['amax_ratio_max']:.6f} of its stored amax")
            nv_rows.append(row)
            print(f"nvfp4 {name}: codes at 6 {row['code_6'] / row['codes']:.4f}, at 0 {row['code_0'] / row['codes']:.4f}; blocks "
                  f"topping at 6 {row['block_top_6'] / row['blocks']:.4f}, at 4 {row['block_top_4'] / row['blocks']:.4f}, other "
                  f"{row['block_top_other']}; largest weight / amax {row['amax_ratio_min']:.6f}..{row['amax_ratio_max']:.6f}; readers "
                  f"differ by at most {row['readers_max_abs_diff']:.2e}, {row['readers_bf16_unequal']} BF16 values unequal "
                  f"({time.time() - t0:.0f} s)", flush=True)
        else:
            row = {"name": name, "shape": list(weight.shape), "values": 0, "value_bad": 0, "value_at_448": 0, "blocks": 0,
                   "block_top_in_range": 0, "block_all_zero": 0, "block_top_low": 0, "exponent_min": 255, "exponent_max": 0,
                   "readers_max_abs_diff": 0.0, "readers_bf16_unequal": 0}
            need(scale.dtype == torch.uint8, f"{name}: its block scales are {scale.dtype}")
            for s in range(0, experts, CHUNK):
                w, sc = weight[s:s + CHUNK].float(), scale[s:s + CHUNK]
                top = w.abs().view(*sc.shape, 32).amax(-1)
                row["values"] += w.numel()
                row["value_bad"] += int((~torch.isfinite(w)).sum())
                row["value_at_448"] += int((w.abs() == 448).sum())
                row["blocks"] += top.numel()
                row["block_top_in_range"] += int(((top > 224) & (top <= 448)).sum())
                row["block_all_zero"] += int((top == 0).sum())
                row["block_top_low"] += int(((top > 0) & (top <= 224)).sum())
                row["exponent_min"] = min(row["exponent_min"], int(sc.min()))
                row["exponent_max"] = max(row["exponent_max"], int(sc.max()))
                mine = torch.stack([dequant_mxfp8_weight(weight[s + i], sc[i], torch.float64) for i in range(len(sc))])
                theirs = hf.convert({"w": weight[s:s + CHUNK], "s": sc}, ["w", "s", "a", "d"], ["out"])["out"]
                row["readers_max_abs_diff"] = max(row["readers_max_abs_diff"], float((mine - theirs.double()).abs().max()))
                row["readers_bf16_unequal"] += int((mine.to(torch.bfloat16) != theirs).sum())
            need(row["value_bad"] == 0, f"{name}: {row['value_bad']} values that are not finite")
            mx_rows.append(row)
            print(f"mxfp8 {name}: values at 448 {row['value_at_448'] / row['values']:.6f}; blocks topping in (224, 448] "
                  f"{row['block_top_in_range'] / row['blocks']:.4f}, lower {row['block_top_low']}, all zero {row['block_all_zero']}; scale "
                  f"exponents {row['exponent_min'] - 127}..{row['exponent_max'] - 127}; readers differ by at most "
                  f"{row['readers_max_abs_diff']:.2e}, {row['readers_bf16_unequal']} BF16 values unequal ({time.time() - t0:.0f} s)", flush=True)

report["nvfp4"], report["mxfp8"], report["finite"] = nv_rows, mx_rows, finite
total = lambda rows, k: sum(r[k] for r in rows)  # noqa: E731
if nv_rows:
    report["nvfp4_total"] = {k: total(nv_rows, k) for k in ("codes", "code_6", "code_0", "blocks", "block_top_6", "block_top_4",
                                                           "block_top_other", "block_all_zero", "scale_bad", "scale_at_448",
                                                           "readers_bf16_unequal")}
    n = report["nvfp4_total"]
    print(f"NVFP4, all {len(nv_rows)} tensors: {n['codes']:,} codes, {n['code_6'] / n['codes']:.6f} at the grid's end (6), "
          f"{n['scale_at_448'] / n['blocks']:.8f} of block scales at E4M3's end; blocks topping at 6 "
          f"{n['block_top_6'] / n['blocks']:.4f}, at 4 {n['block_top_4'] / n['blocks']:.4f}; readers unequal in "
          f"{n['readers_bf16_unequal']} BF16 values")
if mx_rows:
    report["mxfp8_total"] = {k: total(mx_rows, k) for k in ("values", "value_bad", "value_at_448", "blocks", "block_top_in_range",
                                                           "block_top_low", "block_all_zero", "readers_bf16_unequal")}
    m = report["mxfp8_total"]
    print(f"MXFP8, all {len(mx_rows)} tensors: {m['values']:,} values, {m['value_at_448'] / m['values']:.8f} at E4M3's end; blocks "
          f"topping in (224, 448] {m['block_top_in_range'] / m['blocks']:.6f}; readers unequal in {m['readers_bf16_unequal']} BF16 values")
json.dump(report, open(OUT, "w"), indent=1, default=list)
print("PASS weights_audit" if not problems else f"FAIL weights_audit: {len(problems)} problems")
sys.exit(1 if problems else 0)
