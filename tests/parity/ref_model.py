"""Transformers 5.24.1's Inkling2Loop text model with the checkpoint's weights and QAT experts (`qat.QATExperts`).

Run with transformers 5.24.1 first on sys.path (the image has 5.22.2, which has no inkling2_loop):
    PYTHONPATH=/root/.cache/ref-tf524 python3 ...

Names are mapped by transformers' own conversion rules for "inkling2_loop_text" (`conversion_mapping.py`), applied
to each checkpoint key in turn; the conversions that take several tensors (the message queries' merge, the experts)
and the unembedding's unpadding are done here as transformers' ops define them. Every checkpoint key must be used and
every model parameter set, or loading fails.
"""
from __future__ import annotations

import json
import os
import re

import torch
from safetensors import safe_open

from qat import QATExperts

MODEL_DIR = os.environ.get("INKLING_MODEL", "/models/Inkling-2-Mini")


def load_reference(dtype: torch.dtype, device="cuda", exact_functions=True, gamma_after=False, round_bf16=True,
                   functions=None, act_order="tml", act_quant=True):
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming

    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    text = dict(cfg["text_config"])
    text_cfg = Inkling2LoopTextConfig(**text)
    text_cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(text_cfg)
    # The dense expert tensors (49 GB in bf16) are never made: the QAT experts hold the checkpoint's own.
    for layer in model.model.layers:
        layer.mlp.experts = torch.nn.Identity()
    model.to_empty(device=device)
    model.to(dtype)
    # transformers keeps these fp32 whatever the model dtype (`_keep_in_fp32_modules_strict`).
    keep_fp32 = Inkling2LoopForCausalLM._keep_in_fp32_modules_strict
    for name, p in model.named_parameters():
        if any(k in name for k in keep_fp32):
            p.data = p.data.float()
    for name, b in model.named_buffers():
        if "e_score_correction_bias" in name:
            b.data = b.data.float()

    quant = json.load(open(os.path.join(MODEL_DIR, "hf_quant_config.json")))["model"]["parameter_groups"]
    mxfp8 = {t for g in quant if g["compute_dtype"] == "mxfp8" for t in g["tensors"]}

    rules = [r for r in get_checkpoint_conversion_mapping("inkling2_loop_text") if isinstance(r, WeightRenaming)]

    def rename(key: str) -> str:
        for r in rules:
            new, matched = r.rename_source_key(key)
            if matched is not None:
                key = new
        return key

    params = dict(model.named_parameters())
    params.update(dict(model.named_buffers()))
    unset = set(params)
    experts: dict[int, dict] = {}
    queries = {}
    used = set()
    f = safe_open(os.path.join(MODEL_DIR, "model-00001-of-00001.safetensors"), "pt", device="cpu")
    for key in f.keys():
        if not key.startswith("model.llm.") and key != "model.llm.unembed.weight":
            continue
        m = re.match(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_(.*)$", key)
        if m:
            experts.setdefault(int(m[1]), {})[f"{m[2]}_{m[3]}"] = f.get_tensor(key).to(device)
            used.add(key)
            continue
        if key.endswith(("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries")):
            queries[key.rsplit(".", 1)[1]] = f.get_tensor(key)
            used.add(key)
            continue
        if key == "model.llm.unembed.weight":
            target = "lm_head.weight"
            t = f.get_tensor(key)[: text_cfg.unpadded_vocab_size]
        else:
            target = rename(key)
            t = f.get_tensor(key)
        if target not in params:
            raise KeyError(f"{key} -> {target}: no such parameter")
        p = params[target]
        if p.shape != t.shape:
            raise ValueError(f"{key} -> {target}: {tuple(t.shape)} != {tuple(p.shape)}")
        p.data.copy_(t.to(p.dtype))
        unset.discard(target)
        used.add(key)
    # Inkling2LoopMergeMessageQueries: (num_loop_layers, 4, D) = [query, key, value, mlp] of each loop layer.
    q = queries["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
    kv = queries["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
    merged = torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)
    params["model.message_input.query"].data.copy_(merged.to(params["model.message_input.query"].dtype))
    unset.discard("model.message_input.query")

    for i, layer in enumerate(model.model.layers):
        nvfp4 = f"model.llm.layers.{i}.mlp.experts.w13_weight" not in mxfp8
        layer.mlp.experts = QATExperts(experts[i], nvfp4, text_cfg.mlp_gate_softcap, text_cfg.mlp_up_softcap,
                                       exact_functions=exact_functions, gamma_after=gamma_after,
                                       round_bf16=round_bf16, functions=functions, act_order=act_order,
                                       act_quant=act_quant)
    leftover = [k for k in f.keys() if k.startswith("model.llm.") and k not in used]
    if leftover or unset:
        raise RuntimeError(f"unused checkpoint keys {leftover[:10]} ({len(leftover)}); unset params "
                           f"{sorted(unset)[:10]} ({len(unset)})")
    model.eval()
    return model, text_cfg
