"""Reference side of the vision parity: transformers 5.24.1's Inkling2VisionModel (fp32, TF32 off) with the
checkpoint's `model.visual.*` weights, on (a) the pixels transformers' own processor makes from the image bytes and
(b) the same pixels put through TML's input pipeline (CLIP-normalized, rounded to bf16, mapped to [-1, 1], rounded
to bf16: `ops/vision.py`, `_gather_patches_kernel`), against vLLM's encoder output for the same bytes.

    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity python3 vision_ref.py <vllm_vision.pt>
"""
import io
import json
import os
import sys

import torch
from PIL import Image
from safetensors import safe_open

from vision_images import images

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
MODEL = "/models/Inkling-2-Mini"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROCESSOR_CLIP_STD = (0.26862954, 0.2613026, 0.2757771)


def load_vision():
    from transformers import AutoConfig, AutoModel
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightRenaming
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    vcfg = AutoConfig.for_model(**cfg["vision_config"])
    vcfg._attn_implementation = "eager"
    model = AutoModel.from_config(vcfg).float().cuda().eval()
    rules = [r for r in get_checkpoint_conversion_mapping("inkling2") if isinstance(r, WeightRenaming)]
    params = dict(model.named_parameters())
    unset = set(params)
    f = safe_open(os.path.join(MODEL, "model-00001-of-00001.safetensors"), "pt", device="cpu")
    for key in f.keys():
        if not key.startswith("model.visual."):
            continue
        name = key
        for r in rules:
            new, matched = r.rename_source_key(name)
            if matched is not None:
                name = new
        name = name.removeprefix("model.vision_tower.")
        if name not in params:
            raise KeyError(f"{key} -> {name}")
        params[name].data.copy_(f.get_tensor(key).float())
        unset.discard(name)
    assert not unset, unset
    return model


def chunk_eager_attention():
    """transformers' eager attention holds every query-key score at once: a 4,096-pixel image is 169,744 vision
    tokens, 107 GiB of scores a head. The same computation, a block of queries at a time (the scores, the fp32
    softmax and the weighted sum of each query are what the eager function computes for it)."""
    from transformers.models.inkling2 import modeling_inkling2 as m

    whole = m.eager_attention_forward

    def chunked(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, **kw):
        n = query.shape[2]
        if n <= 16384 or position_bias is not None or sinks is not None or attention_mask is not None:
            return whole(module, query, key, value, attention_mask, scaling, dropout, position_bias, sinks, **kw)
        assert module.num_key_value_groups == 1
        out = torch.empty_like(query)
        kt = key.transpose(2, 3)
        for s in range(0, n, 256):
            w = torch.matmul(query[:, :, s:s + 256], kt) * scaling
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            out[:, :, s:s + 256] = torch.matmul(w, value)
        return out.transpose(1, 2).contiguous(), None

    m.eager_attention_forward = chunked


def tml_pixels(pv: torch.Tensor) -> torch.Tensor:
    """transformers' pixel values (2 x/255 - 1, padding at (-1/255) mapped likewise) -> the raw 0..255 values ->
    TML's pipeline."""
    raw = (pv + 1.0) * 0.5 * 255.0
    raw = raw.round()  # the processor's values are exact affine images of integers (and -1 for padding)
    raw = torch.where(pv < -1.0, torch.full_like(raw, -1.0), raw)
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=pv.device)
    pstd = torch.tensor(PROCESSOR_CLIP_STD, dtype=torch.float32, device=pv.device)
    std = torch.tensor(CLIP_STD, dtype=torch.float32, device=pv.device)
    v = ((raw / 255.0 - mean) / pstd).to(torch.bfloat16).float()
    return (2.0 * (v * std + mean) - 1.0).to(torch.bfloat16).float()


def main():
    from transformers import AutoImageProcessor
    cap = torch.load(sys.argv[1])
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = load_vision()
    chunk_eager_attention()
    import copy
    model_bf16 = copy.deepcopy(model).to(torch.bfloat16)
    imgs = images()
    print(f"{'image':>20} {'tokens':>6} {'vLLM-O(tml) relL2':>18} {'vLLM-O(hf) relL2':>17} {'O(hf)-O(tml)':>13} "
          f"{'cos(vLLM,O(tml))':>16}")
    for name, c in zip(cap["names"], cap["caps"]):
        img = Image.open(io.BytesIO(imgs[name]))
        bf = proc(images=[img], return_tensors="pt")
        pv = bf["pixel_values"].float().cuda()
        grid = bf["image_grid_thw"]
        assert torch.equal(grid, c["grid_thw"]), (grid, c["grid_thw"])
        # vLLM's raw pixels against the processor's: the same decode (no resize, the same composite).
        raw = ((pv + 1.0) * 0.5 * 255.0).round()
        raw = torch.where(pv < -1.0, torch.full_like(raw, -1.0), raw)
        same_pixels = torch.equal(raw.cpu().to(torch.bfloat16), c["pixels"])
        with torch.no_grad():
            o_hf = model(pixel_values=pv, image_grid_thw=grid).pooler_output.float()
            o_tml = model(pixel_values=tml_pixels(pv), image_grid_thw=grid).pooler_output.float()
            o_bf = model_bf16(pixel_values=tml_pixels(pv).to(torch.bfloat16),
                              image_grid_thw=grid).pooler_output.float()
        v = c["embeds"].cuda()
        rel = lambda a, b: ((a - b).norm() / b.norm()).item()
        cos = torch.nn.functional.cosine_similarity(v, o_tml, dim=-1).min().item()
        print(f"{name:>20} {v.shape[0]:6d} {rel(v, o_tml):18.3e} {rel(v, o_hf):17.3e} {rel(o_hf, o_tml):13.3e} "
              f"{cos:16.6f}  pixels equal: {same_pixels}  | bf16 ref-O(tml) {rel(o_bf, o_tml):.3e} "
              f"cos {torch.nn.functional.cosine_similarity(o_bf, o_tml, dim=-1).min().item():.6f}")


if __name__ == "__main__":
    main()
