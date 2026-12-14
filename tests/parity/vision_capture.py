"""vLLM side of the vision parity: each test image sent as a data URL through LLM.chat (the served path), with the
encoder's input pixels and output embeddings recorded.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python3 vision_capture.py <out.pt>
"""
import base64
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch

from vision_images import images

CAP = []


def main():
    from vllm import LLM, SamplingParams
    from vllm.models.inkling2.nvidia import vision
    forward = vision.Inkling2VisionEncoder.forward

    def _forward(self, pixels, grid_thw):
        out = forward(self, pixels, grid_thw)
        CAP.append({"pixels": pixels.cpu(), "grid_thw": grid_thw.cpu(), "embeds": out.float().cpu()})
        return out

    vision.Inkling2VisionEncoder.forward = _forward
    imgs = images()
    big = os.environ.get("VISION_SET") == "range"  # a 4,096-pixel image is 10,610 tokens: the served step and a window for it
    llm = LLM(model="/models/Inkling-2-Mini", max_model_len=12288 if big else 4096, gpu_memory_utilization=0.92,
              enforce_eager=True, max_num_seqs=1, max_num_batched_tokens=1024 if big else 4096, enable_prefix_caching=False,
              limit_mm_per_prompt={"image": 1}, mm_processor_cache_gb=0)
    CAP.clear()  # drop the profiling run
    names = []
    for name, data in imgs.items():
        mime = "image/jpeg" if name.endswith(".jpg") else "image/png"
        url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": "Describe this image."}]}]
        llm.chat(msgs, SamplingParams(max_tokens=1, temperature=0))
        names.append(name)
    assert len(CAP) == len(names), (len(CAP), names)
    torch.save({"names": names, "caps": CAP}, sys.argv[1])
    print("captured", names, [tuple(c["embeds"].shape) for c in CAP])


if __name__ == "__main__":
    main()
