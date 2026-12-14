"""Reference forward of a prompt: every decoder layer visit's output and the logits at chosen positions.

    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity python3 ref_capture.py <ids.pt> <out.pt> <mode>

mode "oracle": fp32 throughout (TF32 off), exact sigmoid/tanh in the experts, no bf16 rounding but the experts'
declared quantization: the model's arithmetic at a precision far above bf16's.
mode "bf16": transformers' own bf16 execution, the experts in TML's dataflow with bf16 kernel outputs.
A fourth argument, a vLLM capture, makes the run teacher-forced: each decoder layer visit computes its output from
vLLM's inputs for that visit (its hidden state, the AttnRes blocks and the loop messages, all made of vLLM's earlier
outputs) and records it, then hands vLLM's own output on; the logits are the reference head on vLLM's final state.
Errors then do not compound from layer to layer: each visit's difference is that layer's alone.
"""
import sys
import time

import torch

from ref_model import load_reference

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")


def main():
    ids_path, out_path, mode = sys.argv[1:4]
    data = torch.load(ids_path)
    ids = data["ids"].cuda()[None]
    positions = data["logit_positions"]
    t = time.time()
    if mode == "oracle":
        model, _ = load_reference(torch.float32, exact_functions=True, round_bf16=False)
    elif mode == "bf16":
        model, _ = load_reference(torch.bfloat16, exact_functions=False, round_bf16=True)
    else:
        raise ValueError(mode)
    print(f"loaded in {time.time() - t:.1f}s; {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    own = []
    if len(sys.argv) > 4:
        teacher = torch.load(sys.argv[4])
        forced = teacher["hidden_states"]
        assert len(forced) == model.config.total_num_hidden_layers
        counter = {"v": 0}

        def hook(module, args, kwargs, output):
            v = counter["v"]
            counter["v"] += 1
            own.append(output[0].to(torch.float32).cpu() if output.dim() == 3 else output.float().cpu())
            return forced[v].to(output.device, output.dtype).reshape(output.shape)

        for layer in model.model.layers:
            layer.register_forward_hook(hook, with_kwargs=True)

        def embed_hook(module, args, output):
            emb = teacher["embeds"].to(output.device, output.dtype).reshape(output.shape)
            own.insert(0, output[0].float().cpu())
            return emb

        model.model.embed_tokens.register_forward_hook(embed_hook)
    t = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True,
                    logits_to_keep=torch.tensor(positions, device="cuda"))
    torch.cuda.synchronize()
    print(f"forward in {time.time() - t:.1f}s", flush=True)
    hs = own if own else [h[0].to(torch.float32).cpu() for h in out.hidden_states]
    torch.save({"hidden_states": hs, "logits": out.logits[0].float().cpu(), "logit_positions": positions,
                "mode": mode}, out_path)
    print(f"saved {len(hs)} hidden states, logits {tuple(out.logits.shape)}")


if __name__ == "__main__":
    main()
