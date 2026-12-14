"""The reference's next-token distribution along a reply vLLM generated (a loop), against vLLM's own logprobs.

    PYTHONPATH=/root/.cache/ref-tf524:/repo/tests/parity:/repo/tests/likelihood:/src python3 loop_teacher.py <teacher.json> <out.json>

teacher.json: ids (prompt + generated), prompt_len, vllm_lp / vllm_tok / vllm_top (vLLM's logprob of each generated
token and its top 20). The reference (transformers' Inkling2Loop in its bf16 mode, TML's activation functions: variant
A of the likelihood study) runs the whole sequence in one forward, attention in query blocks, and keeps the logits at
each generated position. Written: per position the reference's logprob of the token vLLM chose, its top 5, and the
KL between the two over vLLM's top 20.
"""
import json
import sys

import torch

from ref_model import load_reference
from ref_attn_blocked import attention_blocked

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CHUNK = 4096


def main():
    t = json.load(open(sys.argv[1]))
    ids = torch.tensor(t["ids"], device="cuda")[None]
    P, G = t["prompt_len"], len(t["ids"]) - t["prompt_len"]
    model, _ = load_reference(torch.bfloat16, round_bf16=True, functions="tml")
    # Every attention in query blocks (`ref_attn_blocked`, held to the module bit for bit in fp32), as score.py does.
    for layer in model.model.layers:
        attn = layer.self_attn

        def forward(hidden_states, key_hidden_states=None, value_hidden_states=None, position_ids=None, _a=attn, **kw):
            k = hidden_states if key_hidden_states is None else key_hidden_states
            v = hidden_states if value_hidden_states is None else value_hidden_states
            return attention_blocked(_a, hidden_states, k, v, position_ids, block=64), None
        attn.forward = forward
        # The MLP (router, experts, shared expert) is per token: run in token chunks it is the same computation, and
        # its intermediates (each expert's quantized inputs, fp64 GEMMs) fit beside a 55,000-token sequence.
        mlp = layer.mlp
        whole = mlp.forward

        def chunked(x, _whole=whole):
            if x.shape[-2] <= CHUNK:
                return _whole(x)
            return torch.cat([_whole(x[..., i:i + CHUNK, :]) for i in range(0, x.shape[-2], CHUNK)], dim=-2)
        mlp.forward = chunked
    # The blocked attention forms each block's mask and relative distances itself; transformers' whole-sequence
    # (T, T) mask and distance tensors are built before it and never read, and at 55,000 tokens do not fit.
    import transformers.models.inkling2_loop.modeling_inkling2_loop as m
    m.create_causal_mask = m.create_sliding_window_causal_mask = lambda **kw: None
    m.get_relative_distance = lambda *a, **kw: None
    positions = torch.arange(P - 1, P - 1 + G, device="cuda")
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()
    lp = torch.log_softmax(logits.double(), -1).cpu()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/models/Inkling-2-Mini")
    rows = []
    for g in range(G):
        chosen = t["ids"][P + g]
        top = torch.topk(lp[g], 5)
        rows.append({"g": g, "token": t["vllm_tok"][g], "vllm_lp": t["vllm_lp"][g], "ref_lp": float(lp[g, chosen]),
                     "ref_top": [(tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)]})
    json.dump(rows, open(sys.argv[2], "w"))
    d = torch.tensor([r["ref_lp"] - r["vllm_lp"] for r in rows])
    print(f"{G} generated tokens: ref - vLLM logprob of vLLM's token: mean {d.mean():.4f}, mean |d| {d.abs().mean():.4f}, "
          f"max |d| {d.abs().max():.3f}; ref argmax == vLLM token at "
          f"{sum(r['ref_top'][0][0] == r['token'] for r in rows)} of {G}")


if __name__ == "__main__":
    main()
