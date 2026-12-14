"""vLLM's forward of a prompt in one prefill: every decoder layer visit's output and the logits at chosen positions.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python3 vllm_capture.py <ids.pt> <out.pt> [make <num_tokens>]

With `make N`, first renders a long chat (the served renderer, reasoning effort high) and keeps its first N tokens
as the prompt, written to <ids.pt>. The layer visit outputs are `stack[num_blocks]` after each
`Inkling2LoopModel._run_layer`: the bf16 hidden state a decoder layer leaves (transformers' layer output).
"""
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

CAPTURE = {"visits": [], "logits": None, "logit_positions": None, "active": False}


def patch():
    from vllm.models.inkling2.nvidia import loop, model

    run_layer = loop.Inkling2LoopModel._run_layer

    def _run_layer(self, i, pass_idx, stack, num_blocks, *args, **kwargs):
        nb, inputs = run_layer(self, i, pass_idx, stack, num_blocks, *args, **kwargs)
        if CAPTURE["active"]:
            keep = os.environ.get("CAPTURE_VISITS", "1") == "1"
            CAPTURE["visits"].append(((i, pass_idx), stack[nb].float().cpu() if keep else None))
        return nb, inputs

    loop.Inkling2LoopModel._run_layer = _run_layer

    forward = loop.Inkling2LoopModel.forward

    def _forward(self, positions, inputs_embeds, *args, **kwargs):
        if CAPTURE["active"]:
            CAPTURE.setdefault("embeds_all", []).append(inputs_embeds.float().cpu())
        return forward(self, positions, inputs_embeds, *args, **kwargs)

    loop.Inkling2LoopModel.forward = _forward

    attention = model.Inkling2DecoderLayer.attention

    def _attention(self, positions, inputs, tau, out=None, pass_idx=0):
        result = attention(self, positions, inputs, tau, out=out, pass_idx=pass_idx)
        if CAPTURE["active"] and os.environ.get("CAPTURE_ATTN") == "1":
            n = CAPTURE.setdefault("attn_calls", 0)
            CAPTURE["attn_calls"] = n + 1
            only = os.environ.get("CAPTURE_ATTN_VISITS")
            keep = only is None or (n % 48) in {int(x) for x in only.split(",")}
            CAPTURE.setdefault("attn", []).append(
                ([t.to(torch.bfloat16).cpu() for t in inputs], result.to(torch.bfloat16).cpu()) if keep else None)
        return result

    model.Inkling2DecoderLayer.attention = _attention

    from vllm.models.inkling2.nvidia import moe

    moe_forward = moe.Inkling2MoE.forward

    def _moe_forward(self, x, *args, **kwargs):
        result = moe_forward(self, x, *args, **kwargs)
        if CAPTURE["active"] and os.environ.get("CAPTURE_MOE") == "1" and len(CAPTURE.setdefault("moe", [])) < 48:
            ids = self.routed_expert_ids(x.contiguous())
            CAPTURE["moe"].append((x.to(torch.bfloat16).cpu(), result.to(torch.bfloat16).cpu(), ids.cpu()))
        return result

    moe.Inkling2MoE.forward = _moe_forward

    compute_logits = model.Inkling2ForConditionalGeneration.compute_logits

    def _compute_logits(self, hidden_states, *args, **kwargs):
        logits = compute_logits(self, hidden_states, *args, **kwargs)
        if CAPTURE["active"] and logits is not None:
            # Prompt logprobs call this chunk by chunk over the prompt's positions, in order, and the sampler once
            # for the last; only the rows at the chosen positions are kept (all of them would not fit in memory).
            n = logits.shape[0]
            if n == 1:
                CAPTURE.setdefault("single", []).append(logits.float().cpu())
            else:
                start = CAPTURE.get("offset", 0)
                CAPTURE["offset"] = start + n
                want = [p - start for p in CAPTURE["logit_positions"] if start <= p < start + n]
                if want:
                    CAPTURE.setdefault("rows", []).append(logits[want].float().cpu())
        return logits

    model.Inkling2ForConditionalGeneration.compute_logits = _compute_logits


CHAT = [
    {"role": "system", "content": "You are a careful assistant. Explain your reasoning, then answer."},
    {"role": "user", "content": "Here is a log of a small service. Find the first error and say what caused it.\n"
     + "\n".join(f"2026-11-26T04:{i // 60:02d}:{i % 60:02d}Z worker-{i % 7} INFO processed batch {i * 37 % 1000} "
                 f"in {(i * 13) % 97 + 3} ms, queue depth {(i * 29) % 41}" for i in range(int(os.environ.get("LOGLINES", 80))))
     + "\n2026-11-26T04:06:41Z worker-3 ERROR batch 777: checksum mismatch after retry (expected 9f2c, got 9f2d)"},
]


def main():
    ids_path, out_path = sys.argv[1:3]
    from vllm import LLM, SamplingParams
    patch()
    n = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[3] == "make" else None
    llm = LLM(model="/models/Inkling-2-Mini", max_model_len=int(os.environ.get("MAXLEN", 4096)), gpu_memory_utilization=0.92, enforce_eager=True,
              max_num_seqs=1, max_num_batched_tokens=int(os.environ.get("MNBT", os.environ.get("MAXLEN", 4096))), enable_prefix_caching=False,
              limit_mm_per_prompt={"image": 0})
    if n is not None:
        tok = llm.get_tokenizer()
        first = llm.chat(CHAT, SamplingParams(max_tokens=1, temperature=0),
                         chat_template_kwargs={"reasoning_effort": "high"})[0]
        ids = list(first.prompt_token_ids)
        assert len(ids) >= n, (len(ids), n)
        ids = ids[:n]
        positions = sorted(set(range(0, n, max(1, n // 64))) | set(range(n - 16, n)))
        torch.save({"ids": torch.tensor(ids), "logit_positions": positions, "text": tok.decode(ids)}, ids_path)
    data = torch.load(ids_path)
    ids = data["ids"].tolist()
    CAPTURE["logit_positions"] = data["logit_positions"]
    CAPTURE["active"] = True
    gen = int(os.environ.get("DECODE", "0"))
    if gen:
        # Prefill (in chunks of max_num_batched_tokens) then gen - 1 decode forwards; the positions they cover
        # are the prompt and every generated token but the last.
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=gen, temperature=0,
                                                                    ignore_eos=True, detokenize=False))[0]
        new = list(o.outputs[0].token_ids)
        CAPTURE["active"] = False
        ids = ids + new[:-1]
        data["ids"] = torch.tensor(ids)
        data["logit_positions"] = sorted(set(data["logit_positions"]) | set(range(len(ids) - gen + 1, len(ids))))
        torch.save(data, out_path + ".ids.pt")
    else:
        llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0,
                                                                detokenize=False))
    CAPTURE["active"] = False
    if gen:
        # The sampler's rows, one per decode step.
        CAPTURE["logits"] = None
        CAPTURE["decode_logits"] = torch.cat(CAPTURE.get("single", []))
    else:
        assert CAPTURE.get("offset") == len(ids), (CAPTURE.get("offset"), len(ids))
        CAPTURE["logits"] = torch.cat(CAPTURE["rows"])
        assert CAPTURE["logits"].shape[0] == len(data["logit_positions"])
    visits = CAPTURE["visits"]
    # Each forward contributes one output per layer visit; a visit's full-sequence tensor is its outputs from
    # every forward, in order (one request: the forwards cover consecutive positions).
    num_visits = 48
    assert len(visits) % num_visits == 0, len(visits)
    forwards = len(visits) // num_visits
    order = [k for k, _ in visits[:num_visits]]
    if visits[0][1] is not None:
        hs = [torch.cat([visits[f * num_visits + v][1] for f in range(forwards)]) for v in range(num_visits)]
        assert hs[0].shape[0] == len(ids), (hs[0].shape, len(ids))
    else:
        hs = []
    attn = CAPTURE.get("attn", [])
    if attn:
        stitched = []
        for v in range(num_visits):
            parts = [attn[f * num_visits + v] for f in range(forwards)]
            if parts[0] is None:
                stitched.append(None)
                continue
            inputs = [torch.cat([p[0][j] for p in parts]) for j in range(len(parts[0][0]))]
            stitched.append((inputs, torch.cat([p[1] for p in parts])))
        CAPTURE["attn"] = stitched
    embeds_all = CAPTURE.get("embeds_all")
    if embeds_all:
        CAPTURE["embeds"] = torch.cat(embeds_all)
    torch.save({"hidden_states": hs, "visit_order": order, "logits": CAPTURE["logits"],
                "embeds": CAPTURE.get("embeds"), "attn": CAPTURE.get("attn", []), "moe": CAPTURE.get("moe", []), "forwards": forwards,
                "decode_logits": CAPTURE.get("decode_logits"), "logit_positions": data["logit_positions"]}, out_path)
    print(f"saved {len(hs)} visits {order[:3]}..{order[-2:]}, logits "
          f"{None if CAPTURE['logits'] is None else tuple(CAPTURE['logits'].shape)}")


if __name__ == "__main__":
    main()
