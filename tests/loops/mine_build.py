"""Candidate loop-prone contexts from the DeepSWE run's own turns, rendered as the server renders them (2026-12-08).

Run in the server's image, offline (render path as tests in ~/inkling/cache/audit-prompt/render_compare.py: what
OnlineRenderer.render_chat does for Inkling 2, with the server's TML text encoder):
    python3 mine_build.py <reqs dir> <out json>
<reqs dir> holds reconstruct.mjs's output (every Chat Completions body Pi sent, rebuilt from its session with Pi
0.83.0 + patches 01-08). Candidates:
  - the 7 tasks that looped in the run: 16 turns each, evenly spaced over the turns whose context is 20k-95k tokens
    (loops set in at 30k-88k);
  - every other task: its longest turn under 95k tokens.
Contexts over 99,000 rendered tokens are dropped (the probe's engine holds 100,000 with room for 300 more).
"""
import glob
import json
import os
import sys

MODEL = "/model"
LOOP_TASKS = ("scriggo-method-declarations", "anko-default-function-arguments", "dynamodb-toolbox-lazy-recursive",
              "koota-query-predicates", "koota-pair-relation-tracking", "oxvg-structural-selector-preservation",
              "valibot-recursive-schema-composition")
PER_LOOP_TASK, LO, HI, MAX_IDS = 16, 20_000, 95_000, 99_000


def est_tokens(body):
    return len(json.dumps(body["messages"], ensure_ascii=False)) / 3.3


_stok = None


def server_tokenizer():
    global _stok
    if _stok is None:
        from transformers import AutoTokenizer
        import vllm.renderers.inkling as ink
        tok = AutoTokenizer.from_pretrained(MODEL)
        kw = {"text_encoder": ink._inkling2_text_encoder(tok)} if hasattr(ink, "_inkling2_text_encoder") else {}
        _stok = ink._HfBackedTmlTokenizer(tok, split_special_tokens=True, **kw)
    return _stok


def render(body):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.inkling import _resolve_inkling2_reasoning_effort
    from vllm.renderers.inkling_encoding import render_inkling2_messages
    req = ChatCompletionRequest.model_validate({**body, "kv_scope": "mine"})
    tool_dicts = None if req.tools is None else [t.model_dump() for t in req.tools]
    params = req.build_chat_params(None, "string", reasoning_effort_map=None)
    kw = dict(params.chat_template_kwargs or {})
    kw.setdefault("tools", tool_dicts)
    return list(render_inkling2_messages(
        req.messages, server_tokenizer(), tools=kw.get("tools"), tool_choice=params.tool_choice,
        parallel_tool_calls=params.parallel_tool_calls,
        reasoning_effort=_resolve_inkling2_reasoning_effort(kw.get("reasoning_effort")),
        continue_final_message=bool(kw.get("continue_final_message"))))


def main(reqs, out_path):
    # ONLY=<task,...> (2026-12-10, held-out set): just those tasks, PER (default 16) turns each, all treated as loop
    # tasks. Trial names truncate the task to 32 characters, so tasks are matched by prefix.
    only = [t for t in os.environ.get("ONLY", "").split(",") if t]
    per = int(os.environ.get("PER", PER_LOOP_TASK))
    picks = []
    for f in sorted(glob.glob(os.path.join(reqs, "*", "*.jsonl"))):
        trial = os.path.basename(f)[:-6]
        task = trial.split("__")[0]
        if only:
            task = next((t for t in only if t.startswith(task)), None)
            if task is None:
                continue
        turns = []
        for line in open(f):
            if not line.strip():
                continue
            o = json.loads(line)
            if o["kind"] == "turn":
                turns.append((o["i"], est_tokens(o["body"]), o["body"]))
        if task in LOOP_TASKS or only:
            band = [t for t in turns if LO <= t[1] <= HI]
            step = max(1, len(band) / per)
            chosen = [band[int(k * step)] for k in range(min(per, len(band)))]
        else:
            under = [t for t in turns if t[1] <= HI]
            chosen = [max(under, key=lambda t: t[1])] if under else []
        picks += [(task, trial, i, body) for i, _, body in chosen]
    out = {}
    for task, trial, i, body in picks:
        ids = render(body)
        if len(ids) > MAX_IDS:
            print("skip (too long)", trial, i, len(ids), flush=True)
            continue
        out[f"{trial}#{i}"] = {"task": task, "loop_task": task in LOOP_TASKS or bool(only), "turn": i, "prompt_ids": ids}
        print(trial, i, len(ids), flush=True)
    json.dump(out, open(out_path, "w"))
    print("contexts", len(out), "loop-task", sum(v["loop_task"] for v in out.values()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
