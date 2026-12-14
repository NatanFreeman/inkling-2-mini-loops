"""Render Pi's real Chat Completions bodies through this server's request path (ChatCompletionRequest validation,
build_chat_params, render_inkling2_messages: what OnlineRenderer.render_chat does) and through Thinking Machines'
renderer (tml_renderers 0.5.0: chat.MessageList.from_openai_chat_dicts + renderers.Inkling2), token for token.

    PYTHONPATH=/tmlr python3 render_compare.py <reqs dir> <out jsonl> [--variant raw|rc] [--effort 0.9] [--jobs N]

variant raw: TML reads Pi's dicts as sent. variant rc: an assistant's `reasoning` is renamed `reasoning_content`
(the OpenAI Chat field TML's reader takes) before TML reads it; the server is always given the dicts as sent.
"""
import glob, json, os, sys
from multiprocessing import Pool

MODEL = "/models/Inkling-2-Mini"
args = sys.argv[1:]
REQS, OUT = args[0], args[1]
VARIANT = args[args.index("--variant") + 1] if "--variant" in args else "raw"
EFFORT = float(args[args.index("--effort") + 1]) if "--effort" in args else 0.9
JOBS = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 4
LIMIT = args[args.index("--only") + 1] if "--only" in args else None

_tok = None
def tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
    return _tok


_stok = None
def server_tokenizer():
    """The renderer's tokenizer adapter as InklingRenderer builds it for Inkling2 (with the server patch, when the
    installed vllm has it: its text encoder)."""
    global _stok
    if _stok is None:
        import vllm.renderers.inkling as ink
        kw = {}
        if hasattr(ink, "_inkling2_text_encoder"):
            kw["text_encoder"] = ink._inkling2_text_encoder(tok())
        _stok = ink._HfBackedTmlTokenizer(tok(), split_special_tokens=True, **kw)
    return _stok


def vllm_ids(body):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.inkling import _HfBackedTmlTokenizer, _resolve_inkling2_reasoning_effort
    from vllm.renderers.inkling_encoding import render_inkling2_messages
    req = ChatCompletionRequest.model_validate({**json.loads(json.dumps(body)), "kv_scope": "audit"})
    tool_dicts = None if req.tools is None else [t.model_dump() for t in req.tools]
    params = req.build_chat_params(None, "string", reasoning_effort_map=None)
    kw = dict(params.chat_template_kwargs or {})
    kw.setdefault("tools", tool_dicts)
    return render_inkling2_messages(
        req.messages, server_tokenizer(), tools=kw.get("tools"),
        tool_choice=params.tool_choice, parallel_tool_calls=params.parallel_tool_calls,
        reasoning_effort=_resolve_inkling2_reasoning_effort(kw.get("reasoning_effort")),
        continue_final_message=bool(kw.get("continue_final_message")))


def tml_messages(body):
    msgs = json.loads(json.dumps(body["messages"]))
    if VARIANT == "rc":
        for m in msgs:
            if m.get("role") == "assistant" and "reasoning" in m:
                m["reasoning_content"] = m.pop("reasoning")
    return msgs


def tml_ids(body):
    from tml_renderers import chat, renderers
    effort = body.get("reasoning_effort")
    eff = EFFORT if effort is None else {"none": 0.0, "low": 0.2, "medium": 0.7, "high": 0.9}.get(effort, effort)
    r = renderers.Inkling2(effort=eff)
    tools = body.get("tools")
    ml = chat.MessageList.from_openai_chat_dicts(tml_messages(body), tools=tools) if tools else \
        chat.MessageList.from_openai_chat_dicts(tml_messages(body))
    spans, _ = r.render_for_completion(ml)
    out = []
    for s in spans:
        inner = s.span
        if type(inner).__name__ == "EncodedTextTokenSpan":
            out.extend(inner.tokens)
        else:
            out.append(type(inner).__name__)
    return out


def one(task):
    path, line_no, o = task
    body = o["body"]
    rec = {"file": os.path.basename(path), "job": path.split("/")[-2], "i": o["i"], "kind": o["kind"],
           "n_messages": len(body["messages"])}
    try:
        a = tml_ids(body)
    except Exception as e:  # noqa: BLE001
        a = f"TML raised {type(e).__name__}: {e}"
    try:
        b = vllm_ids(body)
    except Exception as e:  # noqa: BLE001
        b = f"vLLM raised {type(e).__name__}: {e}"
    if isinstance(a, str) or isinstance(b, str):
        rec.update(ok=False, tml_error=a if isinstance(a, str) else None, vllm_error=b if isinstance(b, str) else None)
        return rec
    rec["len_tml"], rec["len_vllm"] = len(a), len(b)
    rec["ok"] = a == b
    if not rec["ok"]:
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        dec = lambda xs: tok().decode([x for x in xs if isinstance(x, int)])
        rec.update(first_diff=i, ctx=dec(b[max(0, i - 30):i]), tml=dec(a[i:i + 25]), vllm=dec(b[i:i + 25]),
                   tml_ids=a[i:i + 6], vllm_ids=b[i:i + 6])
        # count of differing positions after aligning by a common-suffix check
        rec["same_suffix"] = next((k for k in range(min(len(a), len(b))) if a[-1 - k] != b[-1 - k]), min(len(a), len(b)))
    return rec


def tasks():
    for path in sorted(glob.glob(os.path.join(REQS, "*", "*.jsonl"))):
        if LIMIT and LIMIT not in path:
            continue
        for k, line in enumerate(open(path)):
            o = json.loads(line)
            if "body" in o:
                yield path, k, o


if __name__ == "__main__":
    # Import once before forking so workers share it.
    import vllm.entrypoints.openai.chat_completion.protocol  # noqa: F401
    import vllm.renderers.inkling  # noqa: F401
    import tml_renderers.renderers  # noqa: F401
    tok(); server_tokenizer()
    with Pool(JOBS) as pool, open(OUT, "w") as out:
        n = ok = 0
        for rec in pool.imap(one, tasks(), chunksize=2):
            n += 1; ok += bool(rec.get("ok"))
            out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"{ok}/{n} identical")
