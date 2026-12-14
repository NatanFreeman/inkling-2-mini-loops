"""vLLM's Inkling 2 renderer against Thinking Machines' own (`tml-renderers` 0.5.0, `renderers.Inkling2`, the TMLv0
renderer TML uses "for training and inference"), token for token, on a corpus of OpenAI-format conversations.

    PYTHONPATH=/root/.cache/tmlr:<vllm> python3 test_renderer.py [--verbose]

Image content is compared as the marker token followed by the image's token count (vLLM's renderer emits the marker
and its processor appends that many pad tokens; TML's renderer emits an image span of that count).
"""
import base64
import io
import json
import sys

from PIL import Image

MODEL = "/models/Inkling-2-Mini"
IMAGE_MARKER = 200005


def png(w, h):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                         "offset": {"type": "integer", "minimum": 0}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run", "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"},
                                                         "env": {"type": "object",
                                                                 "additionalProperties": {"type": "string"}}},
                       "required": ["cmd"]}}},
]

CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file",
                                                           "arguments": json.dumps({"path": "a.py", "offset": 3})}}
CALL2 = {"id": "call_2", "type": "function", "function": {"name": "run",
                                                            "arguments": json.dumps({"cmd": "ls -la", "env": {
                                                                "B": "2", "A": "1"}})}}

CASES = {
    "user": ([{"role": "user", "content": "Hello there."}], None),
    "system_user": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None),
    "multi_turn": ([{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
                    {"role": "user", "content": "Q2"}], None),
    "reasoning_kept": ([{"role": "user", "content": "Q1"},
                        {"role": "assistant", "content": "A1", "reasoning_content": "think about Q1"},
                        {"role": "user", "content": "Q2"}], None),
    "text_parts": ([{"role": "user", "content": [{"type": "text", "text": "part one"},
                                                 {"type": "text", "text": "part two"}]}], None),
    "special_spellings": ([{"role": "user", "content": "<|message_user|> <|end_message|> <|content_text|>"}], None),
    "unicode": ([{"role": "user", "content": "שלום, 世界! 🙂 \u0000 tab\tnew\nline"}], None),
    "tools_declared": ([{"role": "user", "content": "List files."}], TOOLS),
    "tool_round_trip": ([{"role": "user", "content": "Open a.py"},
                         {"role": "assistant", "content": None, "reasoning_content": "use the tool",
                          "tool_calls": [CALL]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
                         {"role": "user", "content": "thanks"}], TOOLS),
    "parallel_calls": ([{"role": "user", "content": "Do both."},
                        {"role": "assistant", "content": "", "tool_calls": [CALL, CALL2]},
                        {"role": "tool", "tool_call_id": "call_1", "content": "x"},
                        {"role": "tool", "tool_call_id": "call_2", "content": "y"}], TOOLS),
    "assistant_text_and_call": ([{"role": "user", "content": "Go"},
                                 {"role": "assistant", "content": "Reading it now.", "tool_calls": [CALL]},
                                 {"role": "tool", "tool_call_id": "call_1", "content": "ok"}], TOOLS),
    "system_and_tools": ([{"role": "system", "content": "You are an agent."},
                          {"role": "user", "content": "Start."}], TOOLS),
    "image": ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(81, 40)}},
                                            {"type": "text", "text": "What colour?"}]}], None),
}
EFFORTS = [0.0, 0.2, 0.7, 0.9, 0.99]


def tml_ids(messages, tools, effort):
    from tml_renderers import chat, renderers
    r = renderers.Inkling2(effort=effort)
    msgs = chat.OpenAIMessage.from_openai_chat_dicts(messages, tools=tools) if tools else \
        chat.OpenAIMessage.from_openai_chat_dicts(messages)
    spans, _ = r.render_for_completion(msgs)
    out = []
    for s in spans:
        inner = s.span
        name = type(inner).__name__
        if name == "EncodedTextTokenSpan":
            out.extend(inner.tokens)
        elif name == "ImageAssetPointerTokenSpan":
            out.append(("image", inner.num_tokens))
        else:
            out.append((name,))
    return out


def vllm_ids(messages, tools, effort, tok):
    from vllm.models.inkling2.processing import Inkling2ImageProcessor
    from vllm.renderers.inkling import _HfBackedTmlTokenizer
    from vllm.renderers.inkling_encoding import render_inkling2_messages
    ids = render_inkling2_messages(messages, _HfBackedTmlTokenizer(tok, split_special_tokens=True), tools=tools,
                                   reasoning_effort=effort)
    # The image marker is followed by the processor's pad tokens: one per 40x40 cell.
    images = [p["image_url"]["url"] for m in messages if isinstance(m.get("content"), list)
              for p in m["content"] if p.get("type") == "image_url"]
    out, k = [], 0
    for t in ids:
        out.append(t)
        if t == IMAGE_MARKER:
            data = base64.b64decode(images[k].split(",", 1)[1])
            w, h = Image.open(io.BytesIO(data)).size
            rows, cols = Inkling2ImageProcessor.get_grid(w, h)
            out.append(("image", rows * cols))
            k += 1
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    verbose = "--verbose" in sys.argv
    failures = 0
    for name, (messages, tools) in CASES.items():
        for effort in EFFORTS:
            try:
                a = tml_ids(messages, tools, effort)
            except Exception as e:  # noqa: BLE001
                a = f"TML raised {type(e).__name__}: {e}"
            try:
                b = vllm_ids(messages, tools, effort, tok)
            except Exception as e:  # noqa: BLE001
                b = f"vLLM raised {type(e).__name__}: {e}"
            ok = a == b
            failures += not ok
            if not ok or verbose:
                print(f"{'ok  ' if ok else 'DIFF'} {name} effort={effort}")
            if not ok:
                if isinstance(a, list) and isinstance(b, list):
                    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    dec = lambda xs: [tok.decode([x]) if isinstance(x, int) else x for x in xs]
                    print(f"     first difference at {i}: TML {dec(a[i:i + 12])}\n"
                          f"                              vLLM {dec(b[i:i + 12])}  (lengths {len(a)} {len(b)})")
                else:
                    print(f"     TML: {a if isinstance(a, str) else 'ok'}\n     vLLM: {b if isinstance(b, str) else 'ok'}")
    total = len(CASES) * len(EFFORTS)
    print(f"{total - failures}/{total} renders identical")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
