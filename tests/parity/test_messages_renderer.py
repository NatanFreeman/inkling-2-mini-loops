"""The Messages API's prompts against Thinking Machines' own (`tml-renderers` 0.5.0): an Anthropic Messages body made a
MessageList by TML's own reader (`chat.MessageList.from_anthropic_messages`) and rendered by `renderers.Inkling2`,
against the same body converted by this server (`AnthropicServingMessages.to_chat_completion_request`) and rendered by
its renderer, token for token, at one reasoning effort.

    PYTHONPATH=/root/.cache/tmlr:/src python3 test_messages_renderer.py [--verbose]

Image content is compared as the marker token followed by the image's token count (as test_renderer.py does).
"""
import base64
import io
import json
import sys

from PIL import Image

MODEL = "/models/Inkling-2-Mini"
IMAGE_MARKER = 200005
EFFORT = 0.9


def png(w, h, colour=(10, 120, 200)):
    b = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def image_block(w, h):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png(w, h)}}


TOOLS = [
    {"name": "read_file", "description": "Read a file from the workspace.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"},
                                                       "offset": {"type": "integer", "minimum": 0}},
                      "required": ["path"]}},
    {"name": "screenshot", "description": "Take a screenshot.",
     "input_schema": {"type": "object", "properties": {}}},
]
USE1 = {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.py", "offset": 3}}
USE2 = {"type": "tool_use", "id": "toolu_2", "name": "screenshot", "input": {}}

CASES = {
    "user": dict(messages=[{"role": "user", "content": "Hello there."}]),
    "system_string": dict(system="Be brief.", messages=[{"role": "user", "content": "Hi"}]),
    "system_blocks": dict(system=[{"type": "text", "text": "Rule one."}, {"type": "text", "text": "Rule two."}],
                          messages=[{"role": "user", "content": "Hi"}]),
    "multi_turn": dict(messages=[{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
                                 {"role": "user", "content": "Q2"}]),
    "thinking_kept": dict(messages=[{"role": "user", "content": "Q1"},
                                    {"role": "assistant", "content": [
                                        {"type": "thinking", "thinking": "think about Q1", "signature": "s"},
                                        {"type": "text", "text": "A1"}]},
                                    {"role": "user", "content": "Q2"}]),
    "text_blocks": dict(messages=[{"role": "user", "content": [{"type": "text", "text": "part one"},
                                                               {"type": "text", "text": "part two"}]}]),
    "tools_declared": dict(tools=TOOLS, messages=[{"role": "user", "content": "List files."}]),
    "tool_round_trip": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Open a.py"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "use the tool", "signature": "s"}, USE1]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "print(1)"}]},
        {"role": "user", "content": "thanks"}]),
    "tool_result_text_blocks": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Open a.py"}, {"role": "assistant", "content": [USE1]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                      "content": [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}]}]}]),
    "tool_result_image": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Look"}, {"role": "assistant", "content": [USE2]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2",
                                      "content": [{"type": "text", "text": "the screen:"}, image_block(81, 40)]}]}]),
    "parallel_results": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Do both."}, {"role": "assistant", "content": [USE1, USE2]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "x"},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": [image_block(40, 40)]}]}]),
    "parallel_results_then_text": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Do both."}, {"role": "assistant", "content": [USE1, USE2]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "x"},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "y"},
            {"type": "text", "text": "Now summarise."}]}]),
    "tool_result_error": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Open"}, {"role": "assistant", "content": [USE1]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "no such file",
                                      "is_error": True}]}]),
    "tool_result_empty": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Open"}, {"role": "assistant", "content": [USE1]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": ""}]}]),
    "assistant_text_and_tool": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": [{"type": "text", "text": "Reading it now."}, USE1]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}]}]),
    "tool_result_error_blocks": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Look"}, {"role": "assistant", "content": [USE2]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True,
                                      "content": [{"type": "text", "text": "partly failed"}, image_block(40, 40)]}]}]),
    "system_inline": dict(system="Top.", messages=[
        {"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
        {"role": "system", "content": "Now be terse."}, {"role": "user", "content": "Q2"}]),
    "user_image": dict(messages=[{"role": "user", "content": [image_block(81, 40),
                                                              {"type": "text", "text": "What colour?"}]}]),
}


def flatten(spans):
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


def tml_ids(case):
    from tml_renderers import chat, renderers
    r = renderers.Inkling2(effort=EFFORT)
    kwargs = {k: case[k] for k in ("system", "tools") if k in case}
    msgs = chat.MessageList.from_anthropic_messages(case["messages"], **kwargs)
    spans, _ = r.render_for_completion(msgs)
    return flatten(spans)


def vllm_ids(case, tok, merge):
    from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    from vllm.models.inkling2.processing import Inkling2ImageProcessor
    from vllm.renderers.inkling import _HfBackedTmlTokenizer
    from vllm.renderers.inkling_encoding import render_inkling2_messages

    body = {"model": "m", "max_tokens": 16, "messages": case["messages"], **{k: case[k] for k in ("system", "tools") if k in case}}
    req = AnthropicMessagesRequest.model_validate(body)
    chat_req = AnthropicServingMessages.to_chat_completion_request(req, merge_inline_system=merge)
    messages = [m if isinstance(m, dict) else m.model_dump(exclude_none=True) for m in chat_req.messages]
    tools = [t.model_dump(exclude_none=True) for t in chat_req.tools] if chat_req.tools else None
    ids = render_inkling2_messages(messages, _HfBackedTmlTokenizer(tok, split_special_tokens=True), tools=tools,
                                   reasoning_effort=EFFORT)
    images = [p["image_url"]["url"] for m in messages if isinstance(m.get("content"), list)
              for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
    out, k = [], 0
    for t in ids:
        out.append(t)
        if t == IMAGE_MARKER:
            data = base64.b64decode(images[k].split(",", 1)[1])
            w, h = Image.open(io.BytesIO(data)).size
            rows, cols = Inkling2ImageProcessor.get_grid(w, h)
            out.append(("image", rows * cols))
            k += 1
    return out, messages


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    verbose = "--verbose" in sys.argv
    failures = 0
    for name, case in CASES.items():
        try:
            a = tml_ids(case)
        except Exception as e:  # noqa: BLE001
            a = f"TML raised {type(e).__name__}: {e}"
        for merge in (False,):
            try:
                b, converted = vllm_ids(case, tok, merge)
            except Exception as e:  # noqa: BLE001
                b, converted = f"vLLM raised {type(e).__name__}: {e}", None
            ok = a == b
            failures += not ok
            if not ok or verbose:
                print(f"{'ok  ' if ok else 'DIFF'} {name}")
            if not ok:
                if isinstance(a, list) and isinstance(b, list):
                    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    dec = lambda xs: [tok.decode([x]) if isinstance(x, int) else x for x in xs]
                    print(f"     first difference at {i}: TML  {dec(a[max(0, i - 4):i + 14])}\n"
                          f"                              vLLM {dec(b[max(0, i - 4):i + 14])}  (lengths {len(a)} {len(b)})")
                    print("     converted:", json.dumps(converted)[:600] if converted else None)
                else:
                    print(f"     TML: {a if isinstance(a, str) else 'ok'}\n     vLLM: {b if isinstance(b, str) else 'ok'}")
    print(f"{len(CASES) - failures}/{len(CASES)} renders identical")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
