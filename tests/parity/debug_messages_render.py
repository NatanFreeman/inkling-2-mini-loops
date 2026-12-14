"""Where a Messages turn sent back renders differently from the turn as generated (CPU only).

    python3 debug_messages_render.py <turn1.json> <system.txt>

turn1.json is the Messages answer to [user "Name a color."] with thinking enabled; the turn as generated is rendered
the way the chat API renders it (proven token-exact against the generated tokens, tests/probe/turns_probe.py)."""
import json
import sys

from transformers import AutoTokenizer

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.renderers.inkling import _HfBackedTmlTokenizer
from vllm.renderers.inkling_encoding import render_inkling2_messages

r1 = json.load(open(sys.argv[1]))
system = open(sys.argv[2]).read()
tok = AutoTokenizer.from_pretrained("/models/Inkling-2-Mini")
t = _HfBackedTmlTokenizer(tok, split_special_tokens=True)
user = {"role": "user", "content": "Name a color."}
thinking = "".join(b.get("thinking") or "" for b in r1["content"] if b["type"] == "thinking")
text = "".join(b.get("text") or "" for b in r1["content"] if b["type"] == "text")
nxt = {"role": "user", "content": "Another."}
chat1 = [{"role": "system", "content": system}, user]
chat2 = chat1 + [{"role": "assistant", "content": text, "reasoning_content": thinking}, nxt]
for merge in (False, True):
    for msgs, name in ((([user]), "turn 1"), ([user, {"role": "assistant", "content": r1["content"]}, nxt], "turn 2")):
        req = AnthropicMessagesRequest(model="inkling-2-mini", max_tokens=1400, system=system, messages=msgs,
                                       thinking={"type": "enabled", "budget_tokens": 1024})
        conv = AnthropicServingMessages.to_chat_completion_request(req, merge_inline_system=merge)
        conv_msgs = [m if isinstance(m, dict) else m for m in conv.messages]
        print(f"merge={merge} {name} converted:", json.dumps(conv_msgs, default=str)[-600:])
        ref = render_inkling2_messages(chat1 if name == "turn 1" else chat2, t)
        got = render_inkling2_messages(conv_msgs, t)
        i = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), min(len(ref), len(got)))
        print(f"  chat {len(ref)} tokens, messages {len(got)} tokens, first difference at {i}")
        if i < max(len(ref), len(got)):
            print("  chat    :", repr(tok.decode(ref[max(0, i - 8):i + 20])))
            print("  messages:", repr(tok.decode(got[max(0, i - 8):i + 20])))
