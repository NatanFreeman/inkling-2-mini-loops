"""Whether a turn sent back renders as the tokens the model was given and generated (CPU only).

    python3 debug_turn_tokens.py <chat_turn1_ids.json>

Renders turn 2 (turn 1's messages, the assistant message as the API returned it, a new user message) and compares
its head with turn 1's prompt_token_ids + token_ids."""
import json
import sys

from transformers import AutoTokenizer

from vllm.renderers.inkling import _HfBackedTmlTokenizer
from vllm.renderers.inkling_encoding import render_inkling2_messages

d = json.load(open(sys.argv[1]))
req, r = d["request"], d["response"]
tok = AutoTokenizer.from_pretrained("/models/Inkling-2-Mini")
t = _HfBackedTmlTokenizer(tok, split_special_tokens=True)
m = r["choices"][0]["message"]
p, g = r["prompt_token_ids"], r["choices"][0]["token_ids"]
p_local = render_inkling2_messages(req["messages"], t, tools=req.get("tools"), reasoning_effort=0.9)
print(f"turn 1 prompt: served {len(p)}, rendered here {len(p_local)}, equal {p == p_local}")
back = {"role": "assistant", "content": m.get("content"), "reasoning_content": m.get("reasoning") or m.get("reasoning_content")}
if m.get("tool_calls"):
    back["tool_calls"] = m["tool_calls"]
nxt = ({"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "print('hello')"} if m.get("tool_calls")
       else {"role": "user", "content": "Another."})
turn2 = render_inkling2_messages(req["messages"] + [back, nxt], t, tools=req.get("tools"), reasoning_effort=0.9)
full = p + g
i = next((i for i, (x, y) in enumerate(zip(full, turn2)) if x != y), min(len(full), len(turn2)))
print(f"turn 1 given+generated {len(full)} ({len(p)}+{len(g)}), turn 2 {len(turn2)}, first difference at {i}")
if i < len(full):
    print("  generated:", [tok.decode([x]) for x in full[max(0, i - 6):i + 8]])
    print("  turn 2   :", [tok.decode([x]) for x in turn2[max(0, i - 6):i + 8]])
