"""Where a Responses turn sent back renders differently from the turn as generated (CPU only)."""
import json
import sys

from transformers import AutoTokenizer

from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.utils import construct_input_messages
from vllm.renderers.inkling import _HfBackedTmlTokenizer
from vllm.renderers.inkling_encoding import render_inkling2_messages

r1 = json.load(open(sys.argv[1]))
tok = AutoTokenizer.from_pretrained("/models/Inkling-2-Mini")
t = _HfBackedTmlTokenizer(tok, split_special_tokens=True)
user = {"role": "user", "content": "Name three prime numbers."}
reasoning = r1["output"][0]["content"][0]["text"]
text = r1["output"][1]["content"][0]["text"]
# The turn as the chat API sends it back (and as it was generated, D13's renderer).
chat = [user, {"role": "assistant", "content": text, "reasoning_content": reasoning}, {"role": "user", "content": "And three more."}]
a = render_inkling2_messages(chat, t)
# The turn as Responses converts its items.
req = ResponsesRequest(model="inkling-2-mini", input=[user, *r1["output"], {"role": "user", "content": "And three more."}])
msgs = construct_input_messages(request_input=req.input)
print("converted:", json.dumps(msgs, default=str)[:700])
b = render_inkling2_messages(msgs, t)
i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
print(f"chat {len(a)} tokens, responses {len(b)} tokens, first difference at {i}")
print("chat     :", repr(tok.decode(a[i - 5:i + 15])))
print("responses:", repr(tok.decode(b[i - 5:i + 15])))
