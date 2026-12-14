"""The helper's verdict on the grammar job the server builds for a chat request (D41 debugging).

    python3 debug_grammar_job.py <limit GiB, 0 for none>        (dev container, /models mounted)
"""
import json
import resource
import sys

from transformers import AutoTokenizer

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.inkling import InklingParser
from vllm.v1.structured_output import grammar_work as gw
from vllm.v1.structured_output.backend_xgrammar import _grammar_reads, _job, helper_tokenizer_info
import xgrammar as xgr

limit = int(sys.argv[1])
tok = AutoTokenizer.from_pretrained("/models/Inkling-2-Mini")
info = helper_tokenizer_info(tok, 200064, False)
compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.deserialize_json(info["tokenizer_info"]), max_threads=4, cache_enabled=False)
full = xgr.GrammarCompiler(xgr.TokenizerInfo.deserialize_json(info["full_tokenizer_info"]), max_threads=4, cache_enabled=False)
if limit:
    resource.setrlimit(resource.RLIMIT_AS, (limit << 30, limit << 30))
cases = {
    "json enum of 100k": {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "string", "enum": [f"value-{i}" for i in range(100000)]}}}},
    "grammar deep recursion": {"structured_outputs": {"grammar": "root ::= " + " ".join(f"r{i}" for i in range(3000)) + "\n"
                                                      + "\n".join(f'r{i} ::= "a" | "b" r{i}' for i in range(3000))}},
}
parser = InklingParser(tok)
for name, extra in cases.items():
    req = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=8, **extra)
    req = parser.adjust_request(req)
    params = req.to_sampling_params(8, {})
    reads = _grammar_reads(params)
    steps = _job(params, reads)
    verdict = gw.run(xgr, (compiler, full, False), steps)
    shown = {k: (v[:300] if isinstance(v, str) else v) for k, v in verdict.items() if k != "compiled"}
    print(name, [s[:2] for s in steps], shown, "compiled bytes", len(verdict.get("compiled") or ""))
