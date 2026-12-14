# SPDX-License-Identifier: Apache-2.0
"""A request's grammar read and compiled in helper processes (D41): what the engine takes up is what it would have
compiled, a job that overruns is ended with its helper, and the server goes on.

Uses Inkling-2-Mini's tokenizer where it is present (INKLING_MODEL, default /models/Inkling-2-Mini)."""

from __future__ import annotations

import json
import os
import time

import pytest

xgr = pytest.importorskip("xgrammar")

from vllm.sampling_params import SamplingParams, StructuredOutputsParams  # noqa: E402
from vllm.v1.structured_output import grammar_helpers as gh  # noqa: E402
from vllm.v1.structured_output import grammar_work as gw  # noqa: E402
from vllm.v1.structured_output.utils import grammar_is_likely_lark  # noqa: E402

MODEL = os.environ.get("INKLING_MODEL", "/models/Inkling-2-Mini")


@pytest.mark.parametrize(
    "grammar",
    ["rule: 'abc'", "rule ::= 'abc'", "# c\nroot ::= x", "// x ::= y\nstart: a", "", "a: b // ::=\n", "x ::= y # z"],
)
def test_the_helpers_lark_check_is_the_engines(grammar):
    assert gw.is_lark(grammar) == grammar_is_likely_lark(grammar)


@pytest.fixture(scope="module")
def tokenizer():
    if not os.path.isdir(MODEL):
        pytest.skip("no model folder")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def backend_infos(tokenizer):
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend, helper_tokenizer_info

    vocab = 200064
    told = helper_tokenizer_info(tokenizer, vocab, False)
    full = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab)
    filtered = XgrammarBackend._filter_special_tokens(tokenizer, full)
    return told, filtered, full


def test_the_helpers_are_told_the_engines_tokenizer(backend_infos):
    told, filtered, full = backend_infos
    assert told["tokenizer_info"] == filtered.serialize_json()
    assert told["full_tokenizer_info"] == full.serialize_json()


SPECS = [
    ("JSON", json.dumps({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]})),
    ("JSON_OBJECT", ""),
    ("REGEX", r"[a-z]{3}\d+"),
    ("GRAMMAR", 'root ::= "yes" | "no"'),
    ("GRAMMAR", 'start: "a" | "b"'),
    ("STRUCTURAL_TAG", json.dumps({"structures": [{"begin": "<f>", "schema": {"type": "object"}, "end": "</f>"}],
                                   "triggers": ["<f>"]})),
]


@pytest.mark.parametrize("disable_ws", [False, True])
@pytest.mark.parametrize("kind,spec", SPECS)
def test_a_helpers_compilation_is_the_engines(backend_infos, kind, spec, disable_ws):
    """The helper compiles by `compile_spec` with compilers of the same descriptions; what the engine takes back
    (deserialized with the description `uses_full_vocabulary` names) serializes to the same bytes as the engine's own."""
    _, filtered, full = backend_infos
    compiler = xgr.GrammarCompiler(filtered, max_threads=2, cache_enabled=False)
    full_compiler = xgr.GrammarCompiler(full, max_threads=2, cache_enabled=False)
    own = gw.compile_spec(xgr, compiler, full_compiler, kind, spec, disable_ws)
    verdict = gw.run(xgr, (compiler, full_compiler, disable_ws), [["compile", kind, spec]])
    assert verdict["ok"]
    info = full if gw.uses_full_vocabulary(kind, spec) else filtered
    taken = xgr.CompiledGrammar.deserialize_json(verdict["compiled"], info)
    assert taken.serialize_json() == own.serialize_json()


def test_a_parse_failure_names_its_step():
    verdict = gw.run(xgr, None, [["parse", "regex", "a"], ["parse", "regex", "(unclosed"]])
    assert verdict["ok"] is False and verdict["at"] == 1


@pytest.fixture()
def pool():
    p = gh.GrammarHelpers(helpers=1, waiting=2)
    p.start()
    yield p
    p.stop()


def test_a_read_in_a_helper(pool):
    assert pool.read([["parse", "regex", "[a-z]+"]], 5)["ok"]
    with pytest.raises(gh.Parsed):
        pool.read([["parse", "ebnf", "root ::= "]], 5)


def test_a_job_past_its_deadline_is_ended_and_the_pool_goes_on(pool):
    """A read that runs past its deadline (a JSON schema nested 18 deep: minutes of work) is ended with its helper:
    TooHeavy (the request's own failure); the next job is answered by a helper made again. Run in a container with a
    memory cap (D41's helper limits its own address space too)."""
    s = {"type": "string"}
    for i in range(18):
        s = {"type": "object", "properties": {f"k{i}": s, f"j{i}": s}, "required": [f"k{i}"]}
    t = time.monotonic()
    with pytest.raises(gh.TooHeavy):
        pool.read([["parse", "json_schema", json.dumps(s)]], 1)
    assert time.monotonic() - t < 10
    assert pool.read([["parse", "regex", "a+"]], 10)["ok"]


def test_a_request_read_once_carries_its_compiled_grammar_to_the_engine(backend_infos, monkeypatch):
    """The compiled grammar rides on the request's structured outputs across vLLM's own serialization."""
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    params = SamplingParams(structured_outputs=StructuredOutputsParams(regex="[a-z]+"))
    params.structured_outputs._inkling_read = True
    params.structured_outputs._inkling_compiled = '{"x": 1}'
    data = MsgpackEncoder().encode(params)
    back = MsgpackDecoder(SamplingParams).decode(data)
    assert back.structured_outputs._inkling_compiled == '{"x": 1}'
    assert back.structured_outputs._inkling_read is True


def test_a_compilation_short_of_memory_is_the_servers_want_and_a_refusal_the_requests():
    """A compilation that runs out of memory or threads is heavy (a retryable 503); one xgrammar refuses is the
    request's own failure, at the compile step (D41; ref patch 93)."""

    class Short:
        def compile_grammar(self, spec):
            raise RuntimeError("std::bad_alloc")

    class Refusing:
        def compile_grammar(self, spec):
            raise RuntimeError("[5082] the grammar is not supported")

    steps = [["parse", "ebnf", 'root ::= "a"'], ["compile", "GRAMMAR", 'root ::= "a"']]
    assert gw.run(xgr, (Short(), Short(), False), steps) == {"ok": False, "heavy": True}
    refused = gw.run(xgr, (Refusing(), Refusing(), False), steps)
    assert refused["ok"] is False and refused["at"] == 1 and "not supported" in refused["error"]


def test_a_native_shortage_in_a_read_is_heavy_too():
    class Grammar:
        @staticmethod
        def from_regex(_):
            raise RuntimeError("Resource temporarily unavailable")

    class Lib:
        pass

    lib = Lib()
    lib.Grammar = Grammar
    assert gw.run(lib, None, [["parse", "regex", "a"]]) == {"ok": False, "heavy": True}
