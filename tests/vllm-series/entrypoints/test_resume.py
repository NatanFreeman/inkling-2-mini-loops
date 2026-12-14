# SPDX-License-Identifier: Apache-2.0
"""Going on with an answer that was cut (D53): what is told before the frames are read back, and the engine's part."""
import hashlib
import struct
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from vllm.entrypoints import resume
from vllm.entrypoints.resume import EdkResume, Refused, Sent, check, member_text, name_answer, prompt_digest
from vllm.sampling_params import SamplingParams

PROMPT = [5, 6, 7]


def member(**over):
    base = dict(release="build-1", prompt_sha256=prompt_digest(PROMPT), token_ids=[10, 11, 12], steps=[0, 2, 1],
                sent_sha256="0" * 64, id="chatcmpl-0123456789abcdef", created=1)
    return EdkResume(**{**base, **over})


def request(**over):
    return SimpleNamespace(**{**dict(stream=True, return_token_ids=True, n=1, echo=False, use_beam_search=False), **over})


def run(m=None, req=None, params=None, prompt=PROMPT, vocab=1000, window=100):
    params = params or SamplingParams(temperature=0.0, max_tokens=50)
    check(m or member(), req or request(), params, params, prompt, vocab, window)


@pytest.fixture(autouse=True)
def build(monkeypatch):
    monkeypatch.setenv("INKLING_BUILD", "build-1")


def test_an_answer_that_adds_up_is_admitted():
    run()


@pytest.mark.parametrize("what, kwargs", [
    ("another build", dict(m=member(release="build-2"))),
    ("not a stream", dict(req=request(stream=False))),
    ("no token ids asked", dict(req=request(return_token_ids=False))),
    ("several choices", dict(req=request(n=2))),
    ("another prompt", dict(prompt=[5, 6, 8])),
    ("steps that do not add up", dict(m=member(steps=[0, 1, 1]))),
    ("more steps than ids", dict(m=member(token_ids=[10], steps=[0, 0, 1, 0]))),
    ("an id outside the vocabulary", dict(vocab=12)),
    ("a full window", dict(window=6)),
    ("a seed with a temperature", dict(params=SamplingParams(temperature=0.7, seed=3, max_tokens=50))),
    ("ids past max_tokens", dict(params=SamplingParams(temperature=0.0, max_tokens=3))),
    ("ids that hold a stop token", dict(params=SamplingParams(temperature=0.0, max_tokens=50, stop_token_ids=[11]))),
])
def test_refused(what, kwargs):
    with pytest.raises(Refused) as e:
        run(**kwargs)
    assert str(e.value).startswith("edk_resume is refused: ") and "build-2" not in str(e.value)


def test_refused_where_the_build_is_not_known(monkeypatch):
    monkeypatch.delenv("INKLING_BUILD")
    with pytest.raises(Refused):
        run()


def test_a_callers_stop_id_in_the_thinking_does_not_end_the_ids():
    params = SamplingParams(temperature=0.0, max_tokens=50, stop_token_ids=[11])
    params.answer_stops = {"ids": [11], "open": [900], "close": [901]}
    run(params=params)
    with pytest.raises(Refused):
        run(m=member(token_ids=[900, 11, 12]), params=params)


@pytest.mark.parametrize("over", [
    dict(id="mine"), dict(id="chatcmpl-0123456789ABCDEF"), dict(sent_sha256="xyz"), dict(token_ids=[-1], steps=[0, 1]),
    dict(token_ids=[2**32], steps=[0, 1]), dict(extra=1), dict(token_ids=[1] * (resume.MAX_RESUMED + 1)),
])
def test_a_member_that_is_not_the_balancers_is_not_read(over):
    with pytest.raises(ValidationError):
        member(**over)


def test_prompt_digest_is_four_bytes_an_id_least_significant_first():
    assert prompt_digest([1, 258]) == hashlib.sha256(struct.pack("<2I", 1, 258)).hexdigest()


def test_member_text_is_the_frames_own_spelling():
    frame = '{"id":"x","choices":[{"index":0,"delta":{"content":"a \\"choices\\":[ b","role":"assistant"},"logprobs":null}]}'
    assert member_text(frame, '"choices":[{"index":0,"delta":') == '{"content":"a \\"choices\\":[ b","role":"assistant"}'
    sent = Sent()
    sent.add("{}")
    assert sent.hexdigest() == hashlib.sha256(b"{}\n").hexdigest()


def test_tool_call_ids_are_made_of_the_answers_id():
    from vllm.parser.engine.parser_engine import ParserEngine, ToolCallSlot

    inner = ParserEngine.__new__(ParserEngine)
    outer = SimpleNamespace(_tool_parser=SimpleNamespace(_parser_engine=inner), _reasoning_parser=None)
    name_answer(outer, "chatcmpl-0123456789abcdef")
    first, second, again = ToolCallSlot(), ToolCallSlot(), ToolCallSlot()
    inner._ensure_tool_id(first, "f")
    inner._ensure_tool_id(second, "f")
    other = ParserEngine.__new__(ParserEngine)
    name_answer(other, "chatcmpl-0123456789abcdef")
    other._ensure_tool_id(again, "f")
    want = hashlib.sha256(b"chatcmpl-0123456789abcdef\n0").hexdigest()[:16]
    assert first.id == again.id == f"chatcmpl-tool-{want}" and second.id != first.id


def test_the_engines_request_begins_with_the_ids_as_output():
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request

    params = SamplingParams(temperature=0.0, max_tokens=50)
    params.resumed_token_ids = [900, 11, 12]
    params.answer_stops = {"ids": [11], "open": [900], "close": [901]}
    core = EngineCoreRequest(request_id="r", prompt_token_ids=PROMPT, mm_features=None, sampling_params=params,
                             pooling_params=None, arrival_time=0.0, lora_request=None, cache_salt=None,
                             data_parallel_rank=None)
    made = Request.from_engine_core_request(core, None)
    assert list(made.output_token_ids) == [900, 11, 12] and made.num_output_tokens == 3
    assert list(made.all_token_ids) == PROMPT + [900, 11, 12] and made.num_prompt_tokens == 3 and made.answer_open


def test_naming_an_answer_ends_on_an_object_that_answers_every_attribute():
    from unittest.mock import MagicMock

    name_answer(MagicMock(), "chatcmpl-0123456789abcdef")
