# SPDX-License-Identifier: Apache-2.0
"""A caller's stops count only in the open visible answer (D52): the engine's stop check for ids, the detokenizer's
for strings."""
from types import SimpleNamespace

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine.detokenizer import BaseIncrementalDetokenizer
from vllm.v1.request import RequestStatus

MODEL, THINK, TEXT, TOOL, END, EOS = 900, 901, 902, 903, 904, 905
STOPS = {"ids": [7], "open": [TEXT], "close": [MODEL, THINK, TOOL, END, EOS]}


def run(tokens, params):
    """Feed tokens as the scheduler does; the index it stopped at, or None."""
    request = SimpleNamespace(pooling_params=None, sampling_params=params, output_token_ids=[], answer_open=False,
                              status=None, stop_reason=None, num_tokens=0, num_output_tokens=0, max_tokens=10_000)
    for i, t in enumerate(tokens):
        request.output_token_ids.append(t)
        request.num_tokens += 1
        request.num_output_tokens += 1
        if check_stop(request, 100_000):
            return i, request
    return None, request


def params(**kw):
    p = SamplingParams(stop_token_ids=[7, EOS], **kw)
    p.answer_stops = STOPS
    return p


def test_stop_id_in_thinking_and_tool_call_ends_nothing():
    at, _ = run([MODEL, THINK, 1, 7, 2, END, MODEL, TOOL, 7, END], params())
    assert at is None


def test_stop_id_in_answer_ends_the_turn():
    tokens = [MODEL, THINK, 7, END, MODEL, TEXT, 1, 2, 7, 3]
    at, request = run(tokens, params())
    assert at == 8 and request.status == RequestStatus.FINISHED_STOPPED and request.stop_reason == 7


def test_stop_id_after_the_answer_closed_ends_nothing_and_the_models_own_does():
    at, request = run([MODEL, TEXT, 1, END, 7, MODEL, THINK, 7, EOS], params())
    assert at == 8 and request.stop_reason == EOS


def test_without_the_mark_a_stop_id_ends_anywhere():
    at, _ = run([MODEL, THINK, 7], SamplingParams(stop_token_ids=[7]))
    assert at == 2


def test_a_framing_token_as_the_callers_stop_id():
    p = SamplingParams(stop_token_ids=[END])
    p.answer_stops = {**STOPS, "ids": [END]}
    at, _ = run([MODEL, THINK, 1, END, MODEL, TEXT, 1, END], p)
    assert at == 7  # the end of the answer, never the end of the thinking


class Detok(BaseIncrementalDetokenizer):
    WORDS = {MODEL: "<m>", THINK: "<think>", TEXT: "<text>", TOOL: "<tool>", END: "<end>"}

    def __init__(self, params):
        super().__init__(SimpleNamespace(sampling_params=params))

    def decode_next(self, token_id):
        return self.WORDS.get(token_id, chr(token_id))


def string_params(**kw):
    p = SamplingParams(stop=["ab"], **kw)
    p.answer_stops = {**STOPS, "ids": []}
    return p


A, B, C = ord("a"), ord("b"), ord("c")


@pytest.mark.parametrize("step", [1, 3, 100])
def test_stop_string_only_in_the_answer(step):
    tokens = [MODEL, THINK, A, B, C, END, MODEL, TOOL, A, B, END, MODEL, TEXT, C, A, B, C, END]
    d = Detok(string_params())
    found = None
    for i in range(0, len(tokens), step):
        found = d.update(tokens[i:i + step], False)
        if found:
            break
    assert found == "ab"
    assert d.output_text == "<m><think>abc<end><m><tool>ab<end><m><text>c"
    assert d.token_ids == tokens[:16]


def test_stop_string_across_the_answers_opening_is_none():
    d = Detok(string_params())
    assert d.update([MODEL, THINK, A, END, MODEL, TEXT, B, C, END, A, B], False) is None


def test_stop_string_kept_in_output_and_the_rest_dropped():
    d = Detok(string_params(include_stop_str_in_output=True))
    assert d.update([MODEL, TEXT, C, A, B, END, MODEL, THINK, C], False) == "ab"
    assert d.output_text == "<m><text>cab"


def test_without_the_mark_a_stop_string_ends_anywhere():
    d = Detok(SamplingParams(stop=["ab"]))
    assert d.update([MODEL, THINK, A, B, C], False) == "ab"
    assert d.output_text == "<m><think>"
