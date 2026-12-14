# SPDX-License-Identifier: Apache-2.0
"""An answer cut inside a tool call by its length ends `length` (D26, D60): the stream's step, and the count of
reasoning tokens, which judges nothing."""
from types import SimpleNamespace

import pytest

from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor
from vllm.exceptions import GenerationError
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter


class Unreadable:
    reasoning_parser = None

    def parse_delta(self, **kwargs):
        raise GenerationError("the model wrote a tool call that is not complete JSON")


def processor():
    request = SimpleNamespace(include_reasoning=True, tool_choice="auto", tools=[{}], parallel_tool_calls=True)
    p = ChatStreamProcessor.__new__(ChatStreamProcessor)
    p.request, p.parser, p.keep_tool_calls, p.num_output_tokens, p.tools_streamed, p.hide_metadata = (
        request, Unreadable(), True, 0, False, False)
    return p


def test_a_stream_cut_inside_a_call_by_its_length_ends_length():
    delta, finish = processor().step("{", [1, 2], "length", [9])
    assert delta is None and finish == "length"


@pytest.mark.parametrize("finish", ["stop", None])
def test_any_other_unreadable_call_is_the_error(finish):
    with pytest.raises(GenerationError):
        processor().step("{", [1, 2], finish, [9])


def test_counting_reasoning_tokens_judges_nothing():
    class Engine:
        def _single_pass_parse(self, text, ids):
            raise GenerationError("unreadable")

        def count_reasoning_tokens(self, ids):
            return 7

    adapter = ParserEngineReasoningAdapter.__new__(ParserEngineReasoningAdapter)
    adapter._streaming_count_valid = False
    adapter._counting_parser_engine = Engine()
    adapter.model_tokenizer = SimpleNamespace(decode=lambda ids: "x")
    assert adapter.count_reasoning_tokens([1, 2, 3]) == 7
