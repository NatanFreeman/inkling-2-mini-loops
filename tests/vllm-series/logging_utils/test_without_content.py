# SPDX-License-Identifier: Apache-2.0
"""Failures told by their cause, never their content (D39)."""

from __future__ import annotations

import dataclasses
import logging
import sys
from http import HTTPStatus

import pytest

from vllm.logging_utils import without_content
from vllm.logging_utils.failed_step import counts_of_a_step, failed_step_lines
from vllm.logging_utils.formatter import NewLineFormatter

SECRET = "zq-private-text"


def raise_chain():
    try:
        raise KeyError(SECRET)
    except KeyError as inner:
        raise ValueError(f"could not read {SECRET}") from inner


def test_failure_has_frames_and_types_never_messages():
    try:
        raise_chain()
    except ValueError as exc:
        told = without_content.failure(exc)
    assert SECRET not in told
    assert "KeyError" in told and "ValueError" in told
    assert "raise_chain" in told and "direct cause" in told
    assert "characters, left out of the log" in told


def test_a_group_is_told_member_by_member():
    group = ExceptionGroup("g", [RuntimeError(SECRET), OSError(SECRET)])
    told = without_content.failure(group)
    assert SECRET not in told and "sub-exception 1 of 2" in told and "OSError" in told


def test_the_formatter_withholds_once_serving(monkeypatch):
    formatter = NewLineFormatter("%(message)s")
    try:
        raise_chain()
    except ValueError:
        info = sys.exc_info()
    monkeypatch.setattr(without_content, "_serving", False)
    assert SECRET in formatter.formatException(info)
    monkeypatch.setattr(without_content, "_serving", True)
    assert SECRET not in formatter.formatException(info)


def test_a_failed_step_is_told_by_counts():
    @dataclasses.dataclass
    class Cached:
        req_ids: list

    @dataclasses.dataclass
    class Step:
        scheduled_new_reqs: list
        num_scheduled_tokens: dict
        scheduled_spec_decode_tokens: dict
        scheduled_encoder_inputs: dict
        num_common_prefix_blocks: list
        finished_req_ids: set
        free_encoder_mm_hashes: list
        scheduled_cached_reqs: Cached
        total_num_scheduled_tokens: int

    step = Step([SECRET], {SECRET: 3}, {}, {}, [0], {SECRET}, [SECRET], Cached([SECRET, "b"]), 3)
    told = counts_of_a_step(step)
    assert SECRET not in told and "scheduled_new_reqs=1" in told and "scheduled_cached_reqs=2" in told
    assert all(SECRET not in line for line in failed_step_lines("v", "config", step, None))


def test_an_unexpected_exception_gives_no_words_in_an_answer():
    from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
    from vllm.exceptions import VLLMValidationError

    answer = create_error_response(RuntimeError(SECRET))
    assert answer.error.code == HTTPStatus.INTERNAL_SERVER_ERROR and SECRET not in answer.error.message
    assert "RuntimeError" in answer.error.message
    answer = create_error_response(ValueError(SECRET))
    assert answer.error.code == HTTPStatus.BAD_REQUEST and SECRET not in answer.error.message
    answer = create_error_response(VLLMValidationError("the server's own words"))
    assert answer.error.message == "the server's own words"


@pytest.mark.parametrize("code", [None, 0, 3])
def test_ends_by_number_lets_a_numbered_exit_through(code):
    @without_content.ends_by_number
    def target():
        raise SystemExit(code)

    with pytest.raises(SystemExit) as raised:
        target()
    assert raised.value.code == code


def test_ends_by_number_tells_a_failure_by_its_cause(capsys):
    @without_content.ends_by_number
    def target():
        raise_chain()

    with pytest.raises(SystemExit) as raised:
        target()
    assert raised.value.code == 1
    err = capsys.readouterr().err
    assert SECRET not in err and "ValueError" in err
    logging.getLogger(__name__).info("done")
