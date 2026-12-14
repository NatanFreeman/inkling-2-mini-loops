# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request's choices take its helper-compiled grammar up once (D41)."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from vllm.v1.structured_output import StructuredOutputManager


def _manager():
    manager = StructuredOutputManager.__new__(StructuredOutputManager)
    manager._shared_grammars = {}
    manager._shared_grammars_lock = threading.Lock()
    return manager


def _request(request_id: str, choices: int):
    structured = SimpleNamespace(_inkling_choices=choices)
    return SimpleNamespace(
        request_id=request_id,
        sampling_params=SimpleNamespace(structured_outputs=structured),
    )


def test_choices_of_one_request_take_their_grammar_up_once():
    manager, made = _manager(), []

    def make():
        made.append(object())
        return made[-1]

    with ThreadPoolExecutor(4) as pool:
        grammars = list(
            pool.map(
                lambda i: manager._shared_take_up(_request(f"{i}_r", 4))(make),
                range(4),
            )
        )
    assert len(made) == 1 and all(g is made[0] for g in grammars)
    assert manager._shared_grammars == {}


def test_two_requests_never_share_and_one_choice_is_its_own():
    manager = _manager()
    assert manager._shared_take_up(_request("r", 1)) is None
    a = manager._shared_take_up(_request("0_a", 2))(object)
    b = manager._shared_take_up(_request("0_b", 2))(object)
    assert a is not b


def test_a_failed_take_up_fails_every_choice():
    manager = _manager()

    def fail():
        raise ValueError("unreadable")

    for index in range(2):
        with pytest.raises(ValueError):
            manager._shared_take_up(_request(f"{index}_r", 2))(fail)
    assert manager._shared_grammars == {}
