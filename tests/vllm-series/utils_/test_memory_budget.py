# SPDX-License-Identifier: Apache-2.0
"""The one budget of what requests hold (D55): reservations, the budget's size, what a processed input holds, a
picture counted before it is decoded."""
import gc
import io

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.entrypoints.serve.utils import request_bounds
from vllm.exceptions import QueueOverflowError
from vllm.multimodal.media.image import ImageMediaIO
from vllm.renderers.media_hold import held_bytes, hold
from vllm.utils.memory_budget import FLOOR_BYTES, MemoryBudget, budget_for

GIB = 1 << 30


def test_reservations_take_and_give_back_once():
    budget = MemoryBudget(100)
    a = budget.reserve(60)
    with pytest.raises(QueueOverflowError):
        budget.reserve(41)
    b = budget.reserve(40)
    with pytest.raises(QueueOverflowError):
        a.grow(1)
    assert budget.held == 100 and a.size == 60
    a.release()
    a.release()
    assert budget.held == 40
    b.release()
    assert budget.held == 0
    with pytest.raises(ValueError):
        a.grow(1)


def test_bound_reservation_is_given_back_with_its_owner():
    budget = MemoryBudget(100)

    class Owner:
        pass

    owner = Owner()
    budget.reserve(70).bind(owner)
    assert budget.held == 70
    del owner
    gc.collect()
    assert budget.held == 0


def test_budget_is_the_container_beside_its_tier_and_the_rest():
    reserved = request_bounds.RESERVED_BYTES
    assert reserved == 20 * GIB
    assert budget_for(32 * GIB, 0, reserved, 7) == 12 * GIB
    assert budget_for(288 * GIB, 256 * GIB, reserved, 7) == 12 * GIB
    assert budget_for(16 * GIB, 0, reserved, 7) == FLOOR_BYTES
    assert budget_for(None, 0, reserved, 7) == 7


def test_held_bytes_counts_each_array_once():
    pixels = torch.zeros((10, 40, 40, 3), dtype=torch.bfloat16)
    grid = torch.zeros((1, 3), dtype=torch.int64)
    view = pixels[:5]

    class Elem:
        def __init__(self, data):
            self.data = data

    value = {"image": [{"vision_pixels": Elem(pixels), "again": Elem(view), "vision_grid_thw": Elem(grid)}],
             "more": np.zeros(7, dtype=np.uint8), "text": "abc", "n": 3}
    assert held_bytes(value) == pixels.numel() * 2 + 24 + 7


def test_hold_takes_what_the_processed_input_holds_until_it_is_gone(monkeypatch):
    budget = MemoryBudget(10_000)
    monkeypatch.setattr(request_bounds, "MEMORY", budget)

    class Kwargs(dict):
        pass

    processed = {"mm_kwargs": Kwargs(image=[torch.zeros(1000, dtype=torch.uint8)])}
    assert hold(processed) == 1000 and budget.held == 2000  # the API server's copy and the engine's
    with pytest.raises(QueueOverflowError):
        hold({"mm_kwargs": Kwargs(image=[torch.zeros(4500, dtype=torch.uint8)])})
    assert budget.held == 2000
    del processed
    gc.collect()
    assert budget.held == 0
    assert hold({"prompt_token_ids": [1]}) == 0


def test_a_picture_is_counted_before_it_is_decoded_until_it_is_gone(monkeypatch):
    b = io.BytesIO()
    Image.new("RGB", (100, 50), (1, 2, 3)).save(b, "PNG")
    data = b.getvalue()
    need = len(data) + 100 * 50 * 8
    budget = MemoryBudget(need)
    monkeypatch.setattr(request_bounds, "MEMORY", budget)
    media = ImageMediaIO().load_bytes(data)
    assert media.media.size == (100, 50) and budget.held == need  # held for as long as the decoded picture is
    del media
    gc.collect()
    assert budget.held == 0
    budget.limit = need - 1
    with pytest.raises(QueueOverflowError):
        ImageMediaIO().load_bytes(data)
    assert budget.held == 0
