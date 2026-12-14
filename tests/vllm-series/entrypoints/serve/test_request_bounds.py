# SPDX-License-Identifier: Apache-2.0
"""Request bodies and media work bounded (D35, vllm/entrypoints/serve/utils/request_bounds.py,
vllm/renderers/media_gate.py, vllm/utils/bounded_gate.py)."""

from __future__ import annotations

import asyncio
import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from vllm.entrypoints.serve.utils import request_bounds as rb
from vllm.exceptions import QueueOverflowError
from vllm.renderers.media_gate import carries_media
from vllm.utils.bounded_gate import BoundedGate


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class Recorder:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def __call__(self, message: dict) -> None:
        self.sent.append(message)

    @property
    def status(self) -> int | None:
        return next((m["status"] for m in self.sent if m["type"] == "http.response.start"), None)

    @property
    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent if m["type"] == "http.response.body")


async def reader_app(scope, receive, send):
    """A route that reads its whole body and answers 200 with its length."""
    total = 0
    while True:
        message = await receive()
        total += len(message.get("body", b""))
        if not message.get("more_body"):
            break
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": str(total).encode()})


def scope(length: int | None = None) -> dict:
    headers = [] if length is None else [(b"content-length", str(length).encode())]
    return {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers}


def chunks(sizes: list[int]):
    queue = [{"type": "http.request", "body": b"x" * n, "more_body": i < len(sizes) - 1} for i, n in enumerate(sizes)]

    async def receive():
        return queue.pop(0)

    return receive


def test_a_body_within_the_bound_is_read_whole():
    mw, out = rb.RequestBodyBounds(reader_app, limit=100, budget=1000), Recorder()
    run(mw(scope(90), chunks([40, 50]), out))
    assert out.status == 200 and out.body == b"90" and mw.held == 0


def test_a_declared_length_over_the_bound_is_413_before_any_byte():
    mw, out = rb.RequestBodyBounds(reader_app, limit=100, budget=1000), Recorder()

    async def receive():
        raise AssertionError("no byte is read")

    run(mw(scope(101), receive, out))
    assert out.status == 413 and mw.held == 0


def test_an_undeclared_body_over_the_bound_is_413_at_the_first_byte_past_it():
    mw, out = rb.RequestBodyBounds(reader_app, limit=100, budget=1000), Recorder()
    receive = chunks([60, 60, 60])
    run(mw(scope(None), receive, out))
    assert out.status == 413
    assert json.loads(out.body)["error"]["code"] == 413
    assert mw.held == 0


def test_bodies_in_flight_past_the_budget_are_503_and_give_back_their_bytes():
    mw = rb.RequestBodyBounds(reader_app, limit=100, budget=150)
    mw.held = 100  # another request's body, still being answered
    out = Recorder()
    run(mw(scope(None), chunks([30, 30]), out))
    assert out.status == 503 and mw.held == 100
    out = Recorder()
    run(mw(scope(60), chunks([60]), out))
    assert out.status == 503 and mw.held == 100


def test_the_bound_holds_a_whole_window_of_inkling_text_and_images():
    assert rb.TEXT_BYTES == 131072 * 46 * 6
    assert rb.WINDOW_PIXELS == 131072 * 1600
    # A whole window of images in the costliest lossless form allowed, base64: within the bound.
    assert rb.BODY_BYTES_MAX >= rb.WINDOW_PIXELS * 8 * 4 // 3


@pytest.mark.parametrize("mode", ["RGBA", "I;16"])
def test_a_lossless_noise_image_is_within_its_allowance(mode):
    """A PNG of noise (nothing a compressor can take out), 16 bits a channel where PNG allows it: its bytes a pixel are
    within PIXEL_BYTES and the container's 1/64."""
    rng = np.random.default_rng(0)
    side = 512
    if mode == "RGBA":
        image = Image.fromarray(rng.integers(0, 256, (side, side, 4), dtype=np.uint8), "RGBA")
    else:
        image = Image.fromarray(rng.integers(0, 65536, (side, side), dtype=np.uint16))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=0)
    size = len(buffer.getvalue())
    allowed = side * side * rb.PIXEL_BYTES * rb.CONTAINER_NUMERATOR // rb.CONTAINER_DENOMINATOR + rb.IMAGE_FILE_BYTES
    assert size <= allowed
    assert len(base64.b64encode(buffer.getvalue())) <= -(-allowed * 4 // 3)


def test_the_gate_lets_slots_through_and_refuses_past_its_waiting():
    async def scenario():
        gate = BoundedGate(2, 1)
        release = asyncio.Event()
        inside = []

        async def hold(i):
            async with gate():
                inside.append(i)
                await release.wait()

        tasks = [asyncio.create_task(hold(i)) for i in range(3)]
        await asyncio.sleep(0.01)
        assert inside == [0, 1] and gate.inside == 3
        with pytest.raises(QueueOverflowError):
            async with gate():
                pass
        release.set()
        await asyncio.gather(*tasks)
        assert gate.inside == 0 and inside == [0, 1, 2]

    run(scenario())


def test_a_cancelled_waiter_gives_its_place_back():
    async def scenario():
        gate = BoundedGate(1, 1)
        release = asyncio.Event()

        async def hold():
            async with gate():
                await release.wait()

        first = asyncio.create_task(hold())
        await asyncio.sleep(0.01)
        second = asyncio.create_task(hold())
        await asyncio.sleep(0.01)
        second.cancel()
        await asyncio.sleep(0.01)
        assert gate.inside == 1
        release.set()
        await first

    run(scenario())


def test_what_carries_media():
    assert not carries_media([{"role": "user", "content": "hi"}])
    assert not carries_media([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert carries_media([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}])
    assert carries_media([{"role": "user", "content": [{"type": "something-new"}]}])
    assert carries_media([{"role": "user", "content": [7]}])


def _containers(value) -> int:
    if isinstance(value, dict):
        return 1 + sum(_containers(v) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(_containers(v) for v in value)
    return 0


@pytest.mark.parametrize("size", [1, 2, 3, 7, 64, 65536])
def test_the_json_shape_is_counted_outside_strings_whatever_the_chunks(size):
    doc = {"a": [1, {"b": 'x{[y"z', "c": ["q\\", {}]}], "s": "{",
           "messages": [{"role": "user", "content": 'if (x) { y[0] = "}"; }\\n'}], "t": [[[[]]], {"\\": '\\"[{'}]}
    data = json.dumps(doc).encode()
    shape = rb.JsonShape()
    n = 0
    for i in range(0, len(data), size):
        n = shape.feed(data[i:i + size])
    assert n == _containers(doc)


def test_a_body_of_too_many_json_containers_is_413_before_it_is_parsed():
    """The nested schema that grew the API process past 19 GB (D46): refused as it arrives, at the bound."""
    mw, out = rb.RequestBodyBounds(reader_app, limit=1 << 40, budget=1 << 41), Recorder()
    chunk = b'{"x":' * 1000
    pieces = [chunk] * (rb.MAX_JSON_CONTAINERS // 1000 + 2)

    queue = [{"type": "http.request", "body": p, "more_body": True} for p in pieces]

    async def receive():
        return queue.pop(0) if queue else {"type": "http.request", "body": b"", "more_body": False}

    run(mw(scope(None), receive, out))
    assert out.status == 413 and b"objects and arrays" in out.body and mw.held == 0
