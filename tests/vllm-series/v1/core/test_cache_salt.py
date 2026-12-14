# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cache-salt-from-a-shared-prefix (D62, D83 item 1; the reference's patches 37 and 74, tests/unit/shared_prefix_unit.py):
the blocks before the release's boundary are one cache for every salt, everything after it the salt's, nothing else is
ever shared, and a request with no salt shares with no one."""

import hashlib
from types import SimpleNamespace

import pytest

import vllm.v1.core.kv_cache_utils as utils
from vllm.utils.hashing import sha256
from vllm.v1.core import cache_salt

BLOCK = 16
PUBLIC = list(range(1000, 1100))  # six whole blocks, then four tokens of the seventh
COUNT = len(PUBLIC)
KEY_A, KEY_B = "a" * 64, "b" * 64
PRIVATE_A = list(range(5000, 5200))
PRIVATE_B = list(range(7000, 7200))
PERSONAL = list(range(3000, 3100))
DIGEST = utils.shared_prefix_digest(PUBLIC, COUNT)


@pytest.fixture(autouse=True)
def release_pair(monkeypatch):
    utils.init_none_hash(sha256)
    monkeypatch.setattr(utils, "PUBLIC_PREFIX", (COUNT, DIGEST))


def carrying(key, count=COUNT, digest=DIGEST):
    return f"{key}.{count}.{digest}"


def request(tokens, salt):
    return SimpleNamespace(
        request_id="r",
        cache_salt=salt,
        prompt_token_ids=list(tokens),
        mm_features=[],
        lora_request=None,
        prompt_embeds=None,
        block_hashes=[],
        all_token_ids=list(tokens),
        _all_token_ids=list(tokens),
        num_tokens=len(tokens),
        _prompt_embeds_per_block_hashes={},
    )


def salted_at(req):
    """Indices of the hash blocks whose extra keys carry the salt."""
    out = []
    for i in range(req.num_tokens // BLOCK):
        keys, _ = utils.generate_block_hash_extra_keys(
            req, i * BLOCK, (i + 1) * BLOCK, 0
        )
        if keys and any(isinstance(k, tuple) and k[0] == "cache_salt" for k in keys):
            out.append(i)
    return out


def test_digest_is_sha256_of_little_endian_uint32():
    assert (
        utils.shared_prefix_digest([1, 2, 3], 3)
        == hashlib.sha256(bytes([1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0])).hexdigest()[:32]
    )
    assert utils.shared_prefix_digest([1, 2, 3, 4], 3) == utils.shared_prefix_digest(
        [1, 2, 3], 3
    )


@pytest.mark.parametrize("salt", [KEY_A, "client-chosen-salt", f"{KEY_A}.with.dots"])
def test_plain_salt_is_upstreams(salt):
    req = request(PUBLIC + PRIVATE_A, salt)
    assert utils.cache_salt_from(req) == (salt, 0)
    assert salted_at(req) == [0]


@pytest.mark.parametrize("none", [None, ""])
def test_no_salt_is_a_salt_of_its_own(none):
    one, two = request(PUBLIC, none), request(PUBLIC, none)
    first, second = utils.cache_salt_from(one), utils.cache_salt_from(two)
    assert first[1] == second[1] == 0 and first[0] != second[0]
    assert utils.cache_salt_from(one) == first
    assert salted_at(one) == [0]


def test_release_boundary_shares_only_the_prefix():
    a = request(PUBLIC + PRIVATE_A, carrying(KEY_A))
    assert utils.cache_salt_from(a) == (KEY_A, COUNT)
    # Token 100 sits in block 6: blocks 0-5 are unsalted, block 6 carries the salt, later blocks chain on it.
    assert salted_at(a) == [COUNT // BLOCK]
    assert utils.generate_block_hash_extra_keys(a, 96, 112, 0)[0] == (
        ("cache_salt", KEY_A),
    )


def test_boundary_on_block_edge(monkeypatch):
    monkeypatch.setattr(
        utils, "PUBLIC_PREFIX", (96, utils.shared_prefix_digest(PUBLIC, 96))
    )
    req = request(
        PUBLIC[:96] + PRIVATE_A,
        carrying(KEY_A, 96, utils.shared_prefix_digest(PUBLIC, 96)),
    )
    assert utils.cache_salt_from(req) == (KEY_A, 96)
    assert salted_at(req) == [6]


@pytest.mark.parametrize(
    "prompt",
    [
        [t + 1 if i == 40 else t for i, t in enumerate(PUBLIC)] + PRIVATE_A,
        PUBLIC[:60],
        [-1] + PUBLIC[1:] + PRIVATE_A,
        [2**32] + PUBLIC[1:] + PRIVATE_A,
    ],
)
def test_tokens_not_the_digests_share_nothing(prompt):
    req = request(prompt, carrying(KEY_A))
    assert utils.cache_salt_from(req) == (carrying(KEY_A), 0)
    assert salted_at(req) == ([0] if len(prompt) >= BLOCK else [])


@pytest.mark.parametrize(
    "salt",
    [
        f"{KEY_A}.{COUNT}",
        f"{KEY_A}.{COUNT}.{DIGEST}.x",
        f"{KEY_A.upper()}.{COUNT}.{DIGEST}",
        f"{KEY_A}.0.{DIGEST}",
        f"{KEY_A}.0100.{DIGEST}",
        f"{KEY_A}.{COUNT}.{DIGEST[:-1]}",
        f"{KEY_A}.1000000000.{DIGEST}",
        f"{'a' * 63}.{COUNT}.{DIGEST}",
    ],
)
def test_not_of_the_form_is_a_plain_salt(salt):
    assert utils.cache_salt_from(request(PUBLIC + PRIVATE_A, salt)) == (salt, 0)


def test_decided_once_and_no_token_ids():
    req = request(PUBLIC + PRIVATE_A, carrying(KEY_A))
    first = utils.cache_salt_from(req)
    req.prompt_token_ids = [0] * len(req.prompt_token_ids)
    assert utils.cache_salt_from(req) == first == (KEY_A, COUNT)
    embeds = request(PUBLIC, carrying(KEY_A))
    embeds.prompt_token_ids = None
    assert utils.cache_salt_from(embeds) == (carrying(KEY_A), 0)


@pytest.mark.parametrize(
    "count,digest",
    [
        (COUNT, utils.shared_prefix_digest(PERSONAL, COUNT)),
        (96, utils.shared_prefix_digest(PERSONAL, 96)),
        (16, utils.shared_prefix_digest(PERSONAL, 16)),
        (96, utils.shared_prefix_digest(PUBLIC, 96)),
        (96, DIGEST),
        (COUNT, "0" * 32),
    ],
)
def test_only_the_release_pair_is_a_boundary(count, digest):
    claim = carrying(KEY_A, count, digest)
    req = request(PERSONAL + PRIVATE_A, claim)
    assert utils.cache_salt_from(req) == (claim, 0)
    assert salted_at(req) == [0]


def test_no_public_prefix_shares_nothing(monkeypatch):
    monkeypatch.setattr(utils, "PUBLIC_PREFIX", None)
    req = request(PUBLIC + PRIVATE_A, carrying(KEY_A))
    assert utils.cache_salt_from(req) == (carrying(KEY_A), 0)


def test_block_hashes_share_only_the_prefix():
    hasher = utils.get_request_block_hasher(BLOCK, sha256)
    a = hasher(request(PUBLIC + PRIVATE_A, carrying(KEY_A)))
    b = hasher(request(PUBLIC + PRIVATE_B, carrying(KEY_B)))
    same_text = hasher(request(PUBLIC + PRIVATE_A, carrying(KEY_B)))
    whole = COUNT // BLOCK
    assert a[:whole] == b[:whole] == same_text[:whole]
    assert not set(a[whole:]) & set(same_text[whole:])
    assert not set(a) & set(hasher(request(PUBLIC + PRIVATE_A, None)))


def test_read_public_prefix(tmp_path):
    path = tmp_path / "PUBLIC_PREFIX"
    good = b"inkling-public-prefix 1 2211 " + b"ab" * 16 + b"\n"
    path.write_bytes(good)
    assert cache_salt.read_public_prefix(str(path)) == (2211, "ab" * 16)
    assert cache_salt.read_public_prefix(str(tmp_path / "none")) is None
    for bad in (
        b"",
        good[:-1],
        good.replace(b" 1 ", b" 2 ", 1),
        b"inkling-public-prefix 1 0 " + b"ab" * 16 + b"\n",
        good.replace(b"ab", b"AB"),
        good + b"more\n",
        b"muse-public-prefix 1 2211 " + b"ab" * 16 + b"\n",
        b"\xff",
    ):
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="public prefix"):
            cache_salt.read_public_prefix(str(path))


def test_private_salt():
    assert cache_salt.private_salt(None) == cache_salt.private_salt("") == ""
    assert cache_salt.private_salt(carrying(KEY_A)) == KEY_A
    assert cache_salt.private_salt(f"{KEY_A}.x") == f"{KEY_A}.x"
