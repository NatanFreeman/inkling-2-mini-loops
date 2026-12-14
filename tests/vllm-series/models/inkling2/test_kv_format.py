# SPDX-License-Identifier: Apache-2.0
"""Inkling's KV cache is bfloat16 or the server does not load (D58)."""
import pytest
import torch

from vllm.config.cache import KV_CACHE_DTYPES
from vllm.models.inkling.nvidia.attention import require_trained_kv_format


def test_bfloat16_is_served():
    require_trained_kv_format("auto", torch.bfloat16)
    require_trained_kv_format("bfloat16", torch.bfloat16)


@pytest.mark.parametrize("name", [n for n in KV_CACHE_DTYPES if n not in ("auto", "bfloat16")])
def test_every_other_cache_type_of_this_vllm_is_refused(name):
    with pytest.raises(ValueError, match="bfloat16"):
        require_trained_kv_format(name, torch.bfloat16)


def test_auto_that_is_not_bfloat16_is_refused():
    with pytest.raises(ValueError):
        require_trained_kv_format("auto", torch.float16)
