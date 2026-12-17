# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import cache_views, packet_bytes


def test_packet_geometry_and_allocation():
    assert packet_bytes(256) == 134
    size = 128 * 2 * 134
    spec = SimpleNamespace(block_size=128, num_kv_heads=2, head_size=256, page_size_bytes=size + 128)
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
    view = cache_views(raw, spec, 128)
    assert view.shape == (2, 128, 2, 134) and view.stride(0) == size + 128
    with pytest.raises(ValueError):
        cache_views(raw[1:], spec, 128)
    spec.page_size_bytes = size - 2
    with pytest.raises(ValueError, match="smaller"):
        cache_views(raw[: size - 2], spec, 128)
