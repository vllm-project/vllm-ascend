# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import cache_views, packet_bytes, planar_cache_views


def test_packet_geometry_and_allocation():
    assert packet_bytes(256) == 134
    size = 128 * 2 * 134
    spec = SimpleNamespace(block_size=128, num_kv_heads=2, head_size=256, page_size_bytes=size + 128)
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
    view = cache_views(raw, spec, 128)
    assert view.shape == (2, 2, 128, 134) and view.stride(0) == size + 128
    with pytest.raises(ValueError):
        cache_views(raw[1:], spec, 128)
    spec.page_size_bytes = size - 2
    with pytest.raises(ValueError, match="smaller"):
        cache_views(raw[: size - 2], spec, 128)


def test_mtp_kernel_blocks_preserve_plane_offsets_and_padding():
    content = 128 * 2 * 134
    stride = content + 128
    spec = SimpleNamespace(block_size=6144, num_kv_heads=2, head_size=256, page_size_bytes=48 * stride)
    raw = torch.full((2 * spec.page_size_bytes,), 251, dtype=torch.uint8)
    cache = cache_views(raw, spec, 128)
    assert cache.shape == (96, 2, 128, 134)
    assert cache.stride(0) == stride
    keys, values, scales = planar_cache_views(cache)
    keys[47].fill_(1)
    values[47].fill_(2)
    scales[47].fill_(3)
    keys[48].fill_(4)
    pages = raw.view(96, stride)
    assert (pages[47, :16384] == 1).all()
    assert (pages[47, 16384:32768] == 2).all()
    assert (pages[47, 32768:content].view(torch.bfloat16) == 3).all()
    assert (pages[48, :16384] == 4).all()
    assert (pages[48, 16384:] == 251).all()
    assert (pages[:, content:] == 251).all()
    with pytest.raises(ValueError, match="divide"):
        cache_views(raw, spec, 640)
    spec.page_size_bytes += 2
    with pytest.raises(ValueError, match="evenly padded"):
        cache_views(torch.empty(spec.page_size_bytes, dtype=torch.int8), spec, 128)
