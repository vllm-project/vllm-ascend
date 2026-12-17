# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaCacheLayout, NovaKVGQACacheSpec, NovaVectorSpec
from vllm_ascend.worker.v2.attn_utils import _reshape_packed_attention_cache


def test_single_vector_geometry():
    layout = NovaCacheLayout((NovaVectorSpec(512),))
    assert layout.payload_bytes == 130
    shapes, types = layout.components(1, 128)
    assert shapes == ((1, 128, 128), (1, 1, 128))
    assert types == (torch.uint8, torch.bfloat16)
    with pytest.raises(ValueError):
        NovaVectorSpec(255)


def test_mtp_kernel_blocks_preserve_plane_offsets_and_padding():
    page = 128 * 2 * 134 + 64
    spec = NovaKVGQACacheSpec(
        block_size=6144,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.uint8,
        state_content_bytes=134,
        page_size_padded=48 * page,
    )
    storage = torch.full((48 * page + 64,), 251, dtype=torch.uint8)
    key, value, scales = _reshape_packed_attention_cache(storage[32:-32], spec, 128)
    assert key.shape == value.shape == (48, 2, 64, 128)
    assert scales.shape == (48, 2, 3, 128)
    assert key.stride(0) == value.stride(0) == scales.stride(0) * 2 == page
    assert value.data_ptr() - key.data_ptr() == 2 * 64 * 128
    assert scales.data_ptr() - key.data_ptr() == 4 * 64 * 128
    for plane in (key, value, scales):
        plane.zero_()
    assert (storage[32:-32].view(48, page)[:, -64:] == 251).all()
    assert (storage[:32] == 251).all() and (storage[-32:] == 251).all()
    with pytest.raises(ValueError):
        spec.get_packed_cache_layout(640)
