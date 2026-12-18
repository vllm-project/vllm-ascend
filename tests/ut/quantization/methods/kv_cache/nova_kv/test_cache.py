# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec
from vllm_ascend.worker.v2.attn_utils import _reshape_packed_attention_cache


@pytest.mark.parametrize(
    "layout,reason",
    [
        ({"block_size": 192}, "divisible by 128"),
        ({"block_size": 128, "state_content_bytes": 134}, "unpacked"),
        ({"block_size": 128, "num_head_slots": 1}, "one slot per KV head"),
        ({"block_size": 128, "tokens_per_state": 2}, "one state per token"),
    ],
)
def test_reject_incompatible_cache_before_allocation(layout, reason):
    dense = FullAttentionSpec(num_kv_heads=2, head_size=256, dtype=torch.bfloat16, **layout)
    with pytest.raises(ValueError, match=reason):
        NovaKVGQACacheSpec.from_spec(dense)


def test_kernel_blocks_preserve_plane_offsets_and_padding():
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
