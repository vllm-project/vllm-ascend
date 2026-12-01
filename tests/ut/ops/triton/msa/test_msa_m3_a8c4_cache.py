# SPDX-License-Identifier: Apache-2.0
"""Check dual-page alias boundaries and native-cache isolation."""

import pytest
import torch

from vllm_ascend.ops.triton.msa.msa_m3_a8c4_cache import a8c4_cache_views


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("prefix_bytes", [0, 256])
def test_dual_page_regions_do_not_overlap(heads, prefix_bytes):
    blocks, tokens = 3, 128
    plane_bytes = blocks * tokens * heads * 256
    storage = torch.full((prefix_bytes + 2 * plane_bytes + 256,), 0xCD, dtype=torch.uint8)
    planes = storage[prefix_bytes : prefix_bytes + 2 * plane_bytes].view(2, blocks, tokens, heads, 256)
    views = a8c4_cache_views(planes.view(torch.float8_e4m3fn))
    assert views is not None
    for plane, (fp8, packed, scales, decode) in enumerate(views):
        assert decode.data_ptr() == packed.data_ptr()
        assert fp8.shape == (blocks, tokens, heads, 128)
        assert packed.shape == (blocks, tokens, heads, 64)
        assert scales.shape == (blocks, tokens, heads, 8)
        assert scales.dtype == torch.bfloat16
        for block in range(blocks):
            fp8[block].view(torch.uint8).fill_(block + 1)
            packed[block].fill_(block + 11)
            scales[block].view(torch.uint8).fill_(block + 21)
            raw = planes[plane, block].reshape(-1)
            fp8_end = tokens * heads * 128
            packed_end = fp8_end + tokens * heads * 64
            scale_end = packed_end + tokens * heads * 16
            assert torch.all(raw[:fp8_end] == block + 1)
            assert torch.all(raw[fp8_end:packed_end] == block + 11)
            assert torch.all(raw[packed_end:scale_end] == block + 21)
            assert torch.all(raw[scale_end:] == 0xCD)
    assert torch.all(storage[:prefix_bytes] == 0xCD)
    assert torch.all(storage[-256:] == 0xCD)


def test_native_cache_has_no_a8c4_views():
    native = torch.empty((2, 3, 128, 1, 128), dtype=torch.float8_e4m3fn)
    assert a8c4_cache_views(native) is None
