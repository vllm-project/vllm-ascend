# SPDX-License-Identifier: Apache-2.0
"""Check the A8C4 cache writer against independent packed bytes and scales."""

import pytest
import torch

from vllm_ascend.ops.triton.msa.msa_m3_a8c4_cache import a8c4_cache_views, dual_cache_scatter
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A8C4 requires Ascend 950")


def reference_pack(values):
    grouped = values.float().reshape(*values.shape[:-1], 8, 16)
    amax = grouped.abs().amax(-1)
    scale = torch.where(amax > 0, amax / 6, 1).bfloat16()
    normalized = (grouped / scale.float()[..., None]).abs().clamp_max(6)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    distance = (normalized[..., None] - levels).abs()
    # Exact halfway values choose the even code, independently of threshold sums.
    candidates = distance == distance.amin(-1, keepdim=True)
    priority = torch.tensor([0, 9, 2, 11, 4, 13, 6, 15])
    codes = torch.where(candidates, priority, 99).argmin(-1)
    codes |= (grouped < 0).long() << 3
    codes = codes.reshape(*values.shape[:-1], 64, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).byte()
    return packed, scale


@pytest.mark.parametrize("tokens,heads", [(1, 1), (8, 1), (224, 1), (8, 4)])
def test_scatter_fp4_and_scales(tokens, heads):
    generator = torch.Generator().manual_seed(16153)
    key = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, generator=generator)
    value = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, generator=generator)
    key[0].zero_()  # Zero groups use scale 1, not NaN/zero scale.
    slots = torch.arange(tokens, dtype=torch.int64) + 127
    slots[-1] = -1  # Padding must leave the destination untouched.
    pages = torch.full((2, 4, 128, heads, 256), 0xCD, dtype=torch.uint8, device="npu")
    views = a8c4_cache_views(pages.view(torch.float8_e4m3fn))
    dual_cache_scatter(key.npu(), value.npu(), pages.view(torch.float8_e4m3fn), slots.npu())
    torch.npu.synchronize()
    for values, view in zip((key, value), views):
        expected_data, expected_scale = reference_pack(values)
        for token, slot in enumerate(slots.tolist()):
            if slot >= 0:
                block, row = divmod(slot, 128)
                torch.testing.assert_close(view[1][block, row].cpu(), expected_data[token], rtol=0, atol=0)
                torch.testing.assert_close(view[2][block, row].cpu(), expected_scale[token], rtol=0, atol=0)
        assert torch.all(view[1][0, :127].cpu() == 0xCD)
    # Payload is 208 bytes per K/V token/head, with 48 bytes of accounted padding.
    flat = pages.cpu().reshape(2, 4, -1)
    assert torch.all(flat[..., 128 * heads * 208 :] == 0xCD)
