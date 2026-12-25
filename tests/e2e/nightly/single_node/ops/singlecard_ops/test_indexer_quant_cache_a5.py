# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_op import A5DeviceAdaptor


@pytest.mark.parametrize("page_stride_padding", [0, 32])
def test_indexer_fp8_cache_write_preserves_unwritten_slots(page_stride_padding):
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")

    pages, slots, width = 3, 4, 128
    key_bytes = slots * width
    storage = torch.full((pages, key_bytes + slots * 4 + page_stride_padding), 0, dtype=torch.uint8, device="npu")
    key = storage[:, :key_bytes].view(torch.float8_e4m3fn).view(pages, slots, 1, width)
    scale = storage[:, key_bytes : key_bytes + slots * 4].view(torch.float32).view(pages, slots, 1, 1)
    x = torch.tensor([448.0, 896.0, -448.0], dtype=torch.bfloat16, device="npu")[:, None].expand(-1, width)
    mapping = torch.tensor([9, -1, 2], dtype=torch.int32, device="npu")

    A5DeviceAdaptor.indexer_quant_scatter_part1(x.contiguous(), key, None, mapping, indexer_scale_cache=scale)

    expected_key = torch.zeros(pages, slots, 1, width)
    expected_key[2, 1] = 448
    expected_key[0, 2] = -448
    expected_scale = torch.zeros(pages, slots, 1, 1)
    expected_scale[2, 1] = 1
    expected_scale[0, 2] = 1
    torch.testing.assert_close(key.float().cpu(), expected_key, rtol=0, atol=0)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)
    assert not storage[:, key_bytes + slots * 4 :].cpu().any()
