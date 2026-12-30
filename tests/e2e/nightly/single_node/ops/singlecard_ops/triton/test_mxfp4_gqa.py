# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.mxfp4_gqa import write_dynamic_v, write_high


@pytest.mark.skipif(not is_950(), reason="Ascend 950 GQA")
def test_partial_group_and_padding():
    v = torch.full((2, 2, 4, 128, 32), 0xAA, dtype=torch.uint8, device="npu")
    scales = torch.zeros((2, 2, 16, 2, 16, 2), dtype=torch.uint8, device="npu")
    k_hi = torch.zeros((2, 2, 128, 256), dtype=torch.bfloat16, device="npu")
    v_hi = torch.zeros_like(k_hi)
    for start, stop, value in ((0, 17, 1.0), (17, 32, 2.0)):
        x = torch.full((stop - start + 1, 2, 256), value, dtype=torch.bfloat16, device="npu")
        slots = torch.tensor([*range(128 + start, 128 + stop), -1], device="npu")
        write_dynamic_v(x, slots, v, scales)
        write_high(-x, x, slots, (None, None, v, scales, k_hi, v_hi))
    data = v.cpu()
    assert (data[0] == 0xAA).all() and (data[1, :, :, 32:] == 0xAA).all()
    assert (data[1, :, :, :17] == 0x44).all() and (data[1, :, :, 17:32] == 0x66).all()
    assert (scales.cpu()[1, :, :, 0, :, 0] == 126).all()
    assert (k_hi.cpu()[1, :, :17] == -1).all() and (v_hi.cpu()[1, :, 17:32] == 2).all()
