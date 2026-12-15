# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()


@pytest.mark.parametrize("segmented", [False, True], ids=["bgmv", "sgmv"])
@pytest.mark.parametrize("width,dtype", [(17, torch.float16), (2, torch.float32)])
@torch.inference_mode()
def test_lora_partial_blocks(segmented, width, dtype):
    # A split row, a TP-local rank and an inactive token all cross DMA block boundaries.
    packed = torch.zeros(3, 35, dtype=torch.float16)
    packed[:, -2] = torch.tensor([1, 2, 3])
    x = packed.npu()[:, 1:-1]
    a = torch.ones(1, 4, 33, device="npu", dtype=torch.float16)
    tmp = torch.full((3, 4), -7.0, device="npu")
    if segmented:
        ids = torch.tensor([0, -1], device="npu")
        lens = torch.tensor([2, 1], device="npu")
        torch.ops._C_ascend.sgmv_shrink(x, a, ids, lens, tmp, 0.5)
    else:
        ids = torch.tensor([0, 0, -1], device="npu")
        torch.ops._C_ascend.bgmv_shrink(x, a, ids, tmp, 0.5)
    torch.testing.assert_close(tmp.cpu(), torch.tensor([[0.5] * 4, [1.0] * 4, [-7.0] * 4]), rtol=0, atol=0)

    # Expand consumes the full rank. Check the last column and both neighboring guards.
    full = torch.cat((tmp, tmp), dim=1)
    b = torch.ones(1, width, 8, device="npu", dtype=torch.float16)
    y = torch.full((3, width + 2), 7, device="npu", dtype=dtype)
    if segmented:
        torch.ops._C_ascend.sgmv_expand(full, b, ids, lens, y, 1, width)
    else:
        torch.ops._C_ascend.bgmv_expand(full, b, ids, y, 1, width)
    expected = torch.full((3, width + 2), 7, dtype=dtype)
    expected[0, 1:-1] = 11
    expected[1, 1:-1] = 15
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
