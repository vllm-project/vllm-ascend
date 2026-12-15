# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()


@pytest.mark.parametrize("segmented", [False, True], ids=["bgmv", "sgmv"])
@pytest.mark.parametrize("rank,width,dtype", [(4, 17, torch.float16), (9, 2, torch.float32)])
@torch.inference_mode()
def test_lora_partial_blocks(segmented, rank, width, dtype):
    # Cover a TP-local rank and a nine-label classifier with a split input.
    packed = torch.zeros(3, 35, dtype=torch.float16)
    packed[:, -2] = torch.tensor([1, 2, 3])
    x = packed.npu()[:, 1:-1]
    a = torch.ones(1, rank, 33, device="npu", dtype=torch.float16)
    tmp = torch.full((3, rank), -7.0, device="npu", dtype=torch.float32)
    if segmented:
        ids = torch.tensor([0, -1], device="npu")
        lens = torch.tensor([2, 1], device="npu")
        torch.ops._C_ascend.sgmv_shrink(x, a, ids, lens, tmp, 0.5)
    else:
        ids = torch.tensor([0, 0, -1], device="npu")
        torch.ops._C_ascend.bgmv_shrink(x, a, ids, tmp, 0.5)
    expected = torch.tensor([[0.5], [1.0], [-7.0]]).expand(3, rank)
    torch.testing.assert_close(tmp.cpu(), expected, rtol=0, atol=0)

    # Expand consumes the full rank. Check the last column and both neighboring guards.
    full = torch.ones(3, 8, device="npu", dtype=torch.float32)
    b = torch.ones(1, width, 8, device="npu", dtype=torch.float16)
    y = torch.full((3, width + 2), 7, device="npu", dtype=dtype)
    if segmented:
        torch.ops._C_ascend.sgmv_expand(full, b, ids, lens, y, 1, width)
    else:
        torch.ops._C_ascend.bgmv_expand(full, b, ids, y, 1, width)
    expected = torch.full((3, width + 2), 7, dtype=dtype)
    expected[:2, 1:-1] = 15
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
