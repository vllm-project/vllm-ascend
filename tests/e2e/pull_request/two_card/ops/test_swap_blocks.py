# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="swap_blocks is registered only in A2/A3 builds",
)
def test_swap_blocks_validation():
    """Validate valid copies, strict bounds, atomic pre-checks, and input contracts for swap_blocks."""
    assert hasattr(torch.ops._C_ascend, "swap_blocks"), "rebuild the vllm_ascend_C extension"
    swap_blocks = torch.ops._C_ascend.swap_blocks
    host_src = torch.arange(1, 33, dtype=torch.int32, device="cpu").reshape(2, 16).pin_memory()
    src_backing = torch.zeros((3, 16), dtype=torch.int32, device="npu")
    src_backing[:2].copy_(host_src)
    src_backing[2].fill_(77)
    src = src_backing[:2]
    mapping = torch.tensor([[0, 99, 1], [1, 99, 0]], dtype=torch.int64, device="cpu")[:, ::2]
    expected = host_src.flip(0)
    for source, dst in (
        (src, torch.zeros_like(src)),
        (host_src, torch.zeros_like(src)),
        (src, torch.zeros((2, 16), dtype=torch.int32, device="cpu", pin_memory=True)),
    ):
        swap_blocks(source, dst, mapping)
        torch.npu.current_stream().synchronize()
        torch.testing.assert_close(dst.cpu(), expected)

    backing = torch.zeros((3, 16), dtype=torch.int32, device="npu")
    backing[2].fill_(99)
    expected_backing = backing.cpu().clone()
    dst_view = backing[:2]
    with pytest.raises(RuntimeError, match="dst block index"):
        swap_blocks(src, dst_view, torch.tensor([[0, 1], [0, 2]], dtype=torch.int64, device="cpu"))
    torch.npu.current_stream().synchronize()
    assert torch.equal(backing.cpu(), expected_backing)

    small = torch.zeros((2, 8), dtype=torch.int32, device="npu")
    for source, dst, blocks, error in (
        (src, dst_view, torch.tensor([[2, 0]], dtype=torch.int64, device="cpu"), "src block index"),
        (src, small, mapping, "block sizes"),
        (small, backing[:, :8], mapping, "contiguous"),
        (src, dst_view, torch.tensor([0, 1], dtype=torch.int64, device="cpu"), "shape"),
        (src, dst_view, torch.tensor([[0, 1]], dtype=torch.int32, device="cpu"), "int64"),
    ):
        with pytest.raises(RuntimeError, match=error):
            swap_blocks(source, dst, blocks)
