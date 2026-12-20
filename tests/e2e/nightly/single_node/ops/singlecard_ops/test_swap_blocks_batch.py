# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ACL Runtime D2H batch copy into a mapped Host allocation, read back by AIV.

``swap_blocks_batch`` is a host-side ACL Runtime copy wrapper registered on CPU
dispatch (``csrc/torch_binding.cpp``), not an AscendC or Triton kernel: it walks
the descriptor arrays and submits ``aclrtMemcpy``/``aclrtMemcpyBatchAsync``.
HiSparse hands it every cold KV row it evicts, so the binding must write the same
allocation the AIV cores read back.
"""

import ctypes
from functools import partial

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.host_pool import _ACL_HAC_AIV, allocate_mapped_host

_ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 207000


@pytest.fixture(autouse=True)
def _require_npu():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
        import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401
    assert hasattr(torch.ops._C_ascend, "swap_blocks_batch"), "rebuild the vllm_ascend_C extension"


@pytest.fixture
def mapped_host_allocator(_require_npu):
    """Prefer native mapping; require working MemFabric when it is unsupported."""
    device = torch.npu.current_device()
    acl = ctypes.CDLL("libascendcl.so")
    query = acl.aclrtHostMemMapCapabilities
    query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    capability = ctypes.c_int()
    status = query(device, _ACL_HAC_AIV, ctypes.byref(capability))
    if status == _ACL_ERROR_RT_FEATURE_NOT_SUPPORT or (status == 0 and capability.value == 0):
        # Select the existing backend explicitly for these tests. Allocation
        # failures must propagate, including a missing/unusable MemFabric SDK.
        return partial(allocate_mapped_host, memfabric=True)
    if status != 0:
        raise RuntimeError(f"AIV Host mapping capability query failed unexpectedly: status={status}")
    return allocate_mapped_host


# One descriptor is the smallest batch the binding sees. 2047 is where
# vllm_ascend/hisparse/backend.py stops handing a batch to the binding in one
# call (_D2H_BATCH_LIMIT) and starts splitting it, so the pair pins both ends of
# the contract the HiSparse D2H path relies on.
@pytest.mark.parametrize("count", [1, 2047])
def test_swap_blocks_batch_dma_to_mapped_host(count, mapped_host_allocator):
    """The four-argument D2H ABI writes the same allocation that AIV reads."""
    host = mapped_host_allocator((count, 576), torch.bfloat16)
    source = (torch.arange(count, device="npu") % 97).to(torch.bfloat16)[:, None].expand(count, 576).contiguous()
    row_bytes = 576 * source.element_size()
    src = torch.arange(count, dtype=torch.int64) * row_bytes + source.data_ptr()
    dst = torch.arange(count, dtype=torch.int64) * row_bytes + host.data_ptr()
    sizes = torch.full((count,), row_bytes, dtype=torch.int64)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    try:
        with torch.npu.stream(stream):
            torch.ops._C_ascend.swap_blocks_batch(src, dst, sizes, 1)
        stream.synchronize()
        torch.testing.assert_close(host, source.cpu())
    finally:
        torch.npu.synchronize()
        host._hisparse_registration.close()


def test_swap_blocks_validation():
    """Validate valid copies, strict bounds, atomic pre-checks, and input contracts for swap_blocks."""
    if not hasattr(torch.ops._C_ascend, "swap_blocks"):
        pytest.skip("swap_blocks requires direct kernel builds")

    swap_blocks = torch.ops._C_ascend.swap_blocks
    host_src = torch.arange(1, 33, dtype=torch.int32).reshape(2, 16).pin_memory()
    src = host_src.npu()
    mapping = torch.tensor([[0, 0, 1], [1, 1, 0]], dtype=torch.int64)[:, ::2]
    expected = host_src.flip(0)
    for source, dst in (
        (src, torch.zeros_like(src)),
        (host_src, torch.zeros_like(src)),
        (src, torch.zeros((2, 16), dtype=torch.int32, pin_memory=True)),
    ):
        swap_blocks(source, dst, mapping)
        torch.npu.synchronize()
        torch.testing.assert_close(dst.cpu(), expected)

    backing = torch.zeros((3, 16), dtype=torch.int32, device="npu")
    backing[2].fill_(99)
    dst_view = backing[:2]
    with pytest.raises(RuntimeError, match=r"dst block index 2 out of range \[0, 2\) at mapping row 0"):
        swap_blocks(src, dst_view, torch.tensor([[0, 2]], dtype=torch.int64))
    torch.npu.synchronize()
    assert torch.all(backing[2].cpu() == 99)

    with pytest.raises(RuntimeError, match="mapping row 1"):
        swap_blocks(src, dst_view, torch.tensor([[0, 1], [0, 2]], dtype=torch.int64))
    torch.npu.synchronize()
    assert torch.all(dst_view[1].cpu() == 0)

    small = torch.zeros((2, 8), dtype=torch.int32, device="npu")
    for source, dst, blocks, error in (
        (src, dst_view, torch.tensor([[2, 0]], dtype=torch.int64), "src block index 2"),
        (src, dst_view, torch.tensor([[-1, 0]], dtype=torch.int64), "src block index -1"),
        (src, small, mapping, "block sizes must match"),
        (small, backing[:, :8], mapping, "dst must be contiguous"),
        (src, dst_view, torch.tensor([0, 1], dtype=torch.int64), "block_mapping must have shape"),
        (src, dst_view, torch.tensor([[0, 1]], dtype=torch.int32), "block_mapping must be int64"),
    ):
        with pytest.raises(RuntimeError, match=error):
            swap_blocks(source, dst, blocks)
