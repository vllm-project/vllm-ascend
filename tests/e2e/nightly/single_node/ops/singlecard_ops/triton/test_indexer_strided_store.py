# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-byte regression for the production FP8 shared-storage cache writer."""

from types import SimpleNamespace

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend  # noqa: E402


@pytest.mark.parametrize(
    "large_storage,dtype,scale_tail_stride",
    [
        (False, torch.float8_e4m3fn, 1),
        (False, torch.float8_e5m2, 1),
        (False, torch.float8_e4m3fn, 7),
        (True, torch.float8_e4m3fn, 1),
    ],
)
def test_page_strided_fp8_cache_writer(large_storage, dtype, scale_tail_stride):
    # The large case retains the failing allocation's storage descriptor,
    # including its >8 GB view offset. A small independent tensor alone did
    # not reproduce the native generic-scatter failure.
    pages = 17040 if large_storage else 24
    offset = 8586657792 if large_storage else 256
    block_size, width, page_stride = 128, 128, 16896
    span = pages * page_stride
    backing_bytes = 22877683712 if large_storage else offset + span + 32
    free_bytes, _ = torch.npu.mem_get_info()
    if free_bytes < backing_bytes + (1 << 30):
        pytest.skip("Not enough free HBM for the shared-storage regression")

    raw = torch.empty(backing_bytes, dtype=torch.uint8, device="npu")
    raw[offset - 32 : offset + span + 32].fill_(0xA5)
    key = raw.view(dtype).as_strided((pages, block_size, 1, width), (page_stride, width, width, 1), offset)
    scale = raw.view(torch.float32).as_strided(
        (pages, block_size, 1, 1),
        (page_stride // 4, 1, 1, scale_tail_stride),
        (offset + block_size * width) // 4,
    )
    rows = 1202
    quant_bytes = (torch.arange(rows * width) % 256).to(torch.uint8).reshape(rows, width)
    scales = torch.arange(rows, dtype=torch.float32).add_(0.5).reshape(rows, 1)
    slots = torch.arange(rows, dtype=torch.int32).mul_(17).remainder_(pages * block_size)
    slots[3] = -1
    slots[5] = pages * block_size
    expected = torch.full((span + 64,), 0xA5, dtype=torch.uint8)
    for row, slot in enumerate(slots.tolist()):
        if 0 <= slot < pages * block_size:
            page, token = divmod(slot, block_size)
            start = 32 + page * page_stride + token * width
            expected[start : start + width] = quant_bytes[row]
            start = 32 + page * page_stride + block_size * width + token * 4
            expected[start : start + 4] = scales[row].view(torch.uint8)

    backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.enable_sparse_li_c8 = backend.enable_sparse_li_quant = True
    backend.k_cache = SimpleNamespace(kv_cache=(key, scale))
    npu_slots = slots.npu()
    indices = torch.stack((npu_slots // block_size, npu_slots % block_size), dim=1)
    backend.write_cache(quant_bytes.npu().view(dtype), scales.npu(), npu_slots, indices)
    torch.npu.synchronize()

    # Copy the contiguous backing interval, including both components and
    # all untouched rows/gaps; do not materialize the strided FP8 view.
    actual = raw[offset - 32 : offset + span + 32].cpu()
    assert torch.equal(actual, expected)
