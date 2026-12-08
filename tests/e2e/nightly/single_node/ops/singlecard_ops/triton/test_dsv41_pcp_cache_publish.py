# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-byte publication, including independent slots and shared-pool strides."""

import pytest
import torch

from vllm_ascend.ops.triton.dsv41_pcp_cache_publish import publish_gathered_rows

torch_npu = pytest.importorskip("torch_npu")


@pytest.mark.parametrize("rows", [0, 1, 17, 4096])
@pytest.mark.parametrize("head_dim,index_dim", [(8, 4), (512, 128)])
def test_publication_bytes(rows, head_dim, index_dim):
    block_size = 128
    pages = (rows + block_size - 1) // block_size + 2
    packet = torch.randint(
        0,
        256,
        (rows + 4, head_dim * 2 + index_dim + 2),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(71),
    )
    restore = torch.arange(rows, dtype=torch.int64).flip(0) + 2
    indices = torch.arange(rows, dtype=torch.int64)
    kv_slots = torch.stack((indices // block_size + 1, indices % block_size), -1).int()
    index_slots = kv_slots.flip(0).contiguous()
    kv_slots[1::7] = -1
    index_slots[2::5] = -1
    backings, caches, expected = [], [], []
    for width, dtype in ((head_dim, torch.bfloat16), (index_dim, torch.int8), (1, torch.float16)):
        page_stride = block_size * width + 7
        backing = torch.full((pages * page_stride,), -9, dtype=dtype, device="npu")
        cache = backing.as_strided((pages, block_size, 1, width), (page_stride, width, width, 1))
        backings.append(backing)
        caches.append(cache)
        expected.append(backing.cpu())
    restored = packet.index_select(0, restore)
    widths = (head_dim * 2, index_dim, 2)
    for fragment, backing, cache, slots in zip(
        restored.split(widths, -1), expected, caches, (kv_slots, index_slots, index_slots)
    ):
        expected_cache = backing.as_strided(cache.shape, cache.stride())
        for row in range(rows):
            page, offset = slots[row].tolist()
            if page >= 0:
                expected_cache[page, offset, 0].view(torch.uint8).copy_(fragment[row])
    publish_gathered_rows(packet.to("npu"), restore.to("npu"), kv_slots.to("npu"), index_slots.to("npu"), caches)
    torch.npu.synchronize()
    for actual, reference in zip(backings, expected):
        assert torch.equal(actual.cpu().view(torch.uint8), reference.view(torch.uint8))
