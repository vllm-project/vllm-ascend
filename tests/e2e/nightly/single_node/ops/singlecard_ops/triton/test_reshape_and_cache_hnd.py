# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.reshape_and_cache_hnd import reshape_and_cache_hnd


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("combined_pages", [False, True])
def test_reshape_and_cache_hnd_graph_replay(slot_dtype, combined_pages):
    num_tokens, num_heads, head_size = 65, 2, 64
    block_size, num_blocks = 128, 3
    # QKV projection views can have different token/head strides and offsets.
    key = torch.randn(num_tokens, 3 * num_heads, head_size, device="npu", dtype=torch.bfloat16)[:, num_heads::2]
    value = torch.randn_like(key)
    if combined_pages:
        # Same physical slot layout as MRV2's combined K/V, plus guard space.
        page_elements = num_heads * block_size * head_size
        pool = torch.full((num_blocks, 2 * page_elements + 64), 17, device="npu", dtype=key.dtype)
        key_cache, value_cache = (
            pool[:, start : start + page_elements].view(num_blocks, num_heads, block_size, head_size)
            for start in (32, page_elements + 32)
        )
    else:
        key_cache, value_cache = torch.zeros(
            2, num_blocks, num_heads, block_size, head_size, device="npu", dtype=key.dtype
        ).unbind()
    slots = torch.empty(num_tokens * 2, device="npu", dtype=slot_dtype)[::2]
    slots.fill_(-1)
    assert reshape_and_cache_hnd(key, value, key_cache, value_cache, slots)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        assert reshape_and_cache_hnd(key, value, key_cache, value_cache, slots)

    # Exercise slot zero, page boundaries and invalid slots during replay.
    for mapping in (
        [0, 127, 128, 257, -1, 384] + list(range(1, num_tokens - 5)),
        [256, -1, 383, 129, 130, -1] + list(range(131, 131 + num_tokens - 6)),
        [-1] * num_tokens,
    ):
        slots.copy_(torch.tensor(mapping, dtype=slot_dtype, device="npu"))
        key_cache.zero_()
        value_cache.zero_()
        graph.replay()
        for actual, source in ((key_cache, key), (value_cache, value)):
            source_cpu = source.cpu()
            expected = torch.zeros(actual.shape, dtype=actual.dtype)
            for token, slot in enumerate(mapping):
                if 0 <= slot < num_blocks * block_size:
                    block, offset = divmod(slot, block_size)
                    expected[block, :, offset] = source_cpu[token]
            torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        if combined_pages:
            assert (pool[:, :32].cpu() == 17).all()
            assert (pool[:, -32:].cpu() == 17).all()
    graph.reset()
