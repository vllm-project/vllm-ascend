# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Triton-free slot-mapping fallback.

The fallback serves hardware without Triton support (Ascend 310P, RFC
#15577). These tests pin its math against a manual reference computation
on CPU tensors, so they run on any lane without NPU or Triton.
"""

from __future__ import annotations

import pytest
import torch

from vllm_ascend.ops.triton.compute_slot_mapping import (
    compute_slot_mapping_torch_fallback,
)

PAD_ID = -1


def _reference_slot_mapping(
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_circular: bool,
) -> torch.Tensor:
    """Slow per-token reference mirroring the Triton kernel's math."""
    slot_mapping = torch.full((positions.shape[0] + 16,), PAD_ID, dtype=torch.int32)
    num_reqs = query_start_loc.shape[0] - 1
    for req in range(num_reqs):
        start = int(query_start_loc[req])
        end = int(query_start_loc[req + 1])
        for i in range(start, end):
            pos = int(positions[i])
            if is_circular:
                slot = pos % block_size if pos >= 0 else PAD_ID
            else:
                block_number = int(block_table[req, pos // block_size])
                slot = block_number * block_size + pos % block_size
            slot_mapping[i] = slot
    return slot_mapping


@pytest.mark.parametrize("block_size", [16, 128])
@pytest.mark.parametrize("num_reqs", [1, 3, 8])
def test_fallback_matches_reference(block_size: int, num_reqs: int):
    torch.manual_seed(0)
    max_blocks = 32
    lengths = torch.randint(1, 20, (num_reqs,))
    query_start_loc = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(lengths, 0).to(torch.int32)])
    num_tokens = int(query_start_loc[-1])
    positions = torch.arange(num_tokens, dtype=torch.int64)
    # Block numbers ascend within a request and jump between requests,
    # like real paged allocation.
    block_table = torch.zeros(num_reqs, max_blocks, dtype=torch.int32)
    start_block = 0
    for req in range(num_reqs):
        span = (int(lengths[req]) + block_size - 1) // block_size + 1
        for j in range(span):
            block_table[req, j] = start_block + j
        start_block += span
    slot_mapping = torch.full((num_tokens + 16,), PAD_ID, dtype=torch.int32)

    compute_slot_mapping_torch_fallback(
        num_tokens,
        num_tokens + 16,
        query_start_loc,
        positions,
        block_table,
        max_blocks,
        block_size,
        slot_mapping,
        PAD_ID,
        is_circular=False,
    )

    want = _reference_slot_mapping(query_start_loc, positions, block_table, block_size, False)
    assert torch.equal(slot_mapping, want)


def test_fallback_circular_group():
    block_size = 16
    query_start_loc = torch.tensor([0, 4, 9], dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4], dtype=torch.int64)
    block_table = torch.zeros(2, 8, dtype=torch.int32)
    slot_mapping = torch.full((9 + 16,), PAD_ID, dtype=torch.int32)

    compute_slot_mapping_torch_fallback(
        9,
        25,
        query_start_loc,
        positions,
        block_table,
        8,
        block_size,
        slot_mapping,
        PAD_ID,
        is_circular=True,
    )

    want = _reference_slot_mapping(query_start_loc, positions, block_table, block_size, True)
    assert torch.equal(slot_mapping, want)


def test_fallback_pads_to_max_num_tokens():
    query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    positions = torch.tensor([0, 1, 2], dtype=torch.int64)
    block_table = torch.zeros(1, 8, dtype=torch.int32)
    block_table[0, 0] = 7
    slot_mapping = torch.full((10,), PAD_ID, dtype=torch.int32)

    compute_slot_mapping_torch_fallback(
        3,
        10,
        query_start_loc,
        positions,
        block_table,
        8,
        16,
        slot_mapping,
        PAD_ID,
        is_circular=False,
    )

    assert int(slot_mapping[0]) == 7 * 16 + 0
    assert int(slot_mapping[1]) == 7 * 16 + 1
    assert int(slot_mapping[2]) == 7 * 16 + 2
    assert int(slot_mapping[3]) == PAD_ID
    assert int(slot_mapping[9]) == PAD_ID
