# SPDX-License-Identifier: Apache-2.0

"""Tests for the backend-agnostic DCP metadata math in the attention layer."""

import pytest
import torch

from vllm_ascend.attention.context_parallel import dcp_metadata

_BLOCK_SIZE = 128


@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("cp_kv_cache_interleave_size", [1, 2, 128])
def test_reference_dcp_slot_offsets_matches_doc_formula(dcp_size, cp_kv_cache_interleave_size) -> None:
    block_size = _BLOCK_SIZE
    positions = torch.arange(0, 3 * block_size * dcp_size, dtype=torch.int64)
    virtual_block_size = block_size * dcp_size
    for dcp_rank in range(dcp_size):
        owned_mask, logical_block_idx, block_offset = dcp_metadata.reference_dcp_slot_offsets(
            positions,
            block_size=block_size,
            dcp_size=dcp_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            dcp_rank=dcp_rank,
        )
        # Hand-computed from the design-doc formula:
        # interleave_index = offset_in_virtual_block // interleave,
        # target_rank = interleave_index % dcp_size, and the rank-local tokens
        # packed contiguously inside the virtual block.
        virtual_block_index = positions // virtual_block_size
        offset_in_virtual_block = positions % virtual_block_size
        interleave_index = offset_in_virtual_block // cp_kv_cache_interleave_size
        target_rank = interleave_index % dcp_size
        local_physical_offsets = (
            offset_in_virtual_block // (dcp_size * cp_kv_cache_interleave_size) * cp_kv_cache_interleave_size
            + offset_in_virtual_block % cp_kv_cache_interleave_size
        )
        expected_block_idx = virtual_block_index + local_physical_offsets // block_size
        expected_block_offset = local_physical_offsets % block_size

        torch.testing.assert_close(owned_mask, target_rank == dcp_rank)
        torch.testing.assert_close(logical_block_idx, expected_block_idx)
        torch.testing.assert_close(block_offset, expected_block_offset)


def test_reference_dcp_slot_offsets_matches_hand_computed_values() -> None:
    """Independent oracle: the expected offsets are hand-computed, not derived again."""
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 256, 257, 511], dtype=torch.int64)
    # dcp_size=2, interleave=1: rank 0 owns every even token position. Owned tokens
    # pack contiguously inside the virtual block, so 256 starts logical block 1.
    expected_by_rank = {
        0: (
            [True, False, True, False, True, False, True, False, True, False, False],
            [0] * 8 + [1, 1, 1],
            [0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 127],
        ),
        1: (
            [False, True, False, True, False, True, False, True, False, True, True],
            [0] * 8 + [1, 1, 1],
            [0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 127],
        ),
    }
    for dcp_rank, (owned, block_idx, block_offset) in expected_by_rank.items():
        actual_owned, actual_block_idx, actual_block_offset = dcp_metadata.reference_dcp_slot_offsets(
            positions,
            block_size=_BLOCK_SIZE,
            dcp_size=2,
            cp_kv_cache_interleave_size=1,
            dcp_rank=dcp_rank,
        )
        assert actual_owned.tolist() == owned
        assert actual_block_idx.tolist() == block_idx
        assert actual_block_offset.tolist() == block_offset


def test_reference_dcp_slot_offsets_matches_hand_computed_interleaved_layout() -> None:
    """Oracle for interleave=2: each rank owns two-token runs, packed in pairs."""
    positions = torch.arange(8, dtype=torch.int64)
    expected_by_rank = {
        0: ([True, True, False, False, True, True, False, False], [0, 1, 0, 1, 2, 3, 2, 3]),
        1: ([False, False, True, True, False, False, True, True], [0, 1, 0, 1, 2, 3, 2, 3]),
    }
    for dcp_rank, (owned, block_offset) in expected_by_rank.items():
        actual_owned, actual_block_idx, actual_block_offset = dcp_metadata.reference_dcp_slot_offsets(
            positions,
            block_size=_BLOCK_SIZE,
            dcp_size=2,
            cp_kv_cache_interleave_size=2,
            dcp_rank=dcp_rank,
        )
        assert actual_owned.tolist() == owned
        assert actual_block_idx.tolist() == [0] * 8
        assert actual_block_offset.tolist() == block_offset


@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("cp_kv_cache_interleave_size", [1, 2, 128])
def test_local_seq_lens_counts_only_owned_tokens(dcp_size, cp_kv_cache_interleave_size) -> None:
    seq_lens = torch.tensor([0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024], dtype=torch.int32)
    all_ranks = dcp_metadata.dcp_local_seq_lens(
        seq_lens,
        dcp_size=dcp_size,
        cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
    )
    assert all_ranks.shape == (seq_lens.shape[0], dcp_size)
    # Every token is owned by exactly one rank (the integer sum promotes to int64).
    torch.testing.assert_close(all_ranks.sum(dim=1), seq_lens.to(torch.int64))

    cpu_mirror = seq_lens.clone()
    for dcp_rank in range(dcp_size):
        rank_lens = all_ranks[:, dcp_rank]
        expected_rank_lens = dcp_metadata.dcp_local_seq_lens(
            seq_lens,
            dcp_size=dcp_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            dcp_rank=dcp_rank,
        )
        torch.testing.assert_close(expected_rank_lens, rank_lens)
        device_lens, cpu_lens = dcp_metadata.local_context_lens(
            seq_lens,
            cpu_mirror,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
        )
        torch.testing.assert_close(device_lens, rank_lens)
        torch.testing.assert_close(cpu_lens, rank_lens)


def test_slot_reference_supports_empty_and_single_token() -> None:
    empty_positions = torch.empty(0, dtype=torch.int64)
    empty_owned, empty_block_idx, empty_block_offset = dcp_metadata.reference_dcp_slot_offsets(
        empty_positions,
        block_size=_BLOCK_SIZE,
        dcp_size=2,
        cp_kv_cache_interleave_size=1,
        dcp_rank=0,
    )
    for tensor in (empty_owned, empty_block_idx, empty_block_offset):
        assert tensor.numel() == 0
        assert tensor.dtype in (torch.bool, torch.int64)

    single_position = torch.tensor([0], dtype=torch.int64)
    owned_mask, logical_block_idx, block_offset = dcp_metadata.reference_dcp_slot_offsets(
        single_position,
        block_size=_BLOCK_SIZE,
        dcp_size=2,
        cp_kv_cache_interleave_size=1,
        dcp_rank=0,
    )
    assert owned_mask.tolist() == [True]
    assert logical_block_idx.tolist() == [0]
    assert block_offset.tolist() == [0]
    other_rank_owned, _, _ = dcp_metadata.reference_dcp_slot_offsets(
        single_position,
        block_size=_BLOCK_SIZE,
        dcp_size=2,
        cp_kv_cache_interleave_size=1,
        dcp_rank=1,
    )
    assert other_rank_owned.tolist() == [False]

    # The reference is pure element-wise math, so unsorted positions work too.
    positions = torch.tensor([2047, 0, 3, 128, 129, 1024, 511, 2, 256, 1], dtype=torch.int64)
    dcp_size, cp_kv_cache_interleave_size = 2, 2
    virtual_block_size = _BLOCK_SIZE * dcp_size
    for dcp_rank in range(dcp_size):
        owned_mask, logical_block_idx, block_offset = dcp_metadata.reference_dcp_slot_offsets(
            positions,
            block_size=_BLOCK_SIZE,
            dcp_size=dcp_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            dcp_rank=dcp_rank,
        )
        offset_in_virtual_block = positions % virtual_block_size
        interleave_index = offset_in_virtual_block // cp_kv_cache_interleave_size
        local_physical_offsets = (
            offset_in_virtual_block // (dcp_size * cp_kv_cache_interleave_size) * cp_kv_cache_interleave_size
            + offset_in_virtual_block % cp_kv_cache_interleave_size
        )
        torch.testing.assert_close(owned_mask, interleave_index % dcp_size == dcp_rank)
        torch.testing.assert_close(
            logical_block_idx,
            positions // virtual_block_size + local_physical_offsets // _BLOCK_SIZE,
        )
        torch.testing.assert_close(block_offset, local_physical_offsets % _BLOCK_SIZE)
