# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import pytest
import torch

from vllm_ascend.attention.cache_writer import (
    CacheWriterOwnership,
    select_backend_cache_inputs,
    validate_fused_token_subset,
)


def test_validate_fused_token_subset_accepts_compact_subset():
    assert validate_fused_token_subset(6, [1, 4]) == (1, 4)
    assert validate_fused_token_subset(4, []) == ()
    assert validate_fused_token_subset(4, [0, 1, 2, 3]) == (0, 1, 2, 3)


@pytest.mark.parametrize(
    ("num_tokens", "fused", "match"),
    [
        (-1, [], "num_tokens must be non-negative"),
        (4, [4], "out of range"),
        (4, [-1], "out of range"),
        (4, [2, 2], "strictly increasing"),
        (4, [3, 1], "strictly increasing"),
    ],
)
def test_validate_fused_token_subset_rejects_invalid_indices(num_tokens, fused, match):
    with pytest.raises(ValueError, match=match):
        validate_fused_token_subset(num_tokens, fused)


def test_ownership_splits_fused_and_backend_rows():
    ownership = CacheWriterOwnership.from_fused_indices(5, [0, 3], device="cpu")
    assert ownership.num_tokens == 5
    assert ownership.fused_token_indices.tolist() == [0, 3]
    assert ownership.backend_token_indices.tolist() == [1, 2, 4]
    assert ownership.num_backend_tokens == 3


def test_select_backend_cache_inputs_keeps_backend_rows_only():
    ownership = CacheWriterOwnership.from_fused_indices(5, [0, 3], device="cpu")
    key = torch.arange(5).reshape(5, 1, 1)
    value = key + 100
    slots = torch.tensor([10, 11, 12, 13, 14])

    backend_key, backend_value, backend_slots = select_backend_cache_inputs(ownership, key, value, slots)

    torch.testing.assert_close(backend_key, key[[1, 2, 4]])
    torch.testing.assert_close(backend_value, value[[1, 2, 4]])
    assert backend_slots.tolist() == [11, 12, 14]


def test_ownership_with_all_tokens_fused_leaves_backend_empty():
    ownership = CacheWriterOwnership.from_fused_indices(3, [0, 1, 2], device="cpu")
    assert ownership.num_backend_tokens == 0
    key = torch.arange(3).reshape(3, 1, 1)
    value = key + 1
    slots = torch.tensor([0, 1, 2])

    backend_key, backend_value, backend_slots = select_backend_cache_inputs(ownership, key, value, slots)

    assert backend_key.shape[0] == 0
    assert backend_value.shape[0] == 0
    assert backend_slots.shape[0] == 0


def test_ownership_with_empty_fused_subset_keeps_all_backend_rows():
    ownership = CacheWriterOwnership.from_fused_indices(4, [], device="cpu")
    assert ownership.fused_token_indices.tolist() == []
    assert ownership.backend_token_indices.tolist() == [0, 1, 2, 3]
    assert ownership.num_backend_tokens == 4


def test_ownership_preserves_slot_dtype():
    ownership = CacheWriterOwnership.from_fused_indices(4, [1], device="cpu")
    slots = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    _, _, backend_slots = select_backend_cache_inputs(
        ownership,
        torch.zeros(4, 1),
        torch.zeros(4, 1),
        slots,
    )
    assert backend_slots.dtype == torch.int32
    assert backend_slots.tolist() == [5, 7, 8]
