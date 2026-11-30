# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.mamba import aligned_indices


def _context(output, tables=None, aligned_tables=None):
    if tables is None:
        tables = [torch.zeros((output.shape[1], 64), dtype=torch.int32) for _ in range(output.shape[0])]
    return SimpleNamespace(
        is_initialized=True,
        aligned_state_indices=output,
        aligned_index_block_tables=tables if aligned_tables is None else aligned_tables,
        block_table_stride_req=64,
        block_size=16,
    )


@pytest.mark.parametrize("num_reqs,separate_tables", [(0, False), (17, False), (17, True)])
def test_gather_uses_existing_output(num_reqs, separate_tables):
    num_groups, max_reqs, state_slots, columns = 24, 33, 3, 64
    storage = torch.arange(num_groups * max_reqs * columns, dtype=torch.int32).view(num_groups, max_reqs, columns)
    storage[0, 0, :3] = torch.tensor([2**31 - 1, -(2**31), 2**24 + 1], dtype=torch.int32)
    storage[0, 1, :3] = torch.tensor([-1, 0x7F800001, -0x7FFFFF], dtype=torch.int32)
    tables = list(storage.unbind())
    aligned_tables = [table + 1_000_000 for table in tables] if separate_tables else None
    active_tables = tables if aligned_tables is None else aligned_tables
    lengths = torch.tensor([0, 1, 16, 17, 129] + [33] * (max_reqs - 5), dtype=torch.int32)
    seq_lens = torch.stack((lengths, lengths), dim=1)[:, 0]
    output = torch.full((num_groups, max_reqs, state_slots), -99, dtype=torch.int32)
    ctx = _context(output, tables, aligned_tables)

    actual = aligned_indices.compute_aligned_state_indices(ctx, seq_lens, num_reqs)

    assert actual.shape == (num_groups, num_reqs, state_slots)
    assert actual.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
    assert seq_lens.stride(0) == 2
    if num_reqs:
        first_slot = torch.clamp((lengths[:num_reqs].long() - 1) // 16, min=0)
        indices = first_slot[:, None] + torch.arange(state_slots, dtype=torch.int64)[None, :]
        expected = torch.stack([table[:num_reqs].gather(1, indices) for table in active_tables])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.all(output[:, num_reqs:] == -99)


def test_npu_gather_rejects_non_contiguous_output():
    output = torch.empty((24, 64, 8), dtype=torch.int32)[:, :, ::2]
    with pytest.raises(AssertionError):
        aligned_indices.compute_aligned_state_indices(_context(output), torch.ones(64, dtype=torch.int32), 1)
