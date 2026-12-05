# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.flashmla_kv.decode_metadata import (
    allocate_swa_rows,
    build_swa_rows,
    map_long_rows,
)


@pytest.mark.parametrize("page_size", [64, 128])
def test_flashmla_decode_rows_match_physical_pages_and_pad(page_size):
    def npu(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="npu")

    metadata = SimpleNamespace(
        block_table=npu([[2, 3], [4, 5], [0, 0]]),
        query_start_loc=npu([0, 2, 3, 4]),
        flat_slot_mapping=npu([135, 136, 260, -1, -1], torch.int64),
        seq_lens=npu([256, 256, 0]),
        storage_block_size=page_size,
        num_reqs=3,
    )
    logical = npu(
        [[0, page_size + 1, -1], [page_size - 1, 2 * page_size - 1, 0], [4, page_size, 0], [0, 0, 0], [0, 0, 0]]
    )
    lengths = npu([3, 2, 2, 3, 3])
    positions = npu([7, 8, 4, 1000, 2000], torch.int64)
    rows = allocate_swa_rows(positions, logical.shape[1], positions.numel())
    write_slots = positions.new_empty(positions.numel(), dtype=torch.int32)
    build_swa_rows(metadata, logical, lengths, positions, 1024, rows, write_slots=write_slots)

    expected = npu(
        [
            [2 * page_size, 3 * page_size + 1, -1],
            [3 * page_size - 1, 4 * page_size - 1, -1],
            [4 * page_size + 4, 5 * page_size, -1],
            [-1, -1, -1],
            [-1, -1, -1],
        ]
    )
    torch.testing.assert_close(rows[0][:, :3], expected)
    torch.testing.assert_close(rows[0][:, 3:], torch.full_like(rows[0][:, 3:], -1))
    torch.testing.assert_close(rows[1], npu([7, 8, 4, 0, 0]))
    torch.testing.assert_close(rows[2], npu([False, False, False, True, True], torch.bool))
    torch.testing.assert_close(rows[3], npu([1024, 1024, 1024, 0, 0]))
    torch.testing.assert_close(write_slots, npu([135, 136, 260, -1, -1]))

    long_slots = map_long_rows(logical, lengths, metadata, page_size, positions.numel())
    torch.testing.assert_close(long_slots, rows[0])
