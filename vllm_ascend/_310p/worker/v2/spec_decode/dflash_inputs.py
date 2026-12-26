# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Triton-free DFlash input preparation using the 310P runner's host metadata."""

from dataclasses import dataclass

import numpy as np

PAD_SLOT_ID = -1


@dataclass
class DraftInputs:
    input_ids: np.ndarray
    positions: np.ndarray
    query_start_loc: np.ndarray
    seq_lens: np.ndarray
    query_positions: np.ndarray
    context_positions: np.ndarray
    context_rows: np.ndarray
    context_valid: np.ndarray
    sample_indices: np.ndarray
    sample_positions: np.ndarray
    sample_request_indices: np.ndarray

    def window_view(self, table: np.ndarray, block_size: int, window: int):
        """Drop only whole pages invisible to the first query of each request."""
        positions = self.positions.reshape(len(self.seq_lens), -1)
        skip = np.maximum(positions[:, 0] - window + 1, 0) // block_size
        offset = skip * block_size
        # Keep the captured table shape. Entries beyond the new length are unused.
        columns = np.minimum(skip[:, None] + np.arange(table.shape[1]), table.shape[1] - 1)
        return np.take_along_axis(table, columns, axis=1), self.seq_lens - offset, (positions - offset[:, None]).ravel()

    def make_slots(self, block_tables, block_size, max_model_len, blocks_per_kv_block):
        def slots(pos, row, valid):
            columns = pos // block_size
            in_table = (columns >= 0) & (columns < block_tables.shape[1])
            page_ids = block_tables[row, np.where(in_table, columns, 0)]
            # The 310P table expands logical block 0 into kernel IDs
            # 0 through blocks_per_kv_block - 1. None of these may be written.
            resident = valid & in_table & (page_ids >= blocks_per_kv_block) & (pos < max_model_len)
            return np.where(resident, page_ids.astype(np.int64) * block_size + pos % block_size, PAD_SLOT_ID)

        rows = np.arange(self.seq_lens.size)
        return (
            slots(self.query_positions, rows[:, None], True).ravel(),
            slots(self.context_positions, self.context_rows, self.context_valid),
        )


def prepare_inputs(
    positions: np.ndarray,
    target_offsets: np.ndarray,
    rejected: np.ndarray,
    request_indices: np.ndarray,
    bonus_ids: np.ndarray,
    max_model_len: int,
    mask_token_id: int,
    num_speculative_tokens: int,
) -> DraftInputs:
    """Prepare unpadded, text-only local-TP metadata from CPU mirrors.

    Each bonus ID is the last sampled token or the next chunked-prefill token.
    """
    batch_size = request_indices.size
    query_width = 1 + num_speculative_tokens
    context_counts = np.diff(target_offsets)
    if target_offsets[0] != 0 or np.any(context_counts <= 0):
        raise ValueError("Target offsets must describe a packed batch of nonempty spans.")
    valid_counts = context_counts - rejected
    if np.any(valid_counts < 0) or np.any(rejected < 0):
        raise ValueError("Rejected counts must be within each scheduled span.")

    # A fully rejected span restarts at its first position.
    last_valid_indices = target_offsets[:-1] + np.maximum(valid_counts - 1, 0)
    first_query = positions[last_valid_indices] + (valid_counts > 0)
    query_pos = first_query[:, None] + np.arange(query_width)
    rows = np.arange(batch_size)

    context_rows = np.repeat(rows, context_counts)
    context_pos = positions[: target_offsets[-1]]
    context_valid = np.arange(context_pos.size) < (target_offsets[:-1] + valid_counts)[context_rows]
    input_ids = np.full(query_pos.shape, mask_token_id, dtype=np.int32)
    input_ids[:, 0] = bonus_ids
    query_offsets = np.arange(batch_size + 1, dtype=np.int32) * query_width
    sample_indices = (query_offsets[:-1, None] + np.arange(1, query_width)).ravel()
    return DraftInputs(
        input_ids.ravel(),
        np.minimum(query_pos, max_model_len - 1).ravel(),
        query_offsets,
        np.minimum(first_query + query_width, max_model_len).astype(np.int32),
        query_pos,
        np.where(context_valid, context_pos, 0),
        context_rows,
        context_valid,
        sample_indices,
        query_pos[:, 1:].ravel(),
        np.repeat(request_indices, num_speculative_tokens),
    )
