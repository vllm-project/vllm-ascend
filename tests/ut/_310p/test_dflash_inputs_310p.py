# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import numpy as np
import pytest

from vllm_ascend._310p.worker.v2.spec_decode.dflash_inputs import prepare_inputs


def test_window_view_shifts_only_fully_masked_pages():
    inputs = prepare_inputs(
        np.array([4, 5, 10]), np.arange(4), np.zeros(3, dtype=int), np.arange(3), np.ones(3), 12, 99, 2
    )
    table = np.arange(18).reshape(3, 6)
    pages, lengths, positions = inputs.window_view(table, block_size=2, window=5)
    # First queries at 5, 6, 11 discard 0, 1, 3 pages. The last row hits the model limit.
    np.testing.assert_array_equal(pages[:, :3], [[0, 1, 2], [7, 8, 9], [15, 16, 17]])
    np.testing.assert_array_equal(lengths, [8, 7, 6])
    np.testing.assert_array_equal(positions, [5, 6, 7, 4, 5, 6, 5, 5, 5])
    np.testing.assert_array_equal(inputs.positions, [5, 6, 7, 6, 7, 8, 11, 11, 11])
    np.testing.assert_array_equal(inputs.seq_lens, [8, 9, 12])
    np.testing.assert_array_equal(table, np.arange(18).reshape(3, 6))


def test_dflash_skips_all_kernel_pages_of_the_null_kv_block():
    inputs = prepare_inputs(
        positions=np.array([3, 4, 5, 8]),
        target_offsets=np.array([0, 3, 4]),
        rejected=np.array([1, 0]),
        request_indices=np.array([6, 2]),
        bonus_ids=np.array([11, 22]),
        max_model_len=11,
        mask_token_id=99,
        num_speculative_tokens=2,
    )
    table = np.array([[0, 1, 6, 7, 8, 9], [4, 5, 0, 1, 8, 9]])
    queries, context = inputs.make_slots(table, block_size=2, max_model_len=11, blocks_per_kv_block=2)

    np.testing.assert_array_equal(inputs.input_ids, [11, 99, 99, 22, 99, 99])
    np.testing.assert_array_equal(inputs.query_start_loc, [0, 3, 6])
    np.testing.assert_array_equal(inputs.seq_lens, [8, 11])
    np.testing.assert_array_equal(inputs.sample_indices, [1, 2, 4, 5])
    np.testing.assert_array_equal(inputs.sample_request_indices, [6, 6, 2, 2])
    np.testing.assert_array_equal(queries, [13, 14, 15, 17, 18, -1])
    np.testing.assert_array_equal(context, [-1, 12, -1, 16])


@pytest.mark.parametrize("rejected", [-1, 3])
def test_dflash_rejects_invalid_rejection_counts(rejected):
    with pytest.raises(ValueError, match="Rejected counts"):
        prepare_inputs(np.array([0, 1]), np.array([0, 2]), np.array([rejected]), np.array([0]), np.array([4]), 8, 99, 2)


def test_dflash_model_state_keyword_inputs_and_reordered_host_rows():
    from types import SimpleNamespace

    import torch

    from vllm_ascend._310p.worker.v2.model_state import _Ascend310PModelStateMixin
    from vllm_ascend._310p.worker.v2.spec_decode.dflash_speculator import AscendDFlashSpeculator310

    spec = object.__new__(AscendDFlashSpeculator310)
    spec._draft_dummy_run = False
    spec._prepared_inputs = None
    spec._host_meta = {"requests": np.array([0, 1])}
    tables = [torch.tensor([[4], [6]]), torch.tensor([[8], [9]])]
    spec.block_tables = SimpleNamespace(
        input_block_tables=tables,
        input_block_tables_cpu=[t.numpy() for t in tables],
        kernel_block_sizes=[128, 128],
        blocks_per_kv_block=[1, 1],
    )
    state = SimpleNamespace(dflash_input_writer=spec._prepare_groups)
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 2, 3]),
        idx_mapping_np=np.array([1, 0]),
        positions_cpu=torch.tensor([4, 5, 1]),
    )
    buffers = SimpleNamespace(
        input_ids=torch.zeros(6),
        positions=torch.zeros(6),
        seq_lens=torch.zeros(2),
        query_start_loc=torch.zeros(3),
        is_padding=torch.ones(6, dtype=torch.bool),
    )
    shared = dict(
        input_buffers=buffers,
        context_positions=torch.zeros(3),
        sample_indices=torch.zeros(4),
        sample_pos=torch.zeros(4),
        sample_idx_mapping=torch.zeros(4),
        temperature=None,
        seeds=None,
        input_batch=batch,
        num_sampled=torch.tensor([1, 0]),
        num_rejected=torch.tensor([1, 0]),
        last_sampled=torch.tensor([10, 20]),
        next_prefill_tokens=torch.tensor([30, 40]),
        input_temperature=None,
        input_seeds=None,
        cp_rank=0,
        cp_size=1,
        cp_interleave=1,
        parallel_drafting_token_id=99,
        num_query_per_req=3,
        num_speculative_steps=2,
        max_num_reqs=2,
        max_num_tokens=6,
        max_model_len=128,
        sample_from_anchor=False,
        num_reqs_override=2,
    )
    groups = [
        dict(
            query_slot_mapping=torch.zeros(6),
            context_slot_mapping=torch.zeros(3),
            block_table=t,
            block_size=128,
            block_stride=128,
        )
        for t in tables
    ]
    assert _Ascend310PModelStateMixin.prepare_draft_inputs(state, shared, groups)
    assert buffers.input_ids.tolist() == [20, 99, 99, 30, 99, 99]
    assert buffers.seq_lens.tolist() == [8, 5]
    assert groups[0]["context_slot_mapping"].tolist() == [516, -1, 769]
    assert groups[1]["query_slot_mapping"].tolist() == [1029, 1030, 1031, 1154, 1155, 1156]
    assert not buffers.is_padding.any()
