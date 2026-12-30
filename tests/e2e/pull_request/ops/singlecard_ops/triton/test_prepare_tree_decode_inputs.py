# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, expand_idx_mapping, prepare_pos_seq_lens

from tests.e2e.pull_request.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import prepare_linear_decode_inputs
from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendSpecTreeInputs


@pytest.mark.parametrize("sampled", [0, 1])
def test_decode_inputs_with_reordered_requests_and_short_logits(sampled):
    mapping = torch.tensor([2, 0], dtype=torch.int64, device="npu")
    query_starts = i32([0, 5, 9])
    logit_starts = i32([0, 5, 8])
    positions = torch.full((11,), -1, dtype=torch.int64, device="npu")
    seq_lens = i32([-1] * 4)
    inputs = i32([-1] * 11)
    drafts = torch.tensor([[10, 11, 12, 13, 14], [-1] * 5, [30, 31, 32, 33, 34]], dtype=torch.int64, device="npu")
    parents = i32([-1, *range(15)]).repeat(3, 1)
    parents[0, :5] = i32([-1, 0, 0, 0, 0])
    parents[2, :5] = i32([-1, 0, 0, 1, 2])

    computed = i32([3, 0, 9])
    prefill = i32([3, 0, 8])
    last = torch.tensor([[7], [8], [9]], dtype=torch.int64, device="npu")
    fused_positions, fused_lens, fused_inputs = positions.clone(), seq_lens.clone(), inputs.clone()
    fused = prepare_linear_decode_inputs(
        mapping,
        logit_starts,
        query_starts,
        computed,
        prefill,
        last,
        drafts,
        fused_positions,
        fused_lens,
        fused_inputs,
        8,
        sampled,
        16,
    )
    prepare_pos_seq_lens(mapping, query_starts, computed, positions, seq_lens)
    expanded, local = expand_idx_mapping(mapping, 8, logit_starts, 16)
    logits = combine_sampled_and_draft_tokens(
        inputs,
        mapping,
        last,
        query_starts,
        seq_lens,
        prefill,
        drafts,
        logit_starts,
        num_logits=8,
        num_new_sampled_tokens=sampled,
    )
    # Compare every output before the shared parent pass mutates the positions.
    reference = (expanded, local, logits, positions, seq_lens, inputs)
    torch.testing.assert_close((*fused, fused_positions, fused_lens, fused_inputs), reference)
    # Slot mapping consumes the linear positions before the tree applies.
    assert positions.cpu().tolist() == [9, 10, 11, 12, 13, 3, 4, 5, 6, -1, -1]
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_draft_tokens=6,
        idx_mapping=mapping,
        query_start_loc=query_starts,
        cu_num_logits=logit_starts,
        positions=positions,
    )
    AscendSpecTreeInputs(parents, SimpleNamespace(), track_visibility=True).apply(batch, dummy_run=False)

    # The short row's causal prefix keeps its position and its tree starts at
    # the first logit. Discarded children fall back to the linear chain.
    assert positions.cpu().tolist() == [9, 10, 10, 11, 11, 3, 4, 5, 5, -1, -1]
    assert batch.spec_tree_parents[:, :5].cpu().tolist() == [[-1, 0, 0, 1, 2], [-1, 0, 0, 2, 3]]
    visibility = torch.zeros((15, 15), dtype=torch.bool)
    visibility[0, 0] = visibility[1, 1] = True
    torch.testing.assert_close(batch.spec_tree_visibility[1].cpu(), visibility)
    assert seq_lens.cpu().tolist() == [14, 7, 0, 0]
    assert expanded.cpu().tolist() == [2] * 5 + [0] * 3
    assert local.cpu().tolist() == [0, 1, 2, 3, 4, 0, 1, 2]
    assert logits.cpu().tolist() == [0, 1, 2, 3, 4, 6, 7, 8]
    first = [9, 30, 31, 32, 33] if sampled else [30, 31, 32, 33, 34]
    second = [7, 10, 11] if sampled else [10, 11, 12]
    assert inputs.cpu().tolist() == first + [-1] + second + [-1, -1]


@pytest.mark.parametrize("groups", [1, 2])
def test_fused_w16_slot_mapping_clears_padded_capacity(groups):
    device = torch.device("npu")
    page_size, width, capacity, max_reqs = 128, 16, 2048, 8
    # Distinct nonconsecutive page IDs expose cross-page and cross-group mistakes.
    host_tables = torch.arange(groups * max_reqs * 4, dtype=torch.int32).view(groups, max_reqs, 4) * 7 + 13
    device_tables = host_tables.to(device)
    slot_tables = AscendBlockTables.__new__(AscendBlockTables)
    slot_tables.block_sizes = [page_size] * groups
    slot_tables._slot_mapping_enabled = [True] * groups
    slot_tables.num_kv_cache_groups = groups
    slot_tables.cp_size = 1
    slot_tables.block_table_ptrs = torch.tensor(
        [table.data_ptr() for table in device_tables], dtype=torch.uint64, device=device
    )
    slot_tables.block_table_strides = torch.tensor([device_tables.stride(1)] * groups, dtype=torch.int64, device=device)
    slot_tables.slot_mappings = torch.full((groups, capacity), 777, dtype=torch.int32, device=device)

    computed = torch.tensor([120, 127, 128, 247, 256, 300, 383, 255], dtype=torch.int32)
    device_computed = computed.to(device)
    prefill = i32([0] * max_reqs)
    last = torch.zeros((max_reqs, 1), dtype=torch.int64, device=device)
    drafts = torch.zeros((max_reqs, width - 1), dtype=torch.int64, device=device)
    positions = torch.empty(capacity, dtype=torch.int64, device=device)
    seq_lens = torch.empty(max_reqs, dtype=torch.int32, device=device)
    inputs = torch.empty(capacity, dtype=torch.int32, device=device)

    for request_rows in ([7, 2, 0, 6, 1, 4, 3, 5], [0]):
        live = width * len(request_rows)
        live_starts = list(range(0, live + 1, width))
        padded_starts = live_starts + [2 * width] if len(request_rows) == 1 else live_starts
        indices = torch.tensor(request_rows, dtype=torch.int64)
        prepare_linear_decode_inputs(
            indices.to(device),
            i32(live_starts),
            i32(padded_starts),
            device_computed,
            prefill,
            last,
            drafts,
            positions,
            seq_lens,
            inputs,
            live,
            1,
            width,
            slot_tables=slot_tables,
        )

        linear = computed[indices, None] + torch.arange(width, dtype=torch.int32)
        pages = host_tables[:, indices[:, None], linear // page_size]
        expected = torch.full((groups, capacity), PAD_SLOT_ID, dtype=torch.int32)
        expected[:, :live] = (pages * page_size + linear % page_size).reshape(groups, live)
        torch.testing.assert_close(slot_tables.slot_mappings.cpu(), expected)
