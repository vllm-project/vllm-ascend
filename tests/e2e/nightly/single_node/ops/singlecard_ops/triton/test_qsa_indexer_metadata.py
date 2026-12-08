# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import torch
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch

from vllm_ascend.attention.utils import StepMetadataFinalizers
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAStateMetadataBuilder, QSAIndexerBackend
from vllm_ascend.ops.triton.qwen4_exp import qsa_indexer_metadata as op


def make_builder(ring, ratio, capacity):
    builder_cls = QSAIndexerBackend.get_builder_cls()
    assert builder_cls is AscendQSAStateMetadataBuilder
    builder = builder_cls.__new__(builder_cls)
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = bool(ring)
    builder.kv_cache_spec = SimpleNamespace(block_size=ring)
    builder.compress_ratio = ratio
    builder.storage_block_size = 32
    builder.token_to_req_buffer = torch.full((capacity,), -99, dtype=torch.int32, device="npu")
    builder.logical_positions_buffer = torch.full((capacity,), -99, dtype=torch.int64, device="npu")
    builder.slot_mapping_buffer = torch.full_like(builder.logical_positions_buffer, -99)
    builder.visible_blocks_buffer = torch.full_like(builder.token_to_req_buffer, -99)
    builder.k_work_metadata_buffer = torch.full((capacity, 2), -99, dtype=torch.int32, device="npu")
    return builder


@pytest.mark.parametrize(
    "query_lens,lengths,padding,ring,ratio",
    [
        ([1, 1, 1], [4, 7, 128], 5, 768, 4),
        ([0, 133, 0, 8, 1], [0, 135, 0, 131, 16], 3, 8, 4),
        ([4, 0, 3], [16, 0, 127], 0, 768, 1),
        ([4096], [131072], 0, 768, 4),
        ([0], [0], 8, 768, 4),
        ([0], [0], 0, 768, 4),
    ],
)
def test_paired_build_matches_torch(query_lens, lengths, padding, ring, ratio):
    starts = torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    live = int(starts[-1])
    rows = live + padding
    # Device offsets contain an extra graph-padding request. CPU tail is live.
    device_starts = torch.cat((starts, starts.new_tensor([rows])))
    seq = torch.tensor([*lengths, padding], dtype=torch.int32)
    req = torch.bucketize(torch.arange(live), starts[1:], right=True).to(torch.int32)
    req = torch.cat((req, torch.zeros(padding, dtype=torch.int32)))
    common_slots = torch.arange(rows, dtype=torch.int64)
    common_slots[::7] = -1
    tables = torch.arange(seq.numel() * 8, dtype=torch.int32).view(-1, 8)
    tables[1, 2] = -1
    finalizers = StepMetadataFinalizers()
    tensors = SimpleNamespace(
        num_actual_tokens=rows,
        num_reqs=seq.numel(),
        max_query_len=max(query_lens),
        max_seq_len=max(lengths),
        query_start_loc=device_starts.to("npu"),
        query_start_loc_cpu=starts,
        seq_lens=seq.to("npu"),
        slot_mapping=common_slots.to("npu"),
        step_finalizers=finalizers,
        _token_to_req_indices_cache=None,
    )
    results = []
    # Enqueue compressed first. Both builders use their own strided kernel table.
    for ring_size, compress_ratio, column in [(0, ratio, 0), (ring, 1, 1)]:
        table = tables.clone()
        table[0, column] = 0
        if ring_size:
            table[-2, column] = 1 << 25  # slot multiplication must be int64
        tensors.block_table_tensor = table.to("npu")[:, column::2]
        builder = make_builder(ring_size, compress_ratio, rows + 3)
        actual = builder.build(0, tensors)
        reference = SimpleNamespace(
            num_actual_tokens=rows,
            query_start_loc_cpu=starts,
            query_start_loc=device_starts,
            seq_lens=seq,
            slot_mapping=common_slots,
            block_table_tensor=table[:, column::2],
            token_to_req_indices=lambda _: req,
        )
        expected = _build_qsa_metadata_torch(
            reference,
            torch.empty_like(req),
            torch.empty_like(common_slots),
            torch.empty_like(req),
            torch.empty_like(common_slots),
            storage_block_size=32,
            compress_ratio=compress_ratio,
            circular_buffer_size=ring_size,
        )
        results.append((builder, actual, expected))
    with patch.object(op, "build_qsa_indexer_metadata", wraps=op.build_qsa_indexer_metadata) as launch:
        finalizers.finalize()
        assert launch.call_count == int(rows > 0)
    for builder, actual, expected in results:
        for got, want in zip(
            (actual.token_to_req, actual.logical_positions, actual.slot_mapping),
            (expected[0], expected[1], expected[3]),
        ):
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
        assert actual.visible_blocks.numel() == actual.k_work_metadata.numel() == 0
        for unused in (builder.visible_blocks_buffer, builder.k_work_metadata_buffer):
            assert (unused.cpu() == -99).all()
        for buffer in (builder.token_to_req_buffer, builder.logical_positions_buffer, builder.slot_mapping_buffer):
            assert (buffer[rows:].cpu() == -99).all()


def test_separate_local_and_global_layouts():
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    lengths = torch.tensor([16, 20], dtype=torch.int32)
    local = SimpleNamespace(query_start_loc=offsets, seq_lens=lengths[:1], num_actual_tokens=4)
    global_view = SimpleNamespace(query_start_loc=offsets, seq_lens=lengths[1:], num_actual_tokens=4)
    raw = SimpleNamespace(ring_size=768)
    compressed = SimpleNamespace(ring_size=0)
    batch = op.QSAIndexerMetadataBatch()
    batch.add(local, 4, raw)
    batch.add(global_view, 4, compressed)
    with patch.object(op, "build_qsa_indexer_metadata") as launch:
        batch.finalize()
        batch.finalize()
    assert launch.call_args_list == [call(local, 4, raw, None), call(global_view, 4, None, compressed)]
