# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import torch
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.utils import StepMetadataFinalizers
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAStateMetadataBuilder, QSAIndexerBackend
from vllm_ascend.ops.triton.qwen4_exp import qsa_indexer_metadata as op
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata


def make_builder(ring, ratio, capacity):
    builder_cls = QSAIndexerBackend.get_builder_cls()
    assert builder_cls is AscendQSAStateMetadataBuilder
    assert not builder_cls.supports_draft_decode_metadata_update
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
    "query_lens,lengths,padding,ring,ratio,columns,owners",
    [
        ([1, 1, 1], [4, 7, 128], 5, 768, 4, 4, "paired"),
        ([0, 133, 0, 8, 1], [0, 135, 0, 131, 16], 3, 8, 4, 4, "paired"),
        ([4, 0, 3], [16, 0, 127], 0, 768, 1, 4, "paired"),
        pytest.param([4096], [131072], 0, 768, 4, 4, "paired", id="128k-out-of-range"),
        pytest.param([4096], [131072], 0, 768, 4, 1024, "paired", id="128k-valid"),
        ([0], [0], 8, 768, 4, 4, "paired"),
        ([0], [0], 0, 768, 4, 4, "paired"),
        pytest.param([1, 1], [128, 132], 2, 768, 4, 4, "raw", id="raw-only"),
        pytest.param([1, 1], [128, 260], 2, 768, 4, 4, "compressed", id="compressed-only"),
    ],
)
def test_fused_build_matches_torch(query_lens, lengths, padding, ring, ratio, columns, owners):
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
    tables = torch.arange(seq.numel() * columns * 2, dtype=torch.int32).view(-1, columns * 2)
    tables[1, 2] = -1
    finalizers = StepMetadataFinalizers()
    tensors = SimpleNamespace(
        num_actual_tokens=rows,
        num_mapped_tokens=live,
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
    for owner, ring_size, compress_ratio, column in (("compressed", 0, ratio, 0), ("raw", ring, 1, 1)):
        if owners not in ("paired", owner):
            continue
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
        if owner == "compressed" and columns == 1024:
            expected_slots = expected[3]
            # The valid writes come from logical compressed blocks 992–1023.
            assert (expected_slots >= table[0, 2 * 992].item() * 32).any()
        if owners != "paired":
            assert (expected[3] >= 0).any()
        results.append((builder, actual, expected))
    with patch.object(op, "build_qsa_indexer_metadata", wraps=op.build_qsa_indexer_metadata) as launch:
        finalizers.finalize()
        assert launch.call_count == int(rows > 0)
        if rows:
            assert (launch.call_args.args[2] is not None) == (owners != "compressed")
            assert (launch.call_args.args[3] is not None) == (owners != "raw")
    for builder, actual, expected in results:
        for got, want in zip(
            (actual.token_to_req, actual.logical_positions, actual.slot_mapping),
            (expected[0], expected[1], expected[3]),
        ):
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
        assert actual.visible_blocks.numel() == actual.k_work_metadata.numel() == 0
        if hasattr(actual, "common_slot_mapping"):
            assert actual.common_slot_mapping is tensors.slot_mapping
        for unused in (builder.visible_blocks_buffer, builder.k_work_metadata_buffer):
            assert (unused.cpu() == -99).all()
        for buffer in (builder.token_to_req_buffer, builder.logical_positions_buffer, builder.slot_mapping_buffer):
            assert (buffer[rows:].cpu() == -99).all()


@torch.inference_mode()
def test_paired_metadata_npugraph_replays_updated_inputs():
    rows, ring_size, ratio = 8, 768, 4
    offsets = torch.tensor([0, 2, 4, 8], dtype=torch.int32)
    lengths = torch.tensor([128, 132, 136], dtype=torch.int32)
    slots = torch.arange(rows, dtype=torch.int64)
    tables = (
        torch.tensor([[1], [2], [3]], dtype=torch.int32),
        torch.tensor([[4, 5], [6, 7], [8, 9]], dtype=torch.int32),
    )
    device_offsets = offsets.to("npu")
    device_lengths = lengths.to("npu")
    device_slots = slots.to("npu")
    device_tables = tuple(table.to("npu") for table in tables)
    builders = (make_builder(ring_size, 1, rows), make_builder(0, ratio, rows))

    def build_pair():
        finalizers = StepMetadataFinalizers()
        metadata = tuple(
            builder.build_for_cudagraph_capture(
                SimpleNamespace(
                    query_start_loc=device_offsets,
                    query_start_loc_cpu=offsets,
                    seq_lens=device_lengths,
                    num_actual_tokens=rows,
                    num_reqs=lengths.numel(),
                    max_query_len=4,
                    max_seq_len=136,
                    block_table_tensor=table,
                    slot_mapping=device_slots,
                    step_finalizers=finalizers,
                    _token_to_req_indices_cache=None,
                )
            )
            for builder, table in zip(builders, device_tables)
        )
        finalizers.finalize()
        return tuple(owner.slot_mapping for owner in metadata)

    def torch_reference():
        requests = torch.searchsorted(offsets[1:], torch.arange(rows, dtype=torch.int32), right=True).int()
        return tuple(
            _build_qsa_metadata_torch(
                SimpleNamespace(
                    num_actual_tokens=rows,
                    query_start_loc=offsets,
                    query_start_loc_cpu=offsets,
                    seq_lens=lengths,
                    block_table_tensor=table,
                    slot_mapping=slots,
                    token_to_req_indices=lambda _: requests,
                ),
                torch.empty_like(requests),
                torch.empty_like(slots),
                torch.empty_like(requests),
                torch.empty_like(slots),
                storage_block_size=builder.storage_block_size,
                compress_ratio=builder.compress_ratio,
                circular_buffer_size=builder.kv_cache_spec.block_size,
            )[3]
            for builder, table in zip(builders, tables)
        )

    build_pair()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured_slots = build_pair()
    for output, builder in zip(captured_slots, builders):
        assert output.data_ptr() == builder.slot_mapping_buffer.data_ptr()

    def check_replay(expected):
        graph.replay()
        for output, reference in zip(captured_slots, expected):
            torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)

    initial = torch_reference()
    check_replay(initial)

    # Move tokens between requests without changing the captured row count.
    offsets[1:3] += 2
    device_offsets.copy_(offsets)
    moved = torch_reference()
    assert all(not torch.equal(after, before) for after, before in zip(moved, initial))
    check_replay(moved)

    # Remap both owners on the same graph. Keep each captured input address.
    for table, device_table, shift in zip(tables, device_tables, (10, 20)):
        table.add_(shift)
        device_table.copy_(table)
    remapped = torch_reference()
    assert all(not torch.equal(after, before) for after, before in zip(remapped, moved))
    check_replay(remapped)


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


@pytest.mark.parametrize("capture", [False, True])
def test_finalize_shared_work_before_step_preparation(capture):
    completed = []

    class Batch:
        def __init__(self):
            self.outputs = []

        def finalize(self):
            completed.append(len(self.outputs))
            for output in self.outputs:
                output.fill_(len(self.outputs))

    class Producer:
        def build(self, _, common):
            return self.build_for_cudagraph_capture(common)

        def build_for_cudagraph_capture(self, common):
            assert common.num_mapped_tokens == 1
            batch = common.step_finalizers.get_or_create(Batch)
            output = torch.zeros(1)
            batch.outputs.append(output)
            return output

    class Consumer(Producer):
        def prepare_step_metadata(self, metadata, *_):
            # Both independent cache groups have contributed and the shared
            # batch has populated both outputs before the first consumer runs.
            assert [metadata[name].item() for name in ("first", "second")] == [2, 2]

    groups = [
        [AttentionGroup(AttentionBackend, [name], None, i, metadata_builders=[builder])]
        for i, (name, builder) in enumerate((("first", Consumer()), ("second", Producer())))
    ]
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    for _ in range(2):
        build_attn_metadata(
            attn_groups=groups,
            num_reqs=1,
            num_tokens=2,
            num_actual_tokens=1,
            query_start_loc_gpu=offsets,
            query_start_loc_cpu=offsets,
            max_query_len=1,
            seq_lens=offsets[1:],
            max_seq_len=1,
            block_tables=[offsets[None], offsets[None]],
            slot_mappings=torch.zeros(2, 2, dtype=torch.int64),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[None, None], global_kv_cache_groups=None),
            for_cudagraph_capture=capture,
        )

    assert completed == [2, 2]
