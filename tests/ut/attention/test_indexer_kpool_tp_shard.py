# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP query-row sharding of the GLM KPool indexer (see AscendIndexerKPoolRowShard):
each rank scores a contiguous slice of the batch against the full visible key
history, and the group exchanges the packed int32 top-k rows in place."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention.indexer_kpool import (
    _ROW_SHARD_EXCHANGE_WORKSPACE,
    MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK,
    AscendIndexerKPoolMetadataBuilder,
    AscendIndexerKPoolRowShard,
    _ensure_row_shard_exchange_workspace,
    _exchange_row_shard_topk,
    _row_shard_exchange_chunk_rows,
    _row_shard_exchange_reservation_supported,
    balanced_indexer_row_shard,
)

POOL_SIZE = 4
MODULE = "vllm_ascend.attention.indexer_kpool"


def _common_metadata(query_lens: list[int], seq_lens: list[int]) -> SimpleNamespace:
    """Minimal CommonAttentionMetadata for host-side shard planning."""
    boundaries = [0]
    for query_len in query_lens:
        boundaries.append(boundaries[-1] + query_len)
    num_reqs = len(query_lens)
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=boundaries[-1],
        query_start_loc_cpu=torch.tensor(boundaries, dtype=torch.int64),
        # None mirrors async spec-decode mode: planning must fall back to
        # seq_lens_cpu (and, if that is None too, to a seq_lens host copy).
        _seq_lens_cpu=None,
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        positions=torch.arange(boundaries[-1], dtype=torch.int64),
        block_table_tensor=torch.arange(num_reqs * 8, dtype=torch.int64).reshape(num_reqs, 8),
    )


def _builder(tp_size: int = 4, **overrides) -> AscendIndexerKPoolMetadataBuilder:
    """Builder with only the fields shard planning touches."""
    builder = AscendIndexerKPoolMetadataBuilder.__new__(AscendIndexerKPoolMetadataBuilder)
    builder.tp_size = tp_size
    builder.pcp_size = overrides.pop("pcp_size", 1)
    builder.compress_ratio = POOL_SIZE
    builder.device = torch.device("cpu")
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=overrides.pop("decode_context_parallel_size", 1),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=overrides.pop("cudagraph_mode", CUDAGraphMode.FULL_DECODE_ONLY),
        ),
    )
    assert not overrides, f"unknown overrides: {overrides}"
    return builder


def test_balanced_row_shard_partitions_and_declines():
    """The split covers every row once with >= 1 row per rank and declines
    below the activation floor (or on a single rank). Shapes carry deep
    visible history so the cumulative-cost floor is also cleared."""
    for tp_size in (2, 4, 8):
        rows = MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * tp_size
        shapes = [
            ([4 * rows], [32 * rows]),  # deep single request over long history
            # ragged requests at different context depths
            ([2 * rows, 7, 4 * rows, rows // 3 + 5], [16 * rows, 9007, 32 * rows + 500, 8 * rows + 60005]),
        ]
        for query_lens, seq_lens in shapes:
            sizes = balanced_indexer_row_shard(
                torch.tensor(seq_lens, dtype=torch.int32),
                torch.tensor(query_lens, dtype=torch.int32),
                POOL_SIZE,
                tp_size,
                MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK,
            )
            assert sizes is not None and len(sizes) == tp_size
            assert sum(sizes) == sum(query_lens)
            assert min(sizes) >= 1
            # Contiguous cost balance: each slice stays within one row's
            # scoring cost of its fair share (per-row reference cost).
            q = torch.tensor(query_lens, dtype=torch.int64)
            s = torch.tensor(seq_lens, dtype=torch.int64)
            first_key = torch.repeat_interleave(s - q + 1, q)
            row_idx = torch.arange(int(q.sum()), dtype=torch.int64)
            row_in_req = row_idx - torch.repeat_interleave(torch.cumsum(q, 0) - q, q)
            row_costs = (first_key + row_in_req) // POOL_SIZE
            costs = []
            offset = 0
            for size in sizes:
                costs.append(int(row_costs[offset : offset + size].sum()))
                offset += size
            fair = sum(costs) / tp_size
            worst_row_cost = int(row_costs.max())
            assert max(costs) <= fair + worst_row_cost
    lens = torch.tensor([MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK - 1], dtype=torch.int32)
    assert balanced_indexer_row_shard(lens, lens, POOL_SIZE, 4, MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK) is None
    assert balanced_indexer_row_shard(lens, lens, POOL_SIZE, 1, MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK) is None


def test_row_shard_gate_rejects_unsupported_configurations():
    """The gate is the whole safety envelope; nothing else guards the exchange."""
    rows = MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * 4
    assert _builder()._indexer_row_sharding_supported(rows, graph_capture=False)

    assert not _builder(tp_size=1)._indexer_row_sharding_supported(rows, graph_capture=False)
    assert not _builder(pcp_size=2)._indexer_row_sharding_supported(rows, graph_capture=False)
    assert not _builder(decode_context_parallel_size=2)._indexer_row_sharding_supported(rows, graph_capture=False)
    assert not _builder()._indexer_row_sharding_supported(rows, graph_capture=True)
    assert not _builder(cudagraph_mode=CUDAGraphMode.FULL)._indexer_row_sharding_supported(rows, graph_capture=False)
    assert not _builder()._indexer_row_sharding_supported(rows - 1, graph_capture=False)


@pytest.mark.parametrize(
    "adaptive,prefilling,expect_shard",
    [
        (True, [True, True, False], True),  # Ignore the padded third request.
        (True, [True, False], False),
        (True, [False, False], False),
        (True, None, False),
        (False, [True, False], True),
    ],
)
def test_adaptive_row_sharding_requires_pure_prefill(adaptive, prefilling, expect_shard):
    builder = _builder()
    builder.vllm_config.speculative_config = SimpleNamespace(enable_adaptive_verification=adaptive)
    # Keep the same above-threshold workload so only the phase mask changes.
    common = _common_metadata([8192, 2], [32768, 4096])
    common.is_prefilling = None if prefilling is None else torch.tensor(prefilling)
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=0):
        shard = builder._build_indexer_row_shard(common, graph_capture=False)
    assert (shard is not None) == expect_shard


def test_row_shard_slices_tile_rows_and_rebase_requests():
    """Across ranks the slices tile every row exactly once, the rebased
    request metadata satisfies CANN's T1 constraint, and a request cut by a
    boundary keeps the visible length of its last covered row."""
    query_lens = [5000, 1, 6000, 13000]
    seq_lens = [5000, 4097, 41000, 13002]
    tp_size = 4
    common = _common_metadata(query_lens, seq_lens)
    builder = _builder(tp_size=tp_size)
    covered = []
    for rank in range(tp_size):
        with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=rank):
            shard = builder._build_indexer_row_shard(common, graph_capture=False)
        assert shard is not None
        assert shard.sizes[rank] == shard.stop - shard.start
        covered.append((shard.start, shard.stop))
        # CANN's TND layout requires the query prefix sum's last element
        # to equal the local row count.
        assert int(shard.cum_query_lens[-1]) == shard.stop - shard.start
        assert shard.positions.shape[0] == shard.stop - shard.start
        # Positions keep global values for per-row index packing.
        assert torch.equal(shard.positions, common.positions[shard.start : shard.stop])
        # The block table keeps only the slice's active requests.
        local_rows = int(shard.cum_query_lens[-1])
        for position in (shard.positions[0], shard.positions[-1]):
            request = int(torch.searchsorted(common.query_start_loc_cpu[1:], position + 1))
            assert common.block_table_tensor[request] in shard.block_table
        assert local_rows == sum(int(b) - int(a) for a, b in zip([0, *shard.cum_query_lens[:-1]], shard.cum_query_lens))
    covered.sort()
    assert [start for start, _ in covered] == [0, *[stop for _, stop in covered][:-1]]
    assert covered[-1][1] == common.num_actual_tokens


def test_row_shard_rebases_a_request_cut_midway():
    """A single deep request split across two ranks reports, per rank, the
    visible length of the rank's last covered row -- never a truncated
    history."""
    rows = 2 * MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK
    total_len = rows * 25  # deep history: clears the cumulative-cost floor
    common = _common_metadata([rows], [total_len])
    builder = _builder(tp_size=2)
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=0):
        head = builder._build_indexer_row_shard(common, graph_capture=False)
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=1):
        tail = builder._build_indexer_row_shard(common, graph_capture=False)
    assert head is not None and tail is not None
    # Contiguous tiling; the boundary follows the cost ramp, not row parity.
    assert head.start == 0 and tail.stop == rows and head.stop == tail.start
    head_rows = head.stop - head.start
    tail_rows = tail.stop - tail.start
    # Rank 0's single sliced request ends at its last covered row.
    head_visible = total_len - rows + head_rows
    assert torch.equal(head.cum_query_lens, torch.tensor([head_rows], dtype=torch.int64))
    assert torch.equal(head.seq_lens, torch.tensor([head_visible // POOL_SIZE], dtype=torch.int64))
    assert torch.equal(head.pool_tail, torch.tensor([head_visible % POOL_SIZE], dtype=torch.int64))
    # Rank 1's last row sees the full history.
    assert torch.equal(tail.cum_query_lens, torch.tensor([tail_rows], dtype=torch.int64))
    assert torch.equal(tail.seq_lens, torch.tensor([total_len // POOL_SIZE], dtype=torch.int64))
    assert torch.equal(tail.pool_tail, torch.tensor([total_len % POOL_SIZE], dtype=torch.int64))


def test_row_shard_uploads_npu_metadata_in_one_non_blocking_copy():
    common = _common_metadata([5000, 1, 6000, 13000], [5000, 4097, 41000, 13002])
    builder = _builder()
    fake_npu = SimpleNamespace(type="npu")
    transfers: list[tuple[str, object]] = []
    real_to = torch.Tensor.to

    class NpuBlockTable:
        device = fake_npu

        def __init__(self, tensor):
            self.tensor = tensor

        def __getitem__(self, index):
            return NpuBlockTable(self.tensor[index])

        def is_contiguous(self):
            return self.tensor.is_contiguous()

        def index_select(self, dim, indices):
            raise AssertionError("contiguous active requests should slice block_table without index_select")

    def pin_metadata(tensor):
        transfers.append(("pin", tuple(tensor.shape)))
        return tensor

    def transfer_metadata(tensor, *args, **kwargs):
        if args and args[0] is fake_npu:
            transfers.append(("upload", kwargs))
            return tensor.clone()
        return real_to(tensor, *args, **kwargs)

    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=1):
        expected = builder._build_indexer_row_shard(common, graph_capture=False)
        builder.device = fake_npu
        common.block_table_tensor = NpuBlockTable(common.block_table_tensor)
        with (
            patch.object(torch.Tensor, "pin_memory", pin_metadata),
            patch.object(torch.Tensor, "to", transfer_metadata),
        ):
            actual = builder._build_indexer_row_shard(common, graph_capture=False)

    assert expected is not None and actual is not None
    assert transfers == [("pin", (3, expected.cum_query_lens.numel())), ("upload", {"non_blocking": True})]
    for field in ("cum_query_lens", "seq_lens", "pool_tail"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
    torch.testing.assert_close(actual.block_table.tensor, expected.block_table)


def test_exchange_pads_slices_and_restores_global_row_order():
    """The padded all-gather reassembles per-rank slices in place; trailing
    padding rows of the output buffer are never touched."""
    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()
    sizes = (5, 2, 4)
    total = sum(sizes)
    width = 6
    expected = torch.arange(total * width, dtype=torch.int32).reshape(total, width)
    max_rows = max(sizes)

    def fake_all_gather_into_tensor(out, local, group=None):
        # The collective's result: every rank's padded slice in rank order.
        for rank, size in enumerate(sizes):
            start = sum(sizes[:rank])
            out[rank * max_rows : rank * max_rows + size] = expected[start : start + size]

    with (
        patch(f"{MODULE}.get_tp_group") as group,
        patch("torch.distributed.all_gather_into_tensor", fake_all_gather_into_tensor),
    ):
        group.return_value.device_group = object()
        group.return_value.world_size = len(sizes)
        for rank, shard in enumerate(_make_shards(sizes)):
            buffer = torch.full((total + 3, width), -7, dtype=torch.int32)
            # Packing has already written this rank's slice.
            start = sum(sizes[:rank])
            buffer[start : start + sizes[rank]] = expected[start : start + sizes[rank]]
            _exchange_row_shard_topk(buffer, shard, width)
            assert torch.equal(buffer[:total], expected)
            assert torch.all(buffer[total:] == -7), "padding rows must stay outside the exchange"


def _make_shards(sizes):
    shards = []
    for rank in range(len(sizes)):
        start = sum(sizes[:rank])
        stop = start + sizes[rank]
        dummy = torch.empty(0)
        shards.append(
            AscendIndexerKPoolRowShard(
                start=start,
                stop=stop,
                sizes=sizes,
                positions=dummy,
                cum_query_lens=dummy,
                seq_lens=dummy,
                pool_tail=dummy,
                block_table=dummy,
            )
        )
    return shards


def test_exchange_allocates_and_shares_workspace_across_layers():
    """The exchange runs on one process-wide workspace: the first call
    allocates it (sized to the output buffer's capacity), every later layer
    reuses the same tensors, and rows beyond the step's extents are never
    touched."""
    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()
    sizes = (5, 2, 4)
    total = sum(sizes)
    width = 6
    expected = torch.arange(total * width, dtype=torch.int32).reshape(total, width)
    max_rows = max(sizes)
    capacity = total + 3
    seen_ptrs = []

    def fake_all_gather_into_tensor(out, local, group=None):
        seen_ptrs.append((local.data_ptr(), out.data_ptr()))
        # The collective only ever sees this step's extent of the workspace.
        assert out.shape == (len(sizes) * max_rows, width)
        assert local.shape == (max_rows, width)
        for rank, size in enumerate(sizes):
            start = sum(sizes[:rank])
            out[rank * max_rows : rank * max_rows + size] = expected[start : start + size]

    buffers = []
    with (
        patch(f"{MODULE}.get_tp_group") as group,
        patch("torch.distributed.all_gather_into_tensor", fake_all_gather_into_tensor),
    ):
        group.return_value.device_group = object()
        group.return_value.world_size = len(sizes)
        for rank, shard in enumerate(_make_shards(sizes)):
            # Each layer owns its output buffer row storage but shares the
            # device workspace.
            buffer = torch.full((capacity, width), -7, dtype=torch.int32)
            buffers.append(buffer)
            start = sum(sizes[:rank])
            buffer[start : start + sizes[rank]] = expected[start : start + sizes[rank]]
            _exchange_row_shard_topk(buffer, shard, width)
            assert torch.equal(buffer[:total], expected)

    # The workspace was allocated once from the first exchange, sized to
    # ceil(capacity / world_size) per rank so gather_out stays O(capacity).
    expected_chunk_rows = _row_shard_exchange_chunk_rows(capacity, len(sizes))
    scratch, gather = _ROW_SHARD_EXCHANGE_WORKSPACE[torch.empty(0).device]
    assert scratch.shape == (expected_chunk_rows, width)
    assert gather.shape == (len(sizes) * expected_chunk_rows, width)
    # Every layer's exchange staged and gathered through the same tensors.
    assert seen_ptrs and all(local == scratch.data_ptr() and out == gather.data_ptr() for local, out in seen_ptrs)
    # A later layer (or the draft model) fetching the workspace gets the
    # identical tensors -- no per-backend copy.
    again = _ensure_row_shard_exchange_workspace(buffers[0], width, len(sizes))
    assert again[0].data_ptr() == scratch.data_ptr()
    assert again[1].data_ptr() == gather.data_ptr()


def test_row_shard_workspace_reserved_only_when_gate_supports():
    """The model-build-time reservation engages exactly for deployment shapes
    where the sharded exchange can ever run."""
    from types import SimpleNamespace as NS

    def parallel(tp=8, pcp=1, dcp=1):
        return NS(tensor_parallel_size=tp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp)

    assert _row_shard_exchange_reservation_supported(parallel(), CUDAGraphMode.FULL_DECODE_ONLY)
    for cfg in (
        parallel(tp=1),
        parallel(pcp=2),
        parallel(dcp=2),
    ):
        assert not _row_shard_exchange_reservation_supported(cfg, CUDAGraphMode.FULL_DECODE_ONLY)
    assert not _row_shard_exchange_reservation_supported(parallel(), CUDAGraphMode.FULL)


def test_row_shard_falls_back_when_cpu_mirrors_absent():
    """Async spec-decode batches carry neither CPU seq_lens mirror; planning
    must fall back to a host copy of the device seq_lens."""
    rows = MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * 4
    total_len = rows * 25  # deep history: clears the cumulative-cost floor
    common = _common_metadata([rows], [total_len])
    common.seq_lens_cpu = None
    common._seq_lens_cpu = None
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=0):
        shard = _builder()._build_indexer_row_shard(common, graph_capture=False)
    assert shard is not None
    local_rows = shard.stop - shard.start
    rank0_visible = total_len - rows + local_rows
    assert torch.equal(shard.seq_lens, torch.tensor([rank0_visible // POOL_SIZE], dtype=torch.int64))


def test_row_shard_gates_on_cumulative_cost_not_row_count_alone():
    """Equal row counts, opposite verdicts: a boundary-sized fresh prompt
    (shallow rows, ~8Mi pooled-key pairs) cannot amortize the padded TP
    gather and stays replicated -- measured as a tail-TTFT regression at
    TP8 on 910C under saturation -- while the same rows over deep history
    carry multiples of that work and engage."""
    for tp_size in (4, 8):
        rows = MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * tp_size
        shallow = balanced_indexer_row_shard(
            torch.tensor([rows], dtype=torch.int32),
            torch.tensor([rows], dtype=torch.int32),
            POOL_SIZE,
            tp_size,
            MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK,
        )
        assert shallow is None
        deep = balanced_indexer_row_shard(
            torch.tensor([rows * 25], dtype=torch.int32),
            torch.tensor([rows], dtype=torch.int32),
            POOL_SIZE,
            tp_size,
            MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK,
        )
        assert deep is not None
        assert sum(deep) == rows and min(deep) >= 1


def test_build_indexer_row_shard_declines_below_floor():
    """Below the row floor planning is a no-op and the replicated path stays
    untouched."""
    short = _common_metadata([16], [16])
    assert _builder()._build_indexer_row_shard(short, graph_capture=False) is None


def test_topk_buffer_padding_survives_exchange_and_mtp_compact():
    """Aligned Sparse-MLA padding columns stay -1 across TP exchange and MTP
    compact_topk_indices reuse (the skip_topk path that previously fed dirty
    padding into QSFA).

    Mirrors production: logical width = topk + kpool - 1, buffer width rounded
    up to BLOCK_N=128; the exchange only touches the logical columns.
    """
    from vllm_ascend.models.glm5next.mtp import Glm5NextMultiTokenPredictor

    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()
    sizes = (5, 2, 4)
    total = sum(sizes)
    # Logical top-k width < 128-aligned buffer (e.g. 2051 vs 2176 in GLM-5.3).
    logical_width = 11
    sparse_topk_block_n = 128
    aligned_width = ((logical_width + sparse_topk_block_n - 1) // sparse_topk_block_n) * sparse_topk_block_n
    assert aligned_width > logical_width
    capacity = total + 3
    max_rows = max(sizes)
    # Mutable holder so the gather stub always sees the active batch rows.
    logical_rows: list[torch.Tensor] = []

    def fake_all_gather_into_tensor(out, local, group=None):
        expected = logical_rows[0]
        for rank, size in enumerate(sizes):
            start = sum(sizes[:rank])
            out[rank * max_rows : rank * max_rows + size] = expected[start : start + size]

    def _run_producer_exchange(buffer: torch.Tensor, expected_logical: torch.Tensor) -> None:
        logical_rows.clear()
        logical_rows.append(expected_logical)
        with (
            patch(f"{MODULE}.get_tp_group") as group,
            patch("torch.distributed.all_gather_into_tensor", fake_all_gather_into_tensor),
        ):
            group.return_value.device_group = object()
            group.return_value.world_size = len(sizes)
            for rank, shard in enumerate(_make_shards(sizes)):
                start = sum(sizes[:rank])
                # Producer only fills the logical columns of its local slice.
                buffer[start : start + sizes[rank], :logical_width] = expected_logical[start : start + sizes[rank]]
                _exchange_row_shard_topk(buffer, shard, logical_width)

    def _compact(buffer: torch.Tensor, slot_ids: torch.Tensor) -> None:
        # Call the real MTP gather: entire rows (including padding) move.
        predictor = Glm5NextMultiTokenPredictor.__new__(Glm5NextMultiTokenPredictor)
        predictor._mtp_mla_attns = [SimpleNamespace(topk_indices_buffer=buffer)]
        predictor.compact_topk_indices(slot_ids)

    # Batch 1: construct with -1 padding (the production fix), exchange, compact.
    buffer = torch.full((capacity, aligned_width), -1, dtype=torch.int32)
    expected = torch.arange(total * logical_width, dtype=torch.int32).reshape(total, logical_width)
    _run_producer_exchange(buffer, expected)
    assert torch.equal(buffer[:total, :logical_width], expected)
    assert torch.all(buffer[:, logical_width:] == -1)

    # Reordered slots mimic MTP selecting a subset of prior token rows.
    slot_ids = torch.tensor([8, 1, 5, 0], dtype=torch.int64)
    _compact(buffer, slot_ids)
    assert torch.equal(buffer[: slot_ids.numel(), :logical_width], expected[slot_ids])
    assert torch.all(buffer[:, logical_width:] == -1), "compact must not invent padding values"

    # Batch 2 on the same buffer: proves preservation under reuse, not only
    # constructor initialization (skip_topk keeps the buffer across steps).
    expected2 = (torch.arange(total * logical_width, dtype=torch.int32) + 1000).reshape(total, logical_width)
    # Leave prior compact front rows dirty in the logical columns; the next
    # producer rewrite + exchange must restore global order and keep padding.
    _run_producer_exchange(buffer, expected2)
    assert torch.equal(buffer[:total, :logical_width], expected2)
    assert torch.all(buffer[:, logical_width:] == -1)

    slot_ids2 = torch.tensor([3, 10, 2], dtype=torch.int64)
    _compact(buffer, slot_ids2)
    assert torch.equal(buffer[: slot_ids2.numel(), :logical_width], expected2[slot_ids2])
    assert torch.all(buffer[:, logical_width:] == -1), "padding must survive a second compact reuse"


def test_row_shard_block_table_slice_aliases_storage_zero_copy():
    """Contiguous active request ranges return a contiguous zero-copy view of block_table_tensor."""
    common = _common_metadata([5000, 1, 6000, 13000], [5000, 4097, 41000, 13002])
    builder = _builder(tp_size=4)
    seen_nonzero_offset = False
    for rank in range(4):
        with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=rank):
            shard = builder._build_indexer_row_shard(common, graph_capture=False)
        assert shard is not None
        assert shard.block_table.is_contiguous()
        assert shard.block_table.untyped_storage().data_ptr() == (
            common.block_table_tensor.untyped_storage().data_ptr()
        )
        expected_ptr = (
            common.block_table_tensor.data_ptr() + shard.block_table.storage_offset() * shard.block_table.element_size()
        )
        assert shard.block_table.data_ptr() == expected_ptr
        if shard.block_table.storage_offset() > 0:
            seen_nonzero_offset = True
    assert seen_nonzero_offset


def test_row_shard_noncontiguous_block_table_falls_back_to_contiguous_copy():
    """Non-contiguous block_table_tensor falls back to index_select to guarantee contiguous rows."""
    common = _common_metadata([5000, 1, 6000, 13000], [5000, 4097, 41000, 13002])
    full_cols = common.block_table_tensor.shape[1]
    padded = torch.arange(common.block_table_tensor.shape[0] * full_cols * 2, dtype=torch.int32).view(
        common.block_table_tensor.shape[0], full_cols * 2
    )
    noncontiguous_bt = padded[:, ::2]
    assert not noncontiguous_bt.is_contiguous()
    builder = _builder(tp_size=4)
    common.block_table_tensor = noncontiguous_bt.contiguous()
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=2):
        expected = builder._build_indexer_row_shard(common, graph_capture=False)
    common.block_table_tensor = noncontiguous_bt
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=2):
        shard = builder._build_indexer_row_shard(common, graph_capture=False)
    assert expected is not None and shard is not None
    assert shard.block_table.is_contiguous()
    assert shard.block_table.untyped_storage().data_ptr() != noncontiguous_bt.untyped_storage().data_ptr()
    assert torch.equal(shard.block_table, expected.block_table)


def test_row_shard_avoids_d2h_sync_on_fresh_prefill_with_upper_bound():
    """Fresh prefills with seq_lens_cpu_upper_bound == query_lens avoid device .cpu() sync and cast copies."""
    rows = MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * 4
    # Two long fresh requests whose cumulative cost clears the sharding floor.
    common = _common_metadata([rows * 4, rows * 4], [rows * 4, rows * 4])
    common.seq_lens_cpu = None
    common._seq_lens_cpu = None
    seq_lens_ub = torch.tensor([rows * 4, rows * 4], dtype=torch.int32)
    common.seq_lens_cpu_upper_bound = seq_lens_ub
    # Fail if .cpu() is called on device seq_lens.
    common.seq_lens = SimpleNamespace(cpu=lambda: (_ for _ in ()).throw(AssertionError("unexpected D2H .cpu()")))
    real_to = torch.Tensor.to
    ub_storage_ptr = seq_lens_ub.untyped_storage().data_ptr()

    def forbid_ub_to(tensor, *args, **kwargs):
        if tensor.untyped_storage().data_ptr() == ub_storage_ptr:
            raise AssertionError("seq_lens_cpu_upper_bound should be compared without allocating a .to() copy")
        return real_to(tensor, *args, **kwargs)

    with (
        patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=0),
        patch.object(torch.Tensor, "to", forbid_ub_to),
    ):
        shard = _builder(tp_size=4)._build_indexer_row_shard(common, graph_capture=False)
    assert shard is not None
    assert shard.stop > shard.start


def test_row_shard_falls_back_when_upper_bound_shorter_than_num_reqs():
    """A short seq_lens_cpu_upper_bound falls back to device seq_lens.cpu() safely."""
    rows = MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * 4
    common = _common_metadata([rows * 4, rows * 4], [rows * 4, rows * 4])
    common.seq_lens_cpu = None
    common._seq_lens_cpu = None
    common.seq_lens_cpu_upper_bound = torch.tensor([rows * 4], dtype=torch.int32)
    # Without the length guard this single matching value would broadcast.
    fetch_lengths = Mock(return_value=common.seq_lens)
    common.seq_lens = SimpleNamespace(cpu=fetch_lengths)
    with patch(f"{MODULE}.get_tensor_model_parallel_rank", return_value=0):
        shard = _builder(tp_size=4)._build_indexer_row_shard(common, graph_capture=False)
    fetch_lengths.assert_called_once_with()
    assert shard is not None
    assert shard.stop > shard.start


def test_row_shard_exchange_chunk_rows_scales_workspace_as_o_n():
    """Chunk sizing keeps total workspace at (1 + 1/tp) * capacity (a 1/tp
    factor vs the old (1 + tp) * capacity reservation), with no fixed byte cap."""
    assert _row_shard_exchange_chunk_rows(8192, 8) == 1024
    assert _row_shard_exchange_chunk_rows(16384, 8) == 2048
    assert _row_shard_exchange_chunk_rows(32768, 8) == 4096
    assert _row_shard_exchange_chunk_rows(65536, 8) == 8192
    # Non-divisible capacities round up so balanced splits still fit 1 chunk.
    assert _row_shard_exchange_chunk_rows(8193, 8) == 1025
    assert _row_shard_exchange_chunk_rows(100, 4) == 25
    assert _row_shard_exchange_chunk_rows(100, 2) == 50
    assert _row_shard_exchange_chunk_rows(100, 1) == 100
    # Verify exact -87.5% (1/8) workspace reduction at GLM-5.3-Flash TP8 / 8192.
    width, elem = 2051, 4
    chunk_rows = _row_shard_exchange_chunk_rows(8192, 8)
    new_bytes = (chunk_rows + 8 * chunk_rows) * width * elem
    old_bytes = (8192 + 8 * 8192) * width * elem
    assert new_bytes * 8 == old_bytes


def test_exchange_chunks_skewed_shards_in_place_without_aliasing():
    """Skewed splits exceeding chunk_rows exchange in multiple bounded chunks,
    preserve total gathered rows (sum(chunk_lens) == max(sizes)), never
    overwrite unread local rows or tail sentinels, and keep workspace O(N)."""
    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()
    sizes = (11, 1, 1, 1)
    total = sum(sizes)
    capacity = 16  # chunk_rows = ceil(16 / 4) = 4 -> 3 chunks: [4, 4, 3]
    width = 6
    expected = torch.arange(total * width, dtype=torch.int32).reshape(total, width)
    chunk_lens_per_rank: list[list[int]] = []

    with patch(f"{MODULE}.get_tp_group") as group:
        group.return_value.device_group = object()
        group.return_value.world_size = len(sizes)

        for rank, shard in enumerate(_make_shards(sizes)):
            seen_chunks: list[int] = []
            row_cursor = 0

            def fake_all_gather(out, local, group=None, _seen=seen_chunks, _rank=rank):
                nonlocal row_cursor
                chunk_len = local.shape[0]
                _seen.append(chunk_len)
                assert out.shape == (len(sizes) * chunk_len, width)
                # Confirm the staged local chunk was not corrupted by earlier chunks.
                my_start = sum(sizes[:_rank])
                my_valid = max(0, min(sizes[_rank] - row_cursor, chunk_len))
                if my_valid:
                    assert torch.equal(
                        local[:my_valid],
                        expected[my_start + row_cursor : my_start + row_cursor + my_valid],
                    )
                if my_valid < chunk_len:
                    assert torch.all(local[my_valid:] == -1)
                out.fill_(-1)
                for r, sz in enumerate(sizes):
                    r_start = sum(sizes[:r])
                    valid = max(0, min(sz - row_cursor, chunk_len))
                    if valid:
                        out[r * chunk_len : r * chunk_len + valid] = expected[
                            r_start + row_cursor : r_start + row_cursor + valid
                        ]
                row_cursor += chunk_len

            buffer = torch.full((capacity, width), -7, dtype=torch.int32)
            start = sum(sizes[:rank])
            buffer[start : start + sizes[rank]] = expected[start : start + sizes[rank]]
            with patch("torch.distributed.all_gather_into_tensor", fake_all_gather):
                _exchange_row_shard_topk(buffer, shard, width)
            assert torch.equal(buffer[:total], expected)
            assert torch.all(buffer[total:] == -7)
            chunk_lens_per_rank.append(seen_chunks)

    assert all(chunks == [4, 4, 3] for chunks in chunk_lens_per_rank)
    scratch, gather = _ROW_SHARD_EXCHANGE_WORKSPACE[torch.empty(0).device]
    assert scratch.shape == (4, width)
    assert gather.shape == (16, width)
    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()


def test_exchange_handles_zero_sized_shard_without_skipping_peer():
    """A zero-row rank shares offset 0 with the next non-empty rank; self-copy
    skipping must not drop that peer's rows."""
    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()
    sizes = (0, 6, 2)
    total = sum(sizes)
    capacity = 9  # chunk_rows = ceil(9 / 3) = 3 -> 2 chunks: [3, 3]
    width = 4
    expected = torch.arange(total * width, dtype=torch.int32).reshape(total, width)

    with patch(f"{MODULE}.get_tp_group") as group:
        group.return_value.device_group = object()
        group.return_value.world_size = len(sizes)

        for rank, shard in enumerate(_make_shards(sizes)):
            row_cursor = 0

            def fake_all_gather(out, local, group=None):
                nonlocal row_cursor
                chunk_len = local.shape[0]
                out.fill_(-1)
                for r, sz in enumerate(sizes):
                    r_start = sum(sizes[:r])
                    valid = max(0, min(sz - row_cursor, chunk_len))
                    if valid:
                        out[r * chunk_len : r * chunk_len + valid] = expected[
                            r_start + row_cursor : r_start + row_cursor + valid
                        ]
                row_cursor += chunk_len

            buffer = torch.full((capacity, width), -7, dtype=torch.int32)
            start = sum(sizes[:rank])
            buffer[start : start + sizes[rank]] = expected[start : start + sizes[rank]]
            with patch("torch.distributed.all_gather_into_tensor", fake_all_gather):
                _exchange_row_shard_topk(buffer, shard, width)
            assert torch.equal(buffer[:total], expected)
            assert torch.all(buffer[total:] == -7)
    _ROW_SHARD_EXCHANGE_WORKSPACE.clear()
