# SPDX-License-Identifier: Apache-2.0
"""QSA request planning and dispatch coverage without requiring a native NPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport

from tests.ut.attention.utils import BatchSpec, create_common_attn_metadata
from vllm_ascend.models.qwen4_exp import attention_dispatch, gbsa_union, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat


def run_stub_batch(monkeypatch, phases, query_lengths, kv_lengths):
    starts = [0]
    for length in query_lengths:
        starts.append(starts[-1] + length)
    total = starts[-1]
    q = torch.arange(total, dtype=torch.float32).reshape(total, 1, 1)
    out = torch.zeros_like(q)
    calls = []

    def gbsa(q, k, v, idx, table, requests, positions, lengths, out):
        calls.append(("gbsa", q.flatten().tolist()))
        out.fill_(7)
        return out

    def union(q, k, v, idx, table, requests, positions, lengths, out, *, request_index, prepared, scales=None):
        assert torch.all(requests == request_index)
        calls.append(("union", q.flatten().tolist()))
        out.fill_(7)
        return out

    def union_batch(
        q, k, v, idx, table, requests, positions, lengths, out, *, query_starts, request_indices, prepared, scales=None
    ):
        assert query_starts[0] == 0 and query_starts[-1] == q.shape[0]
        for start, end, request in zip(query_starts, query_starts[1:], request_indices):
            assert torch.all(requests[start:end] == request)
        calls.append(("union_batch", q.flatten().tolist()))
        out.fill_(7)
        return out

    monkeypatch.setattr(attention_dispatch, "qsa_gbsa_attention", gbsa)
    monkeypatch.setattr(attention_dispatch, "qsa_union_gbsa_attention", union)
    monkeypatch.setattr(attention_dispatch, "qsa_union_gbsa_attention_batch", union_batch)
    plan = attention_dispatch.build_qsa_request_plan(torch.tensor(starts), total, torch.tensor(phases))
    seq_lens = torch.tensor(kv_lengths)
    table = torch.zeros(len(phases), 256)
    plan = attention_dispatch.prepare_qsa_union_batches(plan, seq_lens, table, candidate_slots=4)
    requests = torch.repeat_interleave(torch.arange(len(phases)), torch.tensor(query_lengths))
    attention_dispatch.dispatch_qsa_attention(
        q, q, q, torch.zeros(total, 7), table, requests, torch.arange(total), seq_lens, out, plan
    )
    torch.testing.assert_close(out, torch.full_like(out, 7))
    return calls


@pytest.mark.parametrize(
    "query_lengths,kv_lengths",
    [
        pytest.param([2, 4, 1], [2, 24578, 24577], id="first-crossing-and-cached"),
        pytest.param([1, 7, 8, 9, 15, 16, 17, 19], [32768] * 8, id="eight-requests"),
        pytest.param([5, 0, 7], [32768, 0, 65536], id="empty-request-gap"),
    ],
)
def test_prefill_requests_share_one_union_launch(monkeypatch, query_lengths, kv_lengths):
    calls = run_stub_batch(monkeypatch, [True] * len(query_lengths), query_lengths, kv_lengths)
    assert calls == [("union_batch", list(range(sum(query_lengths))))]


def test_pure_decode_is_one_gbsa_call_including_mtp(monkeypatch):
    calls = run_stub_batch(monkeypatch, [False, False, False], [1, 4, 8], [1, 8192, 32768])
    assert calls == [("gbsa", list(range(13)))]


def test_union_batches_do_not_include_decode_rows(monkeypatch):
    calls = run_stub_batch(
        monkeypatch,
        [True, True, False, True, True, True],
        [5, 7, 1, 9, 4, 8],
        [32768, 65536, 131072, 32768, 4096, 65536],
    )
    assert calls == [
        ("union_batch", list(range(12))),
        ("union_batch", list(range(13, 34))),
        ("gbsa", [12]),
    ]


def test_prepare_union_batches_reuses_views_and_gathers_request_gaps():
    plan = attention_dispatch.build_qsa_request_plan(
        torch.tensor([0, 5, 5, 12]),
        12,
        torch.tensor([True, True, True]),
    )
    seq_lens = torch.tensor([32768, 0, 65536], dtype=torch.int32)
    table = torch.arange(12, dtype=torch.int32).reshape(3, 4)
    prepared_plan = attention_dispatch.prepare_qsa_union_batches(plan, seq_lens, table, candidate_slots=4)
    prepared = prepared_plan.prepared_union_batches[0]
    assert prepared.sparse_counts.tolist() == [[4] * 12]
    assert prepared.cu_q.tolist() == [0, 5, 12]
    assert prepared.seq_lens.tolist() == [32768, 65536]
    assert prepared.block_table.tolist() == [table[0].tolist(), table[2].tolist()]
    assert prepared.max_query_length == 7


def test_mixed_batch_runs_prefill_first_then_contiguous_decode_spans(monkeypatch):
    calls = run_stub_batch(
        monkeypatch,
        [False, True, True, False, False, True, False],
        [1, 2, 1, 1, 4, 1, 1],
        [4096, 24576, 24577, 16384, 12, 1, 8192],
    )
    assert calls == [
        ("union_batch", [1, 2, 3]),
        ("union", [9]),
        ("gbsa", [0]),
        ("gbsa", [4, 5, 6, 7, 8]),
        ("gbsa", [10]),
    ]


def test_decode_sentinel_bypasses_request_planner(monkeypatch):
    calls = []

    def gbsa(*args):
        calls.append(args)
        return args[-1]

    monkeypatch.setattr(attention_dispatch, "qsa_gbsa_attention", gbsa)
    q = torch.zeros(4, 3, 8)
    attention_dispatch.dispatch_qsa_attention(
        q, q, q, torch.zeros(4, 7), torch.zeros(1, 1), torch.zeros(4), torch.arange(4), torch.tensor([4]), q, None
    )
    assert len(calls) == 1 and calls[0][0] is q


def test_padding_requests_are_ignored():
    plan = attention_dispatch.build_qsa_request_plan(torch.tensor([0, 1, 3, 8]), 3, torch.tensor([False, True, False]))
    assert [(r.query_start, r.query_end, r.is_prefill) for r in plan] == [(0, 1, False), (1, 3, True)]


def test_phase_metadata_required_to_cover_requests():
    with pytest.raises(ValueError, match="every request"):
        attention_dispatch.build_qsa_request_plan(torch.tensor([0, 1, 2]), 2, torch.tensor([False]))


@pytest.fixture
def builder():
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    return qsa.AscendQSAMetadataBuilder(None, ["main"], config, torch.device("cpu"))


def _common(query_lens, *, prefill=False, pad_size=-1):
    common = create_common_attn_metadata(BatchSpec(query_lens, query_lens), qsa.GBSA_PAGE_SIZE, torch.device("cpu"))
    common.is_prefilling = torch.full((len(query_lens),), prefill)
    common.graph_pad_size = pad_size
    return common


def test_metadata_builder_keeps_decode_capture_on_gbsa(builder, monkeypatch):
    def unexpected_plan(*args):
        pytest.fail("Decode and graph capture must skip CPU request planning")

    monkeypatch.setattr(qsa, "build_qsa_request_plan", unexpected_plan)
    assert builder.get_cudagraph_support(builder.vllm_config, None) == AttentionCGSupport.UNIFORM_BATCH
    assert not builder.supports_draft_decode_metadata_update
    common = _common([4], pad_size=4)
    assert builder.build(0, common).qsa_request_plan is None
    # Capture dummy inputs can look like prefills; the decode capture contract
    # must not freeze the prefill request plan into the graph.
    common.is_prefilling = torch.tensor([True])
    captured = builder.build_for_cudagraph_capture(common)
    assert captured.qsa_request_plan is None
    assert not hasattr(captured, "qsa_request_cu_q")


def test_metadata_builder_uses_phase_flags_for_prefill(builder):
    common = _common([4096], prefill=True, pad_size=4096)
    meta = builder.build(0, common)
    assert meta.block_table is common.block_table_tensor
    assert meta.qsa_request_plan.requests == (attention_dispatch.QSARequest(0, 0, 4096, True),)


def test_only_pure_eager_prefill_exposes_mtp_tail_count(builder):
    common = _common([4, 19], prefill=True)
    assert builder.build(0, common).mtp_prefill_reqs == 2
    with qsa.qsa_metadata_build_scope(full_graph=True):
        assert not hasattr(builder.build(0, common), "mtp_prefill_reqs")
    assert not hasattr(builder.build_for_cudagraph_capture(common), "mtp_prefill_reqs")
    common.is_prefilling[0] = False
    assert not hasattr(builder.build(0, common), "mtp_prefill_reqs")


@pytest.mark.parametrize(
    ("spec", "fmt", "dtype", "shape", "layout", "mode"),
    [
        (None, QSAKVCacheFormat.BF16, torch.bfloat16, (1, 128, 1, 256), "PA_BBND", 0),
        (qsa.QSAInt8C8Spec, QSAKVCacheFormat.INT8_C8, torch.int8, (1, 1, 128, 256), "PA_BNBD", 7),
        (qsa.QSAMXFP8Spec, QSAKVCacheFormat.MXFP8_C8, torch.float8_e4m3fn, (1, 128, 1, 256), "PA_BBND", 6),
        (qsa.QSAMXFP4Spec, QSAKVCacheFormat.MXFP4_C4, torch.uint8, (1, 1, 128, 128), "PA_BNBD", 4),
    ],
)
def test_union_schedule_reuses_gbsa_metadata_config(builder, monkeypatch, spec, fmt, dtype, shape, layout, mode):
    builder.kv_cache_spec = Mock(spec=spec) if spec else None
    if builder.kv_cache_spec is not None:
        builder.kv_cache_spec.head_size = 256
    config = builder.vllm_config
    config.kv_transfer_config = SimpleNamespace(is_kv_producer=True, is_kv_consumer=False)
    config.scheduler_config = SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=2)
    indexer = SimpleNamespace(
        compressed_key_cache=SimpleNamespace(prefix="compressed"),
        raw_key_cache=SimpleNamespace(prefix="raw"),
        index_n_heads=2,
        index_head_dim=128,
        compress_ratio=4,
        token_topk=1024,
    )

    layers = {
        name: SimpleNamespace(
            indexer=indexer,
            qsa_kv_format=fmt,
            num_heads=12,
            head_dim=256,
            topk_indices_buffer=torch.empty(32, 259, dtype=torch.int32),
            kv_cache=(torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype)),
        )
        for name in ("main", "other")
    }
    config.compilation_config = SimpleNamespace(static_forward_context=layers)
    resolve = Mock(wraps=qsa.resolve_qsa_kv_layout)
    schedule = Mock()
    monkeypatch.setattr(qsa, "resolve_qsa_kv_layout", resolve)
    monkeypatch.setattr(attention_dispatch.gbsa, "generic_block_sparse_attention_metadata", schedule)

    # Resolve each layer's layout once, but build a fresh schedule for each step.
    for step, (lengths, groups, capacity) in enumerate([([9], 2, 3), ([3, 17], 4, 5)], start=1):
        schedule.return_value = torch.tensor([step], dtype=torch.int32)
        common = _common(lengths, prefill=True)
        main = builder.build(0, common)
        metadata = {"main": main, "other": main, "compressed": common}
        builder.prepare_step_metadata(metadata, list(layers), sum(lengths), set())

        prepared = main.qsa_request_plan.prepared_union_batches[0]
        if fmt is QSAKVCacheFormat.MXFP4_C4:
            schedule.assert_not_called()
            assert prepared.gbsa_metadata is None
            continue
        assert resolve.call_count == len(layers)
        assert schedule.call_count == step
        assert prepared.gbsa_metadata is schedule.return_value
        args, kwargs = schedule.call_args
        assert args[0].shape == (1, groups, capacity)
        torch.testing.assert_close(args[1], torch.zeros((1, groups), dtype=torch.int32))
        assert args[2:6] == (12, 1, 256, [8, 4])
        assert kwargs["layout_kv"] == layout
        assert kwargs["quant_mode"] == mode


@pytest.mark.parametrize("second_format", [QSAKVCacheFormat.MXFP8_C8, QSAKVCacheFormat.MXFP4_C4])
def test_union_schedule_rejects_mixed_formats(second_format):
    # The same logical heads and NHD layout do not imply the same GBSA mode.
    context = {}
    for name, fmt in (("first", QSAKVCacheFormat.BF16), ("second", second_format)):
        context[name] = SimpleNamespace(
            indexer=SimpleNamespace(compress_ratio=4, token_topk=2048),
            topk_indices_buffer=torch.empty(1, 515, dtype=torch.int32),
            qsa_kv_format=fmt,
            num_heads=12,
            head_dim=256,
            kv_cache=(torch.empty(1, 128, 1, 256),),
        )
    assert qsa._resolve_union_config(context, list(context), 512) is None


@pytest.mark.parametrize(
    ("dtype", "mode", "has_prepared_metadata", "reuse"),
    [
        (torch.bfloat16, 0, True, True),
        (torch.int8, 7, True, True),
        (torch.float8_e4m3fn, 6, True, True),
        (torch.int8, 7, False, False),
        (torch.uint8, 4, True, False),
        (torch.uint8, 4, False, False),
    ],
)
def test_union_schedule_keeps_layer_counts(monkeypatch, dtype, mode, has_prepared_metadata, reuse):
    query = torch.empty(8, 4, 256, dtype=torch.bfloat16)
    cache = torch.empty(1, 128, 1, 128 if mode == 4 else 256, dtype=dtype)
    scales = None
    if mode:
        scale = torch.ones(1)
        scales = gbsa_union.UnionScales(scale, scale, scale if mode == 7 else None, is_c4=mode == 4)
        packed = torch.empty(8, 4, cache.shape[-1], dtype=dtype)
        monkeypatch.setattr(gbsa_union.UnionScales, "prepare_query", lambda self, q: (packed, scale))
    ops = Mock(
        spec_set=attention_dispatch.gbsa,
        generic_block_sparse_attention_metadata=Mock(return_value=torch.tensor([2])),
        generic_block_sparse_attention=Mock(return_value=(torch.ones_like(query), None)),
    )
    shared = torch.tensor([1])
    for count in (1, 2):
        counts = torch.tensor([[count]], dtype=torch.int32)
        output = torch.empty_like(query)
        gbsa_union._run_union_gbsa(
            ops,
            query,
            cache,
            cache,
            (torch.tensor([[[0, 1]]]), counts, torch.ones(1, 1, 8)),
            torch.tensor([0, 8]),
            torch.tensor([8]),
            torch.tensor([[0]]),
            output,
            max_query_length=8,
            prepared_metadata=shared if has_prepared_metadata else None,
            scales=scales,
        )
        args, kwargs = ops.generic_block_sparse_attention.call_args
        assert args[4] is counts and kwargs["quant_mode"] == mode
        assert kwargs["metadata"] is (shared if reuse else ops.generic_block_sparse_attention_metadata.return_value)
        if not reuse:
            args, kwargs = ops.generic_block_sparse_attention_metadata.call_args
            assert args[1] is counts and kwargs["quant_mode"] == mode
    assert ops.generic_block_sparse_attention_metadata.call_count == (0 if reuse else 2)


def test_metadata_builder_rejects_unknown_phase_instead_of_guessing(builder):
    common = _common([1])
    common.is_prefilling = None
    with pytest.raises(ValueError, match="is_prefilling"):
        builder.build(0, common)


@pytest.mark.parametrize(
    "pad_size,starts",
    [(-1, [0, 1, 2]), (5, [0, 3, 5]), (-1, [0, 5, 5]), (-1, [1, 3, 5]), (-1, [0, 3, 4]), (-1, [0, 5])],
)
def test_request_page_table_requires_packed_queries(builder, pad_size, starts):
    common = _common([1, 1] if starts == [0, 1, 2] else [3, 2], pad_size=pad_size)
    common.query_start_loc = common.query_start_loc_cpu = torch.tensor(starts, dtype=torch.int32)
    meta = builder.build(0, common)
    assert not hasattr(meta, "qsa_request_cu_q")


@pytest.mark.parametrize(
    "starts,valid", [([0, 6, 6], True), ([0, 3, 5], False), ([1, 3, 6], False), ([0, 7, 6], False)]
)
def test_full_graph_query_offsets_require_padded_request_span(builder, starts, valid):
    common = _common([3, 3])
    common.query_start_loc = common.query_start_loc_cpu = torch.tensor(starts, dtype=torch.int32)
    with qsa.qsa_metadata_build_scope(full_graph=True):
        meta = builder.build(0, common)
    if valid:
        assert meta.qsa_graph_query_offsets is common.query_start_loc
    else:
        assert not hasattr(meta, "qsa_graph_query_offsets")


@pytest.mark.parametrize(
    ("starts", "tokens", "covered"),
    [([0, 2, 4], 4, 4), ([0, 2, 8], 4, 4), ([1, 4], 4, -1), ([0, 2], 4, 2), ([0, 3, 2, 4], 4, -1), ([0, 0], 0, 0)],
)
def test_output_row_coverage_is_conservative(starts, tokens, covered):
    phases = torch.ones(len(starts) - 1, dtype=torch.bool)
    plan = attention_dispatch.build_qsa_request_plan(torch.tensor(starts), tokens, phases)
    assert plan.covered_rows == covered


def test_idle_attention_is_scoped_and_never_captured(builder):
    common = _common([4], pad_size=4)
    assert builder.build(0, common, is_runtime_idle_dp=True).qsa_idle_eager
    assert not getattr(builder.build(0, common, for_capture=True, is_runtime_idle_dp=True), "qsa_idle_eager", False)
    assert not builder.build(0, common).qsa_idle_eager


@pytest.mark.parametrize(
    ("starts", "phases", "kv_lengths", "expected_kv"),
    [
        pytest.param([0, 4, 10], [True, True], [4096, 4096], [4096, 4096], id="contiguous"),
        pytest.param([0, 5, 5, 12], [True, True, True], [32768, 0, 65536], [32768, 65536], id="with-gap"),
    ],
)
def test_prepare_union_batches_reuses_cpu_seq_lens_without_d2h(monkeypatch, starts, phases, kv_lengths, expected_kv):
    plan = attention_dispatch.build_qsa_request_plan(
        torch.tensor(starts, dtype=torch.int32), starts[-1], torch.tensor(phases, dtype=torch.bool)
    )
    seq_lens = torch.tensor(kv_lengths, dtype=torch.int32)
    seq_lens_cpu = torch.tensor(kv_lengths, dtype=torch.int64)
    table = torch.arange(len(phases) * 4, dtype=torch.int32).reshape(len(phases), 4)
    orig_to = torch.Tensor.to

    def guarded_to(self, *args, **kwargs):
        if kwargs.get("device") == "cpu" and kwargs.get("dtype") == torch.int32:
            raise AssertionError("Unexpected D2H copy of seq_lens when seq_lens_cpu is provided")
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", guarded_to)
    prepared = attention_dispatch.prepare_qsa_union_batches(
        plan, seq_lens, table, candidate_slots=4, seq_lens_cpu=seq_lens_cpu
    ).prepared_union_batches[0]
    assert prepared.seq_lens_cpu.dtype == torch.int32
    assert prepared.seq_lens_cpu.tolist() == expected_kv
    assert prepared.fixed_kv_length == (expected_kv[0] if len(set(expected_kv)) == 1 else None)


def test_prepare_union_batches_falls_back_when_cpu_seq_lens_too_short():
    plan = attention_dispatch.build_qsa_request_plan(
        torch.tensor([0, 5, 5, 12], dtype=torch.int32), 12, torch.tensor([True, True, True], dtype=torch.bool)
    )
    seq_lens = torch.tensor([32768, 0, 65536], dtype=torch.int32)
    table = torch.arange(12, dtype=torch.int32).reshape(3, 4)
    prepared = attention_dispatch.prepare_qsa_union_batches(
        plan, seq_lens, table, candidate_slots=4, seq_lens_cpu=torch.tensor([1], dtype=torch.int32)
    ).prepared_union_batches[0]
    assert prepared.seq_lens_cpu.tolist() == [32768, 65536]


def test_union_staging_ring_buffer_cycles_and_grows_on_npu(monkeypatch):
    allocations: list[tuple[int, bool]] = []
    orig_empty = torch.empty

    def fake_empty(size, *args, **kwargs):
        pin = bool(kwargs.pop("pin_memory", False))
        allocations.append((int(size), pin))
        return orig_empty(size, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)
    ring = attention_dispatch.UnionStagingRingBuffer(num_slots=4)
    npu_dev = SimpleNamespace(type="npu")
    ptrs = [ring.acquire(16, npu_dev).data_ptr() for _ in range(4)]
    assert len(set(ptrs)) == 4
    assert all(pin for _, pin in allocations)
    # Fifth acquire wraps to slot 0 and reuses the existing pinned buffer.
    assert ring.acquire(12, npu_dev).data_ptr() == ptrs[0]
    assert len(allocations) == 4
    # Larger request on slot 1 reallocates that slot.
    grown = ring.acquire(64, npu_dev)
    assert grown.numel() == 64
    assert len(allocations) == 5
    assert allocations[-1] == (64, True)


def test_union_staging_ring_buffer_expands_without_resetting_cursor(monkeypatch):
    orig_empty = torch.empty

    def fake_empty(size, *args, **kwargs):
        kwargs.pop("pin_memory", False)
        return orig_empty(size, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)
    ring = attention_dispatch.UnionStagingRingBuffer(num_slots=4)
    npu_dev = SimpleNamespace(type="npu")

    # Step 1: 2 union batches occupy slots 0 and 1.
    ring.ensure_capacity(2)
    step1_ptrs = [ring.acquire(16, npu_dev).data_ptr() for _ in range(2)]
    assert ring._cursor == 2

    # Step 2: 2 union batches must continue from slot 2 (not reset to slot 0).
    ring.ensure_capacity(2)
    step2_ptrs = [ring.acquire(16, npu_dev).data_ptr() for _ in range(2)]
    assert set(step1_ptrs).isdisjoint(set(step2_ptrs))

    # Step 3: 6 union batches (>4) dynamically expand the ring with zero intra-step wrap.
    ring.ensure_capacity(6)
    assert ring._num_slots == 6
    assert len(ring._slots) == 6
    assert len(ring._events) == 6
    step3_ptrs = [ring.acquire(16, npu_dev).data_ptr() for _ in range(6)]
    assert len(set(step3_ptrs)) == 6


def test_union_staging_ring_buffer_syncs_event_on_reuse_and_skips_during_capture(monkeypatch):
    orig_empty = torch.empty

    def fake_empty(size, *args, **kwargs):
        kwargs.pop("pin_memory", False)
        return orig_empty(size, *args, **kwargs)

    capturing = {"flag": False}
    events_created: list[object] = []

    class _FakeEvent:
        def __init__(self) -> None:
            self.records: list[object] = []
            self.syncs = 0
            events_created.append(self)

        def record(self, stream=None) -> None:
            self.records.append(stream)

        def synchronize(self) -> None:
            self.syncs += 1

    fake_npu = SimpleNamespace(
        Event=_FakeEvent,
        current_stream=lambda: "stream0",
        is_current_stream_capturing=lambda: capturing["flag"],
    )
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    ring = attention_dispatch.UnionStagingRingBuffer(num_slots=2)
    npu_dev = SimpleNamespace(type="npu")

    ring.acquire(16, npu_dev)
    ring.record(npu_dev)
    ring.acquire(16, npu_dev)
    ring.record(npu_dev)
    assert len(events_created) == 2
    assert events_created[0].records == ["stream0"]
    assert events_created[0].syncs == 0

    # Reusing slot 0 must synchronize its recorded event first.
    ring.acquire(16, npu_dev)
    assert events_created[0].syncs == 1
    ring.record(npu_dev)
    assert len(events_created[0].records) == 2

    # During graph capture, skip both event.synchronize() and event.record().
    capturing["flag"] = True
    ring.acquire(16, npu_dev)
    ring.record(npu_dev)
    assert events_created[1].syncs == 0
    assert len(events_created[1].records) == 1


def test_prepare_union_batches_ensures_ring_capacity_for_many_batches():
    # Six prefill requests separated by decode requests yield 6 union batches.
    phases = [True, False] * 6
    starts = list(range(len(phases) + 1))
    plan = attention_dispatch.build_qsa_request_plan(
        torch.tensor(starts, dtype=torch.int32),
        len(phases),
        torch.tensor(phases, dtype=torch.bool),
    )
    assert len(plan.union_batches) == 6
    ring = attention_dispatch.UnionStagingRingBuffer(num_slots=4)
    seq_lens = torch.full((len(phases),), 64, dtype=torch.int32)
    table = torch.zeros((len(phases), 4), dtype=torch.int32)
    prepared = attention_dispatch.prepare_qsa_union_batches(
        plan,
        seq_lens,
        table,
        candidate_slots=4,
        seq_lens_cpu=seq_lens,
        staging_ring=ring,
    )
    assert len(prepared.prepared_union_batches) == 6
    assert ring._num_slots == 6


def test_prepare_union_batches_falls_back_to_blocking_copy_on_event_creation_error(monkeypatch):
    copy_flags: list[bool] = []
    npu_dev = SimpleNamespace(type="npu")
    orig_empty = torch.empty

    class _FakeStagingTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data

        def numel(self) -> int:
            return self._data.numel()

        def __getitem__(self, item):
            return _FakeStagingTensor(self._data[item])

        def view(self, *args):
            return _FakeStagingTensor(self._data.view(*args))

        def copy_(self, other):
            self._data.copy_(other._data if isinstance(other, _FakeStagingTensor) else other)
            return self

        def zero_(self):
            self._data.zero_()
            return self

        def fill_(self, value):
            self._data.fill_(value)
            return self

        def to(self, *args, **kwargs):
            copy_flags.append(bool(kwargs.get("non_blocking", False)))
            return self._data.clone()

    class _FakeNpuTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data
            self.device = npu_dev
            self.shape = data.shape

        def __getitem__(self, item):
            return _FakeNpuTensor(self._data[item])

        def to(self, *args, **kwargs):
            return self._data.to(*args, **kwargs)

    def fake_empty(size, *args, **kwargs):
        kwargs.pop("pin_memory", False)
        return _FakeStagingTensor(orig_empty(size, *args, **kwargs))

    def broken_event():
        raise RuntimeError("NPU event allocation failed")

    fake_npu = SimpleNamespace(
        Event=broken_event,
        current_stream=lambda: "stream0",
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    plan = attention_dispatch.build_qsa_request_plan(
        torch.tensor([0, 4], dtype=torch.int32),
        4,
        torch.tensor([True], dtype=torch.bool),
    )
    ring = attention_dispatch.UnionStagingRingBuffer(num_slots=2)
    seq_lens = _FakeNpuTensor(torch.tensor([64], dtype=torch.int32))
    seq_lens_cpu = torch.tensor([64], dtype=torch.int32)
    table = _FakeNpuTensor(torch.zeros((1, 4), dtype=torch.int32))

    # Run 3 steps (> num_slots=2) so slot 0 is reused; every copy must fall back
    # to non_blocking=False and never leave an unmarked in-flight slot.
    for _ in range(3):
        attention_dispatch.prepare_qsa_union_batches(
            plan,
            seq_lens,
            table,
            candidate_slots=4,
            seq_lens_cpu=seq_lens_cpu,
            staging_ring=ring,
        )

    assert copy_flags == [False, False, False]
    assert ring._pending == [False, False]
    assert ring._events == [None, None]
