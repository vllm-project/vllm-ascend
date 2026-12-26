# SPDX-License-Identifier: Apache-2.0
"""QSA request planning and dispatch coverage without requiring a native NPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport

from tests.ut.attention.utils import BatchSpec, create_common_attn_metadata
from vllm_ascend.models.qwen4_exp import attention_dispatch, qsa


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


@pytest.mark.parametrize(
    ("spec", "dtype", "shape", "layout"),
    [
        (None, torch.bfloat16, (1, 128, 1, 256), "PA_BBND"),
        (qsa.QSAInt8C8Spec, torch.int8, (1, 1, 128, 256), "PA_BNBD"),
        (qsa.QSAMXFP8Spec, torch.float8_e4m3fn, (1, 128, 1, 256), "PA_BBND"),
        (qsa.QSAMXFP4Spec, torch.uint8, (1, 1, 128, 128), "PA_BNBD"),
    ],
)
def test_union_schedule_reuses_gbsa_metadata_config(builder, monkeypatch, spec, dtype, shape, layout):
    builder.kv_cache_spec = Mock(spec=spec) if spec else None
    if spec:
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

        if spec is not None:
            schedule.assert_not_called()
            assert main.qsa_request_plan.prepared_union_batches[0].gbsa_metadata is None
            continue
        assert resolve.call_count == len(layers)
        assert schedule.call_count == step
        assert main.qsa_request_plan.prepared_union_batches[0].gbsa_metadata is schedule.return_value
        args, kwargs = schedule.call_args
        assert args[0].shape == (1, groups, capacity)
        torch.testing.assert_close(args[1], torch.zeros((1, groups), dtype=torch.int32))
        assert args[2:6] == (12, 1, 256, [8, 4])
        assert kwargs["layout_kv"] == layout
        assert kwargs["quant_mode"] == 0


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


@pytest.mark.parametrize("dim", [192, 256])
def test_c4_union_uses_logical_dimension_and_actual_counts(dim):
    from vllm_ascend.models.qwen4_exp.gbsa_union import _run_union_gbsa

    query = torch.zeros((8, 2, dim), dtype=torch.bfloat16)
    cache = torch.empty((2, 128, 1, dim // 2), dtype=torch.uint8)
    output = torch.empty((8, 2, dim), dtype=torch.bfloat16)
    scales = tuple(torch.empty(1, dtype=torch.float8_e8m0fnu) for _ in range(3))
    params = SimpleNamespace(
        is_c4=True, mode=4, p=None, k=scales[1], v=scales[2], prepare_query=lambda q: (q[..., ::2].byte(), scales[0])
    )
    data = (torch.ones(1, 1, 4), torch.ones(1, 1), torch.ones(1, 1, 16))
    metadata = Mock(return_value=torch.tensor([4]))
    run = Mock(return_value=(torch.ones_like(output), None))
    ops = SimpleNamespace(
        GBSAQuantMode=attention_dispatch.gbsa.GBSAQuantMode,
        generic_block_sparse_attention_metadata=metadata,
        generic_block_sparse_attention=run,
    )
    _run_union_gbsa(
        ops,
        query,
        cache,
        cache,
        data,
        torch.tensor([0, 8]),
        torch.tensor([8]),
        torch.tensor([[1]]),
        output,
        max_query_length=8,
        prepared_metadata=torch.tensor([0]),
        scales=params,
    )
    assert metadata.call_args.args[1] is data[1]
    assert metadata.call_args.args[4] == dim
    assert metadata.call_args.kwargs["quant_mode"] == 4
    kwargs = run.call_args.kwargs
    assert kwargs["metadata"] is metadata.return_value
    assert kwargs["quant_mode"] == 4
    assert kwargs["softmax_scale"] == dim**-0.5
    assert kwargs["attention_out_dtype"] == output.dtype
    for field, scale in zip(("q_dequant_scale", "k_dequant_scale", "v_dequant_scale"), scales):
        assert kwargs[field] is scale
    assert torch.all(output == 1)
    with pytest.raises(ValueError, match="packed MXFP4"):
        _run_union_gbsa(
            ops,
            query[..., :-1],
            cache,
            cache,
            data,
            torch.tensor([0, 8]),
            torch.tensor([8]),
            torch.tensor([[1]]),
            output,
            max_query_length=8,
            scales=params,
        )
    run.assert_called_once()


@pytest.mark.parametrize("mx", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_c8_prefill_selects_matching_physical_pages(monkeypatch, mx, dtype, out_dtype):
    fmt = qsa.QSAKVCacheFormat.MXFP8_C8 if mx else qsa.QSAKVCacheFormat.INT8_C8
    q = torch.empty(2, 2, 256, dtype=dtype)
    kv = torch.empty(4, 1, 128, 256, dtype=torch.float8_e4m3fn if mx else torch.int8)
    scales = (
        (torch.zeros(4, 1, 128, 8, dtype=torch.uint8), torch.zeros(4, 1, 2, 512, dtype=torch.uint8))
        if mx
        else (torch.ones(4, 1, 128, 1),)
    )
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        topk_indices_buffer=torch.zeros(2, 4),
        indexer=SimpleNamespace(compress_ratio=4, token_topk=4),
        fa_v=SimpleNamespace(scale=torch.ones(1, 256)),
        c8_p_scale=torch.tensor([127.0]),
    )
    rows = torch.arange(2)
    original = torch.tensor([[3]], dtype=torch.int32)
    plan = attention_dispatch.build_qsa_request_plan(torch.tensor([0, 2]), 2, torch.tensor([True]))
    meta = SimpleNamespace(num_actual_tokens=2, qsa_request_plan=plan, block_table=original)
    output = torch.empty_like(q, dtype=out_dtype)
    dispatch = Mock(return_value=output)
    monkeypatch.setattr(qsa, "dispatch_qsa_attention", dispatch)
    qsa.AscendQSAImpl._dispatch_qsa(
        SimpleNamespace(head_size=256),
        layer,
        q,
        (kv, kv, *scales),
        meta,
        output,
        rows,
        rows,
        torch.tensor([2]),
    )
    args, kw = dispatch.call_args
    assert args[8].dtype == out_dtype
    assert args[1].data_ptr() == kv.data_ptr() and args[4] is original
    assert kw["scales"].k.data_ptr() == scales[0].data_ptr()
    assert kw["scales"].k.shape == ((4, 1, 128, 4, 2) if mx else (4, 1, 128))
    assert kw["scales"].v.data_ptr() == (scales[1] if mx else layer.fa_v.scale).data_ptr()
    assert kw["scales"].p is (None if mx else layer.c8_p_scale)
    with pytest.raises(ValueError, match="Union requires"):
        qsa.AscendQSAImpl._dispatch_qsa(
            SimpleNamespace(head_size=256), layer, q, (kv, kv, *scales[:-1]), meta, q, rows, rows, torch.tensor([2])
        )
    dispatch.assert_called_once()


def test_producer_plans_native_int8_union_without_bf16_staging(monkeypatch):
    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = Mock(spec=qsa.QSAInt8C8Spec)
    builder.kv_cache_spec.head_size = 256
    builder.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    source_table = torch.tensor([[3]], dtype=torch.int32)
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda *a: SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.arange(2), block_table=source_table),
    )
    common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True]),
        query_start_loc_cpu=torch.tensor([0, 2]),
        num_actual_tokens=2,
    )
    metadata = builder.build(0, common)
    assert metadata.qsa_request_plan.union_batches
    assert metadata.block_table is source_table


@pytest.mark.parametrize("dim, mode", [(192, 4), (256, 4), (256, 6)])
def test_mx_union_preserves_page_strides_across_disjoint_prefills(monkeypatch, dim, mode):
    from vllm_ascend.models.qwen4_exp import gbsa_union
    from vllm_ascend.ops import gbsa

    # Two adjacent prefills, a decode row and a final single prefill.
    plan = attention_dispatch.build_qsa_request_plan(
        torch.tensor([0, 2, 5, 6, 9]), 9, torch.tensor([True, True, False, True])
    )
    table = torch.tensor([[3], [0], [2], [1]], dtype=torch.int32)
    lengths = torch.tensor([21, 23, 7, 14], dtype=torch.int32)
    plan = attention_dispatch.prepare_qsa_union_batches(plan, lengths, table, candidate_slots=8)
    meta = SimpleNamespace(num_actual_tokens=9, qsa_request_plan=plan, block_table=table)
    layer = SimpleNamespace(
        indexer=SimpleNamespace(token_topk=32, compress_ratio=4),
        topk_indices_buffer=torch.zeros(9, 11, dtype=torch.int32),
    )
    dtype = torch.uint8 if mode == 4 else torch.float8_e4m3fn
    width = dim // 2 if mode == 4 else dim
    pages = torch.empty(4, 2, 2, 128, width, dtype=dtype)
    k, v = pages.unbind(1)
    ks = torch.empty(4, 2, 128, dim // 32, dtype=torch.uint8)
    vs = torch.empty(4, 2, 2, dim * 2, dtype=torch.uint8)
    query = torch.empty(9, 16, dim, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    packed = torch.empty(9, 16, width, dtype=dtype)
    qs = torch.empty(9, 16, dim // 64, 2, dtype=torch.uint8)
    calls = []

    def quantize(x, **kwargs):
        start = (x.data_ptr() - query.data_ptr()) // (query.stride(0) * query.element_size())
        end = start + x.shape[0]
        return packed[start:end], qs[start:end]

    def metadata(idx, count, h, n, d, shape, **kwargs):
        assert (h, n, d, shape) == (16, 2, dim, [8, 4])
        assert kwargs["mask_mode"] == 3 and kwargs["quant_mode"] == mode
        assert kwargs["residual_block_mode"] == 0
        return torch.empty(0)

    def attention(q, key, value, *args, **kwargs):
        start, end = (0, 5) if q.shape[0] == 5 else (6, 9)
        calls.append((start, end))
        assert q.data_ptr() == packed[start:].data_ptr()
        assert key.data_ptr() == k.data_ptr() and value.data_ptr() == v.data_ptr()
        assert key.stride() == k.stride() and value.stride() == v.stride()
        assert kwargs["q_dequant_scale"].data_ptr() == qs[start:].data_ptr()
        assert kwargs["k_dequant_scale"].data_ptr() == ks.data_ptr()
        assert kwargs["v_dequant_scale"].data_ptr() == vs.data_ptr()
        assert kwargs["attention_out_dtype"] == output.dtype
        assert kwargs["layout_kv"] == "PA_BNBD"
        assert kwargs["quant_mode"] == mode and kwargs["mask_mode"] == 3
        assert kwargs["softmax_scale"] == dim**-0.5
        assert kwargs["attn_mask"].dtype == torch.int32
        assert torch.equal(kwargs["block_table"], table[:2] if start == 0 else table[3:])
        return torch.ones_like(output[start:end]), None

    def decode(q, key, value, *args, **kwargs):
        calls.append("decode")
        assert q.data_ptr() == packed[5:].data_ptr()
        assert kwargs["q_scale"].data_ptr() == qs[5:].data_ptr()
        assert kwargs["k_scale"].data_ptr() == ks.data_ptr()
        assert kwargs["v_scale"].data_ptr() == vs.data_ptr()
        return args[-1].fill_(2)

    monkeypatch.setattr(qsa.torch_npu, "float4_e2m1fn_x2", object(), raising=False)
    monkeypatch.setattr(qsa.torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(gbsa_union, "_cann_union_inputs", lambda *_: (torch.ones(1, 1, 1, dtype=torch.int32),) * 3)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", metadata)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", attention)
    monkeypatch.setattr(attention_dispatch, "qsa_gbsa_attention", decode)
    impl = qsa.AscendQSAImpl(16, dim, dim**-0.5, 2, "mxfp4" if mode == 4 else "mxfp8")
    rows = torch.arange(9)
    impl._dispatch_qsa(layer, query, (k, v, ks, vs), meta, output, rows, rows, lengths)
    assert calls == [(0, 5), (6, 9), "decode"]
    assert torch.equal(output[:, 0, 0], torch.tensor([1, 1, 1, 1, 1, 2, 1, 1, 1]))
