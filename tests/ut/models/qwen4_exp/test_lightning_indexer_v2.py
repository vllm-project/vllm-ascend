# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for padded request bounds and the QSA/Liv2 buffer contract."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def selector(monkeypatch):
    # Load the real selector without importing vLLM or a Triton NPU runtime.
    # Only device kernels and the external stride utility are replaced.
    upstream = ModuleType("cann_ops_transformer")
    bindings = SimpleNamespace(
        lightning_indexer_v2_metadata=Mock(return_value=torch.empty(1024, dtype=torch.int32)),
        lightning_indexer_v2=Mock(
            side_effect=lambda q, k, w, topk, **kwargs: (
                torch.zeros(q.shape[0], 1, topk, dtype=torch.int32),
                torch.empty(0),
            )
        ),
    )
    for name, op in (
        ("lightning_indexer_metadata", bindings.lightning_indexer_v2_metadata),
        ("lightning_indexer", bindings.lightning_indexer_v2),
    ):
        monkeypatch.setattr(torch.ops.cann_ops_transformer, name, op, raising=False)

    def fake_pack(groups, positions, lengths, mapping, ratio, topk, out):
        # Check buffer wiring; real packing arithmetic is covered on NPU.
        out[positions >= 0] = 7
        out[positions < 0] = -1

    packing = ModuleType("vllm_ascend.ops.triton.qwen4_exp.qsa")
    packing.__dict__.update(
        pack_qsa_group_indices_npu=Mock(side_effect=fake_pack),
        qsa_store_kv_rows=Mock(),
        quantize_qsa_indexer_rows=Mock(),
    )
    utilities = ModuleType("vllm.utils.torch_utils")
    utilities.__dict__.update(canonicalize_singleton_dim_strides=Mock(side_effect=lambda tensor: tensor))
    preparation = ModuleType("vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare")

    def reference_prepare(query, lengths, starts, ratio):
        # CPU oracle for the device boundary, not execution of the Triton kernel.
        weight = torch.tensor(1 / 128**0.5, dtype=torch.bfloat16).float()
        return (
            weight.expand(query.shape[:2]).clone(),
            starts[: lengths.numel() + 1].clamp_max(query.shape[0]),
            lengths.floor_divide(ratio),
            lengths.remainder(ratio),
        )

    preparation.__dict__.update(prepare_qsa_lightning_v2_inputs=Mock(side_effect=reference_prepare))
    capabilities = ModuleType("vllm_ascend.models.qwen4_exp.capabilities")
    capabilities.__dict__.update(use_qsa_hotpath=Mock(return_value=True))
    for module in (upstream, packing, utilities, preparation, capabilities):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/lightning_indexer.py"
    spec = importlib.util.spec_from_file_location("vllm_ascend.models.qwen4_exp.qsa_liv2_contract", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, bindings, packing, utilities


def _inputs():
    return dict(
        query=torch.empty(6, 4, 128, dtype=torch.bfloat16),
        compressed_key_cache=torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)[::2],
        attn_metadata=SimpleNamespace(
            block_table=torch.arange(12, dtype=torch.int32).reshape(3, 4),
            token_to_req=torch.tensor([0, 0, 1, 1, 2, 2]),
            logical_positions=torch.tensor([31, 32, 32, 33, -1, -1]),
            seq_lens=torch.tensor([33, 34, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
            num_actual_tokens=6,
        ),
        token_topk=2048,
        compress_ratio=4,
        out=torch.full((6, 515), 99, dtype=torch.int32),
    )


@pytest.mark.parametrize("rows", [6, 10])
@pytest.mark.parametrize("joint", [False, True])
def test_union_only_reuses_groups(selector, rows, joint):
    module, bindings, packing, _ = selector
    inputs = _inputs()
    inputs["query"] = torch.empty(rows, 4, 128, dtype=torch.bfloat16)
    inputs["out"] = torch.full((rows, 515), 99, dtype=torch.int32)
    md = inputs["attn_metadata"]
    md.num_actual_tokens = rows
    md.query_start_loc = torch.tensor([0, 2, 4, rows], dtype=torch.int32)
    md.seq_lens = md.query_start_loc.diff()
    md.logical_positions = torch.cat([torch.arange(n) for n in md.seq_lens.tolist()])
    md.token_to_req = torch.repeat_interleave(torch.arange(3), md.seq_lens)
    groups = torch.full((rows, 1, 512), -1, dtype=torch.int32)
    groups[md.logical_positions >= 3, 0, 0] = 0
    expected = groups.squeeze(1).clone()
    bindings.lightning_indexer_v2.side_effect = None
    bindings.lightning_indexer_v2.return_value = (groups, None)

    if joint:
        key, value = (torch.empty(rows, 256, dtype=torch.bfloat16) for _ in range(2))
        key_cache, value_cache = (torch.empty(1, 128, 1, 256, dtype=torch.bfloat16) for _ in range(2))
        slots = torch.arange(rows)
        inputs.update(
            main_key=key,
            main_value=value,
            main_key_cache=key_cache,
            main_value_cache=value_cache,
            main_slot_mapping=slots,
        )

    result = module.qsa_select_paged_tokens_lightning_v2(**inputs, union_only=True)

    if joint:
        packing.qsa_store_kv_rows.assert_called_once_with(key_cache, value_cache, slots, key, value)
    else:
        packing.qsa_store_kv_rows.assert_not_called()

    packing.pack_qsa_group_indices_npu.assert_not_called()
    assert result.data_ptr() == groups.data_ptr()
    torch.testing.assert_close(result, expected)
    assert (inputs["out"] == 99).all()


def test_non_a3_preserves_wide_output_fallback(selector, monkeypatch):
    module, _, packing, _ = selector
    monkeypatch.setattr(module, "use_qsa_hotpath", lambda: False)
    inputs = _inputs()
    inputs["out"] = torch.full((6, 2051), 99, dtype=torch.int32)

    result = module.qsa_select_paged_tokens_lightning_v2(**inputs)

    assert result is inputs["out"]
    assert torch.all(result[:4, :515] == 7)
    assert torch.all(result[4:, :515] == -1)
    assert torch.all(result[:, 515:] == -1)
    pack_out = packing.pack_qsa_group_indices_npu.call_args.args[6]
    assert pack_out.shape == (6, 515)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "rows,starts,expected_starts",
    [
        (4, [0, 2, 4, 6], [0, 2, 4, 4]),
        (6, [0, 2, 4, 6], [0, 2, 4, 6]),
        (6, [0, 2, 4, 4], [0, 2, 4, 4]),
    ],
    ids=["trimmed-query", "dummy-query-zero-key", "repeated-terminal"],
)
def test_padded_bounds_preserve_output_and_metadata(selector, monkeypatch, rows, starts, expected_starts, prepared):
    module, bindings, packing, utilities = selector
    inputs = _inputs()
    inputs["query"] = inputs["query"][:rows]
    inputs["attn_metadata"].query_start_loc = torch.tensor(starts, dtype=torch.int32)
    if prepared:
        from tests.ut.models.qwen4_exp.test_input_adapter import (
            AscendQwen4ExpQSAAttention,
            _load_adapter,
        )

        adapter_cls, _ = _load_adapter(monkeypatch)
        monkeypatch.setattr(
            torch.ops.cann_ops_transformer, "lightning_indexer_metadata", bindings.lightning_indexer_v2_metadata
        )
        layer = AscendQwen4ExpQSAAttention()
        adapter = adapter_cls([layer])
        inputs["attn_metadata"].num_actual_tokens = rows
        adapter._prepare_lightning(
            layer,
            inputs["attn_metadata"],
            full_graph=False,
            prepared_this_step={},
        )
    result = module.qsa_select_paged_tokens_lightning_v2(**inputs)
    assert result is inputs["out"]
    assert torch.all(result[: min(rows, 4)] == 7)
    assert torch.all(result[4:rows] == -1)
    assert torch.all(result[rows:] == 99)
    bindings.lightning_indexer_v2_metadata.assert_called_once()
    metadata = (
        inputs["attn_metadata"].qsa_lightning_v2_metadata
        if prepared
        else bindings.lightning_indexer_v2_metadata.return_value
    )
    metadata_kwargs = bindings.lightning_indexer_v2_metadata.call_args.kwargs
    assert metadata_kwargs["batch_size"] == 3
    bindings.lightning_indexer_v2.assert_called_once()
    args, kwargs = bindings.lightning_indexer_v2.call_args
    assert args[0] is inputs["query"]
    assert args[1] is inputs["compressed_key_cache"]
    assert not args[1].is_contiguous()
    assert args[2].dtype == torch.float32
    expected_weight = torch.tensor(1 / 128**0.5, dtype=torch.bfloat16).float()
    torch.testing.assert_close(args[2], expected_weight.expand(rows, 4))
    assert args[3] == 512
    assert kwargs["metadata"] is metadata
    assert kwargs["block_table"].shape == (3, 4)
    assert kwargs["block_table"].data_ptr() == inputs["attn_metadata"].block_table.data_ptr()
    for name in ("cu_seqlens_q", "seqused_k", "cmp_residual_k"):
        torch.testing.assert_close(metadata_kwargs[name], kwargs[name])
    torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor(expected_starts, dtype=torch.int32))
    torch.testing.assert_close(inputs["attn_metadata"].query_start_loc, torch.tensor(starts, dtype=torch.int32))
    torch.testing.assert_close(kwargs["seqused_k"], torch.tensor([8, 8, 0], dtype=torch.int32))
    torch.testing.assert_close(kwargs["cmp_residual_k"], torch.tensor([1, 2, 0], dtype=torch.int32))
    assert (kwargs["layout_q"], kwargs["layout_k"], kwargs["mask_mode"], kwargs["cmp_ratio"]) == (
        "TND",
        "PA_BBND",
        3,
        4,
    )
    utilities.canonicalize_singleton_dim_strides.assert_called_once()
    module.prepare_qsa_lightning_v2_inputs.assert_called_once()
    packing.pack_qsa_group_indices_npu.assert_called_once()


def test_empty_query_preserves_output_without_launch(selector):
    module, bindings, packing, _ = selector
    inputs = _inputs()
    inputs["query"] = inputs["query"][:0]
    result = module.qsa_select_paged_tokens_lightning_v2(**inputs)
    assert result is inputs["out"]
    assert torch.all(result == 99)
    bindings.lightning_indexer_v2.assert_not_called()
    bindings.lightning_indexer_v2_metadata.assert_not_called()
    packing.pack_qsa_group_indices_npu.assert_not_called()
    module.prepare_qsa_lightning_v2_inputs.assert_not_called()


@pytest.mark.parametrize("hisparse_enabled", [False, True])
@pytest.mark.parametrize("device, rows, contiguous", [("A3", 160, False), ("A5", 1088, True)])
def test_bf16_pages_are_remapped_only_with_hisparse(selector, monkeypatch, hisparse_enabled, device, rows, contiguous):
    module, bindings, _, _ = selector
    inputs = _inputs()
    table = inputs["attn_metadata"].block_table
    cache = Mock(spec=torch.Tensor, dtype=torch.bfloat16, shape=(2, rows, 1, 128))
    cache.device.type = "npu"
    cache.is_contiguous.return_value = contiguous
    remapped = inputs["compressed_key_cache"], table + 1
    monkeypatch.setattr(module, "get_ascend_device_type", lambda: module.AscendDeviceType[device])
    monkeypatch.setattr(module, "_remap_bf16_indexer_pages", lambda *_: remapped)

    inputs["compressed_key_cache"] = cache
    module.qsa_select_paged_tokens_lightning_v2(**inputs, hisparse_page_tables={} if hisparse_enabled else None)

    args, kwargs = bindings.lightning_indexer_v2.call_args
    expected_cache, expected_table = remapped if hisparse_enabled else (cache, table)
    assert args[1] is expected_cache
    assert kwargs["block_table"].data_ptr() == expected_table.data_ptr()


def test_oversized_indexer_pages_split_without_copying(selector):
    module, _, _, _ = selector
    cache = torch.empty(2, 1088, 1, 128, dtype=torch.bfloat16)
    table = torch.tensor([[1, -1]], dtype=torch.int32)
    dense, remapped = module._remap_bf16_indexer_pages(cache, table, {})
    assert dense.data_ptr() == cache.data_ptr()
    assert dense.shape[1] == 64
    assert remapped.tolist() == [list(range(17, 34)) + [-1] * 17]


def test_bf16_unaligned_pages_require_a_remap_only_above_the_operator_limit(selector):
    module, _, _, _ = selector
    cache = torch.empty(2, 1089, 1, 128, dtype=torch.bfloat16)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    small = cache[:, :128]
    assert module._remap_bf16_indexer_pages(small, table, {})[0] is small
    with pytest.raises(ValueError, match="oversized BF16 LightningIndexerV2"):
        module._remap_bf16_indexer_pages(cache, table, {})


def test_bf16_page_remap_reuses_only_matching_layouts_within_a_step(selector):
    remap = selector[0]._remap_bf16_indexer_pages
    cache, other_layer = torch.empty(2, 8, 128, 1, 128, dtype=torch.bfloat16)[:, ::2]
    table = torch.tensor([[0, -1, 2]], dtype=torch.int32)
    step_tables: dict[tuple[object, ...], torch.Tensor] = {}

    dense, remapped = remap(cache, table, step_tables)
    other_dense, reused = remap(other_layer, table, step_tables)
    assert reused is remapped
    assert dense.is_contiguous() and dense.data_ptr() == cache.data_ptr()
    assert other_dense.data_ptr() == other_layer.data_ptr()

    _, different_layout = remap(cache[:, :96], table, step_tables)
    assert different_layout.shape != remapped.shape

    # The cache uses every other page. Padding stays at -1.
    for view in (table[:, :2], table[:, ::2], table.clone().fill_(-1)):
        _, actual = remap(cache, view, step_tables)
        torch.testing.assert_close(actual, torch.where(view < 0, -1, view * 2))


def test_further_trimmed_query_regenerates_prepared_schedule(selector):
    module, bindings, _, _ = selector
    inputs = _inputs()
    inputs["attn_metadata"].qsa_lightning_v2_metadata = torch.empty(1024, dtype=torch.int32)
    inputs["query"] = inputs["query"][:4]
    inputs["out"] = None
    allocated = module.qsa_select_paged_tokens_lightning_v2(**inputs)
    assert allocated.shape == (4, 515) and torch.all(allocated == 7)
    bindings.lightning_indexer_v2_metadata.assert_called_once()
    assert (
        bindings.lightning_indexer_v2.call_args.kwargs["metadata"]
        is bindings.lightning_indexer_v2_metadata.return_value
    )
    torch.testing.assert_close(
        bindings.lightning_indexer_v2_metadata.call_args.kwargs["cu_seqlens_q"],
        torch.tensor([0, 2, 4, 4], dtype=torch.int32),
    )


@pytest.mark.parametrize("fp8_quantized", [False, True])
def test_cross_layer_prepared_inputs_are_reused(selector, monkeypatch, fp8_quantized):
    module, bindings, _, _ = selector
    inputs = _inputs()
    metadata = inputs["attn_metadata"]
    metadata.qsa_num_live_tokens = inputs["query"].shape[0]
    schedule = torch.empty(1024, dtype=torch.int32)
    field = "qsa_quant_lightning_v2_metadata" if fp8_quantized else "qsa_lightning_v2_metadata"
    setattr(metadata, field, schedule)
    quant_metadata = Mock()
    quant_indexer = Mock(return_value=(torch.zeros(6, 1, 512, dtype=torch.int32), torch.empty(0)))
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "quant_lightning_indexer_metadata", quant_metadata, raising=False
    )
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "quant_lightning_indexer", quant_indexer, raising=False)
    if fp8_quantized:
        inputs["compressed_key_cache"] = (
            inputs["compressed_key_cache"].to(torch.float8_e4m3fn),
            torch.ones(4, 16, 1, 1),
        )
        inputs["query"].fill_(0)
    metadata.qsa_compressed_lengths = torch.tensor([8, 8, 0], dtype=torch.int32)
    metadata.qsa_residual_lengths = torch.tensor([1, 2, 0], dtype=torch.int32)
    metadata.qsa_cu_seqlens_q = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    metadata.qsa_score_weights = torch.full((8, 4), 0.125, dtype=torch.float32)
    inputs["out"].fill_(123)

    module.qsa_select_paged_tokens_lightning_v2(**inputs)

    bindings.lightning_indexer_v2_metadata.assert_not_called()
    indexer = quant_indexer if fp8_quantized else bindings.lightning_indexer_v2
    quant_metadata.assert_not_called()
    indexer.assert_called_once()
    args, kwargs = indexer.call_args
    assert kwargs["metadata"] is schedule
    if fp8_quantized:
        bindings.lightning_indexer_v2.assert_not_called()
        assert args[0].dtype == args[1].dtype == torch.float8_e4m3fn
        assert kwargs["quant_mode"] == 1
        torch.testing.assert_close(args[3], torch.ones(6, 4))
        torch.testing.assert_close(args[4], torch.ones(4, 16, 1))
    assert kwargs["seqused_k"].data_ptr() == metadata.qsa_compressed_lengths.data_ptr()
    assert kwargs["cmp_residual_k"].data_ptr() == metadata.qsa_residual_lengths.data_ptr()
    assert kwargs["cu_seqlens_q"].data_ptr() == metadata.qsa_cu_seqlens_q.data_ptr()
    assert args[2].data_ptr() == metadata.qsa_score_weights.data_ptr()
    # Prepared metadata/weights are reusable, but the selection output is not:
    # packing leaves row-dependent unused columns untouched.
    assert not torch.any(inputs["out"] == 123)


def _prefill_plan(sizes, history, phases=None):
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches

    offsets = torch.tensor([0, *sizes]).cumsum(0)
    lens = torch.tensor(sizes, dtype=torch.int32) + torch.tensor(history, dtype=torch.int32)
    table = torch.arange(len(sizes), dtype=torch.int32).view(-1, 1)
    plan = build_qsa_request_plan(offsets, sum(sizes), torch.tensor(phases or [True] * len(sizes)))
    return prepare_qsa_union_batches(plan, lens, table, candidate_slots=512), table


@pytest.mark.parametrize("tp,rank", [(2, 0), (4, 3)])
def test_int8_tp_prefill_quantizes_local_rows_and_reuses_their_schedule(selector, monkeypatch, tp, rank):
    from tests.ut.models.qwen4_exp.test_input_adapter import AscendQwen4ExpQSAAttention
    from vllm_ascend.models.qwen4_exp import indexer_tp, input_adapter

    module, _, packing, _ = selector
    group = SimpleNamespace(world_size=tp, rank_in_group=rank)
    profile = SimpleNamespace(supports=lambda _: True)
    monkeypatch.setattr(input_adapter, "get_tp_group", lambda: group)
    monkeypatch.setattr(input_adapter, "get_ascend_config", lambda: SimpleNamespace(qsa_prefill_query_sharding=True))
    monkeypatch.setattr(input_adapter, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(input_adapter.envs, "VLLM_BATCH_INVARIANT", False)
    for target in (module, input_adapter):
        monkeypatch.setattr(target, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(input_adapter, "request_batched_decode_width", module.request_batched_decode_width)
    schedule = Mock(return_value=torch.tensor([123], dtype=torch.int32))
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "quant_lightning_indexer_metadata", schedule, raising=False)

    # Rank 3 gets no rows from the short request. At TP2 only rank 0 gets a 1025-row span.
    sizes = [4097, 2]
    rows = sum(sizes)
    plan, _ = _prefill_plan(sizes, [3, 65])
    table = torch.arange(66, dtype=torch.int32).view(2, 33)
    cache = torch.zeros(66, 32, 1, 132, dtype=torch.int8)
    layer = AscendQwen4ExpQSAAttention()
    layer.indexer.qsa_indexer_format = module.QSAIndexerFormat.INT8_DYNAMIC
    layer.indexer.compressed_key_cache.kv_cache = cache
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer], max_num_tokens=rows)
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        max_query_len=max(sizes),
        block_table=table,
        query_start_loc=torch.tensor([0, 4097, rows], dtype=torch.int32),
        seq_lens=torch.tensor([4100, 67], dtype=torch.int32),
        logical_positions=torch.cat((torch.arange(3, 4100), torch.arange(65, 67))),
        token_to_req=torch.repeat_interleave(torch.arange(2), torch.tensor(sizes)),
    )
    other = SimpleNamespace(**vars(metadata))
    step: dict[tuple[object, ...], object] = {}
    for item in (metadata, other):
        adapter._prepare_lightning(layer, item, full_graph=False, request_plan=plan, prepared_this_step=step)
    shard = other.qsa_tp_indexer
    assert shard is metadata.qsa_tp_indexer
    schedule.assert_called_once()
    args, meta = schedule.call_args
    assert args == (4, 1, 128, 512)
    assert meta["max_seqlen_k"] == 33 * 32
    assert meta["quant_mode"] == 2 and meta["mask_mode"] == 3
    assert meta["batch_size"] == (3 if tp == 2 else 2)
    assert meta["max_seqlen_q"] == (1025 if tp == 2 else 512)
    assert meta["cu_seqlens_q"][-1] == shard.rows.numel()

    query = (torch.arange(rows) % 127).bfloat16()[:, None, None].expand(-1, 4, 128)
    quantize = Mock(side_effect=lambda q: (q.to(torch.int8), q[:, :, 0].half(), torch.ones_like(q[:, :, 0]).half()))
    monkeypatch.setattr(module, "prepare_qli_query", quantize)
    local = query[shard.rows]
    ids = local[:, :1, :1].int()
    qli = Mock(return_value=(ids, None))
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "quant_lightning_indexer", qli, raising=False)
    gathered = torch.full((shard.gather_rows * tp, 1, 1), -1, dtype=torch.int32)
    gathered[shard.restore] = query[:, :1, :1].int()
    gather = Mock(return_value=(gathered, None))
    monkeypatch.setattr(indexer_tp, "all_gather_async", gather)
    module.qsa_select_paged_tokens_lightning_v2(query, cache, other, 2048, 4)

    quantize.assert_called_once()
    torch.testing.assert_close(quantize.call_args.args[0], local)
    (codes, key, weights, scales, key_scales, topk), kw = qli.call_args
    torch.testing.assert_close(codes, local.to(torch.int8))
    torch.testing.assert_close(scales, local[:, :, 0].half())
    assert weights.shape == scales.shape and topk == 512
    assert key.data_ptr() == cache.data_ptr() and key_scales.shape == (66, 32, 1)
    assert kw["metadata"] is schedule.return_value
    for name in ("cu_seqlens_q", "seqused_k", "cmp_residual_k", "max_seqlen_q", "quant_mode", "mask_mode"):
        torch.testing.assert_close(kw[name], meta[name])
    last = shard.rows[kw["cu_seqlens_q"][1:] - 1]
    torch.testing.assert_close(kw["block_table"], table[metadata.token_to_req[last]])
    torch.testing.assert_close(4 * kw["seqused_k"] + kw["cmp_residual_k"], metadata.logical_positions[last].int() + 1)
    torch.testing.assert_close(gather.call_args.args[0], gathered.chunk(tp)[rank])
    torch.testing.assert_close(packing.pack_qsa_group_indices_npu.call_args.args[0], query[:, 0, :1].int())

    # Reusing the same metadata for mixed prefill/decode must restore full-batch tiling.
    mixed, _ = _prefill_plan(sizes, [3, 65], [True, False])
    adapter._prepare_lightning(layer, other, full_graph=False, request_plan=mixed, prepared_this_step=step)
    assert other.qsa_tp_indexer is None
    assert schedule.call_count == 2
    torch.testing.assert_close(schedule.call_args.kwargs["cu_seqlens_q"], metadata.query_start_loc)
    assert schedule.call_args.kwargs["max_seqlen_q"] == max(sizes)


@pytest.mark.parametrize(
    "sizes,history,phases",
    [
        ([4095], [0], [True]),
        ([2048, 2048], [0, 0], [True, True]),
        ([1024, 1024, 1024, 1024], [0] * 4, [True] * 4),
        ([4096, 5], [0, -1], [True, True]),
        ([8191, 1], [16384, 32], [True, False]),
        ([4096], [4096], [False]),
    ],
)
def test_tp_indexer_rejects_short_or_decode_batches(sizes, history, phases):
    from vllm_ascend.models.qwen4_exp.indexer_tp import prepare_tp_indexer

    plan, table = _prefill_plan(sizes, history, phases)
    group = SimpleNamespace(world_size=4, rank_in_group=0)
    assert prepare_tp_indexer(plan, table, sum(sizes), group, 4, 128, 512, 4) is None


def test_tp_prefill_gate_uses_max_query_length_not_total_rows():
    from vllm_ascend.models.qwen4_exp.indexer_tp import prepare_tp_indexer

    group = SimpleNamespace(world_size=4, rank_in_group=0)

    def eligible(sizes, history):
        plan, table = _prefill_plan(sizes, history)
        return prepare_tp_indexer(plan, table, sum(sizes), group, 4, 128, 512, 4) is not None

    assert not eligible([4095], [0])
    assert not eligible([2048, 2048], [0, 0])
    assert not eligible([1024, 1024, 1024, 1024], [117376, 0, 0, 0])
    assert eligible([4096], [0])
    assert eligible([4096], [117376])
    assert eligible([256, 4096], [16128, 0])


def test_tp_prefill_gate_accepts_hardware_threshold_override():
    from vllm_ascend.models.qwen4_exp.indexer_tp import prepare_tp_indexer

    group = SimpleNamespace(world_size=4, rank_in_group=0)

    def eligible(sizes, min_query_len):
        plan, table = _prefill_plan(sizes, [0] * len(sizes))
        return prepare_tp_indexer(
            plan, table, sum(sizes), group, 4, 128, 512, 4, min_query_len=min_query_len
        ) is not None

    assert not eligible([4096], 6144)
    assert not eligible([6143], 6144)
    assert eligible([6144], 6144)
    assert eligible([4096, 6144], 6144)


@pytest.mark.parametrize("tp,heads,rows", [(1, 4, 4096), (8, 4, 8192), (4, 8, 4096), (4, 4, 4095)])
def test_tp_indexer_rejects_unsupported_geometry(tp, heads, rows):
    from vllm_ascend.models.qwen4_exp.indexer_tp import prepare_tp_indexer

    plan, table = _prefill_plan([4096], [16384])
    group = SimpleNamespace(world_size=tp, rank_in_group=0)
    assert prepare_tp_indexer(plan, table, rows, group, heads, 128, 512, 4) is None


@pytest.mark.parametrize(
    "sizes,history,world_size",
    [
        ([4096], [0], 4),
        ([4096, 1], [0, 0], 2),
        ([256, 7168], [130816, 117376], 4),
        ([2560, 31, 1281, 975, 4101], [4096, 117964, 16384, 0, 2], 4),
    ],
)
def test_tp_indexer_restores_causal_rows_and_gathers_the_whole_batch(selector, monkeypatch, sizes, history, world_size):
    from vllm_ascend.models.qwen4_exp import indexer_tp

    module, bindings, packing, _ = selector
    plan, table = _prefill_plan(sizes, history)
    rows = sum(sizes)
    ids = torch.arange(rows, dtype=torch.int32)
    query = ids[:, None, None]
    weights = torch.ones(rows, 4)
    expected_req = torch.repeat_interleave(table[:, 0], torch.tensor(sizes))
    visible = torch.cat([torch.arange(n) + start + 1 for n, start in zip(sizes, history)])

    def select(q, k, w, topk, **kw):
        assert kw.get("metadata") is None
        # Encode the causal mask and the request's physical page in the result.
        lengths = kw["seqused_k"] * 4 + kw["cmp_residual_k"]
        widths = kw["cu_seqlens_q"].diff()
        assert torch.all(widths > 0)
        assert q.shape[0] == w.shape[0] == widths.sum()
        ends = torch.cat([torch.arange(end - width + 1, end + 1) for end, width in zip(lengths, widths)])
        page = torch.repeat_interleave(kw["block_table"][:, 0], widths)
        return torch.stack((q[:, 0, 0], ends, page), dim=1).unsqueeze(1), None

    bindings.lightning_indexer_v2.side_effect = select
    packing.pack_qsa_group_indices_npu.side_effect = None
    plans = []
    gathered_inputs = []
    cap = (rows + world_size - 1) // world_size
    for rank in range(world_size):
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank)
        tp = indexer_tp.prepare_tp_indexer(plan, table, rows, group, 4, 128, 512, 4)
        assert tp is not None
        assert tp.rows.dtype == tp.restore.dtype == torch.int32
        assert tp.rows.untyped_storage().data_ptr() == tp.restore.untyped_storage().data_ptr()
        part = tp.select_local(query, table, weights, 512)
        assert cap - 1 <= part.shape[0] <= cap
        gathered_inputs.append(torch.nn.functional.pad(part, (0, 0, 0, 0, 0, cap - len(part)), value=-1))
        plans.append(tp)
    bindings.lightning_indexer_v2_metadata.assert_not_called()
    bindings.lightning_indexer_v2.reset_mock()

    inputs = _inputs()
    inputs.update(query=query, out=None)
    metadata = inputs["attn_metadata"]
    metadata.block_table = table
    metadata.token_to_req = expected_req
    metadata.logical_positions = visible - 1
    metadata.seq_lens = torch.tensor(sizes, dtype=torch.int32) + torch.tensor(history, dtype=torch.int32)
    metadata.query_start_loc = torch.tensor([0, *sizes]).cumsum(0)
    metadata.num_actual_tokens = rows
    for rank, tp in enumerate(plans):
        gather = Mock(return_value=(torch.cat(gathered_inputs), None))
        monkeypatch.setattr(indexer_tp, "all_gather_async", gather)
        metadata.qsa_tp_indexer = tp
        module.qsa_select_paged_tokens_lightning_v2(**inputs)
        result = packing.pack_qsa_group_indices_npu.call_args.args[0]
        gather.assert_called_once()
        torch.testing.assert_close(gather.call_args.args[0], gathered_inputs[rank])
        assert gather.call_args.kwargs["async_op"] is False
        torch.testing.assert_close(result, torch.stack((ids, visible, expected_req), dim=1))
    assert bindings.lightning_indexer_v2.call_count == world_size
    bindings.lightning_indexer_v2_metadata.assert_not_called()
