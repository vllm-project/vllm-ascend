# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen3.8 unified C8 architecture, A5 MXFP8 backend, and A2/A3 INT8 contracts."""

import ctypes
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
import torch

from tests.ut.models.test_qwen4_exp_cache_config import _allocate_mrv2_kv_cache, _groups
from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.models.qwen4_exp import qsa, union_layout
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAInt8C8Spec,
    QSAKVCacheFormat,
    QSAMXFP8Spec,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    build_qwen4_kv_cache_layout,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


def test_int8_recipe_is_recognized_and_requires_a3_support(monkeypatch):
    prefix = "model.layers.0.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    fmt = resolve_qsa_kv_cache_format(quant, prefix, effective_cache_dtype="auto")
    indexer = resolve_qsa_indexer_format(quant, prefix, main_format=fmt)
    assert fmt is QSAKVCacheFormat.INT8_C8
    assert indexer is QSAIndexerFormat.INT8_DYNAMIC
    from vllm_ascend.models.qwen4_exp import c8_formats

    monkeypatch.setattr(c8_formats.torch, "npu", SimpleNamespace(is_available=lambda: True), raising=False)
    monkeypatch.setattr(c8_formats, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: False))
    with pytest.raises(ValueError, match="Ascend A3"):
        c8_formats.validate_qsa_format_hardware_support(fmt, indexer)
    monkeypatch.setattr(c8_formats, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: True))
    c8_formats.validate_qsa_format_hardware_support(fmt, indexer)


def _make_qsa(monkeypatch, *, cache_dtype="mxfp8", draft=False, heads=1):
    prefix = "model.mtp.layers.48.self_attn" if draft else "model.layers.0.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_FP8_DYNAMIC",
        }
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype, block_size=256, kv_cache_dtype_skip_layers=["48"] if cache_dtype == "mxfp8" else []
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )

    def init_indexer(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.index_head_dim = 128
        self.raw_key_cache = SimpleNamespace()
        self.compressed_key_cache = SimpleNamespace(dtype=torch.bfloat16, head_size=128)

    def init_attention(self, *, prefix, quant_config, **kwargs):
        torch.nn.Module.__init__(self)
        self.head_dim = 256
        self.num_kv_heads = heads
        self.kv_cache_dtype = "auto"
        self.kv_cache_torch_dtype = torch.bfloat16
        self.attn_backend = qsa.AscendQSABackend
        self.impl = SimpleNamespace()
        self.indexer = qsa.upstream_qsa.QSAIndexer(prefix=f"{prefix}.indexer", quant_config=quant_config)

    monkeypatch.setattr(qsa.upstream_indexer.QSAIndexer, "__init__", init_indexer)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *args: None)
    layer = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=prefix, quant_config=quant)
    return layer, config


def test_bf16_qsa_cache_planning(monkeypatch):
    layer, config = _make_qsa(monkeypatch, cache_dtype="auto")
    config.compilation_config = SimpleNamespace(static_forward_context={"target": layer})
    spec = attn_utils_v2.get_kv_cache_spec(config)["target"]
    assert spec.dtype == torch.bfloat16 and not spec.is_draft
    assert spec.num_head_slots == 2 and spec.state_content_bytes == 256 * 2
    assert layer.get_kv_cache_spec(config).dtype == torch.bfloat16


def test_qsa_cache_planning_with_bf16_draft(monkeypatch):
    target, _ = _make_qsa(monkeypatch)
    draft, config = _make_qsa(monkeypatch, draft=True)
    draft.is_draft_layer = True
    config.compilation_config = SimpleNamespace(static_forward_context={"target": target, "draft": draft})
    specs = attn_utils_v2.get_kv_cache_spec(config)

    assert config.cache_config.cache_dtype == "mxfp8"
    assert target.qsa_kv_format is QSAKVCacheFormat.MXFP8_C8
    assert target.indexer.qsa_indexer_format is QSAIndexerFormat.FP8_E4M3
    assert isinstance(specs["target"], QSAMXFP8Spec)
    assert not specs["target"].supports_layerwise_reuse
    cache = target.indexer.compressed_key_cache
    assert (cache.dtype, cache.head_size) == (torch.uint8, 132)

    assert draft.qsa_kv_format is QSAKVCacheFormat.BF16
    assert draft.indexer.qsa_indexer_format is QSAIndexerFormat.BF16
    assert specs["draft"].is_draft and specs["draft"].dtype == torch.bfloat16
    assert not isinstance(specs["draft"], QSAMXFP8Spec)
    cache = draft.indexer.compressed_key_cache
    assert (cache.dtype, cache.head_size) == (torch.bfloat16, 128)


def _three_block_config(groups):
    cache = SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
    budget = 3 * get_qwen4_exp_pool_bytes_per_block(groups)
    config = get_qwen4_exp_kv_cache_config(SimpleNamespace(cache_config=cache), groups, budget)
    assert config is not None and config.num_blocks == 3
    return config


def test_a5_mxfp8_scale_regions_and_mooncake_views(monkeypatch) -> None:
    groups = _groups()
    layer, config = _make_qsa(monkeypatch)
    groups[0].kv_cache_spec = layer.get_kv_cache_spec(config)
    groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    config = _three_block_config(groups)
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks, vs = caches[name]
        assert k.dtype == v.dtype == torch.float8_e4m3fn
        assert ks.shape == (6, 128, 1, 8)
        assert vs.shape == (6, 2, 1, 512)
        assert ks.is_contiguous() and vs.is_contiguous()
    name = groups[0].layer_names[0]
    _, receiver, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    for tag, (src, dst) in enumerate(zip(caches[name], receiver[name], strict=True), start=1):
        shape = MooncakeBaseConnectorWorker._get_transfer_block_shape(groups[0].kv_cache_spec, src)
        page_bytes = src[0].numel() * src.element_size()
        assert shape[0] == 1
        stride = src.stride(0) * src.element_size()
        local: list[npt.NDArray[np.uint64]] = []
        remote: list[npt.NDArray[np.uint64]] = []
        lengths: list[npt.NDArray[np.uint64]] = []
        MooncakePullRecvingThread._append_block_transfer_addresses(
            MooncakePullRecvingThread._prepare_block_transfer_ranges([4, 5], [0, 1], coalesce=stride == page_bytes),
            dst.data_ptr(),
            src.data_ptr(),
            dst.stride(0) * dst.element_size(),
            stride,
            page_bytes,
            local,
            remote,
            lengths,
        )
        src[:2].view(torch.uint8).fill_(tag)
        for destinations, sources, sizes in zip(local, remote, lengths, strict=True):
            for dst_addr, src_addr, length in zip(destinations, sources, sizes, strict=True):
                ctypes.memmove(int(dst_addr), int(src_addr), int(length))
        assert torch.all(dst[4:6].view(torch.uint8) == tag)
    assert layout.region("qsa_k_scale").page_size_bytes == 256 * 8


def test_mixed_qsa_cache_keeps_c8_stride_and_private_bf16_pages(monkeypatch) -> None:
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, heads=2)
    main = groups[0]
    bf16 = replace(main.kv_cache_spec, head_size=256, head_size_v=256)
    specs = dict.fromkeys(main.layer_names, layer.get_kv_cache_spec(config))
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs.copy()))
    all_c8 = build_qwen4_kv_cache_layout(groups, num_blocks=3)
    assert all_c8 is not None
    for name in main.layer_names[1:]:
        specs[name] = bf16
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs))
    config = _three_block_config(groups)
    monkeypatch.setattr(config, "kv_cache_layout", "HND", raising=False)
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    k, v, ks, vs = caches[main.layer_names[0]]
    assert k.shape == v.shape == (6, 2, 128, 256)
    assert ks.shape == (6, 2, 128, 8)
    assert vs.shape == (6, 2, 2, 512)
    assert layout.slot_backing_size == all_c8.slot_backing_size
    for name in main.layer_names[1:]:
        key, value = caches[name]
        assert key.shape[2] == value.shape[2] == 128
        assert key.dtype == value.dtype == torch.bfloat16

    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: object())
    with pytest.raises(ValueError, match="layerwise cache reuse"):
        _allocate_mrv2_kv_cache(config, monkeypatch)


@pytest.mark.parametrize("hnd", [False, True])
def test_mxfp8_v_scale_bind_reload_and_wake(monkeypatch, hnd):
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda self: None)
    owner, _ = _make_qsa(monkeypatch, heads=2)
    with pytest.raises(ValueError, match="static E8M0"):
        owner.process_weights_after_loading()
    scale = owner.attn.v_cache_scale
    channels = (torch.arange(scale.numel()) % 11 + 120).to(torch.uint8)
    scale.copy_(channels)
    owner.process_weights_after_loading()
    cache = torch.zeros(6, 2, 2, 512, dtype=torch.uint8)
    key = torch.empty((6, 2, 128, 256) if hnd else (6, 128, 2, 256), device="meta")

    def packed(values):
        paired = values.view(2, owner.head_dim).repeat_interleave(2, dim=-1)
        return paired.unsqueeze(1 if hnd else 0).expand_as(cache)

    expected = packed(channels)
    context = {"gbsa": owner}
    bind_kv_cache_to_layers({"gbsa": (key, key, torch.empty(1), cache)}, context)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_cache_config = SimpleNamespace(num_blocks=3)
    runner.compilation_config = SimpleNamespace(static_forward_context=context)
    runner._fill_c8_mxfp_v_scale_caches()
    assert torch.equal(cache, expected)
    assert not runner._c8_mxfp_v_scale_caches[0].refill_on_reuse
    reciprocal = owner.v_cache_scale_reciprocal
    before = reciprocal.clone()
    scale.add_(1)
    scale[0] = 0
    runner.refresh_c8_mxfp_v_scale_cpu_copies(kv_resident=True)
    assert reciprocal.data_ptr() == owner.v_cache_scale_reciprocal.data_ptr()
    assert reciprocal[0] == 1 and torch.equal(reciprocal[1:], before[1:] / 2)
    updated = channels + 1
    updated[0] = 127
    assert torch.equal(cache, packed(updated))

    # A weights-only wake must defer page writes until the KV pool is mapped.
    cache.zero_()
    scale.zero_()
    runner.restore_c8_mxfp_scale_weights()
    assert torch.equal(scale, updated)
    # An explicitly loaded all-zero calibration is valid, unlike discarded memory.
    scale.zero_()
    runner.refresh_c8_mxfp_v_scale_cpu_copies(kv_resident=False)
    assert torch.all(reciprocal == 1)
    scale.copy_(channels)
    runner.refresh_c8_mxfp_v_scale_cpu_copies(kv_resident=False)
    assert torch.equal(reciprocal, before)
    assert torch.count_nonzero(cache) == 0
    scale.zero_()
    runner.restore_c8_mxfp_v_scale_caches()
    assert torch.equal(cache, expected)


def test_prefill_reuses_union_layout_only_for_request_supersets(monkeypatch):
    # The padded table exceeds the page budget, but its active columns fit.
    table = torch.zeros(20, 2048, dtype=torch.int32)
    lengths = torch.full((20,), 131072, dtype=torch.int32)
    common = SimpleNamespace(
        pcp_context=None,
        is_prefilling=torch.ones(20, dtype=torch.bool),
        query_start_loc_cpu=torch.linspace(0, 635, 21, dtype=torch.int32),
        num_actual_tokens=635,
        num_reqs=20,
        seq_lens_cpu_upper_bound=lengths,
    )
    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    layer, config = _make_qsa(monkeypatch)
    builder.kv_cache_spec = layer.get_kv_cache_spec(config)
    builder.vllm_config = SimpleNamespace(
        attention_config=config.attention_config,
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
    )
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda *a, **kw: SimpleNamespace(block_table=table, num_actual_tokens=635),
    )
    meta = builder.build(0, cast(Any, common))
    assert meta.qsa_step_union_active_cols == 1024
    assert meta.qsa_step_union_superset_ok
    meta.slot_mapping = torch.arange(635)
    rows = torch.zeros(635, dtype=torch.int32)
    side = SimpleNamespace(seq_lens=lengths.clone(), logical_positions=rows, token_to_req=rows)
    layer.kv_cache = (torch.empty(1024),)
    layer.indexer.raw_key_cache.prefix = "raw"
    layer.indexer.compress_ratio = 4
    layer.topk_indices_buffer = torch.empty(635, 515, dtype=torch.int32)
    pages = Mock(return_value=(rows[:1], rows, torch.zeros(1024, dtype=torch.int32), None))
    monkeypatch.setattr(union_layout, "prepare_union_pages", pages)

    # Sparse selections depend on the layer. Only request-level mappings can be shared.
    layer.indexer.token_topk = 32
    builder._prepare_request_layout(layer, meta, {"raw": side})
    pages.assert_not_called()
    layer.indexer.token_topk = 2048
    builder._prepare_request_layout(layer, meta, {"raw": side})
    # Forward must reuse the primed layout with the same active page bound.
    qsa._prepare_step_union_layout(meta, 1024, layer.topk_indices_buffer, rows, side.seq_lens, rows)
    pages.assert_called_once()
    assert pages.call_args.args[4] is side.seq_lens
    assert pages.call_args.kwargs["active_table_cols"] == 1024

    meta.qsa_dense_page_layouts = {}
    layer.indexer.token_topk = 32
    builder._prepare_request_layout(layer, meta, {"raw": side})
    assert meta.qsa_dense_page_layouts


def test_a3_int8_c8_backend_attention_union_and_draft_guard(monkeypatch) -> None:
    from vllm_ascend.models.qwen4_exp import int8_c8_backend as backend
    from vllm_ascend.models.qwen4_exp import qsa, union_layout
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan
    from vllm_ascend.ops.triton.qwen4_exp.union_cache import uses_request_superset_pages

    # 1. Short-prefill grouping heuristic bounds.
    plan = build_qsa_request_plan(torch.tensor([0, 1024], dtype=torch.int32), 1024, torch.tensor([True]))
    assert backend.int8_c8_prefill_kv_length(plan, 1024, torch.tensor([4096], dtype=torch.int32)) == 4096
    assert backend.int8_c8_prefill_kv_length(plan, 1024, torch.tensor([16384], dtype=torch.int32)) is None

    # 2. Active superset page bounds & cross-layer step_layouts cache on padded block_table.
    lengths_cpu = torch.tensor([131072] * 20, dtype=torch.int32)
    cols, superset_ok = union_layout.active_superset_page_bounds(lengths_cpu, 20, 1120)
    assert cols == 1024 and superset_ok is True
    padded_table = torch.zeros(20, 1120, dtype=torch.int32)
    large_indices = torch.zeros(635, 515, dtype=torch.int32)
    tiny_indices = torch.zeros(8, 515, dtype=torch.int32)
    assert uses_request_superset_pages(large_indices, padded_table, 0, superset_page_budget_ok=True) is True
    assert uses_request_superset_pages(tiny_indices, padded_table, 0, superset_page_budget_ok=True) is False

    # 3. Native INT8 GBSA request-batched dispatch honors cached used_q / has_visible.
    gbsa_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        backend,
        "prepare_qsa_gbsa_inputs",
        lambda idx, pos, lens, req, table, heads, cu_q=None, **kw: (
            torch.zeros(heads, idx.shape[0], 512, dtype=torch.int32),
            torch.ones(heads, idx.shape[0], dtype=torch.int32),
            lens,
            cu_q,
            table,
        ),
    )
    monkeypatch.setattr(
        backend,
        "quantize_qsa_query",
        lambda q: (torch.zeros(q.shape, dtype=torch.int8), torch.ones(q.shape[:2], dtype=torch.float32)),
    )
    monkeypatch.setattr(
        backend,
        "generic_block_sparse_attention",
        lambda *args, **kwargs: (gbsa_calls.append(kwargs) or torch.ones(args[0].shape, dtype=torch.bfloat16), None),
    )
    cu_q = torch.tensor([0, 2, 4], dtype=torch.int64)
    used_q = torch.tensor([2, 0], dtype=torch.int32)
    has_visible = torch.tensor([[[True]], [[True]], [[False]], [[False]]])
    out = torch.full((4, 2, 128), -1.0, dtype=torch.bfloat16)
    res = backend.qsa_int8_c8_attention(
        query=torch.zeros(4, 2, 128, dtype=torch.bfloat16),
        key_cache=torch.zeros(2, 128, 1, 128, dtype=torch.int8),
        value_cache=torch.zeros(2, 128, 1, 128, dtype=torch.int8),
        compact_indices=torch.zeros(4, 515, dtype=torch.int32),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        token_to_req=torch.tensor([0, 0, -1, -1], dtype=torch.int32),
        logical_positions=torch.tensor([14, 15, -1, -1], dtype=torch.int32),
        seq_lens=torch.tensor([16, 0], dtype=torch.int32),
        output=out,
        v_scale=torch.ones(1, 128, dtype=torch.float32),
        p_scale=torch.tensor([127.0], dtype=torch.float32),
        key_scales=torch.ones(2, 1, 128, dtype=torch.float32),
        prepared_metadata=torch.zeros(4, dtype=torch.int32),
        query_start_loc=cu_q,
        max_query_len=2,
        used_q=used_q,
        has_visible=has_visible,
    )
    assert len(gbsa_calls) == 1
    assert gbsa_calls[0]["seqused_q"] is used_q
    assert (res[:2] == 1.0).all()

    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = QSAInt8C8Spec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.int8)
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(ascend_qsa_enable_prefill_union=False), kv_transfer_config=None
    )
    assert builder.uses_c8_cache()
    # 4. Single-token eager/draft decode skips temporary qsa_request_cu_q.
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda self, *a, **k: SimpleNamespace(block_table=torch.zeros(2, 4, dtype=torch.int32), num_actual_tokens=2),
    )
    common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([False, False]),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_actual_tokens=2,
        num_reqs=2,
    )
    meta = builder.build(0, cast(Any, common))
    assert not hasattr(meta, "qsa_request_cu_q")

    # 5. Fused compress + RMSNorm + MRoPE + INT8 store contract accepts 132-byte INT8 indexer cache.
    from vllm_ascend.ops.triton.qwen4_exp.qsa import can_fuse_qsa_compress_norm_store

    raw_k = torch.zeros(4, 1, 128, dtype=torch.bfloat16)
    norm_w = torch.ones(128, dtype=torch.bfloat16)
    int8_comp_cache = torch.zeros(2, 128, 1, 132, dtype=torch.int8)
    assert can_fuse_qsa_compress_norm_store(raw_k, norm_w, int8_comp_cache) is True
