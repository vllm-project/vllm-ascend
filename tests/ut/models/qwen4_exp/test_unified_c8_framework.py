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
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import collect_configured_register_regions
from vllm_ascend.models.qwen4_exp import qsa, union_layout
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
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


def test_int8_recipe_is_recognized_but_rejected_before_allocation():
    prefix = "model.layers.0.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_dtype_skip_layers=[]))
    fmt = resolve_qsa_kv_cache_format(quant, prefix, effective_cache_dtype="auto")
    indexer = resolve_qsa_indexer_format(quant, prefix, main_format=fmt)
    assert fmt is QSAKVCacheFormat.INT8_C8
    assert indexer is QSAIndexerFormat.INT8_DYNAMIC
    with pytest.raises(NotImplementedError, match="A2/A3 INT8"):
        qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=prefix, quant_config=quant)


def _make_qsa(monkeypatch, *, cache_dtype="mxfp8", draft=False, heads=1):
    prefix = "model.mtp.layers.48.self_attn" if draft else "model.layers.0.self_attn"
    mxfp = "MXFP4" if cache_dtype == "mxfp4" else "MXFP8"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": f"QK_{mxfp}_DYNAMIC_V_{mxfp}_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_MXFP4_DYNAMIC" if cache_dtype == "mxfp4" else "QK_FP8_DYNAMIC",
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


@pytest.mark.parametrize(
    "cache_dtype,payload_dtype,storage_width", [("mxfp8", torch.float8_e4m3fn, 256), ("mxfp4", torch.uint8, 128)]
)
def test_a5_mxfp_scale_regions_and_mooncake_views(monkeypatch, cache_dtype, payload_dtype, storage_width):
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, cache_dtype=cache_dtype)
    groups[0].kv_cache_spec = layer.get_kv_cache_spec(config)
    groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    config = _three_block_config(groups)
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks, vs = caches[name]
        assert k.dtype == v.dtype == payload_dtype
        assert k.shape == v.shape == (6, 128, 1, storage_width)
        assert not k.is_contiguous() and not v.is_contiguous()
        assert k.stride(0) == v.stride(0) >= 2 * k[0].numel()
        assert v.data_ptr() == k.data_ptr() + k[0].numel()
        assert k[2].data_ptr() - k.data_ptr() == layout.region("r0").block_stride
        assert ks.shape == (6, 128, 1, 8)
        assert vs.shape == (6, 2, 1, 512)
        assert ks.is_contiguous() and vs.is_contiguous()
    name = groups[0].layer_names[0]
    _, receiver, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    # Block 0 on the receiver belongs to GDN while the target QSA pages 4/5
    # map to manager block 2. The transfer must not overwrite block 0.
    conv, ssm = receiver[groups[3].layer_names[0]]
    conv[0].fill_(7)
    ssm[0].fill_(9)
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
    assert torch.all(conv[0] == 7) and torch.all(ssm[0] == 9)


def test_mxfp4_thirteen_subpages_share_one_gdn_block(monkeypatch):
    # TP4/MTP3 on 950: 13 packed kernel pages share the physical stride of
    # one 30 KiB conv + 768 KiB SSM manager block.
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, cache_dtype="mxfp4")
    groups[0].kv_cache_spec = replace(layer.get_kv_cache_spec(config), block_size=1664)
    groups[2].kv_cache_spec = replace(groups[2].kv_cache_spec, block_size=1664)
    groups[3].kv_cache_spec = replace(
        groups[3].kv_cache_spec, shapes=((6, 2560), (12, 128, 128)), dtypes=(torch.bfloat16, torch.float32)
    )
    layout = build_qwen4_kv_cache_layout(groups, num_blocks=2)
    assert layout is not None
    backing = torch.full((layout.backing_size,), 0x35, dtype=torch.uint8)
    name = groups[0].layer_names[0]
    key, value, k_scale, v_scale = layout.bind_owner_views(
        name, backing, 128, 128, layerwise_reuse=False, kv_cache_layout="NHD"
    )
    assert key.shape == value.shape == (26, 128, 1, 128)
    assert key.stride(0) == value.stride(0) == 62976
    assert key[13].data_ptr() - key[0].data_ptr() == layout.region("r0").block_stride == 818688
    assert value.data_ptr() - key.data_ptr() == 16384
    assert k_scale.is_contiguous() and v_scale.is_contiguous()
    for page in (0, 12, 13, 25):
        key[page].fill_(0x12)
        value[page].fill_(0x34)
    expected = torch.full_like(backing, 0x35)
    for page in (0, 12, 13, 25):
        start = page * 62976
        expected[start : start + 16384] = 0x12
        expected[start + 16384 : start + 32768] = 0x34
    assert torch.equal(backing, expected)


@pytest.mark.parametrize("cache_dtype,heads,kv_cache_layout", [("mxfp8", 2, "HND"), ("mxfp4", 1, "NHD")])
def test_mixed_qsa_cache_keeps_mxfp_stride_and_private_bf16_pages(monkeypatch, cache_dtype, heads, kv_cache_layout):
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, cache_dtype=cache_dtype, heads=heads)
    main = groups[0]
    bf16 = replace(main.kv_cache_spec, head_size=256, head_size_v=256)
    specs = dict.fromkeys(main.layer_names, layer.get_kv_cache_spec(config))
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs.copy()))
    all_mxfp = build_qwen4_kv_cache_layout(groups, num_blocks=3)
    assert all_mxfp is not None
    for name in main.layer_names[1:]:
        specs[name] = bf16
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs))
    config = _three_block_config(groups)
    monkeypatch.setattr(config, "kv_cache_layout", kv_cache_layout, raising=False)
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    k, v, ks, vs = caches[main.layer_names[0]]
    if cache_dtype == "mxfp8":
        assert k.shape == v.shape == (6, 2, 128, 256)
        assert ks.shape == (6, 2, 128, 8)
        assert vs.shape == (6, 2, 2, 512)
    else:
        assert k.shape == v.shape == (6, 128, 1, 128)
        assert ks.shape == (6, 128, 1, 8)
        assert vs.shape == (6, 2, 1, 512)
    assert layout.slot_backing_size == all_mxfp.slot_backing_size
    token_axis = 2 if kv_cache_layout == "HND" else 1
    for name in main.layer_names[1:]:
        key, value = caches[name]
        assert key.shape[token_axis] == value.shape[token_axis] == 128
        assert key.dtype == value.dtype == torch.bfloat16

    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: object())
    with pytest.raises(ValueError, match="layerwise cache reuse"):
        _allocate_mrv2_kv_cache(config, monkeypatch)


def test_c4_skipped_draft_uses_dense_indexer_banks_without_an_unused_shared_slot(monkeypatch):
    groups = _groups()
    block_size = 1792
    target_sources = [f"model.layers.{layer}.self_attn" for layer in range(3, 48, 4)]
    draft_source = "model.mtp.layers.48.self_attn"
    sources = [*target_sources, draft_source]
    layer, config = _make_qsa(monkeypatch, cache_dtype="mxfp4")
    target_main = replace(layer.get_kv_cache_spec(config), block_size=block_size)
    draft_main = replace(groups[0].kv_cache_spec, block_size=block_size, head_size=256, head_size_v=256)
    raw = replace(groups[1].kv_cache_spec, head_size=140)
    draft_indexer = replace(groups[2].kv_cache_spec, block_size=block_size, head_size=128)
    target_indexer = replace(draft_indexer, head_size=68, dtype=torch.uint8)
    specs = {f"{source}.attn": target_main for source in target_sources}
    specs[f"{draft_source}.attn"] = draft_main
    specs.update({f"{source}.indexer.compressed_key_cache": target_indexer for source in target_sources})
    specs[f"{draft_source}.indexer.compressed_key_cache"] = draft_indexer
    composite = UniformTypeKVCacheSpecs.from_specs(specs)
    assert composite is not None
    gdn = replace(
        groups[3].kv_cache_spec,
        block_size=141312,
        shapes=((6, 5120), (24, 128, 128)),
    )
    gdn_layers = [f"model.layers.{i}.linear_attn" for i in range(48) if i % 4 != 3]
    groups = [
        replace(groups[0], layer_names=list(specs), kv_cache_spec=composite),
        replace(groups[1], layer_names=[f"{source}.indexer.raw_key_cache" for source in sources], kv_cache_spec=raw),
        *(replace(groups[3], layer_names=gdn_layers[i::3], kv_cache_spec=gdn) for i in range(3)),
        replace(groups[4], kv_cache_spec=replace(groups[4].kv_cache_spec, shapes=((122880,),))),
    ]

    # Match a 48-layer, D256, 1792-token pool with one BF16 MTP QSA layer.
    # Only the compact BF16 banks are added; the target and GDN share 12 slots.
    per_block = get_qwen4_exp_pool_bytes_per_block(groups)
    assert per_block == 13_127_104
    cache = SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
    plan = get_qwen4_exp_kv_cache_config(SimpleNamespace(cache_config=cache), groups, 2 * per_block)
    assert plan is not None and plan.num_blocks == 2
    layout = build_qwen4_kv_cache_layout(groups, plan.num_blocks)
    assert layout is not None and layout.slot_count == 12
    assert layout.region("r0").block_stride == 849_408
    assert layout.region("r5").page_size_bytes == 30_464

    backings = layout.allocate_backing(lambda size: torch.empty(size, dtype=torch.uint8))
    caches = {
        name: layout.bind_owner_views(name, backing, 128, 128, layerwise_reuse=False, kv_cache_layout="NHD")
        for name, backing in backings.items()
    }
    target_key, target_scales = caches[f"{target_sources[-1]}.indexer.compressed_key_cache"]
    draft_key = caches[f"{draft_source}.indexer.compressed_key_cache"]
    assert target_key.shape == (28, 32, 1, 64) and target_key.is_contiguous()
    assert target_scales.shape == (28, 32, 1, 2, 2) and target_scales.is_contiguous()
    assert draft_key.shape == (28, 32, 1, 128) and draft_key.is_contiguous()
    assert target_scales.data_ptr() + target_scales.numel() <= draft_key.data_ptr()
    registered = collect_configured_register_regions(plan, caches)
    assert len(registered.ptrs) == 2
    assert registered.logical_total_bytes == 2 * per_block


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
