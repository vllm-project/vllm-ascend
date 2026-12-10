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
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.models.qwen4_exp import c8_formats, qsa, union_layout
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAInt8C8Spec,
    QSAKVCacheFormat,
    QSAMXFP8Spec,
    qsa_int8_c8_indexer_cache_views,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    build_qwen4_kv_cache_layout,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


def test_int8_recipe_is_recognized_and_validated(monkeypatch):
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

    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    a3_caps = {HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION, HardwareCapability.NATIVE_INT8_SPARSE}
    a5_caps = {HardwareCapability.INDEXER_QUANT_CACHE}
    a3_profile = SimpleNamespace(supports=lambda cap: cap in a3_caps, supports_weight_format=lambda wf: False)
    a5_profile = SimpleNamespace(
        supports=lambda cap: cap in a5_caps,
        supports_weight_format=lambda wf: wf is WeightFormat.MXFP8,
    )

    monkeypatch.setattr(c8_formats, "get_current_hardware_profile", lambda: a3_profile)
    qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.INT8_C8, QSAIndexerFormat.INT8_DYNAMIC)
    with pytest.raises(ValueError, match="MXFP8"):
        qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.MXFP8_C8, QSAIndexerFormat.BF16)
    with pytest.raises(ValueError, match="INDEXER_QUANT_CACHE"):
        qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.BF16, QSAIndexerFormat.FP8_E4M3)

    monkeypatch.setattr(c8_formats, "get_current_hardware_profile", lambda: a5_profile)
    qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.MXFP8_C8, QSAIndexerFormat.FP8_E4M3)
    with pytest.raises(ValueError, match="INT8 sparse attention"):
        qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.INT8_C8, QSAIndexerFormat.BF16)
    with pytest.raises(ValueError, match="INT8 sparse indexer"):
        qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.BF16, QSAIndexerFormat.INT8_DYNAMIC)


def test_int8_skip_layers_and_hisparse_guard(monkeypatch):
    def init_indexer(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.index_head_dim = 128
        self.index_n_heads = 4
        self.raw_key_cache = SimpleNamespace()
        self.compressed_key_cache = SimpleNamespace(dtype=torch.bfloat16, head_size=128)

    def init_attention(self, *, prefix, quant_config, **kwargs):
        torch.nn.Module.__init__(self)
        self.head_dim = 256
        self.num_kv_heads = 1
        self.total_num_kv_heads = 2
        self.kv_cache_dtype = "auto"
        self.kv_cache_torch_dtype = torch.bfloat16
        self.attn_backend = qsa.AscendQSABackend
        self.impl = SimpleNamespace()
        self.indexer = qsa.upstream_qsa.QSAIndexer(prefix=f"{prefix}.indexer", quant_config=quant_config)

    monkeypatch.setattr(qsa.upstream_indexer.QSAIndexer, "__init__", init_indexer)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *args: None)
    monkeypatch.setattr(qsa, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(qsa, "get_tensor_model_parallel_rank", lambda: 0)

    target_prefix = "model.layers.0.self_attn"
    draft_prefix = "model.mtp.layers.48.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{target_prefix}.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            f"{target_prefix}.indexer.quant_type": "QK_INT8_DYNAMIC",
            f"{draft_prefix}.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            f"{draft_prefix}.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=256, kv_cache_dtype_skip_layers=["48"]),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace(model_type="qwen4_exp")),
    )
    target = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=target_prefix, quant_config=quant)
    draft = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=draft_prefix, quant_config=quant)

    assert target.qsa_kv_format is QSAKVCacheFormat.INT8_C8
    assert target.kv_cache_torch_dtype == torch.int8
    assert target.indexer.qsa_indexer_format is QSAIndexerFormat.INT8_DYNAMIC
    assert hasattr(target, "fa_v")

    assert draft.qsa_kv_format is QSAKVCacheFormat.BF16
    assert draft.kv_cache_torch_dtype == torch.bfloat16
    assert draft.indexer.qsa_indexer_format is QSAIndexerFormat.BF16
    assert not hasattr(draft, "fa_v")

    hisparse_cfg = SimpleNamespace(
        cache_config=config.cache_config,
        attention_config=SimpleNamespace(hisparse_config=object()),
        parallel_config=config.parallel_config,
        model_config=config.model_config,
    )
    with pytest.raises(NotImplementedError, match="HiSparse"):
        qsa.AscendQwen4ExpQSAAttention(vllm_config=hisparse_cfg, prefix=target_prefix, quant_config=quant)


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
    per_block = get_qwen4_exp_pool_bytes_per_block(groups)
    assert per_block is not None
    budget = 3 * per_block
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


def test_a2_a3_int8_c8_layout_and_mixed_bf16_hnd_draft(monkeypatch) -> None:
    groups = _groups()
    int8_spec = QSAInt8C8Spec(
        block_size=256,
        num_kv_heads=1,
        head_size=256,
        head_size_v=256,
        dtype=torch.int8,
    )
    groups[0].kv_cache_spec = int8_spec
    groups[2].kv_cache_spec = replace(groups[2].kv_cache_spec, dtype=torch.int8, head_size=132)
    groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    config = _three_block_config(groups)
    _, caches, all_int8_layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks = caches[name]
        assert k.dtype == v.dtype == torch.int8
        assert k.shape[1:3] == (128, 1)
        assert ks.dtype == torch.float32 and ks.shape == (6, 1, 128, 1)
        int8_spec.validate_head_major_scale_page(ks)
    name = groups[0].layer_names[0]
    _, receiver, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    for tag, (src, dst) in enumerate(zip(caches[name], receiver[name], strict=True), start=1):
        shape = MooncakeBaseConnectorWorker._get_transfer_block_shape(int8_spec, src)
        assert shape[0] == 1 and len(shape) == 3
        page_bytes = src[0].numel() * src.element_size()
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
    for name in groups[2].layer_names:
        codes, scales = qsa_int8_c8_indexer_cache_views(caches[name])
        assert codes.shape == (6, 32, 1, 128) and codes.dtype == torch.int8
        assert scales.shape == (6, 32, 1) and scales.dtype == torch.float16

    # Verify mixed INT8 C8 target (NHD) + skipped BF16 draft (HND) keeps C8 stride.
    mixed_groups = _groups()
    mixed_groups[3].kv_cache_spec = replace(mixed_groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    main = mixed_groups[0]
    bf16 = replace(main.kv_cache_spec, head_size=256, head_size_v=256)
    specs: dict[str, Any] = dict.fromkeys(main.layer_names, int8_spec)
    for name in main.layer_names[1:]:
        specs[name] = bf16
    mixed_groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs))
    mixed_groups[2].kv_cache_spec = replace(mixed_groups[2].kv_cache_spec, dtype=torch.int8, head_size=132)
    mixed_cfg = _three_block_config(mixed_groups)
    monkeypatch.setattr(mixed_cfg, "kv_cache_layout", "HND", raising=False)
    _, mixed_caches, mixed_layout = _allocate_mrv2_kv_cache(mixed_cfg, monkeypatch)
    assert mixed_layout.slot_backing_size == all_int8_layout.slot_backing_size
    assert len(mixed_caches[main.layer_names[0]]) == 3
    assert mixed_caches[main.layer_names[0]][0].shape[1:3] == (128, 1)
    for name in main.layer_names[1:]:
        key, value = mixed_caches[name]
        assert key.shape[2] == value.shape[2] == 128
        assert key.dtype == value.dtype == torch.bfloat16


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
