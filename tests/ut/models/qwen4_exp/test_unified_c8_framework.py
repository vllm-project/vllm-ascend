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
    QSAStaticInt8VParameters,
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


def test_int8_recipe_is_recognized_but_rejected_before_allocation():
    prefix = "model.layers.0.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    fmt = resolve_qsa_kv_cache_format(SimpleNamespace(), quant, prefix, effective_cache_dtype="auto")
    indexer = resolve_qsa_indexer_format(quant, prefix, main_format=fmt)
    assert fmt is QSAKVCacheFormat.INT8_C8
    assert indexer is QSAIndexerFormat.INT8_DYNAMIC
    with pytest.raises(NotImplementedError, match="A2/A3 INT8"):
        qsa.validate_qsa_format_hardware_support(fmt, indexer)


def _make_qsa(monkeypatch, *, skip=False, head_dim=256):
    prefix = "model.layers.0.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_FP8_DYNAMIC",
        }
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="mxfp8", block_size=256, kv_cache_dtype_skip_layers=["0"] if skip else []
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
        self.head_dim = head_dim
        self.num_kv_heads = 1
        self.kv_cache_dtype = "auto"
        self.kv_cache_torch_dtype = torch.bfloat16
        self.impl = SimpleNamespace()
        self.indexer = qsa.upstream_qsa.QSAIndexer(prefix=f"{prefix}.indexer", quant_config=quant_config)

    monkeypatch.setattr(qsa.upstream_indexer.QSAIndexer, "__init__", init_indexer)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *args: None)
    layer = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=prefix, quant_config=quant)
    return layer, config


@pytest.mark.parametrize("skip", [False, True])
def test_qsa_construction_resolves_fp8_recipe_once(monkeypatch, skip):
    layer, config = _make_qsa(monkeypatch, skip=skip)
    assert config.cache_config.cache_dtype == "mxfp8"
    assert layer.qsa_kv_format is (QSAKVCacheFormat.BF16 if skip else QSAKVCacheFormat.MXFP8_C8)
    assert layer.indexer.qsa_indexer_format is (QSAIndexerFormat.BF16 if skip else QSAIndexerFormat.FP8_E4M3)
    if hasattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "get_kv_cache_config"):
        spec = layer.get_kv_cache_config(config).spec
        if skip:
            assert spec.dtype == torch.bfloat16 and not isinstance(spec, QSAMXFP8Spec)
        else:
            assert isinstance(spec, QSAMXFP8Spec)
            assert spec == layer.get_kv_cache_spec(config)
            assert not spec.supports_layerwise_reuse
    cache = layer.indexer.compressed_key_cache
    assert (cache.dtype, cache.head_size) == ((torch.bfloat16, 128) if skip else (torch.uint8, 132))


def test_native_fa_mapping_is_layer_local():
    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    config = AscendModelSlimConfig({"fa_quant_type": "FAKQuant"})
    config.register_native_fa_parameters("model.layers.0.self_attn")
    mapper = config.get_cache_scale_mapper()
    for suffix in ("fa_v.scale", "fa_v.offset"):
        native = f"model.layers.0.self_attn.{suffix}"
        assert mapper.map_name(native) == native
        legacy = f"model.layers.1.self_attn.mla_attn.mla_attn.{suffix}"
        assert mapper.map_name(f"model.layers.1.self_attn.{suffix}") == legacy
        assert mapper.map_name(legacy) == legacy


def _three_block_config(groups):
    cache = SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
    budget = 3 * get_qwen4_exp_pool_bytes_per_block(groups)
    config = get_qwen4_exp_kv_cache_config(SimpleNamespace(cache_config=cache), groups, budget)
    assert config is not None and config.num_blocks == 3
    return config


@pytest.mark.parametrize("head_dim", [192, 256])
def test_a5_mxfp8_scale_regions_and_mooncake_views(monkeypatch, head_dim) -> None:
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, head_dim=head_dim)
    groups[0].kv_cache_spec = layer.get_kv_cache_spec(config)
    if head_dim == 256:
        groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    config = _three_block_config(groups)
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks, vs = caches[name]
        assert k.dtype == v.dtype == torch.float8_e4m3fn
        assert ks.shape == (6, 128, 1, head_dim // 32)
        assert vs.shape == (6, 2, 1, head_dim * 2)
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
    assert layout.region("qsa_k_scale").page_size_bytes == 256 * head_dim // 32


def test_a2_a3_int8_c8_layout(monkeypatch) -> None:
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
    config = _three_block_config(groups)
    _, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks = caches[name]
        assert k.dtype == v.dtype == torch.int8
        assert ks.dtype == torch.float32 and ks.shape == (6, 1, 128)
        int8_spec.validate_head_major_scale_page(ks)
    for name in groups[2].layer_names:
        codes, scales = qsa_int8_c8_indexer_cache_views(caches[name])
        assert codes.shape == (6, 32, 1, 128) and codes.dtype == torch.int8
        assert scales.shape == (6, 32, 1) and scales.dtype == torch.float16

    v_params = QSAStaticInt8VParameters(total_heads=2, dim=256, tp_size=2, tp_rank=1)
    v_params.load_scale(v_params.scale, torch.linspace(0.1, 1.0, 512, dtype=torch.float32))
    v_params.load_offset(v_params.offset, torch.zeros(512, dtype=torch.int8))
    v_params.process_weights_after_loading()
    assert v_params.scale.shape == (1, 256)


def test_mixed_qsa_cache_keeps_c8_stride_and_private_bf16_pages(monkeypatch) -> None:
    groups = _groups()
    layer, config = _make_qsa(monkeypatch)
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
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    assert layout.slot_backing_size == all_c8.slot_backing_size
    assert len(caches[main.layer_names[0]]) == 4
    for name in main.layer_names[1:]:
        key, value = caches[name]
        assert key.dtype == value.dtype == torch.bfloat16

    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: object())
    with pytest.raises(ValueError, match="layerwise cache reuse"):
        _allocate_mrv2_kv_cache(config, monkeypatch)


@pytest.mark.parametrize("head_dim", [192, 256])
def test_mxfp8_v_scale_bind_reload_and_wake(monkeypatch, head_dim):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda self: None)
    owner, _ = _make_qsa(monkeypatch, head_dim=head_dim)
    with pytest.raises(ValueError, match="static E8M0"):
        owner.process_weights_after_loading()
    scale = owner.attn.v_cache_scale
    channels = (torch.arange(head_dim) % 8 + 120).to(torch.uint8)
    scale.copy_(channels)
    owner.process_weights_after_loading()
    cache = torch.empty(6, 2, 1, head_dim * 2, dtype=torch.uint8)
    expected = channels.repeat_interleave(2).expand_as(cache)
    owner.bind_kv_cache((torch.empty(1), torch.empty(1), torch.empty(1), cache))
    assert torch.equal(cache, expected)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_cache_config = SimpleNamespace(num_blocks=3)
    runner.compilation_config = SimpleNamespace(static_forward_context={"gbsa": owner})
    runner._fill_c8_mxfp_v_scale_caches()
    assert not runner._c8_mxfp_v_scale_caches[0].refill_on_reuse
    reciprocal = owner.v_cache_scale_reciprocal
    before = reciprocal.clone()
    scale.add_(1)
    runner.refresh_c8_mxfp_v_scale_cpu_copies(kv_resident=True)
    assert reciprocal.data_ptr() == owner.v_cache_scale_reciprocal.data_ptr()
    assert torch.equal(reciprocal, before / 2)
    assert torch.equal(cache, expected + 1)

    # A weights-only wake must defer page writes until the KV pool is mapped.
    cache.zero_()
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
    builder._prepare_request_layout(layer, meta, {"raw": side})
    pages.assert_called_once()
    assert pages.call_args.args[4] is side.seq_lens

    meta.qsa_dense_page_layouts = {}
    layer.indexer.token_topk = 32
    builder._prepare_request_layout(layer, meta, {"raw": side})
    assert meta.qsa_dense_page_layouts
