# SPDX-License-Identifier: Apache-2.0
"""Qwen QSA cache layout, weight loading and dispatch for C4 and C8."""

import ctypes
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, MambaSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.models.test_qwen4_exp_cache_config import _groups
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.attention.mxfp_v_scale import refresh_mxfp_v_scales, restore_mxfp_v_scales
from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, UniformTypeKVCacheSpecs
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.models.qwen4_exp import attention_dispatch, oscar, qsa, union_layout
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAKVCacheFormat,
    QSAMXFP4Spec,
    QSAMXFP8Spec,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.ops.triton.qwen4_exp import union_cache
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


def test_int8_recipe_is_recognized():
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
    assert fmt.gbsa_metadata == ("qsa_c8_gbsa_metadata", 7)
    assert indexer.quant_mode == 2


@pytest.mark.parametrize("recipe", [None, "QK_FP8_DYNAMIC", "QK_INT8_DYNAMIC"])
def test_c4_rejects_missing_or_incompatible_recipes(recipe):
    prefix = "model.layers.3.self_attn"
    checkpoint = "model.language_model.layers.3.self_attn"
    quant = SimpleNamespace(quant_description={})
    if recipe is not None:
        quant.quant_description[f"{checkpoint}.quant_type"] = recipe
        quant.quant_description[f"{checkpoint}.indexer.quant_type"] = recipe
    with pytest.raises(ValueError, match="QSA MXFP4"):
        resolve_qsa_kv_cache_format(quant, prefix, effective_cache_dtype="mxfp4")

    quant.quant_description[f"{checkpoint}.quant_type"] = "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"
    fmt = resolve_qsa_kv_cache_format(quant, prefix, effective_cache_dtype="mxfp4")
    with pytest.raises(ValueError, match="QK_MXFP4_DYNAMIC"):
        resolve_qsa_indexer_format(quant, prefix, main_format=fmt)


def test_c4_skip_layer_bypasses_checkpoint_requirements():
    prefix = "model.mtp.layers.48.self_attn"
    cache = SimpleNamespace(kv_cache_dtype_skip_layers=["48"])
    fmt = resolve_qsa_kv_cache_format(None, prefix, effective_cache_dtype="mxfp4", cache_config=cache)
    assert fmt is QSAKVCacheFormat.BF16
    assert resolve_qsa_indexer_format(None, prefix, main_format=fmt, cache_config=cache) is QSAIndexerFormat.BF16


def _make_qsa(monkeypatch, *, cache_dtype="mxfp8", draft=False, heads=1, dcp_size=1, pcp_size=None, compress_ratio=4):
    prefix = "model.mtp.layers.48.self_attn" if draft else "model.layers.0.self_attn"
    is_int8_c8 = cache_dtype == "int8_c8"
    effective_cache_dtype = "auto" if is_int8_c8 else cache_dtype
    if is_int8_c8:
        quant_description = {
            f"{prefix}.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
        monkeypatch.setattr(qsa, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(qsa, "get_tensor_model_parallel_rank", lambda: 0)
    else:
        mxfp = "MXFP4" if cache_dtype == "mxfp4" else "MXFP8"
        quant_description = {
            f"{prefix}.quant_type": f"QK_{mxfp}_DYNAMIC_V_{mxfp}_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_MXFP4_DYNAMIC" if cache_dtype == "mxfp4" else "QK_FP8_DYNAMIC",
        }
    quant = SimpleNamespace(quant_description=quant_description)
    pcp = dcp_size if pcp_size is None else pcp_size
    cache_cfg = SimpleNamespace(
        cache_dtype=effective_cache_dtype, block_size=256, kv_cache_dtype_skip_layers=["48"] if draft else []
    )
    static_context: dict[str, Any] = {}
    config = SimpleNamespace(
        cache_config=cache_cfg,
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp_size),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(static_forward_context=static_context),
    )

    def init_indexer(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.index_head_dim = 128
        self.index_n_heads = 4
        self.compress_ratio = compress_ratio
        raw_prefix = f"{prefix}.indexer.raw_key_cache"
        comp_prefix = f"{prefix}.indexer.compressed_key_cache"
        self.raw_key_cache = SimpleNamespace(
            key_head_size=128,
            dtype=torch.bfloat16,
            cache_rope_positions=False,
            cache_config=cache_cfg,
            prefix=raw_prefix,
            compress_ratio=compress_ratio,
        )
        self.compressed_key_cache = SimpleNamespace(
            dtype=torch.bfloat16,
            head_size=128,
            cache_config=cache_cfg,
            prefix=comp_prefix,
            compress_ratio=compress_ratio,
        )
        static_context[raw_prefix] = self.raw_key_cache
        static_context[comp_prefix] = self.compressed_key_cache

    def init_attention(self, *, prefix, quant_config, **kwargs):
        torch.nn.Module.__init__(self)
        self.attn_output_gate = False
        self.head_dim = 256
        self.num_kv_heads = heads
        self.total_num_kv_heads = heads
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


def test_oscar_checkpoint_rotations():
    # Non-symmetric permutations distinguish the exported weights from their transposes.
    qk = torch.eye(4)[[2, 0, 3, 1]]
    vo = torch.eye(4)[[1, 2, 0, 3]]
    weights = {"q_rot": qk.T, "k_rot": qk.T, "v_rot": vo.T, "o_rot": vo}
    layer = torch.nn.Module()
    oscar.register_oscar_rotations(layer, {f"attn.{name}": "FLOAT" for name in weights}, "attn", 4)
    with pytest.raises(ValueError, match="Missing or non-finite.*q_rot"):
        oscar.validate_oscar_rotations(layer)
    layer.load_state_dict(weights)
    oscar.validate_oscar_rotations(layer)
    q, k, v = torch.arange(12, dtype=torch.bfloat16).reshape(3, 1, 4)
    qr, kr, vr = oscar.rotate_oscar_qkv(layer, q, k, v)
    for actual, original, rotation in ((qr, q, qk), (kr, k, qk), (vr, v, vo)):
        torch.testing.assert_close(actual, (original.float() @ rotation).bfloat16())
    oscar.restore_oscar_output_(layer, vr)
    torch.testing.assert_close(vr, v)


@pytest.mark.parametrize(
    "cache_dtype,expected",
    [
        ("mxfp4", "separate MXFP4 K/V scale caches"),
        ("mxfp8", "separate MXFP8 K/V scale caches"),
        ("int8_c8", "INT8 C8 scale caches"),
    ],
)
def test_dcp_rejects_separate_mx_scale_caches(monkeypatch, cache_dtype, expected):
    with pytest.raises(NotImplementedError, match=expected):
        _make_qsa(monkeypatch, cache_dtype=cache_dtype, dcp_size=4)


def test_dcp_rejects_mismatched_compression_ratio(monkeypatch):
    with pytest.raises(ValueError, match="compression ratio 4"):
        _make_qsa(monkeypatch, cache_dtype="auto", dcp_size=4, compress_ratio=8)


def test_bf16_qsa_cache_planning(monkeypatch):
    layer, config = _make_qsa(monkeypatch, cache_dtype="auto")
    config.compilation_config = SimpleNamespace(static_forward_context={"target": layer})
    spec = attn_utils_v2.get_kv_cache_spec(config)["target"]
    assert spec.dtype == torch.bfloat16 and not spec.is_draft
    assert spec.num_head_slots == 2 and spec.state_content_bytes == 256 * 2
    assert layer.get_kv_cache_spec(config).dtype == torch.bfloat16


@pytest.mark.parametrize(
    "cache_dtype,kv_format,index_fmt,spec,index_bytes",
    [
        ("mxfp8", QSAKVCacheFormat.MXFP8_C8, QSAIndexerFormat.FP8_E4M3, QSAMXFP8Spec, 132),
        ("mxfp4", QSAKVCacheFormat.MXFP4_C4, QSAIndexerFormat.MXFP4, QSAMXFP4Spec, 68),
    ],
)
def test_qsa_cache_planning_with_bf16_draft(monkeypatch, cache_dtype, kv_format, index_fmt, spec, index_bytes):
    target, _ = _make_qsa(monkeypatch, cache_dtype=cache_dtype)
    draft, config = _make_qsa(monkeypatch, cache_dtype=cache_dtype, draft=True)
    draft.is_draft_layer = True
    config.compilation_config = SimpleNamespace(static_forward_context={"target": target, "draft": draft})
    specs = attn_utils_v2.get_kv_cache_spec(config)

    assert config.cache_config.cache_dtype == cache_dtype
    assert target.qsa_kv_format is kv_format
    assert target.indexer.qsa_indexer_format is index_fmt
    assert isinstance(specs["target"], spec)
    assert not specs["target"].supports_layerwise_reuse
    cache = target.indexer.compressed_key_cache
    assert (cache.dtype, cache.head_size) == (torch.uint8, index_bytes)

    assert draft.qsa_kv_format is QSAKVCacheFormat.BF16
    assert draft.indexer.qsa_indexer_format is QSAIndexerFormat.BF16
    assert specs["draft"].is_draft and specs["draft"].dtype == torch.bfloat16
    assert not isinstance(specs["draft"], spec)
    cache = draft.indexer.compressed_key_cache
    assert (cache.dtype, cache.head_size) == (torch.bfloat16, 128)


def _three_block_config(groups):
    cache = SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
    budget = 3 * get_qwen4_exp_pool_bytes_per_block(groups)
    config = get_qwen4_exp_kv_cache_config(SimpleNamespace(cache_config=cache), groups, budget)
    assert config is not None and config.num_blocks == 3
    return config


def _allocate_unified_qsa_kv_cache(
    config,
    monkeypatch,
    *,
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend

    runtime = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
    )
    layers = {}
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        layer_specs = (
            spec.kv_cache_specs
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else {name: spec for name in group.layer_names}
        )
        for name, layer_spec in layer_specs.items():
            if isinstance(layer_spec, HiddenStateCacheSpec):
                backend = CacheOnlyAttentionBackend
            elif isinstance(layer_spec, MambaSpec):
                backend = PleShortConvAttentionBackend if layer_spec.tp_replicated else AscendGDNAttentionBackend
            elif isinstance(layer_spec, (CircularBufferSpec, MLAAttentionSpec)):
                backend = qsa.AscendQSAIndexerBackend
            else:
                backend = qsa.AscendQSABackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend, num_heads=1)
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})
    block_sizes = [128] * len(config.kv_cache_groups)
    return attn_utils_v2.allocate_kv_cache_main(config, torch.device("cpu"), layout, block_sizes)


@pytest.mark.parametrize(
    "cache_dtype,dtype,width,page_stride,gdn_ssm_rows",
    [
        ("mxfp8", torch.float8_e4m3fn, 256, 67584, 384),
        ("mxfp4", torch.uint8, 128, 34816, 256),
    ],
)
def test_a5_mxfp_scale_regions_and_mooncake_views(monkeypatch, cache_dtype, dtype, width, page_stride, gdn_ssm_rows):
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, cache_dtype=cache_dtype)
    groups[0].kv_cache_spec = layer.get_kv_cache_spec(config)
    groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (gdn_ssm_rows, 128)))
    config = _three_block_config(groups)
    tensors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    # GDN state layers must overlay onto the QSA MXFP8/MXFP4 main slots rather than
    # allocating private slots in the shared backing.
    qsa_offsets = [tensors[name].offset for name in groups[0].layer_names]
    gdn_offsets = [tensors[name].offset for name in groups[3].layer_names]
    assert gdn_offsets == qsa_offsets[: len(gdn_offsets)]
    caches = _allocate_unified_qsa_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks, vs = caches[name]
        assert k.dtype == v.dtype == dtype
        assert k.shape == v.shape == (6, 128, 1, width)
        assert ks.shape == (6, 128, 1, 8)
        assert vs.shape == (6, 2, 1, 512)
        for comp in (k, v, ks, vs):
            assert comp[:1].is_contiguous()
            assert comp.stride(0) * comp.element_size() == page_stride
        assert (vs.stride(0) * vs.element_size()) % 512 == 0
    name = groups[0].layer_names[0]
    receiver = _allocate_unified_qsa_kv_cache(config, monkeypatch)
    # A transfer to QSA pages 4/5 must leave the GDN state in block 0 intact.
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
    assert torch.all(conv[0] == 7) and torch.all(ssm[0] == 9)


@pytest.mark.parametrize("cache_dtype,width", [("mxfp8", 256), ("mxfp4", 128)])
def test_mixed_qsa_cache_keeps_mxfp_stride_and_private_bf16_pages(monkeypatch, cache_dtype, width):
    groups = _groups()
    layer, config = _make_qsa(monkeypatch, cache_dtype=cache_dtype, heads=2)
    main = groups[0]
    bf16 = replace(main.kv_cache_spec, head_size=256, head_size_v=256)
    specs = dict.fromkeys(main.layer_names, layer.get_kv_cache_spec(config))
    assert specs[main.layer_names[0]].state_content_bytes == 2 * (width + 8)
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs.copy()))
    for name in main.layer_names[1:]:
        specs[name] = bf16
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs))
    config = _three_block_config(groups)
    caches = _allocate_unified_qsa_kv_cache(config, monkeypatch, layout=KVCacheLayout.LBHNC)
    k, v, ks, vs = caches[main.layer_names[0]]
    assert k.shape == v.shape == (6, 2, 128, width)
    assert ks.shape == (6, 2, 128, 8)
    assert vs.shape == (6, 2, 2, 512)
    tensors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    assert tensors[main.layer_names[0]].block_stride == specs[main.layer_names[0]].page_size_bytes
    for name in main.layer_names[1:]:
        key, value = caches[name]
        assert key.shape[2] == value.shape[2] == 128
        assert key.dtype == value.dtype == torch.bfloat16
        assert tensors[name].block_stride == bf16.page_size_bytes

    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: object())
    with pytest.raises(ValueError, match="layerwise cache reuse"):
        _allocate_unified_qsa_kv_cache(config, monkeypatch, layout=KVCacheLayout.LBHNC)


@pytest.mark.parametrize("tp_size,rank,head", [(2, 1, 1), (4, 1, 0), (4, 2, 1)])
def test_mxfp4_v_scale_validates_global_channels_before_tp(monkeypatch, tp_size, rank, head):
    from vllm_ascend.quantization.methods.kv_cache import mxfp_c8

    monkeypatch.setattr(mxfp_c8, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(mxfp_c8, "get_tensor_model_parallel_rank", lambda: rank)
    owner, _ = _make_qsa(monkeypatch, cache_dtype="mxfp4")
    owner.total_num_kv_heads = 2
    scale = owner.attn.v_cache_scale
    channels = (torch.arange(2 * owner.head_dim) % 11 + 120).to(torch.uint8).view(-1, 1)
    for invalid in (channels.float(), channels[: owner.head_dim], channels[:1]):
        with pytest.raises(ValueError, match="fa_v.scale"):
            scale.weight_loader(scale, invalid)
    scale.weight_loader(scale, channels)
    torch.testing.assert_close(scale, channels.view(2, -1)[head])


@pytest.mark.parametrize("cache_dtype", ["mxfp4", "mxfp8"])
def test_qsa_mx_rejects_invalid_cache_before_rebinding(monkeypatch, cache_dtype):
    layer, _ = _make_qsa(monkeypatch, cache_dtype=cache_dtype)
    original = torch.empty(0)
    layer.kv_cache = original
    for invalid in (torch.empty(4), (torch.empty(0), torch.empty(0))):
        with pytest.raises(ValueError, match="K/V and two scale caches"):
            layer.bind_kv_cache(invalid)
        assert layer.kv_cache is original


def test_qsa_bf16_binding_preserves_dense_mtp_views_and_hisparse_cache(monkeypatch):
    layer, _ = _make_qsa(monkeypatch, draft=True, heads=2)
    block_size, width = 4, layer.num_kv_heads * layer.head_dim
    # Keep padding between blocks so a contiguous reshape would address the wrong rows.
    storage = torch.zeros(3, 2 * block_size * width + 16, dtype=torch.bfloat16)
    cache = storage[:, :-16].view(3, 2, block_size, width)
    layer.bind_kv_cache(cache)
    key, value = layer.kv_cache
    assert key.shape == value.shape == (3, block_size, layer.num_kv_heads, layer.head_dim)
    key.fill_(1)
    value.fill_(2)
    assert torch.all(cache[:, 0] == 1) and torch.all(cache[:, 1] == 2)
    assert not storage[:, -16:].any()

    views = layer.kv_cache
    layer.bind_kv_cache(views)
    assert layer.kv_cache is views
    layer.hisparse_cache = Mock()
    layer.bind_kv_cache(cache)
    assert layer.kv_cache is cache


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("cache_dtype", ["mxfp4", "mxfp8"])
def test_mx_v_scale_bind_reload_and_wake(monkeypatch, hnd, cache_dtype):
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda self: None)
    owner, _ = _make_qsa(monkeypatch, heads=2, cache_dtype=cache_dtype)
    with pytest.raises(ValueError, match="static E8M0"):
        owner.process_weights_after_loading()
    scale = owner.attn.v_cache_scale
    channels = (torch.arange(scale.numel()) % 11 + 120).to(torch.uint8)
    if cache_dtype == "mxfp4":
        owner._qsa_model_dtype = torch.float16
    channels[1] = 111  # The reciprocal 2**16 would overflow FP16.
    scale.copy_(channels)
    owner.process_weights_after_loading()
    assert owner.v_cache_scale_reciprocal[1].float() == 2**16
    cache = torch.zeros(6, 2, 2, 512, dtype=torch.uint8)
    width = 128 if cache_dtype == "mxfp4" else 256
    shape = (6, 2, 128, width) if hnd else (6, 128, 2, width)
    key = torch.empty(shape, dtype=owner.kv_cache_torch_dtype, device="meta")

    def packed(values):
        paired = values.view(2, owner.head_dim).repeat_interleave(2, dim=-1)
        return paired.unsqueeze(1 if hnd else 0).expand_as(cache)

    expected = packed(channels)
    alias, _ = _make_qsa(monkeypatch, heads=2, cache_dtype=cache_dtype)
    alias.kv_sharing_target_layer_name = "gbsa"
    context = {"gbsa": owner, "alias": alias}
    views = (key, key, torch.empty(1), cache)
    bind_kv_cache_to_layers({"gbsa": views, "alias": views}, context)
    assert owner.kv_cache is alias.kv_cache is views
    assert owner.static_kv_cache_components == alias.static_kv_cache_components == (3,)
    assert not hasattr(alias, "mxfp_v_scale")
    assert torch.equal(cache, expected)
    assert owner.mxfp_v_scale.shared_pages
    # Simulating Mamba/GDN overwriting recycled block 1 (kernel pages 2 and 3)
    # must restore the static V scales via MXFPVScaleBlockZeroer.
    from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages
    from vllm_ascend.worker.v2.utils import MXFPVScaleBlockZeroer

    zeroer = MXFPVScaleBlockZeroer(Mock(), MXFPScalePages(context.values(), 3))
    cache[2:4].fill_(0x5A)
    zeroer.zero_block_ids([1])
    assert torch.equal(cache, expected)
    reciprocal = owner.v_cache_scale_reciprocal
    before = reciprocal.clone()
    # Unchanged scales (including raw zero-absmax bytes normalized to 127)
    # are allowed while the shared KV pool is resident.
    assert int(channels[7]) == 127
    scale[7] = 0
    owner.process_weights_after_loading()
    refresh_mxfp_v_scales(context.values(), kv_resident=True)
    assert int(scale[7]) == 127
    assert torch.equal(reciprocal, before)
    assert torch.equal(cache, expected)

    # Mutating V scales while the shared KV pool is resident must be rejected
    # so live GDN blocks sharing physical pages are never overwritten.
    cache[2:4].fill_(0x5A)
    resident_snapshot = cache.clone()
    scale.add_(1)
    scale[0] = 0
    owner.process_weights_after_loading()
    with pytest.raises(RuntimeError, match="Cannot change QSA MXFP V scales while the KV cache is resident"):
        refresh_mxfp_v_scales(context.values(), kv_resident=True)
    assert torch.equal(reciprocal, before)
    assert torch.equal(cache, resident_snapshot)

    # Reloading changed scales while the KV pool is suspended updates the
    # reciprocal in place and defers page writes until the KV pool wakes up.
    cache.zero_()
    refresh_mxfp_v_scales(context.values(), kv_resident=False)
    assert reciprocal.data_ptr() == owner.v_cache_scale_reciprocal.data_ptr()
    assert reciprocal[0] == 1 and torch.equal(reciprocal[1:], before[1:] / 2)
    updated = channels + 1
    updated[0] = 127
    assert torch.count_nonzero(cache) == 0

    # A weights-only wake must defer page writes until the KV pool is mapped.
    scale.zero_()
    reciprocal.zero_()
    restore_mxfp_v_scales(context.values(), ["weights"])
    assert torch.equal(scale, updated)
    assert reciprocal[0] == 1 and torch.equal(reciprocal[1:], before[1:] / 2)
    # An explicitly loaded all-zero calibration is valid, unlike discarded memory.
    scale.zero_()
    refresh_mxfp_v_scales(context.values(), kv_resident=False)
    assert torch.all(reciprocal == 1)
    scale.copy_(channels)
    refresh_mxfp_v_scales(context.values(), kv_resident=False)
    assert torch.equal(reciprocal, before)
    assert torch.count_nonzero(cache) == 0
    scale.zero_()
    restore_mxfp_v_scales(context.values(), ["kv_cache"])
    assert torch.count_nonzero(scale) == 0
    assert torch.equal(cache, expected)


@pytest.mark.parametrize("cache_dtype", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", "kv_both", None])
def test_prefill_reuses_union_layout_only_for_request_supersets(monkeypatch, cache_dtype, role):
    # The padded table exceeds the page budget, but its active columns fit.
    table = torch.zeros(20, 2048, dtype=torch.int32)
    lengths = torch.full((20,), 131072, dtype=torch.int32)
    starts = torch.linspace(0, 635, 21, dtype=torch.int32)
    common = SimpleNamespace(
        pcp_context=None,
        is_prefilling=torch.ones(20, dtype=torch.bool),
        query_start_loc_cpu=starts,
        query_start_loc=starts,
        num_actual_tokens=635,
        num_reqs=20,
        seq_lens_cpu_upper_bound=lengths,
    )
    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    layer, config = _make_qsa(monkeypatch, cache_dtype=cache_dtype)
    builder.kv_cache_spec = layer.get_kv_cache_spec(config)
    config.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnector", kv_role=role) if role else None
    builder.vllm_config = config
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda *a, **kw: SimpleNamespace(
            block_table=table, num_actual_tokens=common.num_actual_tokens, slot_mapping=torch.arange(640)
        ),
    )
    if role != "kv_producer":
        # Mix a single-token prompt tail and longer prefills with one decode row.
        starts[1], starts[-2] = 1, 634
        common.is_prefilling[-1] = False
        meta = builder.build(0, cast(Any, common))
        assert meta.qsa_request_plan is None
        assert torch.equal(meta.qsa_request_cu_q, starts)
        return
    meta = builder.build(0, cast(Any, common))
    assert meta.qsa_step_union_active_cols == 1024
    assert meta.qsa_step_union_superset_ok
    assert meta.slot_mapping.numel() == 635
    common.num_actual_tokens = 641
    with pytest.raises(ValueError, match="slot mapping is shorter"):
        builder.build(0, cast(Any, common))
    common.num_actual_tokens = 635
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


@pytest.mark.parametrize("width", [512, 515], ids=["direct", "packed"])
def test_sparse_union_marks_all_candidate_slots(monkeypatch, width):
    # Keep the real layout and group-count logic, but mark pages on CPU instead of launching Triton.
    def mark_pages(indices, positions, lengths, requests, table, used, *args, **meta):
        groups = meta["GROUPS"]
        assert groups == 512
        union_cache._mark_pages_vectorized(indices, positions, lengths, requests, table, used, groups, used.numel())

    monkeypatch.setattr(union_cache, "_union_grid", lambda rows: (rows,))
    monkeypatch.setattr(union_cache, "_mark_pages", {(2,): mark_pages})
    plan = attention_dispatch.build_qsa_request_plan(torch.tensor([0, 2]), 2, torch.tensor([True]))
    table = torch.arange(17, dtype=torch.int32)[None, :]
    lengths = torch.tensor([2050], dtype=torch.int32)
    prepared = attention_dispatch.prepare_qsa_union_batches(plan, lengths, table, candidate_slots=512)
    indices = torch.full((2, width), -1, dtype=torch.int32)
    indices[:, 0] = 0
    # Only the last three block IDs reference pages 1-3. Packed rows also carry tail token positions.
    indices[:, 509:512] = torch.tensor([32, 64, 96], dtype=torch.int32)
    if width == 515:
        indices[:, 512:] = torch.tensor([[2048, -1, -1], [2048, 2049, -1]], dtype=torch.int32)
    positions = torch.tensor([2048, 2049])
    owners = torch.zeros(2, dtype=torch.int32)
    layout = union_layout.prepare_union_layout(
        17, positions, indices, positions, lengths, owners, table, prepared, None
    )
    assert layout.pages.tolist() == [0, 1, 2, 3, 16]
    assert layout.current_destinations.tolist() == [512, 513]


@pytest.mark.parametrize("kv_format", [QSAKVCacheFormat.MXFP8_C8, QSAKVCacheFormat.INT8_C8])
def test_idle_c8_attention_initializes_output_without_quantizing(monkeypatch, kv_format):
    from vllm_ascend.models.qwen4_exp import gbsa as qsa_gbsa

    is_int8 = kv_format is QSAKVCacheFormat.INT8_C8
    layer = SimpleNamespace(
        qsa_kv_format=kv_format,
        indexer=SimpleNamespace(token_topk=32, compress_ratio=4),
        topk_indices_buffer=torch.zeros(2, 11, dtype=torch.int32),
        fa_v=SimpleNamespace(scale=torch.ones(1, 256)),
        c8_p_scale=torch.ones(2),
    )
    metadata = SimpleNamespace(num_actual_tokens=2, qsa_request_plan=None, qsa_idle_eager=True)
    impl = qsa.AscendQSAImpl(2, 256, 0.0625, 1, "auto" if is_int8 else "mxfp8")
    quantize = Mock(side_effect=AssertionError("idle attention must not quantize dummy inputs"))
    monkeypatch.setattr(qsa.torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(qsa_gbsa, "quantize_qsa_query", quantize)
    cache = torch.empty(1, 128, 1, 256, dtype=torch.int8 if is_int8 else torch.float8_e4m3fn)
    caches = (cache, cache, torch.ones(1, 1, 128, 1)) if is_int8 else (cache, cache)
    output = torch.full((4, 2, 256), float("nan"))
    result = impl._dispatch_qsa(
        layer,
        torch.empty(2, 2, 256),
        caches,
        metadata,
        output,
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
    )
    assert result is output
    assert torch.equal(output, torch.zeros_like(output))
    quantize.assert_not_called()


def _make_int8_c8_pcp_runtime_layer(monkeypatch, *, pcp_size=2):
    layer, config = _make_qsa(monkeypatch, cache_dtype="int8_c8", pcp_size=pcp_size, dcp_size=1)
    layer.layer_name = "layers.0.self_attn"
    layer.num_heads, layer.num_kv_heads, layer.head_dim = 2, 1, 256
    layer.hisparse_cache = None
    layer.indexer.token_topk = 2048
    layer.indexer.skip_topk = False
    layer.topk_indices_buffer = torch.zeros(4, 515, dtype=torch.int32)
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones(64, 64, dtype=torch.bfloat16))
    layer.q_norm = SimpleNamespace(weight=torch.ones(256, dtype=torch.bfloat16))
    cache = torch.zeros(2, 128, 1, 256, dtype=torch.int8)
    layer.kv_cache = (cache, cache, torch.ones(2, 1, 128, 1))
    layer.impl = qsa.AscendQSAImpl(2, 256, 0.0625, 1, "auto")
    return layer, config


def test_int8_c8_pcp_colocated_gbsa_batching_and_negative_position_mask(monkeypatch):
    from vllm_ascend.models.qwen4_exp import gbsa as qsa_gbsa
    from vllm_ascend.models.qwen4_exp import input_adapter

    layer, config = _make_int8_c8_pcp_runtime_layer(monkeypatch, pcp_size=4)
    assert layer.qsa_kv_format is QSAKVCacheFormat.INT8_C8
    assert isinstance(layer.indexer.raw_key_cache, qsa.AscendPCPQSARawKeyCache)
    assert isinstance(layer.indexer.compressed_key_cache, qsa.AscendPCPQSACompressedKeyCache)
    assert (layer.indexer.compressed_key_cache.dtype, layer.indexer.compressed_key_cache.head_size) == (
        torch.int8,
        132,
    )

    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = layer.get_kv_cache_spec(config)
    config.kv_transfer_config = None
    builder.vllm_config = config
    global_slots = torch.arange(10, 18).unsqueeze(0)
    common = SimpleNamespace(
        pcp_context=SimpleNamespace(
            local_token_indices=torch.tensor([0, 1]),
            global_batch=SimpleNamespace(num_tokens=8, num_tokens_after_padding=8),
            global_slot_mappings=global_slots,
        ),
        pcp_cache_group_idx=0,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True, True]),
        query_start_loc_cpu=torch.tensor([0, 256, 512], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 256, 512], dtype=torch.int32),
        num_actual_tokens=512,
        num_reqs=2,
        max_query_len=256,
        seq_lens_cpu_upper_bound=torch.tensor([256, 4096], dtype=torch.int32),
    )
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda *_a, **_kw: SimpleNamespace(
            block_table=torch.zeros(2, 32, dtype=torch.int32),
            num_actual_tokens=512,
            max_query_len=256,
            slot_mapping=torch.arange(512),
        ),
    )
    meta = builder.build(0, cast(Any, common))
    assert torch.equal(meta.slot_mapping, global_slots[0])
    assert getattr(meta, "c8_prefill_kv_length", None) is None
    assert torch.equal(meta.qsa_request_cu_q, torch.tensor([0, 256, 512], dtype=torch.int64))

    gbsa_meta_calls: list[dict[str, Any]] = []

    def fake_gbsa_meta(*_a: Any, **kw: Any) -> torch.Tensor:
        gbsa_meta_calls.append(kw)
        return torch.tensor([7, 8, 9], dtype=torch.int32)

    monkeypatch.setattr(input_adapter, "generic_block_sparse_attention_metadata", fake_gbsa_meta)
    raw_meta = SimpleNamespace(
        token_to_req=torch.cat((torch.zeros(256, dtype=torch.int32), torch.ones(256, dtype=torch.int32))),
        logical_positions=torch.cat((torch.arange(256), torch.arange(3840, 4096))),
        seq_lens=torch.tensor([256, 4096], dtype=torch.int32),
    )
    input_adapter.Qwen4ExpPreparedInputAdapter([layer], max_num_tokens=512)._prepare_gbsa(
        layer, meta, raw_meta, full_graph=False, prepared_this_step={}
    )
    assert len(gbsa_meta_calls) == 1
    assert (gbsa_meta_calls[0]["mask_mode"], gbsa_meta_calls[0]["max_seqlen_q"]) == (1, 256)
    assert torch.equal(gbsa_meta_calls[0]["cu_seqlens_q"], torch.tensor([0, 256, 512], dtype=torch.int64))

    monkeypatch.setattr(
        qsa_gbsa,
        "prepare_qsa_gbsa_inputs",
        lambda _idx, _pos, _seq, _req, tbl, *_a, **_kw: (
            torch.zeros(2, 1, 4, dtype=torch.int32),
            torch.ones(2, 1, dtype=torch.int32),
            torch.tensor([8, 8], dtype=torch.int32),
            None,
            tbl,
        ),
    )
    monkeypatch.setattr(qsa_gbsa, "quantize_qsa_query", lambda q: (q.to(torch.int8), torch.ones(q.shape[:2])))
    monkeypatch.setattr(qsa_gbsa, "generic_block_sparse_attention_metadata", fake_gbsa_meta)
    monkeypatch.setattr(
        qsa_gbsa,
        "generic_block_sparse_attention",
        lambda q_in, *_a, **_kw: (torch.full((q_in.shape[0], q_in.shape[1], 256), 3.0, dtype=torch.bfloat16), None),
    )
    out = torch.ones(2, 2, 256, dtype=torch.bfloat16)
    full_graph_meta = SimpleNamespace(
        num_actual_tokens=2,
        qsa_request_plan=None,
        pcp_full_graph=True,
        block_table=torch.zeros(2, 1, dtype=torch.int32),
    )
    layer.impl._dispatch_qsa(
        layer,
        torch.ones(2, 2, 256, dtype=torch.bfloat16),
        layer.kv_cache,
        full_graph_meta,
        out,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([7, -1], dtype=torch.int32),
        torch.tensor([8, 8], dtype=torch.int32),
    )
    assert torch.all(out[0] == 3.0) and torch.all(out[1] == 0.0)


@pytest.mark.parametrize("has_union_plan", [False, True])
def test_int8_c8_pcp_kv_store_remaps_rows_in_kernel_unless_union_active(monkeypatch, has_union_plan):
    from vllm_ascend.ops.triton.qwen4_exp import store_qsa_c8_kv_rows as store_c8_kv_mod

    layer, _ = _make_int8_c8_pcp_runtime_layer(monkeypatch)
    launches: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _Recorder:
        def __getitem__(self, _grid):
            return lambda *args, **kwargs: launches.append((args, kwargs))

    monkeypatch.setattr(store_c8_kv_mod, "_store_c8_kv_rows", _Recorder())
    monkeypatch.setattr(store_c8_kv_mod, "get_vectorcore_num", lambda: 48)
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(qsa, "all_gather_async", lambda t, *_a, **_kw: (torch.cat((t, t + 100), dim=0), None))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda *_a: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_a: None)

    restore_idx = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    forward_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    monkeypatch.setattr(layer.impl, "forward", lambda *_a, **kw: forward_kv.update(current_kv=kw["current_kv"]))
    monkeypatch.setattr(layer.indexer, "forward", lambda _h, _p, selected, **_kw: (selected, None))
    main_meta = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.tensor([4, 5, 6, 7], dtype=torch.int64),
        qsa_request_plan=object() if has_union_plan else None,
    )
    side_meta = SimpleNamespace(
        num_actual_tokens=2,
        pcp_context=SimpleNamespace(local_num_tokens=2, hidden_restore_idx=restore_idx),
        token_to_req=torch.zeros(2, dtype=torch.int32),
        logical_positions=torch.arange(2, dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
    )
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={layer.layer_name: main_meta, layer.indexer.raw_key_cache.prefix: side_meta}
        ),
    )
    local_k = torch.tensor([1.0, 2.0], dtype=torch.bfloat16).view(2, 1, 1).expand(2, 1, 256).contiguous()
    layer._run_qsa(
        torch.zeros(2, 256, dtype=torch.bfloat16),
        torch.arange(2, dtype=torch.int64),
        torch.zeros(2, 2, 256, dtype=torch.bfloat16),
        local_k,
        local_k + 10,
        torch.zeros(2, 2, 256, dtype=torch.bfloat16),
    )
    assert len(launches) == 1
    args, kwargs = launches[0]
    assert kwargs["USE_SOURCE_ROW_MAP"] is (not has_union_plan)
    expected_rows = [101, 1, 102, 2] if has_union_plan else [1, 2, 101, 102]
    assert torch.equal(args[0][:, 0, 0], torch.tensor(expected_rows, dtype=torch.bfloat16))
    if has_union_plan:
        assert torch.equal(forward_kv["current_kv"][0][:, 0, 0], torch.tensor([101, 1, 102, 2], dtype=torch.bfloat16))
    else:
        assert torch.equal(args[3], restore_idx)


def test_int8_c8_pcp_indexer_fuses_compression_and_c8_store(monkeypatch):
    layer, _ = _make_int8_c8_pcp_runtime_layer(monkeypatch)
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(qsa, "all_gather_async", lambda t, *_a, **_kw: (torch.cat((t, t + 100), dim=0), None))
    layer.indexer.k_layernorm = SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.indexer.rotary_emb = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        _match_cos_sin_cache_dtype=lambda t: torch.ones(64, 64, dtype=t.dtype, device=t.device),
    )
    layer.indexer.raw_key_cache.bind_kv_cache((torch.zeros(2, 4, 1, 128, dtype=torch.bfloat16),))
    comp_cache = torch.zeros(2, 32, 1, 132, dtype=torch.int8)
    layer.indexer.compressed_key_cache.bind_kv_cache((comp_cache,))
    fused_calls: list[dict[str, Any]] = []
    unfused_pool = Mock()
    monkeypatch.setattr(qsa, "qsa_compress_groups_with_ratio_fused", lambda *_a, **kw: fused_calls.append(kw))
    monkeypatch.setattr(qsa, "_compress_qsa_groups", unfused_pool)
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", lambda *_a, **_kw: None)
    restore_idx = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    pcp_idx_meta = SimpleNamespace(
        pcp_context=SimpleNamespace(local_num_tokens=2, hidden_restore_idx=restore_idx),
        write_metadata=SimpleNamespace(
            num_actual_tokens=4,
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            token_to_req=torch.zeros(4, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            logical_positions=torch.arange(4, dtype=torch.int32),
            slot_mapping=torch.arange(4, dtype=torch.int64),
        ),
    )
    layer.indexer._update_and_compress(
        torch.ones(2, 1, 128, dtype=torch.bfloat16),
        torch.arange(2, dtype=torch.int64),
        cast(Any, pcp_idx_meta),
        cast(Any, pcp_idx_meta),
    )
    assert len(fused_calls) == 1
    assert fused_calls[0]["compressed_cache"] is comp_cache
    assert torch.equal(fused_calls[0]["source_row_map"], restore_idx)
    unfused_pool.assert_not_called()


@pytest.mark.parametrize(
    ("pcp_full_graph", "rows", "live_rows", "max_query_len", "expected_max_q"),
    [
        (False, 4, 4, 2, 2),
        (True, 2, 0, 0, 1),
    ],
)
def test_int8_c8_pcp_qli_batches_segments_and_idle_full_graph_ranks(
    monkeypatch, pcp_full_graph, rows, live_rows, max_query_len, expected_max_q
):
    import sys
    from types import ModuleType

    from vllm_ascend.device.hardware_profile import HardwareCapability
    from vllm_ascend.models.qwen4_exp import lightning_indexer

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", ModuleType("cann_ops_transformer"))
    monkeypatch.setattr(
        lightning_indexer,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap is HardwareCapability.NATIVE_INT8_SPARSE),
    )
    monkeypatch.setattr(lightning_indexer, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(
        lightning_indexer,
        "prepare_qli_query",
        lambda q: (
            q.to(torch.int8),
            torch.ones(q.shape[:2], dtype=torch.float16),
            torch.ones(q.shape[:2], dtype=torch.float16),
        ),
    )
    per_row_fallback = Mock(side_effect=AssertionError("PCP INT8 QLI must not fall back to per-row TND"))
    monkeypatch.setattr(lightning_indexer, "_select_paged_tokens_int8_per_row", per_row_fallback)
    qli_calls: list[dict[str, Any]] = []

    def fake_qli(q_in: torch.Tensor, *_a: Any, **kw: Any) -> tuple[torch.Tensor, None]:
        qli_calls.append(kw)
        return torch.zeros((q_in.shape[0], 1, 512), dtype=torch.int32), None

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "quant_lightning_indexer_metadata",
        lambda *_a, **_kw: torch.tensor([11, 22], dtype=torch.int32),
        raising=False,
    )
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "quant_lightning_indexer", fake_qli, raising=False)
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", lambda *_a: None)

    step_cu_q = torch.tensor([0, live_rows // 2, live_rows, 99], dtype=torch.int32)
    meta = SimpleNamespace(
        pcp_context=SimpleNamespace(local_token_indices=torch.arange(rows)),
        pcp_full_graph=pcp_full_graph,
        num_actual_tokens=rows,
        qsa_num_live_tokens=live_rows,
        max_query_len=max_query_len,
        seq_lens=torch.tensor([16, 16], dtype=torch.int32),
        query_start_loc=torch.tensor([0, live_rows // 2, live_rows], dtype=torch.int32),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        logical_positions=torch.arange(rows, dtype=torch.int32),
        token_to_req=torch.arange(rows, dtype=torch.int32) % 2,
        qsa_cu_seqlens_q=step_cu_q,
        qsa_compressed_lengths=torch.tensor([4, 4, 99], dtype=torch.int32),
        qsa_residual_lengths=torch.zeros(3, dtype=torch.int32),
        qsa_c8_lightning_v2_metadata=torch.tensor([11, 22], dtype=torch.int32),
    )
    lightning_indexer.qsa_select_paged_tokens_lightning_v2(
        torch.randn(rows, 4, 128, dtype=torch.bfloat16),
        torch.zeros(4, 32, 1, 132, dtype=torch.int8),
        cast(Any, meta),
        2048,
        4,
        indexer_format=QSAIndexerFormat.INT8_DYNAMIC,
    )
    assert len(qli_calls) == 1
    assert (qli_calls[0]["mask_mode"], qli_calls[0]["max_seqlen_q"]) == (3, expected_max_q)
    assert qli_calls[0]["cu_seqlens_q"].untyped_storage().data_ptr() == step_cu_q.untyped_storage().data_ptr()
    assert qli_calls[0]["metadata"] is meta.qsa_c8_lightning_v2_metadata
    per_row_fallback.assert_not_called()


@pytest.mark.parametrize("hnd", [False, True])
def test_c4_union_warmup_uses_bound_page_strides(monkeypatch, hnd):
    from tests.ut.model_executor.warmup.helpers import make_registry

    heads, dim = 2, 192
    shape = (heads, 128, dim // 2) if hnd else (128, heads, dim // 2)
    # K, V, and scales are views into differently padded pools.
    k = torch.empty(2, 2, *shape, dtype=torch.uint8)[:, 0]
    v = torch.empty(2, 3, *shape, dtype=torch.uint8)[:, 0]
    scale_shape = (heads, 128, dim // 32) if hnd else (128, heads, dim // 32)
    ks = torch.empty(2, 4, *scale_shape, dtype=torch.uint8)[:, 0]
    vs = torch.empty(2, 5, *scale_shape, dtype=torch.uint8)[:, 0]
    restore = union_cache.union_restore
    registry = make_registry()
    layers = [SimpleNamespace(index=i, head_dim=dim) for i in range(2)]
    with registry.activate():
        for layer in layers:
            restore.register_warmup(layer, torch.bfloat16)
    # Cache binding follows construction. Equal layouts should compile only once.
    for layer in layers:
        layer.kv_cache = (k, v, ks, vs)
    kernel = Mock()
    monkeypatch.setattr(restore, "kernel", kernel)
    monkeypatch.setattr(union_cache, "_union_grid", lambda tasks: (tasks,))
    monkeypatch.setattr("vllm.distributed.is_global_first_rank", lambda: False)
    registry.warmup()
    kernel.warmup.assert_called_once()
    args, meta = kernel.warmup.call_args
    assert (args[0].dtype, args[1].dtype) == (torch.int64, torch.int32)
    assert (meta["HEADS"], meta["HND"], meta["DIM"]) == (heads, hnd, dim)
    assert (meta["K_PAGE_STRIDE"], meta["V_PAGE_STRIDE"]) == (k.stride(0), v.stride(0))
    assert (meta["KS_PAGE_STRIDE"], meta["VS_PAGE_STRIDE"]) == (ks.stride(0), vs.stride(0))


def test_mxfp4_writers_reject_missing_rows_before_launch():
    from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import store_mxfp4_indexer_keys, store_qsa_mxfp4_kv
    from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages

    slots = torch.arange(2)
    keys = torch.empty(1, 32, 1, 64, dtype=torch.uint8)
    scales = torch.empty(1, 32, 1, 2, 2, dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="one slot per compressed key row"):
        store_mxfp4_indexer_keys(torch.empty(2, 128), keys, scales, slots[:1])

    row = torch.empty(1, 1, 256)
    cache = torch.empty(1, 128, 1, 128, dtype=torch.uint8)
    ks = torch.empty(1, 128, 1, 8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="K/V row for every slot"):
        store_qsa_mxfp4_kv(row, row, torch.ones(256), cache, cache, ks, slots, is_hnd=False)
    with pytest.raises(ValueError, match="K/V row for every destination"):
        materialize_prepared_pages((cache, cache, ks, ks), (row.expand(2, -1, -1), row), slots[:1], slots)


def test_unified_fp8_indexer_binding_and_int8_c8_views(monkeypatch) -> None:
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAInt8C8Spec

    # Single-component QSA indexer views unwrap to a tensor in create_kv_cache_runtime_views,
    # while two-component quantized indexers keep their (key, scale) tuple.
    groups = _groups()
    groups[0].kv_cache_spec = QSAInt8C8Spec(
        block_size=256, num_kv_heads=2, head_size=256, head_size_v=256, dtype=torch.int8
    )
    groups[2].kv_cache_spec = replace(groups[2].kv_cache_spec, head_size=132, dtype=torch.uint8)
    config = _three_block_config(groups)
    caches = _allocate_unified_qsa_kv_cache(config, monkeypatch, layout=KVCacheLayout.LBHNC)
    for name in groups[0].layer_names:
        k, v, ks = caches[name]
        assert k.dtype == v.dtype == torch.int8
        assert ks.dtype == torch.float32
        assert k.shape == v.shape == (6, 2, 128, 256)
        assert ks.shape == (6, 2, 128, 1)
    for name in groups[1].layer_names:
        assert isinstance(caches[name], tuple) and len(caches[name]) == 1
    for name in groups[2].layer_names:
        fp8_k, fp8_scale = caches[name]
        assert fp8_k.dtype == torch.float8_e4m3fn and fp8_k.shape == (6, 32, 1, 128)
        assert fp8_scale.dtype == torch.float32 and fp8_scale.shape == (6, 32, 1, 1)
