# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 KV cache layout, quantization weights, and MTP attention behavior."""

import math
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention import attention_c4_mxfp
from vllm_ascend.attention.attention_c4_mxfp import (
    AscendC4MXFPAttentionBackend,
    AscendC4MXFPAttentionBackendImpl,
    mxfp4_cache_spec,
    mxfp4_cache_views_for_spec,
    mxfp_blocks_per_page,
)
from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.kv_cache import mxfp_c4
from vllm_ascend.quantization.methods.kv_cache.mxfp_c4 import (
    AscendC4MXFPKVCacheAttentionMethod,
    _c4_rotation_loader,
    _c4_scale_loader,
    _validate_mxfp4_mtp,
)

PREFIX = "model.layers.3.self_attn"


def signed_hadamard(head_size: int) -> torch.Tensor:
    if head_size <= 0 or head_size & (head_size - 1):
        raise ValueError("Hadamard head size must be a positive power of two")
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < head_size:
        h = np.block([[h, h], [h, -h]])
    signs = np.random.default_rng(0).choice([-1.0, 1.0], head_size).astype(np.float32)
    return torch.from_numpy(signs[:, None] * h / math.sqrt(head_size))


def runtime():
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp4"),
        speculative_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )


@pytest.fixture
def ascend_config(monkeypatch):
    config = SimpleNamespace(mxfp4_static_v_scale=False)
    monkeypatch.setattr(mxfp_c4, "get_ascend_config", lambda: config)
    monkeypatch.setattr(mxfp_c4, "get_current_vllm_config", runtime)
    monkeypatch.setattr("vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config_or_none", runtime)
    monkeypatch.setattr("vllm_ascend.quantization.methods.kv_cache.mxfp_c8.get_current_vllm_config", runtime)
    monkeypatch.setattr(mxfp_c4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    return config


def layer_and_method(desc, prefix=PREFIX):
    layer = torch.nn.Module()
    layer.num_kv_heads = 2
    layer.head_size = layer.head_size_v = 256
    layer.impl = object.__new__(AscendC8MXFPAttentionBackendImpl.__base__)
    method = AscendC4MXFPKVCacheAttentionMethod(desc, prefix + ".attn")
    method.create_weights(layer)
    return layer, method


def load_weights(layer, desc, prefix, tensors):
    params = dict(layer.named_parameters())
    mapper = AscendModelSlimConfig(desc).get_cache_scale_mapper()
    for name, weight in mapper.apply((f"{prefix}.{key}", value) for key, value in tensors.items()):
        param = params[name.removeprefix(prefix + ".attn.")]
        param.weight_loader(param, weight)


def loaded_layer(prefix, *, use_qk, use_v, use_scale):
    tensors = {}
    if use_qk:
        tensors["q_rot"] = tensors["k_rot"] = signed_hadamard(256).T.contiguous()
    if use_v:
        tensors["v_rot"] = torch.eye(256).roll(shifts=2, dims=0)
        tensors["o_rot"] = tensors["v_rot"].T.contiguous()
    desc = {f"{prefix}.{name}": "FLOAT" for name in tensors}
    if use_scale:
        desc.update({"kv_cache_type": "V4", prefix + ".v_proj.kv_cache_scale": "V4"})
        scale = (torch.arange(512) % 17 + 114).to(torch.uint8)
        tensors["v_proj.kv_cache_scale"] = scale.view(-1, 1)
        tensors["v_proj.kv_cache_offset"] = torch.zeros_like(scale).view(-1, 1)
    else:
        scale = torch.full((512,), 127, dtype=torch.uint8)
    layer, method = layer_and_method(desc, prefix)
    load_weights(layer, desc, prefix, tensors)
    method.process_weights_after_loading(layer)
    assert torch.equal(layer.v_cache_scale, scale)
    assert torch.equal(layer.v_cache_scale_float_reciprocal, torch.exp2(127 - scale.float()).bfloat16())
    assert not any(param.ndim == 2 for param in layer.parameters())
    assert sum(buf.ndim == 2 for buf in layer.buffers()) == 2 * (use_qk + use_v)
    qk = tensors["q_rot"].bfloat16() if use_qk else None
    value = tensors["v_rot"].bfloat16() if use_v else None
    for group, matrix_t in (("qk", qk), ("v", value)):
        name = f"_mxfp_{group}_rotation"
        torch.testing.assert_close(getattr(layer, name + "_t", None), matrix_t)
        torch.testing.assert_close(getattr(layer, name, None), matrix_t.T if matrix_t is not None else None)
        if matrix_t is not None:
            assert getattr(layer, name).is_contiguous() and getattr(layer, name + "_t").is_contiguous()
    return layer, qk, value


# Cache layout and page alignment


@pytest.mark.parametrize(
    ("dim", "heads", "ratio", "padding"),
    [(256, 2, 1, 0), (256, 2, 9, 256), (128, 1, 8, 256)],
)
def test_c4_packed_budget_and_nonzero_offset(dim, heads, ratio, padding):
    spec = mxfp4_cache_spec(
        FullAttentionSpec(
            block_size=512 * ratio, num_kv_heads=heads, head_size=dim, head_size_v=dim, dtype=torch.bfloat16
        )
    )
    assert spec.state_content_bytes == dim + dim // 16
    assert spec.page_size_bytes == 512 * ratio * heads * (dim + dim // 16)
    spec = replace(spec, page_size_padded=spec.page_size_bytes + padding * ratio)
    backing = torch.full((128 + 2 * spec.page_size_bytes + 64,), 99, dtype=torch.int8)
    raw = backing[128:-64]
    k, v, ks, vs = mxfp4_cache_views_for_spec(raw, spec, 512)
    assert k.shape == v.shape == (2 * ratio, heads, dim // 64, 512, 32)
    assert ks.shape == (2 * ratio, heads, 32, dim // 64, 16, 2)
    assert vs.shape == (2 * ratio, heads, dim // 16, 8, 16, 2)
    pitch = spec.page_size_bytes // ratio
    start = 0
    pages = raw.view(2 * ratio, pitch)
    for marker, view in enumerate((k, ks, v, vs), start=1):
        size = view[0].numel()
        assert view.stride(0) == pitch and view[0].is_contiguous()
        view.fill_(marker)
        assert (pages[:, start : start + size] == marker).all()
        start += size
    assert (pages[:, start:] == 99).all()
    assert (backing[:128] == 99).all() and (backing[-64:] == 99).all()


@pytest.mark.parametrize("layout,padding", [("PA_NZ", 8192), ("PA_BBND", 0), ("PA_BNBD", 8192)])
def test_static_v_scale_omits_fourth_view_even_with_hybrid_padding(layout, padding):
    dense = FullAttentionSpec(block_size=1024, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    spec = mxfp4_cache_spec(dense, static_v_scale=True)
    assert spec.page_size_bytes == 2 * 1024 * 264
    pitch = spec.page_size_bytes // 2 + padding
    spec = replace(spec, page_size_padded=2 * pitch)
    raw = torch.full((4 * pitch,), 37, dtype=torch.int8)
    k, v, ks = mxfp4_cache_views_for_spec(raw, spec, 512, layout=layout)
    for part in (k, v, ks):
        assert part.stride(0) == pitch
        part[1].fill_(12)
    pages = raw.view(4, pitch)
    assert (pages[1, : 512 * 2 * 264] == 12).all()
    assert (pages[1, 512 * 2 * 264 :] == 37).all()
    assert (pages[[0, 2, 3]] == 37).all()


@pytest.mark.parametrize("block_size", [0, 128, 768])
def test_mxfp_rejects_partial_kernel_blocks(block_size):
    with pytest.raises(ValueError, match="whole kernel blocks"):
        mxfp_blocks_per_page(block_size, 512)


@pytest.mark.parametrize("static", [False, True])
def test_c4_hybrid_planning_counts_packed_one_token_page(monkeypatch, static):
    heads = 2
    monkeypatch.setattr(
        "vllm_ascend.attention.attention_c4_mxfp.get_ascend_config",
        lambda: SimpleNamespace(mxfp4_static_v_scale=static),
    )
    spec = AscendC4MXFPAttentionBackend.customize_spec(
        FullAttentionSpec(block_size=1, num_kv_heads=heads, head_size=256, dtype=torch.uint8)
    )
    assert spec.page_size_bytes == heads * (264 if static else 272)
    assert spec.head_size == 256 and spec.head_size_v == 256
    assert AscendC4MXFPAttentionBackend.get_supported_kernel_block_sizes() == [512]


def test_mtp_uses_same_mxfp4_views_as_target(monkeypatch):
    from vllm_ascend.worker.v2 import attn_utils

    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="mxfp4"))
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    spec = mxfp4_cache_spec(FullAttentionSpec(block_size=512, num_kv_heads=2, head_size=256, dtype=torch.uint8))
    group = attn_utils.AttentionGroup(
        kv_cache_group_id=0, kv_cache_spec=spec, layer_names=["target", "draft"], backend=AscendC4MXFPAttentionBackend
    )
    cache = SimpleNamespace(num_blocks=2, kv_cache_groups=[group], kv_cache_tensors=[])
    raw = {name: torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8) for name in group.layer_names}
    views = attn_utils._reshape_kv_cache_v2([group], raw, "mxfp4", [512], {}, cache)
    for name in group.layer_names:
        k, v, ks, vs = views[name]
        assert k.dtype == v.dtype == ks.dtype == vs.dtype == torch.uint8
        assert k.shape == v.shape == (2, 2, 4, 512, 32)


# Rotation weights and V scales


def test_rotation_mapper_on_reload_is_scoped_to_mxfp4(monkeypatch):
    from vllm.model_executor.layers.attention import Attention

    from vllm_ascend.quantization.configs import modelslim_config

    config = runtime()
    config.model_config.hf_config = SimpleNamespace(model_type="qwen3_5")
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: None)
    desc = {f"{PREFIX}.{name}": "FLOAT" for name in ("q_rot", "k_rot")}
    quant = AscendModelSlimConfig(desc)
    key = PREFIX + ".q_rot"
    assert list(quant.get_cache_scale_mapper().apply([(key, 1)])) == [(key, 1)]
    quant.get_quant_method(Mock(spec=Attention, kv_cache_dtype="mxfp4"), PREFIX + ".attn")
    assert list(quant.get_cache_scale_mapper().apply([(key, 1)])) == [(PREFIX + ".attn._mxfp_q_rot", 1)]


@pytest.mark.usefixtures("ascend_config")
def test_undeclared_v_scale_rejects_unexpected_weight():
    layer, _ = layer_and_method({})
    with pytest.raises(ValueError, match="not declared"):
        layer.v_cache_scale.weight_loader(layer.v_cache_scale, torch.full((512,), 128, dtype=torch.uint8))


@pytest.mark.usefixtures("ascend_config")
def test_declared_v_scale_must_be_loaded():
    layer, method = layer_and_method({"kv_cache_type": "V4", PREFIX + ".v_proj.kv_cache_scale": "V4"})
    with pytest.raises(ValueError, match="V scale"):
        method.process_weights_after_loading(layer)


@pytest.mark.usefixtures("ascend_config")
@pytest.mark.parametrize("name", ["q_rot", "k_rot", "v_rot", "o_rot"])
def test_rotation_pair_must_be_declared_together(name):
    with pytest.raises(ValueError):
        layer_and_method({f"{PREFIX}.{name}": "FLOAT"})


@pytest.mark.usefixtures("ascend_config")
@pytest.mark.parametrize("first,second", [("q_rot", "k_rot"), ("v_rot", "o_rot")])
def test_rotation_pair_must_be_loaded_and_match(first, second):
    desc = {f"{PREFIX}.{name}": "FLOAT" for name in (first, second)}
    layer, method = layer_and_method(desc)
    rotation = torch.eye(256).roll(1, 0)
    load_weights(layer, desc, PREFIX, {first: rotation})
    with pytest.raises(ValueError):
        method.process_weights_after_loading(layer)
    load_weights(layer, desc, PREFIX, {second: rotation.T.contiguous() if first == "q_rot" else rotation})
    with pytest.raises(ValueError):
        method.process_weights_after_loading(layer)


@pytest.mark.parametrize("bad", [0, 255])
def test_invalid_scale_is_not_sanitized(bad):
    with pytest.raises(ValueError):
        _c4_scale_loader(torch.empty(512, dtype=torch.uint8), torch.full((512, 1), bad, dtype=torch.uint8))


def test_rotation_loader_rejects_cast_or_transposed_shape():
    with pytest.raises(ValueError):
        _c4_rotation_loader(torch.empty(256, 256), signed_hadamard(256).bfloat16())
    with pytest.raises(ValueError):
        _c4_rotation_loader(torch.empty(256, 256), torch.empty(128, 512))


@pytest.mark.parametrize(
    ("tp_size", "global_heads", "expected"),
    [
        (1, 2, [[0, 1]]),
        (2, 4, [[0, 1], [2, 3]]),
        (3, 6, [[0, 1], [2, 3], [4, 5]]),
        (3, 1, [[0], [0], [0]]),
        (4, 2, [[0], [0], [1], [1]]),
    ],
)
def test_c4_v_scale_follows_sharded_or_replicated_kv_heads(monkeypatch, tp_size, global_heads, expected):
    dims = 256
    weights = torch.arange(124, 124 + global_heads, dtype=torch.uint8).view(-1, 1).expand(-1, dims)
    monkeypatch.setattr(mxfp_c4, "get_tensor_model_parallel_world_size", lambda: tp_size)
    rank = Mock()
    monkeypatch.setattr(mxfp_c4, "get_tensor_model_parallel_rank", rank)
    for tp_rank, head_indices in enumerate(expected):
        rank.return_value = tp_rank
        parameter = torch.empty(len(head_indices) * dims, dtype=torch.uint8)
        _c4_scale_loader(parameter, weights.reshape(-1, 1))
        torch.testing.assert_close(parameter.reshape(-1, dims), weights[head_indices])


def test_c4_v_scale_rejects_incompatible_tp(monkeypatch):
    monkeypatch.setattr(mxfp_c4, "get_tensor_model_parallel_world_size", lambda: 3)
    monkeypatch.setattr(mxfp_c4, "get_tensor_model_parallel_rank", lambda: 0)
    with pytest.raises(ValueError, match="heads incompatible with TP=3"):
        _c4_scale_loader(torch.empty(256, dtype=torch.uint8), torch.full((512,), 127, dtype=torch.uint8))


# MTP configuration


@pytest.mark.parametrize("method,dtype", [("mtp", None), ("mtp", "mxfp4"), ("qwen3_5_mtp", "mxfp4")])
def test_native_mtp_accepts_normalized_method(method, dtype):
    config = SimpleNamespace(
        method=method,
        kv_cache_dtype=dtype,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5_mtp")),
    )
    _validate_mxfp4_mtp(config)


@pytest.mark.parametrize(
    "method,model_type,dtype,error",
    [
        ("mtp", "deepseek_mtp", "mxfp4", NotImplementedError),
        ("draft_model", "qwen3_5_mtp", "mxfp4", NotImplementedError),
        ("mtp", "qwen3_5_mtp", "int8", ValueError),
        ("mtp", "qwen3_5_mtp", "auto", ValueError),
        ("mtp", "qwen3_5_mtp", "bfloat16", ValueError),
        ("mtp", "qwen3_5_mtp", "mxfp8", ValueError),
    ],
)
def test_native_mtp_rejects_unsupported_draft(method, model_type, dtype, error):
    config = SimpleNamespace(
        method=method,
        kv_cache_dtype=dtype,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )
    with pytest.raises(error):
        _validate_mxfp4_mtp(config)


# Attention dispatch and graph replay


@pytest.mark.parametrize("prefix,static", [(PREFIX, False), ("mtp.layers.0.self_attn", True)])
@pytest.mark.parametrize("use_qk", [False, True])
@pytest.mark.parametrize("use_v", [False, True])
@pytest.mark.parametrize("use_scale", [False, True])
def test_independent_rotations_and_v_scale(monkeypatch, ascend_config, prefix, static, use_qk, use_v, use_scale):
    from vllm_ascend.ops.triton import mxfp4_cache

    ascend_config.mxfp4_static_v_scale = static
    layer, qk, value_rotation = loaded_layer(prefix, use_qk=use_qk, use_v=use_v, use_scale=use_scale)
    impl = layer.impl
    impl.vllm_config = runtime()
    impl.kv_sharing_target_layer_name = None
    impl.num_heads, impl.head_size = 4, 256
    q = torch.randn((2, 4, 256), dtype=torch.bfloat16)
    k = torch.randn((2, 2, 256), dtype=torch.bfloat16)
    v = torch.randn_like(k)
    qfa_output = torch.randn_like(q)
    quantize = Mock(side_effect=lambda x, **kwargs: (x, None))
    write_cache = Mock()
    monkeypatch.setattr(attention_c4_mxfp.torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(attention_c4_mxfp, "notify_kv_cache_written", Mock())
    monkeypatch.setattr(mxfp4_cache, "write_mxfp4_cache", write_cache)
    monkeypatch.setattr(mxfp4_cache, "scatter_v_scales", Mock())

    def forward_attention(
        query, query_scale, kv_cache, attn_metadata, output, *, copy_output, static_v_descale, **kwargs
    ):
        assert copy_output == (not use_v)
        if static:
            assert torch.equal(
                static_v_descale.view(torch.uint8), layer.v_cache_scale.view(2, 256, 1).expand(-1, -1, 2)
            )
        else:
            assert static_v_descale is None
        return output.copy_(qfa_output) if copy_output else qfa_output

    monkeypatch.setattr(impl, "_forward_mxfp4_attention", forward_attention)
    metadata = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.tensor([0, 1]))
    cache = (None,) * (3 if static else 4)
    result = impl.forward(layer, q, k, v, cache, metadata, output=torch.empty_like(q))
    assert mxfp4_cache.scatter_v_scales.call_count == (0 if static else 1)
    assert write_cache.call_args.args[3] is layer.v_cache_scale_float_reciprocal
    assert write_cache.call_args.args[4] is cache
    for call, tensor in zip(quantize.call_args_list, (q, k), strict=True):
        assert call.kwargs["block_size"] == 32 and call.kwargs["scale_alg"] == 2
        torch.testing.assert_close(call.args[0], tensor @ qk.T if use_qk else tensor)
    torch.testing.assert_close(write_cache.call_args.args[1], v @ value_rotation.T if use_v else v, rtol=0, atol=0)
    torch.testing.assert_close(result, qfa_output @ value_rotation if use_v else qfa_output, rtol=0, atol=0)


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("use_v", [False, True])
def test_v4_fused_prepare_and_qfa(monkeypatch, static, use_v, ascend_config):
    ascend_config.mxfp4_static_v_scale = static
    monkeypatch.setattr(mxfp_c4, "enable_custom_op", lambda: True)
    monkeypatch.setattr(mxfp_c4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    packed = torch.zeros((1, 16, 128), dtype=torch.uint8)
    prepare = Mock(return_value=(packed, torch.zeros((1, 16, 4, 2), dtype=torch.uint8)))
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(qkv_rotate_quant_cache=prepare))
    layer, qk, value_rotation = loaded_layer(PREFIX, use_qk=True, use_v=use_v, use_scale=True)
    impl = layer.impl
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = 16, 2, 256, 0.0625
    impl.kv_sharing_target_layer_name = impl.sliding_window = None
    impl.vllm_config = runtime()
    q = torch.zeros((1, 16, 256), dtype=torch.bfloat16)
    kv = q[:, :2].contiguous()
    qfa_output = torch.randn_like(q)
    qfa = Mock(return_value=(qfa_output, torch.empty(0)))
    plan = Mock()
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(quant_flash_attn=qfa, quant_flash_attn_metadata=plan)
    )
    monkeypatch.setattr(attention_c4_mxfp, "notify_kv_cache_written", Mock())
    metadata = attention_c4_mxfp.AscendMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        slot_mapping=torch.tensor([0]),
        causal=True,
        query_start_loc_gpu=torch.tensor([0, 1]),
        seq_lens_gpu=torch.tensor([1]),
    )
    k = torch.empty((1, 2, 4, 512, 32), dtype=torch.uint8)
    cache = (k, torch.empty_like(k), torch.empty((1, 2, 32, 4, 16, 2), dtype=torch.uint8))
    if not static:
        cache += (torch.zeros((1, 2, 16, 8, 16, 2), dtype=torch.uint8),)
    output = torch.full((2, 16, 256), 37, dtype=torch.bfloat16)
    assert impl.forward(layer, q, kv, kv, cache, metadata, output=output) is output
    torch.testing.assert_close(output[:1], qfa_output @ value_rotation if use_v else qfa_output)
    assert torch.all(output[1:] == 37)
    assert torch.equal(prepare.call_args.args[3], qk)
    torch.testing.assert_close(prepare.call_args.kwargs.get("v_rotation_t"), value_rotation)
    assert prepare.call_args.args[4] is layer.v_cache_scale_float_reciprocal
    for call in (plan.call_args, qfa.call_args):
        assert call.kwargs["backend"] == "ascendc" and call.kwargs["quant_mode"] == 5
    assert qfa.call_args.kwargs["metadata"] is plan.return_value
    assert "out" not in qfa.call_args.kwargs
    assert qfa.call_args.kwargs["quant_schema"] == 2
    for view, writer, reader in zip(
        cache[:3], prepare.call_args.args[7:10], (qfa.call_args.args[i] for i in (1, 2, 4)), strict=True
    ):
        assert writer is view and reader.data_ptr() == view.data_ptr()
    descale = qfa.call_args.args[5]
    assert descale.dtype == torch.float8_e8m0fnu
    if static:
        assert prepare.call_args.kwargs["write_v_scale"] is False
        assert prepare.call_args.args[5] is None and prepare.call_args.args[10] is None
        assert qfa.call_args.kwargs["v_descale_mode"] == "static"
        assert descale.is_contiguous() and descale is layer._mxfp_static_v_descale
        assert "_mxfp_static_v_descale" not in layer.state_dict()
        assert torch.equal(descale.view(torch.uint8), layer.v_cache_scale.view(2, 256, 1).expand(-1, -1, 2))
        impl.kv_sharing_target_layer_name = "other_layer"
        with pytest.raises(ValueError, match="cross-layer"):
            impl.forward(layer, q, kv, kv, cache, metadata, output=torch.empty_like(q))
    else:
        assert prepare.call_args.args[10] is cache[3]
        assert prepare.call_args.kwargs.get("write_v_scale", True)
        assert qfa.call_args.kwargs["v_descale_mode"] == "paged"
        assert descale.data_ptr() == cache[3].data_ptr()
    with pytest.raises(ValueError, match="cache views"):
        impl.forward(layer, q, kv, kv, cache[:-1], metadata, output=torch.empty_like(q))


def test_qfa_discarded_capture_never_supplies_live_metadata():
    first, second = (object.__new__(AscendC4MXFPAttentionBackendImpl) for _ in range(2))
    metadata = AscendMetadata(
        num_actual_tokens=5,
        query_start_loc_gpu=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([5], dtype=torch.int32),
    )
    first._begin_qfa_layer(metadata)
    dry = first._qfa_step_lengths(metadata, 5)
    dry[0].zero_()
    dry[1].zero_()
    metadata.qfa_metadata_cache["plan"] = object()
    second._begin_qfa_layer(metadata)
    assert second._qfa_step_lengths(metadata, 5) is dry
    first._begin_qfa_layer(metadata)
    live = first._qfa_step_lengths(metadata, 5)
    assert live[0].tolist() == [0, 5] and live[1].tolist() == [5]
    assert "plan" not in metadata.qfa_metadata_cache
    second._begin_qfa_layer(metadata)
    assert second._qfa_step_lengths(metadata, 5) is live
