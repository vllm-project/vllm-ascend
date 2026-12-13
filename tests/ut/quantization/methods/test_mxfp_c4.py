# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.mxfp4_test_utils import signed_hadamard
from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.attention.attention_c4_mxfp import _rotate_c4_heads
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.kv_cache import mxfp_c4
from vllm_ascend.quantization.methods.kv_cache.mxfp_c4 import (
    AscendC4MXFPKVCacheAttentionMethod,
    _c4_rotation_loader,
    _c4_scale_loader,
    _validate_mxfp4_mtp,
    validate_c4_config,
)

PREFIX = "model.layers.3.self_attn"
CONFIG = {
    "version": 1,
    "mode": "qkv",
    "head_dim": 256,
    "seed": 0,
    "recipe": "turboquant_default_signed_hadamard_v1",
    "matrix_sha256": "ca70b9def213b38eb4066626b2808ec33d5694c38f7f92085703936e8925d22d",
    "placement": "post_rope_before_cache",
    "inverse_placement": "before_output_gate",
    "compute_dtype": "float32",
    "output_dtype": "bfloat16",
    "q": {"dtype": "mxfp4", "block_size": 32, "scale_alg": 2, "dst_type_max": 7.25},
    "k": {"dtype": "mxfp4", "block_size": 32, "scale_alg": 2, "dst_type_max": 7.25},
    "v": {
        "dtype": "mxfp4",
        "scope": "per_head_channel",
        "calibration": "static",
        "exponent": "floor(log2(amax*8/7.25+9.6e-7))-2",
        "statistics_dtype": "float32",
        "round_mode": "rint",
    },
    "quant_schema": 2,
    "calibration_attention": "bf16_eager_after_qkv_quant_dequant",
    "p_quantization_simulated": False,
    "propagation": "recompute_after_qkv_quantization",
    "scope": "target_full_attention_only",
}


@pytest.fixture(autouse=True)
def c4_config(monkeypatch):
    config = SimpleNamespace(mxfp4_static_v_scale=False)
    monkeypatch.setattr(mxfp_c4, "get_ascend_config", lambda: config)
    return config


def description():
    return {PREFIX + ".quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL", PREFIX + ".c4_config": deepcopy(CONFIG)}


def runtime(dtype="mxfp4"):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=dtype),
        speculative_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )


def layer_and_method(desc=None, *, v4_checkpoint=False):
    from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl

    layer = torch.nn.Module()
    layer.num_kv_heads = 2
    layer.head_size = layer.head_size_v = 256
    layer.impl = object.__new__(AscendC8MXFPAttentionBackendImpl.__base__)
    method = AscendC4MXFPKVCacheAttentionMethod(
        description() if desc is None else desc, PREFIX + ".attn", v4_checkpoint=v4_checkpoint
    )
    with patch("vllm_ascend.quantization.methods.kv_cache.mxfp_c4.get_current_vllm_config", return_value=runtime()):
        method.create_weights(layer)
    return layer, method


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "qk"),
        ("quant_schema", 0),
        ("inverse_placement", "after_gate"),
        ("p_quantization_simulated", True),
        ("head_dim", 128),
    ],
)
def test_rejects_incompatible_contract(field, value):
    config = deepcopy(CONFIG)
    config[field] = value
    with pytest.raises(ValueError, match="Unsupported"):
        validate_c4_config(config)


@pytest.mark.parametrize("field", ["q", "k"])
def test_rejects_old_alg0_or_c7(field):
    config = deepcopy(CONFIG)
    config[field]["scale_alg"] = 0
    with pytest.raises(ValueError):
        validate_c4_config(config)
    config = deepcopy(CONFIG)
    config[field]["dst_type_max"] = 7.0
    with pytest.raises(ValueError):
        validate_c4_config(config)


def test_checkpoint_parameters_loaded_and_inverse_prepared(monkeypatch):
    matrix = signed_hadamard(256)
    matrix[0].neg_()  # Preserve orthogonality while changing the export digest.
    desc = description()
    desc[PREFIX + ".c4_config"]["matrix_sha256"] = hashlib.sha256(matrix.numpy().tobytes()).hexdigest()
    layer, method = layer_and_method(desc)
    scale = torch.arange(512, dtype=torch.int32).remainder(9).add(119).to(torch.uint8).view(-1, 1)
    layer.v_cache_scale.weight_loader(layer.v_cache_scale, scale)
    layer._mxfp_rotation.weight_loader(layer._mxfp_rotation, matrix)
    monkeypatch.setattr(mxfp_c4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    with patch("vllm_ascend.quantization.methods.kv_cache.mxfp_c8.get_current_vllm_config", return_value=runtime()):
        method.process_weights_after_loading(layer)
    assert torch.equal(layer.v_cache_scale, scale.flatten())
    assert torch.equal(layer.v_cache_scale_float_reciprocal, torch.exp2(127 - scale.flatten().float()).bfloat16())
    assert torch.equal(layer._mxfp_rotation, matrix)
    assert layer._mxfp_inverse_rotation.dtype == torch.bfloat16
    assert torch.equal(layer._mxfp_inverse_rotation, matrix.T.bfloat16())
    assert layer.impl.q_quant_options == {"block_size": 32, "scale_alg": 2, "dst_type_max": 7.25}
    assert layer.impl.k_quant_max == 7.25
    assert layer.impl.qfa_quant_schema == 2


@pytest.mark.parametrize("folded", [True, False])
@pytest.mark.parametrize("static", [False, True])
def test_v4_checkpoint_preserves_value_rotation_and_separate_inverse(monkeypatch, folded, static, c4_config):
    from vllm_ascend.attention import attention_c4_mxfp
    from vllm_ascend.ops.triton import mxfp4_cache

    c4_config.mxfp4_static_v_scale = static
    monkeypatch.setattr("vllm_ascend.attention.flashinfer_qfa.validate_static_v_scale_support", lambda: None)
    desc = {"kv_cache_type": "V4", PREFIX + ".v_proj.kv_cache_scale": "V4"}
    if not folded:
        desc[PREFIX + ".v_rot"] = "FLOAT"
    layer, method = layer_and_method(desc, v4_checkpoint=True)
    qk = signed_hadamard(256).T.contiguous()
    output_rotation = torch.eye(256).roll(shifts=1, dims=0)
    value_rotation = torch.eye(256).roll(shifts=2, dims=0)
    scale = torch.full((512, 1), 121, dtype=torch.uint8)
    tensors = {
        "q_rot": qk,
        "k_rot": qk,
        "o_rot": output_rotation,
        "v_proj.kv_cache_scale": scale,
        "v_proj.kv_cache_offset": torch.zeros_like(scale),
    }
    if not folded:
        tensors["v_rot"] = value_rotation
    params = dict(layer.named_parameters())
    mapper = AscendModelSlimConfig(desc).get_cache_scale_mapper()
    for name, weight in mapper.apply((f"{PREFIX}.{key}", value) for key, value in tensors.items()):
        param = params[name.removeprefix(PREFIX + ".attn.")]
        param.weight_loader(param, weight)
    monkeypatch.setattr(mxfp_c4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    with patch("vllm_ascend.quantization.methods.kv_cache.mxfp_c8.get_current_vllm_config", return_value=runtime()):
        method.process_weights_after_loading(layer)

    impl = layer.impl
    impl.vllm_config = runtime()
    impl.kv_sharing_target_layer_name = None
    impl.qfa_kv_layout = "PA_NZ"
    impl.head_size = 256
    q = torch.randn((2, 4, 256), dtype=torch.bfloat16)
    k = torch.randn((2, 2, 256), dtype=torch.bfloat16)
    v = torch.randn_like(k)
    qfa_output = torch.randn_like(q)
    quantize = Mock(side_effect=lambda x, **kwargs: (x, scale))
    write_cache = Mock()
    monkeypatch.setattr(attention_c4_mxfp.torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(attention_c4_mxfp, "notify_kv_cache_written", Mock())
    monkeypatch.setattr(mxfp4_cache, "write_mxfp4_cache", write_cache)
    monkeypatch.setattr(mxfp4_cache, "scatter_v_scales", Mock())

    def forward_attention(query, query_scale, kv_cache, attn_metadata, output, *, copy_output, **kwargs):
        assert copy_output
        return output.copy_(qfa_output)

    monkeypatch.setattr(impl, "_forward_mxfp4_attention", forward_attention)
    metadata = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.tensor([0, 1]))
    cache = (None,) * (3 if static else 4)
    result = impl.forward(layer, q, k, v, cache, metadata, output=torch.empty_like(q))
    assert mxfp4_cache.scatter_v_scales.call_count == (0 if static else 1)
    assert write_cache.call_args.args[4] is cache

    assert not hasattr(layer, "_mxfp_cube_rotation_t")
    torch.testing.assert_close(layer.v_cache_scale, scale.flatten())
    torch.testing.assert_close(quantize.call_args_list[0].args[0], q @ qk.T.bfloat16())
    torch.testing.assert_close(quantize.call_args_list[1].args[0], k @ qk.T.bfloat16())
    expected_v = v if folded else v @ value_rotation.T.bfloat16()
    torch.testing.assert_close(write_cache.call_args.args[1], expected_v, rtol=0, atol=0)
    torch.testing.assert_close(result, qfa_output @ output_rotation.T.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("device_type", "has_prepare"),
    [(AscendDeviceType.A5, True), (AscendDeviceType.A5, False), (AscendDeviceType.A3, True)],
)
def test_checkpoint_selects_fused_prepare_when_available(monkeypatch, device_type, has_prepare):
    layer, method = layer_and_method()
    matrix = signed_hadamard(256)
    layer.v_cache_scale.weight_loader(layer.v_cache_scale, torch.full((512,), 127, dtype=torch.uint8))
    layer._mxfp_rotation.weight_loader(layer._mxfp_rotation, matrix)
    layer.impl.num_heads, layer.impl.num_kv_heads = 4, 1
    enable_custom_op = Mock(return_value=True)
    monkeypatch.setattr(mxfp_c4, "enable_custom_op", enable_custom_op)
    monkeypatch.setattr(mxfp_c4, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    ops = SimpleNamespace()
    if has_prepare:
        ops.mxfp4_fwht_qkv_cube_cache = Mock()
    monkeypatch.setattr(torch.ops, "_C_ascend", ops, raising=False)
    with patch("vllm_ascend.quantization.methods.kv_cache.mxfp_c8.get_current_vllm_config", return_value=runtime()):
        method.process_weights_after_loading(layer)
    matrix_bf16 = matrix.bfloat16()
    assert torch.equal(layer._mxfp_rotation_bf16, matrix_bf16)
    if device_type == AscendDeviceType.A5:
        enable_custom_op.assert_called_once_with()
    else:
        enable_custom_op.assert_not_called()
    if device_type == AscendDeviceType.A5 and has_prepare:
        assert torch.equal(layer._mxfp_cube_rotation_t, matrix_bf16.T)
    else:
        assert not hasattr(layer, "_mxfp_cube_rotation_t")
        assert torch.equal(layer._mxfp_inverse_rotation, matrix_bf16.T)
    value = torch.randn((1, 16, 512), dtype=torch.bfloat16)[..., ::2]
    for inverse, weight in ((False, matrix_bf16), (True, matrix_bf16.T)):
        result = _rotate_c4_heads(value, layer, inverse=inverse)
        expected = torch.mm(value.reshape(-1, 256), weight.contiguous()).reshape(value.shape)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert result.dtype == torch.bfloat16 and result.is_contiguous()


@pytest.mark.parametrize("method", ["mtp", "qwen3_5_mtp"])
@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "mxfp8", "mxfp4"])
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
        ("mtp", "deepseek_mtp", "auto", NotImplementedError),
        ("draft_model", "qwen3_5_mtp", "auto", NotImplementedError),
        ("mtp", "qwen3_5_mtp", "int8", ValueError),
        ("mtp", "qwen3_5_mtp", None, ValueError),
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


@pytest.mark.parametrize("static", [False, True])
def test_prepare_and_qfa_use_the_same_v_scale_mode(monkeypatch, static, c4_config):
    from vllm_ascend.attention import attention_c4_mxfp, flashinfer_qfa

    c4_config.mxfp4_static_v_scale = static
    layer, method = layer_and_method()
    codes = torch.arange(512).remainder(17).add(114).to(torch.uint8)
    layer.v_cache_scale.weight_loader(layer.v_cache_scale, codes)
    layer._mxfp_rotation.weight_loader(layer._mxfp_rotation, signed_hadamard(256))
    monkeypatch.setattr(flashinfer_qfa, "validate_static_v_scale_support", lambda: None)
    monkeypatch.setattr(mxfp_c4, "enable_custom_op", lambda: True)
    monkeypatch.setattr(mxfp_c4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    packed = torch.zeros((1, 16, 128), dtype=torch.uint8)
    prepare = Mock(return_value=(packed, torch.zeros((1, 16, 4, 2), dtype=torch.uint8)))
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(mxfp4_fwht_qkv_cube_cache=prepare))
    with patch("vllm_ascend.quantization.methods.kv_cache.mxfp_c8.get_current_vllm_config", return_value=runtime()):
        method.process_weights_after_loading(layer)

    impl = layer.impl
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = 16, 2, 256, 0.0625
    impl.kv_sharing_target_layer_name = impl.sliding_window = None
    impl.vllm_config = runtime()
    q = torch.zeros((1, 16, 256), dtype=torch.bfloat16)
    kv = q[:, :2].contiguous()
    qfa = Mock(return_value=q)
    monkeypatch.setattr(flashinfer_qfa, "quant_flash_attn", qfa)
    monkeypatch.setattr(impl, "_get_qfa_metadata", Mock())
    monkeypatch.setattr(attention_c4_mxfp, "notify_kv_cache_written", Mock())
    metadata = attention_c4_mxfp.AscendMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        slot_mapping=torch.tensor([0]),
        causal=True,
        query_start_loc_gpu=torch.tensor([0, 1]),
        seq_lens_gpu=torch.tensor([1]),
    )
    cache = (torch.empty((1, 2, 4, 512, 32), dtype=torch.uint8),) * 3
    if not static:
        cache += (torch.zeros((1, 2, 16, 8, 16, 2), dtype=torch.uint8),)
    impl.forward(layer, q, kv, kv, cache, metadata, output=torch.empty_like(q))
    assert prepare.call_args.args[4] is layer.v_cache_scale_float_reciprocal
    descale = qfa.call_args.args[5]
    assert descale.dtype == torch.float8_e8m0fnu
    if static:
        assert prepare.call_args.kwargs["write_v_scale"] is False
        assert prepare.call_args.args[5] is None and prepare.call_args.args[10] is None
        assert qfa.call_args.kwargs["v_descale_mode"] == "static"
        assert descale.is_contiguous() and descale is layer._mxfp_static_v_descale
        assert "_mxfp_static_v_descale" not in layer.state_dict()
        assert torch.equal(descale.view(torch.uint8), codes.view(2, 256, 1).expand(-1, -1, 2))
        impl.kv_sharing_target_layer_name = "other_layer"
        with pytest.raises(ValueError, match="cross-layer"):
            impl.forward(layer, q, kv, kv, cache, metadata, output=torch.empty_like(q))
    else:
        assert prepare.call_args.args[10] is cache[3]
        assert prepare.call_args.kwargs.get("write_v_scale", True)
        assert "v_descale_mode" not in qfa.call_args.kwargs
        assert descale.data_ptr() == cache[3].data_ptr()
    with pytest.raises(ValueError, match="cache views"):
        impl.forward(layer, q, kv, kv, cache[:-1], metadata, output=torch.empty_like(q))


def test_cube_inverse_writes_short_decode_to_caller_buffer(monkeypatch):
    from vllm_ascend.attention import attention_c4_mxfp

    impl = object.__new__(attention_c4_mxfp.AscendC4MXFPAttentionBackendImpl)
    impl.vllm_config = runtime()
    impl.k_quant_max = 7.25
    impl.num_heads, impl.head_size = 16, 256
    impl.q_quant_options = {}
    matrix = signed_hadamard(256).bfloat16()
    layer = SimpleNamespace(_mxfp_rotation_bf16=matrix, _mxfp_cube_rotation_t=matrix.T.contiguous())
    query = torch.randn((1, 16, 256), dtype=torch.bfloat16)
    output = torch.full((2, 16, 256), 37, dtype=torch.bfloat16)
    monkeypatch.setattr(attention_c4_mxfp.torch_npu, "npu_dynamic_mx_quant", lambda *args, **kwargs: (None, None))
    attention = Mock(return_value=query)
    monkeypatch.setattr(impl, "_forward_mxfp4_attention", attention)

    result = impl.forward(layer, query, None, None, (None,) * 4, SimpleNamespace(num_actual_tokens=1), output=output)

    assert result is output
    assert attention.call_args.kwargs["copy_output"] is False
    expected = torch.mm(query.view(-1, 256), matrix.T.contiguous()).view_as(query)
    torch.testing.assert_close(result[:1], expected, rtol=0, atol=0)
    assert torch.all(result[1:] == 37)


def test_missing_scale_and_missing_or_corrupt_matrix_fail():
    layer, method = layer_and_method()
    with pytest.raises(ValueError, match="V scale"):
        method.process_weights_after_loading(layer)
    layer.v_cache_scale.weight_loader(layer.v_cache_scale, torch.full((512, 1), 121, dtype=torch.uint8))
    with pytest.raises(ValueError, match="rotation"):
        method.process_weights_after_loading(layer)
    matrix = signed_hadamard(256)
    matrix[0, 0] *= -1
    layer._mxfp_rotation.weight_loader(layer._mxfp_rotation, matrix)
    with pytest.raises(ValueError, match="rotation"):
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


def test_checkpoint_mapping_and_dtype_guard():
    config = AscendModelSlimConfig(description())
    name = "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config_or_none"
    with patch(name, return_value=runtime()):
        mapper = config.get_cache_scale_mapper()
        mapped = dict(
            mapper.apply(
                [(PREFIX + ".fa_v.scale", 1), (PREFIX + ".c4_rotation.matrix", 2), (PREFIX + ".fa_v.offset", 3)]
            )
        )
        assert mapped == {PREFIX + ".attn.v_cache_scale": 1, PREFIX + ".attn._mxfp_rotation": 2}
    for dtype in ["auto", "bfloat16", "mxfp8"]:
        # Mapping is independent of the current model context, including the
        # BF16 MTP draft. The actual target method validates cache dtype.
        with patch(name, return_value=runtime(dtype)):
            assert config.get_cache_scale_mapper() is not None
        layer, method = layer_and_method()
        with (
            patch(
                "vllm_ascend.quantization.methods.kv_cache.mxfp_c4.get_current_vllm_config", return_value=runtime(dtype)
            ),
            pytest.raises(ValueError, match="mxfp4"),
        ):
            method.create_weights(layer)


@pytest.mark.parametrize("dtype", ["mxfp4", "bfloat16"])
def test_c4_fakquant_header_never_uses_mla_mapping(dtype):
    # ModelSlim AscendV1 writes this legacy header even for the C4 recipe.
    # Test all six FA tensors, not just the directly consumed V scale.
    desc = description()
    desc["fa_quant_type"] = "FAKQuant"
    weights = {}
    for head in ["q", "k", "v"]:
        for field in ["scale", "offset"]:
            key = PREFIX + ".fa_" + head + "." + field
            desc[key] = "FLOAT"
            weights[key] = torch.ones(512, 1)
    weights[PREFIX + ".c4_rotation.matrix"] = signed_hadamard(256)
    config = AscendModelSlimConfig(desc)
    name = "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config_or_none"
    with patch(name, return_value=runtime(dtype)):
        mapper = config.get_cache_scale_mapper()
        mapped = dict(mapper.apply(weights.items()))
        assert set(mapped) == {PREFIX + ".attn.v_cache_scale", PREFIX + ".attn._mxfp_rotation"}
        assert not config.enable_fa_quant
        # The nested Qwen loader can apply the mapper again.
        assert set(dict(mapper.apply(mapped.items()))) == set(mapped)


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


@pytest.mark.parametrize(("block_size", "expected"), [(None, None), (2048, 2048), ("2048", 2048)])
def test_mtp_draft_kv_block_size_parses_in_ascend_config(block_size, expected):
    config = AscendConfig(mtp_draft_kv_block_size=block_size, sparse_kv_offload_config=SparseKVOffloadConfig())

    assert config.mtp_draft_kv_block_size == expected


@pytest.mark.parametrize("static", [False, True])
def test_unrotated_mtp_uses_unit_scale_and_raw_qkv(monkeypatch, c4_config, static):
    from vllm_ascend.attention import attention_c4_mxfp as c4
    from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl
    from vllm_ascend.ops.triton import mxfp4_cache

    c4_config.mxfp4_static_v_scale = static
    monkeypatch.setattr("vllm_ascend.attention.flashinfer_qfa.validate_static_v_scale_support", lambda: None)
    layer = torch.nn.Module()
    layer.num_kv_heads = 2
    layer.head_size = layer.head_size_v = 256
    layer.impl = object.__new__(AscendC8MXFPAttentionBackendImpl.__base__)
    method = AscendC4MXFPKVCacheAttentionMethod({}, "mtp.layers.0.self_attn.attn", unrotated_mtp=True)
    monkeypatch.setattr(mxfp_c4, "get_current_vllm_config", runtime)
    monkeypatch.setattr("vllm_ascend.quantization.methods.kv_cache.mxfp_c8.get_current_vllm_config", runtime)
    method.create_weights(layer)
    method.process_weights_after_loading(layer)
    assert set(dict(layer.named_parameters())).isdisjoint({"_mxfp_rotation", "_mxfp_v4_value_rotation"})
    assert torch.all(layer.v_cache_scale == 127)
    assert torch.all(layer.v_cache_scale_float_reciprocal == 1)
    if static:
        assert torch.all(layer._mxfp_static_v_descale.view(torch.uint8) == 127)
    impl = layer.impl
    impl.vllm_config = runtime()
    impl.kv_sharing_target_layer_name = None
    impl.qfa_kv_layout = "PA_NZ"
    impl.head_size = 256
    q = torch.randn(2, 4, 256, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 256, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    expected = torch.randn_like(q)
    quantize = Mock(side_effect=lambda x, **kw: (x, None))
    monkeypatch.setattr(c4.torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(c4, "_rotate_c4_heads", Mock(side_effect=AssertionError("unexpected rotation")))
    monkeypatch.setattr(c4, "notify_kv_cache_written", Mock())
    write = Mock()
    monkeypatch.setattr(mxfp4_cache, "write_mxfp4_cache", write)
    monkeypatch.setattr(mxfp4_cache, "scatter_v_scales", Mock())

    def attention(query, query_scale, cache, metadata, output, *, copy_output, static_v_descale, **kwargs):
        assert copy_output and (static_v_descale is not None) == static
        return output.copy_(expected)

    monkeypatch.setattr(impl, "_forward_mxfp4_attention", attention)
    metadata = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.tensor([0, 1]))
    result = impl.forward(layer, q, k, v, (None,) * (3 if static else 4), metadata, output=torch.empty_like(q))
    assert len(quantize.call_args_list) == 2
    for call, tensor in zip(quantize.call_args_list, (q, k)):
        assert torch.equal(call.args[0], tensor)
        assert call.kwargs["block_size"] == 32 and call.kwargs["scale_alg"] == 2
    assert torch.equal(write.call_args.args[1], v)
    assert mxfp4_cache.scatter_v_scales.call_count == (0 if static else 1)
    assert torch.equal(result, expected)
