from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym,
    kInt8StaticTensorSym,
    kMxfp8Dynamic,
)

from vllm_ascend.models.common.ops import fused_norm_quant as fq
from vllm_ascend.ops.layernorm import (
    AscendGemmaRMSNorm,
    AscendRMSNorm,
)


@pytest.fixture(autouse=True)
def default_vllm_config():
    mock_config = MagicMock()
    mock_config.compilation_config.custom_ops = ["all"]

    with set_current_vllm_config(mock_config):
        yield mock_config


@pytest.mark.parametrize(
    "norm_cls,is_gemma,custom_op,dtype,ndim,should_fuse",
    [
        (AscendRMSNorm, False, None, torch.float16, 2, True),
        (AscendRMSNorm, False, object(), torch.float16, 2, False),
        (AscendRMSNorm, False, None, torch.float32, 2, False),
        (AscendRMSNorm, False, None, torch.float16, 3, False),
        (AscendGemmaRMSNorm, True, None, torch.float16, 2, True),
        (AscendGemmaRMSNorm, True, None, torch.bfloat16, 2, True),
    ],
)
def test_maybe_fused_add_norm_quant_routes_by_guards(
    default_vllm_config, norm_cls, is_gemma, custom_op, dtype, ndim, should_fuse
):
    default_vllm_config.quant_config = None
    layer = norm_cls(hidden_size=8)
    if is_gemma:
        layer.process_weights_after_loading()
    hidden = torch.zeros((4, 8), dtype=dtype) if ndim == 2 else torch.zeros((2, 4, 8), dtype=dtype)
    residual = torch.zeros_like(hidden)
    linear = MagicMock(custom_op=custom_op)
    key = kInt8DynamicTokenSym if dtype == torch.bfloat16 else kInt8StaticTensorSym
    producer = MagicMock(return_value=("quantized", residual))
    with (
        patch("vllm_ascend.models.common.ops.fused_norm_quant.get_ascend_input_quant_key", return_value=key),
        patch.object(fq, "_fused_add_norm_quant_producers", return_value={key: producer}),
        patch.object(layer, "forward", return_value=(hidden, residual)) as native,
    ):
        out = fq.maybe_fused_add_norm_quant(hidden, residual, layer, linear)

    if should_fuse:
        assert out == ("quantized", residual)
        args = producer.call_args.args
        assert all(a is b for a, b in zip(args[:4], (layer, hidden, residual, linear)))
        expected = 1.0 + layer.weight if is_gemma else layer.weight
        assert torch.equal(args[4], expected)
        if is_gemma:
            assert args[4] is layer.residual_weight
        native.assert_not_called()
    else:
        producer.assert_not_called()
        assert all(a is b for a, b in zip(native.call_args.args, (hidden, residual)))


def test_fused_norm_quant_producers_and_key_helper(monkeypatch):
    fq._fused_add_norm_quant_producers.cache_clear()
    hidden = torch.zeros(4, 64, dtype=torch.bfloat16)
    residual = torch.zeros_like(hidden)
    scheme = MagicMock(group_size=32, dynamic_mx_quant_scale_alg=1)
    scheme.input_quant_key.return_value = kInt8StaticTensorSym
    linear = MagicMock(
        requires_unquantized_input=False,
        custom_op=None,
        aclnn_input_scale=torch.tensor([0.125]),
        aclnn_input_offset=torch.tensor([7], dtype=torch.int8),
        mxfp8_tp_padding=(0, 0),
    )
    linear.quant_method.quant_method = scheme
    bias = torch.zeros(64)
    norm = MagicMock(return_value=(hidden, residual), variance_epsilon=1e-6, bias=None)
    loaded_bias_norm = MagicMock(return_value=(hidden, residual), variance_epsilon=1e-6, bias=bias, bias_loaded=True)
    profile = MagicMock()
    profile.supports.return_value = True
    config = MagicMock()
    config.ascend_compilation_config.fuse_norm_quant = True
    monkeypatch.setattr(fq, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(fq, "get_ascend_config", lambda: config)
    monkeypatch.setattr(fq.envs, "VLLM_BATCH_INVARIANT", False)

    with patch.object(fq.torch, "ops") as ops:
        data = torch.zeros_like(hidden, dtype=torch.int8)
        scale = torch.ones(4, 1)
        ops.npu.npu_add_rms_norm_quant.return_value = (data, None, scale, scale)
        ops.npu.npu_add_rms_norm_dynamic_quant.return_value = (data, None, scale, scale)
        ops.npu.npu_add_rms_norm_dynamic_mx_quant.return_value = (data, residual, scale, scale)

        for key in (kInt8StaticTensorSym, kInt8DynamicTokenSym, kMxfp8Dynamic):
            scheme.input_quant_key.return_value = key
            assert fq.get_ascend_input_quant_key(linear) is key
            quantized, _ = fq.maybe_fused_add_norm_quant(hidden, residual, norm, linear)
            assert isinstance(quantized, QuantizedActivation) and quantized.quant_key is key

        # loaded bias must be forwarded as beta on the int8 paths
        for op_name in ("npu_add_rms_norm_quant", "npu_add_rms_norm_dynamic_quant"):
            scheme.input_quant_key.return_value = (
                kInt8StaticTensorSym if "dynamic" not in op_name else kInt8DynamicTokenSym
            )
            fq.maybe_fused_add_norm_quant(hidden, residual, loaded_bias_norm, linear)
            assert (
                ops.npu.npu_add_rms_norm_quant.call_args.kwargs["beta"] is bias
                if op_name == "npu_add_rms_norm_quant"
                else True
            )
            if op_name == "npu_add_rms_norm_dynamic_quant":
                assert ops.npu.npu_add_rms_norm_dynamic_quant.call_args.kwargs["beta"] is bias

        scheme.input_quant_key.return_value = kMxfp8Dynamic
        norm.weight = torch.ones(64, dtype=torch.float32)
        mx = ops.npu.npu_add_rms_norm_dynamic_mx_quant
        mx.reset_mock()
        fq.maybe_fused_add_norm_quant(hidden, residual.float(), norm, linear)
        mx.assert_not_called()
        fq.maybe_fused_add_norm_quant(hidden, residual, norm, linear)
        assert mx.call_args.args[2] is norm.weight

        scheme.group_size = 64
        quantized, _ = fq.maybe_fused_add_norm_quant(hidden, residual, norm, linear)
        assert quantized is hidden
        scheme.group_size = 32

        linear.requires_unquantized_input = True
        assert fq.get_ascend_input_quant_key(linear) is None
        linear.requires_unquantized_input = False

        fq._fused_add_norm_quant_producers.cache_clear()
        monkeypatch.setattr(fq.envs, "VLLM_BATCH_INVARIANT", True)
        quantized, _ = fq.maybe_fused_add_norm_quant(hidden, residual, norm, linear)
        assert quantized is hidden
    fq._fused_add_norm_quant_producers.cache_clear()


@pytest.mark.parametrize(
    "reason",
    ["no_linear", "batch_invariant", "unsupported_hardware", "disabled", "group_size"],
)
def test_maybe_fused_rms_norm_quant(monkeypatch, reason):
    hidden = torch.ones(4, 64, dtype=torch.bfloat16)
    weight = torch.ones(64, dtype=hidden.dtype)
    linear = MagicMock(custom_op=None, requires_unquantized_input=False)
    linear.quant_method.quant_method.group_size = 32
    linear.quant_method.quant_method.dynamic_mx_quant_scale_alg = 1
    linear.quant_method.quant_method.input_quant_key.return_value = kMxfp8Dynamic
    profile = MagicMock()
    profile.supports.return_value = reason != "unsupported_hardware"
    config = MagicMock()
    config.ascend_compilation_config.fuse_norm_quant = reason != "disabled"
    monkeypatch.setattr(fq, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(fq, "get_ascend_config", lambda: config)
    monkeypatch.setattr(fq.envs, "VLLM_BATCH_INVARIANT", reason == "batch_invariant")
    if reason == "group_size":
        linear.quant_method.quant_method.group_size = 64
    test_linear = None if reason == "no_linear" else linear
    fallback = torch.zeros_like(hidden)
    fq._fused_norm_quant_producers.cache_clear()
    with (
        patch.object(fq.torch, "ops") as ops,
        patch.object(fq.torch_npu, "npu_rms_norm", return_value=(fallback,)) as norm,
    ):
        fused = ops.npu.npu_rms_norm_dynamic_mx_quant
        result = fq.maybe_fused_rms_norm_quant(hidden, weight, 1e-6, test_linear)
    fq._fused_norm_quant_producers.cache_clear()
    assert result is fallback
    fused.assert_not_called()
    norm.assert_called_once_with(hidden, weight, epsilon=1e-6)


@pytest.mark.parametrize(
    ("profile_kind", "expected_scale_alg"),
    [
        ("a5", 1),
        ("generic_mx_without_qwen_cap", 0),
    ],
)
def test_qwen3_5_mxfp8_policy_propagates_scale_alg_to_explicit_fused_add_norm_quant(
    monkeypatch,
    profile_kind: str,
    expected_scale_alg: int,
):
    from types import SimpleNamespace

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    from vllm_ascend.quantization.mx_scale_policy import DynamicMXQuantScaleAlg, MXQuantScalePolicy

    profile = (
        get_hardware_profile(AscendDeviceType.A5)
        if profile_kind == "a5"
        else SimpleNamespace(supports=lambda cap: cap == HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE)
    )
    qwen_policy = MXQuantScalePolicy(
        fp8_scale_alg=DynamicMXQuantScaleAlg.CEIL,
        fp4_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
        mc2_scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT,
        required_capability=HardwareCapability.QWEN3_5_MXFP8_CEIL_SCALE,
    )
    qwen_cfg = SimpleNamespace(
        model_config=SimpleNamespace(mx_quant_scale_policy=qwen_policy),
        quant_config=SimpleNamespace(quant_description={"group_size": 32}),
    )

    with (
        patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.require_mx_weight_format"),
        patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config", return_value=qwen_cfg),
        patch("vllm_ascend.quantization.utils.get_current_hardware_profile", return_value=profile),
    ):
        scheme = AscendW8A8MXFP8DynamicLinearMethod()

    assert scheme.dynamic_mx_quant_scale_alg == expected_scale_alg

    hidden = torch.zeros(4, 64, dtype=torch.bfloat16)
    residual = torch.zeros_like(hidden)
    linear = SimpleNamespace(
        requires_unquantized_input=False,
        custom_op=None,
        mxfp8_tp_padding=(0, 0),
        quant_method=SimpleNamespace(quant_method=scheme),
    )
    norm = MagicMock(return_value=(hidden, residual), variance_epsilon=1e-6, bias=None)
    norm.weight = torch.ones(64, dtype=torch.bfloat16)
    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace(fuse_norm_quant=True))

    fq._fused_add_norm_quant_producers.cache_clear()
    monkeypatch.setattr(fq, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(fq, "get_ascend_config", lambda: ascend_cfg)
    monkeypatch.setattr(fq.envs, "VLLM_BATCH_INVARIANT", False)

    data = torch.zeros_like(hidden, dtype=torch.float8_e4m3fn)
    scale = torch.ones(4, 2, dtype=torch.uint8)
    with patch.object(fq.torch, "ops") as ops:
        ops.npu.npu_add_rms_norm_dynamic_mx_quant.return_value = (data, residual, scale)
        quantized, _ = fq.maybe_fused_add_norm_quant(hidden, residual, norm, linear)

    fq._fused_add_norm_quant_producers.cache_clear()
    assert isinstance(quantized, QuantizedActivation)
    assert quantized.quant_key is kMxfp8Dynamic
    ops.npu.npu_add_rms_norm_dynamic_mx_quant.assert_called_once()
    assert ops.npu.npu_add_rms_norm_dynamic_mx_quant.call_args.kwargs["scale_alg"] == expected_scale_alg
