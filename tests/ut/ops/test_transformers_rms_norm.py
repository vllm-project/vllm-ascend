from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.models.transformers.fusers import rms_norm as upstream_norm

from vllm_ascend import utils
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile, get_hardware_profile
from vllm_ascend.ops.transformers_rms_norm import AscendTPAwareRMSNorm


@pytest.fixture(params=["default", "310p"])
def norm_config(request):
    config = MagicMock()
    config.quant_config = None
    config.compilation_config.custom_ops = ["all"]
    # Exercise the real CustomOp dispatch on CPU, mocking only platform detection.
    platform = MagicMock()
    for name in ("is_rocm", "is_cpu", "is_tpu", "is_xpu"):
        getattr(platform, name).return_value = False
    platform.is_out_of_tree.return_value = True
    device_type = AscendDeviceType._310P if request.param == "310p" else AscendDeviceType.A2
    with (
        set_current_vllm_config(config),
        patch("vllm.model_executor.custom_op.current_platform", platform),
        patch.object(upstream_norm, "model_parallel_is_initialized", return_value=False),
        patch.dict(op_registry_oot, clear=True),
        patch.object(utils, "_ASCEND_CUSTOMOP_IS_REIGISTERED", False),
        patch.object(utils, "REGISTERED_ASCEND_OPS", {}),
        patch.object(utils, "get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
    ):
        utils.register_ascend_customop(config)
        yield config


def rms_reference(x, weight, eps):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized.to(weight.dtype) * weight).to(x.dtype)


@pytest.mark.parametrize(
    "norm_config, dtype",
    [
        ("default", torch.float16),
        ("default", torch.bfloat16),
        ("default", torch.float32),
        ("310p", torch.float16),
        ("310p", torch.float32),
    ],
    indirect=["norm_config"],
)
@pytest.mark.parametrize("shape", [(2, 3, 16), (0, 16)])
def test_tp_aware_norm_registration_and_dispatch(norm_config, dtype, shape):
    norm = upstream_norm.TPAwareRMSNorm(shape[-1], eps=1e-5, dtype=dtype)
    assert type(norm) is op_registry_oot["TPAwareRMSNorm"]
    assert isinstance(norm, upstream_norm.TPAwareRMSNorm)
    assert (norm.tp_size, norm.tp_rank) == (1, 0)
    assert norm.bias is None
    assert not norm.bias_loaded
    x = torch.randn(shape, dtype=dtype)
    expected = rms_reference(x, norm.weight, norm.variance_epsilon)

    with (
        patch("torch_npu.npu_rms_norm", return_value=(expected, None)) as kernel,
        patch.object(upstream_norm, "tensor_model_parallel_all_gather") as gather,
    ):
        assert norm(x) is expected

    kernel.assert_called_once_with(x, norm.weight, norm.variance_epsilon)
    gather.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("sharded", [False, True])
def test_tp_aware_norm_preserves_gather_normalize_and_split(norm_config, rank, sharded):
    with (
        patch.object(upstream_norm, "model_parallel_is_initialized", return_value=True),
        patch.object(upstream_norm, "get_tensor_model_parallel_world_size", return_value=2),
        patch.object(upstream_norm, "get_tensor_model_parallel_rank", return_value=rank),
    ):
        norm = upstream_norm.TPAwareRMSNorm(8)
    assert (norm.tp_size, norm.tp_rank) == (2, rank)
    full = torch.arange(1, 17, dtype=torch.float32).view(2, 8)
    x = full.chunk(2, dim=-1)[rank] if sharded else full
    expected = rms_reference(full, norm.weight, norm.variance_epsilon)

    def kernel(input_, weight, eps):
        return rms_reference(input_, weight, eps), None

    with (
        patch("torch_npu.npu_rms_norm", side_effect=kernel) as rms_norm,
        patch.object(upstream_norm, "tensor_model_parallel_all_gather", return_value=full) as gather,
    ):
        actual = norm(x)

    torch.testing.assert_close(actual, expected.chunk(2, dim=-1)[rank] if sharded else expected)
    if sharded:
        gather.assert_called_once()
        assert gather.call_args.args[0].is_contiguous()
        torch.testing.assert_close(gather.call_args.args[0], x)
    else:
        gather.assert_not_called()
    assert rms_norm.call_args.args[0] is full


def test_tp_aware_norm_rejects_uneven_shard_before_kernel(norm_config):
    norm = upstream_norm.TPAwareRMSNorm(8)
    norm.tp_size = 2
    with (
        patch("torch_npu.npu_rms_norm") as kernel,
        patch.object(upstream_norm, "tensor_model_parallel_all_gather") as gather,
        pytest.raises(ValueError, match="does not tile it evenly"),
    ):
        norm(torch.ones(2, 3))
    kernel.assert_not_called()
    gather.assert_not_called()


@pytest.mark.parametrize("has_weight", [False, True])
def test_tp_aware_norm_initializes_ascend_weights_and_bias(norm_config, has_weight):
    norm_config.quant_config = MagicMock()
    norm_config.quant_config.quant_description = {"model.layers.0.input_layernorm.bias": "W8A8"}
    norm = upstream_norm.TPAwareRMSNorm(8, has_weight=has_weight)
    assert norm.has_weight is has_weight
    if has_weight:
        assert dict(norm.named_parameters())["weight"] is norm.weight
    else:
        assert dict(norm.named_buffers())["weight"] is norm.weight
        assert "weight" not in norm.state_dict()
    bias = torch.arange(8, dtype=torch.float32)
    norm.bias.weight_loader(norm.bias, bias)
    assert norm.bias_loaded
    x = torch.ones(2, 8)
    with patch("torch_npu.npu_rms_norm", return_value=(x.clone(), None)):
        torch.testing.assert_close(norm(x), x + bias)


@pytest.mark.parametrize("custom_ops, enabled", [(["all", "-rms_norm"], False), (["none", "+rms_norm"], True)])
def test_tp_aware_norm_preserves_rms_norm_switch(norm_config, custom_ops, enabled):
    norm_config.compilation_config.custom_ops = custom_ops
    norm = upstream_norm.TPAwareRMSNorm(8)
    x = torch.randn(2, 8)
    expected = rms_reference(x, norm.weight, norm.variance_epsilon)
    with patch("torch_npu.npu_rms_norm", return_value=(expected, None)) as kernel:
        torch.testing.assert_close(norm(x), expected)

    if enabled:
        kernel.assert_called_once_with(x, norm.weight, norm.variance_epsilon)
    else:
        kernel.assert_not_called()


@pytest.mark.parametrize("with_residual", [False, True])
def test_tp_aware_norm_preserves_loaded_bias_in_native_fallback(norm_config, with_residual):
    norm_config.quant_config = MagicMock()
    norm_config.quant_config.quant_description = {"model.layers.0.input_layernorm.bias": "W8A8"}
    x = torch.randn(2, 8)
    residual = torch.randn_like(x) if with_residual else None
    added = x + residual if with_residual else x
    bias = torch.linspace(-1, 1, 8)
    norm = upstream_norm.TPAwareRMSNorm(8)
    norm.bias.weight_loader(norm.bias, bias)
    norm_config.compilation_config.custom_ops = ["none"]
    native_norm = upstream_norm.TPAwareRMSNorm(8)
    native_norm.bias.weight_loader(native_norm.bias, bias)
    unbiased = rms_reference(added, norm.weight, norm.variance_epsilon)
    expected = unbiased + bias

    with (
        patch("vllm_ascend.ops.layernorm.enable_custom_op", return_value=False),
        patch("torch_npu.npu_rms_norm", return_value=(unbiased.clone(), None)) as rms_norm,
        patch("torch_npu.npu_add_rms_norm", create=True, return_value=(unbiased.clone(), None, added)) as add_norm,
    ):
        native = native_norm(x, residual)
        rms_norm.assert_not_called()
        add_norm.assert_not_called()
        device = norm(x, residual)

    if with_residual:
        add_norm.assert_called_once()
        torch.testing.assert_close(native, (expected, added))
    else:
        rms_norm.assert_called_once()
        torch.testing.assert_close(native, expected)
    torch.testing.assert_close(device, native)


@pytest.mark.parametrize("norm_config", ["310p"], indirect=True)
@pytest.mark.parametrize(
    "width, input_dtype, weight_dtype",
    [
        pytest.param(8, torch.float16, torch.float16, id="short-fp16"),
        pytest.param(16, torch.bfloat16, torch.bfloat16, id="bf16"),
        pytest.param(16, torch.float16, torch.float32, id="mixed-dtype"),
    ],
)
def test_tp_aware_norm_310p_falls_back_for_unsupported_rms_norm_inputs(norm_config, width, input_dtype, weight_dtype):
    norm = upstream_norm.TPAwareRMSNorm(width, dtype=weight_dtype)
    x = torch.randn(2, width, dtype=input_dtype)
    expected = rms_reference(x, norm.weight, norm.variance_epsilon)
    with patch("torch_npu.npu_rms_norm") as kernel:
        torch.testing.assert_close(norm(x), expected)
    kernel.assert_not_called()


def test_tp_aware_norm_preserves_residual_interface(norm_config):
    norm = upstream_norm.TPAwareRMSNorm(8)
    x = torch.randn(2, 8)
    residual = torch.randn_like(x)
    added = x + residual
    expected = rms_reference(added, norm.weight, norm.variance_epsilon)
    with (
        patch("vllm_ascend.ops.layernorm.enable_custom_op", return_value=False),
        patch("torch_npu.npu_add_rms_norm", create=True, return_value=(expected, None, added)) as add_norm,
        patch("torch_npu.npu_rms_norm") as rms_norm,
    ):
        output, output_residual = norm(x, residual)
    assert output is expected
    assert output_residual is added
    add_norm.assert_called_once_with(x, residual, norm.weight, norm.variance_epsilon)
    rms_norm.assert_not_called()


@pytest.mark.parametrize("kwargs", [{"hidden_size": 0, "has_weight": False}, {"hidden_size": 8, "var_hidden_size": 4}])
@pytest.mark.parametrize("with_residual", [False, True])
def test_tp_aware_norm_keeps_native_for_unsupported_kernel_inputs(norm_config, kwargs, with_residual):
    norm = upstream_norm.TPAwareRMSNorm(**kwargs)
    norm.tp_size = 2
    x = torch.randn(2, 8)
    residual = torch.randn_like(x) if with_residual else None
    expected = (torch.ones_like(x), torch.ones_like(x)) if with_residual else torch.ones_like(x)
    with (
        patch.object(upstream_norm.RMSNorm, "forward_native", return_value=expected) as native,
        patch("torch_npu.npu_rms_norm") as kernel,
        patch("torch_npu.npu_add_rms_norm", create=True) as add_kernel,
        patch.object(upstream_norm, "tensor_model_parallel_all_gather") as gather,
    ):
        assert norm(x, residual) is expected
    native.assert_called_once_with(x, residual)
    kernel.assert_not_called()
    add_kernel.assert_not_called()
    gather.assert_not_called()


def test_tp_aware_norm_selects_hardware_implementation():
    if get_current_hardware_profile().supports(HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS):
        from vllm_ascend._310p.ops.transformers_rms_norm import AscendTPAwareRMSNorm310

        assert op_registry_oot["TPAwareRMSNorm"] is AscendTPAwareRMSNorm310
    else:
        assert op_registry_oot["TPAwareRMSNorm"] is AscendTPAwareRMSNorm
