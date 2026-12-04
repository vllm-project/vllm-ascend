from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym,
    kInt8StaticTensorSym,
    kMxfp8Dynamic,
)
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.model_executor.fusion import fused_norm_quant as fused_norm_quant_module
from vllm_ascend.ops import layernorm as ascend_layernorm
from vllm_ascend.ops.layernorm import (
    AscendFusedRMSNormGated,
    AscendGemmaRMSNorm,
    AscendRMSNorm,
    AscendRMSNormGated,
    LayerNormFn,
)
from vllm_ascend.utils import enable_custom_op

enable_custom_op()


@pytest.fixture
def dummy_tensor():
    return torch.randn(4, 8, dtype=torch.float16)


def mock_rms_norm(x, weight, eps):
    return x + 1, None


def mock_add_rms_norm(x, residual, weight, eps):
    return 2 * x, None, 2 * residual


def mock_add_rms_norm_bias(x, residual, weight, bias, eps):
    if bias is None:
        return 2 * x, None, 2 * residual
    else:
        return 2 * x + bias, None, 2 * residual


@pytest.fixture(autouse=True)
def default_vllm_config():
    mock_config = MagicMock()
    mock_config.compilation_config.custom_ops = ["all"]

    with set_current_vllm_config(mock_config):
        yield mock_config


@pytest.mark.skip("Skip as register_kernels has NPU SocName checking in CANN 8.5.0.")
@pytest.mark.parametrize("residual", [None, torch.randn(4, 8, dtype=torch.float32)])
@patch("torch_npu.npu_rms_norm", side_effect=mock_rms_norm)
@patch("torch_npu.npu_add_rms_norm", side_effect=mock_add_rms_norm)
@patch("torch.ops._C_ascend.npu_add_rms_norm_bias", side_effect=mock_add_rms_norm_bias)
def test_RMSNorm_forward(
    mock_add_rms_norm_bias, mock_add_rmsnorm, mock_rmsnorm, residual, dummy_tensor, default_vllm_config
):
    layer = RMSNorm(hidden_size=8, eps=1e-05)
    if residual is not None:
        out_x, out_residual = layer.forward_oot(dummy_tensor, residual)
        expected_out_x = 2 * dummy_tensor
        expected_out_residual = 2 * residual
        mock_add_rms_norm_bias.assert_called_once()
        assert torch.allclose(out_x, expected_out_x)
        assert torch.allclose(out_residual, expected_out_residual)
    else:
        out_x = layer.forward_oot(dummy_tensor, residual)
        expected_out_x = dummy_tensor + 1

        mock_rmsnorm.assert_called_once()
        assert torch.allclose(out_x, expected_out_x)


def test_RMSNorm_supports_quant_config_without_quant_description(default_vllm_config):
    default_vllm_config.quant_config = object()

    layer = RMSNorm(hidden_size=8, eps=1e-05)

    assert layer.bias is None


def test_ascend_rms_norm_registers_existing_weightless_tensor_as_buffer(monkeypatch, default_vllm_config):
    default_vllm_config.quant_config = None
    original_init = RMSNorm.__init__
    original_weights = []

    def capture_weight(module, *args, **kwargs):
        original_init(module, *args, **kwargs)
        original_weights.append(module.weight)

    monkeypatch.setattr(RMSNorm, "__init__", capture_weight)
    layer = AscendRMSNorm(hidden_size=8, has_weight=False)

    assert layer.weight is original_weights[-1]
    assert dict(layer.named_buffers())["weight"] is layer.weight
    assert "weight" not in dict(layer.named_parameters())
    assert "weight" not in layer.state_dict()


def test_ascend_rms_norm_keeps_learned_weight_as_parameter(default_vllm_config):
    default_vllm_config.quant_config = None
    layer = AscendRMSNorm(hidden_size=8, has_weight=True)

    assert isinstance(layer.weight, torch.nn.Parameter)
    assert dict(layer.named_parameters())["weight"] is layer.weight
    assert "weight" not in dict(layer.named_buffers())
    assert "weight" in layer.state_dict()


def test_RMSNorm_creates_bias_from_quant_description(default_vllm_config):
    quant_config = MagicMock()
    quant_config.quant_description = {"model.layers.0.input_layernorm.bias": "W8A8"}
    default_vllm_config.quant_config = quant_config

    layer = RMSNorm(hidden_size=8, eps=1e-05)

    assert layer.bias is not None
    assert not layer.bias.requires_grad


@patch("vllm_ascend.ops.layernorm.enable_custom_op", return_value=True)
@patch("torch.ops._C_ascend.npu_add_rms_norm_bias", create=True, side_effect=mock_add_rms_norm_bias)
@patch("torch_npu.npu_add_rms_norm", create=True, side_effect=mock_add_rms_norm)
def test_GemmaRMSNorm_residual_uses_native_op(
    mock_native, mock_bias_op, _custom_op_enabled, dummy_tensor, default_vllm_config
):
    """GemmaRMSNorm has no beta, so AddRmsNormBias has nothing to fuse.

    The operator is only reachable where the custom OPP is installed, while the
    native operator computes the same result everywhere.

    ``enable_custom_op`` is pinned to True even though the method no longer
    consults it: that is what the removed branch keyed on, so the pin makes this
    test fail against the previous implementation on a CPU runner too, where the
    ambient value is False and both implementations would otherwise agree.
    """
    layer = GemmaRMSNorm(hidden_size=8, eps=1e-05)
    assert not hasattr(layer, "bias")

    residual = torch.randn(4, 8, dtype=torch.float16)
    out_x, out_residual = layer.forward_oot(dummy_tensor, residual)

    mock_native.assert_called_once()
    mock_bias_op.assert_not_called()
    assert torch.allclose(out_x, 2 * dummy_tensor)
    assert torch.allclose(out_residual, 2 * residual)


def test_FusedRMSNormGated_dispatches_to_ascend_kernel(default_vllm_config):
    layer = FusedRMSNormGated(hidden_size=8, eps=1e-6, activation="sigmoid")
    x = torch.randn(1, 4, 2, 8)
    gate = torch.randn(4, 2, 8)
    residual = torch.randn_like(x)
    expected = (torch.empty_like(x), torch.empty_like(x))

    with patch("vllm_ascend.ops.fused_rms_norm_gated.rms_norm_gated", return_value=expected) as fused_norm_gate:
        actual = layer(x, gate, residual=residual, prenorm=True, residual_in_fp32=True)

    assert isinstance(layer, AscendFusedRMSNormGated)
    assert actual is expected
    fused_norm_gate.assert_called_once_with(
        x,
        gate,
        layer.weight,
        layer.bias,
        "sigmoid",
        residual=residual,
        eps=1e-6,
        prenorm=True,
        residual_in_fp32=True,
        out=None,
    )


@pytest.mark.parametrize("activation", ["sigmoid", "swish"])
def test_RMSNormGated_forwards_activation(default_vllm_config, activation):
    layer = AscendRMSNormGated(
        hidden_size=8,
        eps=1e-6,
        norm_before_gate=True,
        activation=activation,
    )
    x = torch.randn(2, 8)
    z = torch.randn_like(x)
    expected = torch.empty_like(x)

    with patch.object(LayerNormFn, "apply", return_value=expected) as apply:
        assert layer.forward_oot(x, z) is expected

    assert apply.call_args.args[-1] == activation


def test_LayerNormFn_forwards_sigmoid_to_npu_kernel(default_vllm_config):
    x = torch.randn(2, 8)
    z = torch.randn_like(x)
    weight = torch.ones(8)
    bias = torch.zeros(8)
    expected = torch.empty_like(x)
    rstd = torch.ones(2)

    with patch(
        "vllm_ascend.ops.layernorm.layer_norm_fwd_npu",
        return_value=(expected, None, rstd),
    ) as npu_kernel:
        actual = LayerNormFn.apply(
            x,
            weight,
            bias,
            z,
            1e-6,
            None,
            True,
            True,
            "sigmoid",
        )

    assert actual.data_ptr() == expected.data_ptr()
    assert npu_kernel.call_args.kwargs["activation"] == "sigmoid"


@pytest.mark.skipif(
    get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES),
    reason="310P device unittest case.",
)
@pytest.mark.parametrize("residual", [None, torch.randn(4, 8, dtype=torch.float16)])
@patch("torch_npu.npu_rms_norm", side_effect=mock_rms_norm)
@patch("torch_npu.npu_add_rms_norm", side_effect=mock_add_rms_norm)
def test_RMSNorm_forward_310p(mock_add_rmsnorm, mock_rmsnorm, residual, dummy_tensor, default_vllm_config):
    layer = RMSNorm(hidden_size=8, eps=1e-05)
    if residual is not None:
        out_x, out_residual = layer.forward_oot(dummy_tensor, residual)
        expected_out_x = 2 * dummy_tensor
        expected_out_residual = 2 * residual
        mock_add_rmsnorm.assert_called_once()
        assert torch.allclose(out_x, expected_out_x)
        assert torch.allclose(out_residual, expected_out_residual)
    else:
        out_x = layer.forward_oot(dummy_tensor, residual)
        expected_out_x = dummy_tensor + 1
        mock_rmsnorm.assert_called_once()
        assert torch.allclose(out_x, expected_out_x)


class _CountingQuantDescription(dict):
    """Counts full scans so the cache can be asserted on."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scans = 0

    def __iter__(self):
        self.scans += 1
        return super().__iter__()


@pytest.fixture
def clean_norm_bias_cache():
    ascend_layernorm._NORM_BIAS_IN_QUANT_DESCRIPTION.clear()
    yield
    ascend_layernorm._NORM_BIAS_IN_QUANT_DESCRIPTION.clear()


def test_norm_bias_lookup_scans_quant_description_once(clean_norm_bias_cache):
    """Every RMSNorm used to rescan the whole quant_description."""
    quant_description = _CountingQuantDescription(
        {
            "model.layers.0.self_attn.q_proj.weight": "W8A8",
            "model.layers.0.input_layernorm.norm.bias": "FLOAT",
        }
    )

    assert ascend_layernorm._quant_description_has_norm_bias(quant_description) is True
    assert ascend_layernorm._quant_description_has_norm_bias(quant_description) is True

    assert quant_description.scans == 1


def test_norm_bias_lookup_reports_missing_bias(clean_norm_bias_cache):
    quant_description = {"model.layers.0.self_attn.q_proj.weight": "W8A8"}

    assert ascend_layernorm._quant_description_has_norm_bias(quant_description) is False


def test_norm_bias_lookup_ignores_a_stale_entry(clean_norm_bias_cache):
    """An id can only be reused after the old dict is gone; never trust it blindly."""
    quant_description = {"model.layers.0.input_layernorm.norm.bias": "FLOAT"}
    ascend_layernorm._NORM_BIAS_IN_QUANT_DESCRIPTION[id(quant_description)] = ({}, False)

    assert ascend_layernorm._quant_description_has_norm_bias(quant_description) is True


def test_norm_bias_lookup_handles_empty_description(clean_norm_bias_cache):
    assert ascend_layernorm._quant_description_has_norm_bias({}) is False
    assert ascend_layernorm._quant_description_has_norm_bias(None) is False
    assert not ascend_layernorm._NORM_BIAS_IN_QUANT_DESCRIPTION


def _build_ascend_rms_norm(with_bias: bool) -> AscendRMSNorm:
    layer = AscendRMSNorm(hidden_size=8, eps=1e-6)
    if with_bias:
        layer.bias = torch.nn.Parameter(torch.full((8,), 0.25))
    return layer


@pytest.mark.parametrize("with_bias", [False, True])
@patch("torch.ops._C_ascend.npu_add_rms_norm_bias", side_effect=mock_add_rms_norm_bias, create=True)
@patch("torch_npu.npu_add_rms_norm", side_effect=mock_add_rms_norm, create=True)
@patch("vllm_ascend.ops.layernorm.enable_custom_op", return_value=False)
def test_ascend_rms_norm_residual_falls_back_to_native_when_custom_ops_disabled(
    mock_enable, mock_native, mock_fused, with_bias, default_vllm_config
):
    """Regression guard for #16139: with custom ops disabled (batch-invariant
    mode), the residual path must route through native npu_add_rms_norm — the
    exact call site batch_invariant.py monkey-patches — instead of the fused
    custom op, which does not support batch invariance."""
    default_vllm_config.quant_config = None
    layer = _build_ascend_rms_norm(with_bias)
    x = torch.randn(4, 8)
    residual = torch.randn(4, 8)

    out_x, out_residual = layer.forward_oot(x, residual)

    expected_x, _, expected_residual = mock_add_rms_norm(x, residual, layer.weight, layer.variance_epsilon)
    if with_bias:
        expected_x = expected_x + layer.bias
    mock_enable.assert_called_once()
    mock_fused.assert_not_called()
    mock_native.assert_called_once()
    assert torch.allclose(out_x, expected_x)
    assert torch.allclose(out_residual, expected_residual)


@patch("torch.ops._C_ascend.npu_add_rms_norm_bias", side_effect=mock_add_rms_norm_bias, create=True)
@patch("torch_npu.npu_add_rms_norm", side_effect=mock_add_rms_norm, create=True)
@patch("vllm_ascend.ops.layernorm.enable_custom_op", return_value=True)
def test_ascend_rms_norm_residual_uses_fused_op_when_custom_ops_enabled(
    mock_enable, mock_native, mock_fused, default_vllm_config
):
    """With custom ops enabled, the residual path goes through the fused
    npu_add_rms_norm_bias call site with the exact argument order."""
    default_vllm_config.quant_config = None
    layer = _build_ascend_rms_norm(with_bias=False)
    x = torch.randn(4, 8)
    residual = torch.randn(4, 8)

    out_x, out_residual = layer.forward_oot(x, residual)

    mock_enable.assert_called_once()
    mock_fused.assert_called_once_with(x, residual, layer.weight, layer.bias, layer.variance_epsilon)
    mock_native.assert_not_called()
    assert torch.allclose(out_x, 2 * x)
    assert torch.allclose(out_residual, 2 * residual)


@pytest.mark.parametrize(
    "norm_cls,is_gemma,custom_op,ndim,should_fuse",
    [
        (AscendRMSNorm, False, None, 2, True),
        (AscendRMSNorm, False, object(), 2, False),
        (AscendRMSNorm, False, None, 3, False),
        (AscendGemmaRMSNorm, True, None, 2, True),
    ],
)
def test_forward_fused_routes_by_guards(default_vllm_config, norm_cls, is_gemma, custom_op, ndim, should_fuse):
    default_vllm_config.quant_config = None
    layer = norm_cls(hidden_size=8)
    hidden = torch.zeros(4, 8, dtype=torch.float16) if ndim == 2 else torch.zeros(2, 4, 8, dtype=torch.float16)
    residual = torch.zeros_like(hidden)
    linear = MagicMock(custom_op=custom_op)
    key = object()
    with (
        patch("vllm_ascend.ops.layernorm.get_ascend_input_quant_key", return_value=key),
        patch("vllm_ascend.ops.layernorm.fused_norm_quant", return_value=(hidden, residual)) as fused,
        patch.object(layer, "forward", return_value=(hidden, residual)) as native,
    ):
        out = layer.forward_fused(hidden, residual, linear)

    assert out[0] is hidden and out[1] is residual
    if should_fuse:
        args = fused.call_args.args
        assert all(a is b for a, b in zip(args[:5], (key, layer, hidden, residual, linear)))
        expected = 1.0 + layer.weight if is_gemma else layer.weight
        assert torch.equal(args[5], expected)
        native.assert_not_called()
    else:
        fused.assert_not_called()
        assert all(a is b for a, b in zip(native.call_args.args, (hidden, residual)))


def test_fused_norm_quant_producers_and_key_helper(monkeypatch):
    fq = fused_norm_quant_module
    fq._fused_norm_quant_producers.cache_clear()
    hidden = torch.zeros(4, 64, dtype=torch.bfloat16)
    residual = torch.zeros_like(hidden)
    weight = torch.ones(64)
    scheme = MagicMock(group_size=32, dynamic_mx_quant_scale_alg=1)
    scheme.input_quant_key.return_value = kInt8StaticTensorSym
    linear = MagicMock(
        requires_unquantized_input=False,
        aclnn_input_scale=torch.tensor([0.125]),
        aclnn_input_offset=torch.tensor([7], dtype=torch.int8),
        mxfp8_tp_padding=(0, 0),
    )
    linear.quant_method.quant_method = scheme
    norm = MagicMock(return_value=(hidden, residual), variance_epsilon=1e-6, bias=None)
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
            quantized, _ = fq.fused_norm_quant(key, norm, hidden, residual, linear, weight)
            assert isinstance(quantized, QuantizedActivation) and quantized.quant_key is key

        scheme.group_size = 64
        quantized, _ = fq.fused_norm_quant(kMxfp8Dynamic, norm, hidden, residual, linear, weight)
        assert quantized is hidden
        scheme.group_size = 32

        linear.requires_unquantized_input = True
        assert fq.get_ascend_input_quant_key(linear) is None
        linear.requires_unquantized_input = False

        fq._fused_norm_quant_producers.cache_clear()
        monkeypatch.setattr(fq.envs, "VLLM_BATCH_INVARIANT", True)
        quantized, _ = fq.fused_norm_quant(kInt8StaticTensorSym, norm, hidden, residual, linear, weight)
        assert quantized is hidden
    fq._fused_norm_quant_producers.cache_clear()
