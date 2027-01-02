from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from vllm_ascend.ops import layernorm as ascend_layernorm
from vllm_ascend.ops.layernorm import (
    AscendFusedRMSNormGated,
    AscendGemmaRMSNorm,
    AscendRMSNorm,
    AscendRMSNormGated,
    LayerNormFn,
)
from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
from vllm_ascend.utils import enable_custom_op, vllm_version_is

enable_custom_op()


@pytest.fixture
def dummy_tensor():
    return torch.randn(4, 8, dtype=torch.float16)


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


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="enforce_enable is only supported on vLLM main")
def test_ascend_rms_norm_forwards_enforce_enable(default_vllm_config):
    default_vllm_config.quant_config = None
    layer = AscendRMSNorm(hidden_size=8, enforce_enable=True)

    assert layer._enforce_enable is True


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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gemma_residual_weight_survives_reload(dtype):
    layer = AscendGemmaRMSNorm(hidden_size=2048).to(dtype)
    raw = torch.linspace(-1.5, 1.5, 2048, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(raw)
    assert torch.equal(layer.residual_weight, 1.0 + raw)

    with torch.inference_mode():
        layer.process_weights_after_loading()
    gamma = layer.residual_weight
    assert torch.equal(gamma, 1.0 + raw)
    assert torch.equal(layer.weight, raw)
    assert set(layer.state_dict()) == {"weight"}

    # Simulate an in-place vLLM reload, then a regular PyTorch checkpoint load.
    with torch.no_grad():
        layer.weight.zero_()
    layer.process_weights_after_loading()
    assert layer.residual_weight is gamma
    assert torch.equal(gamma, torch.ones_like(raw))
    layer.load_state_dict({"weight": -raw})
    assert layer.residual_weight is gamma
    assert torch.equal(gamma, 1.0 + (-raw))


def test_gemma_residual_weight_after_dtype_conversion():
    layer = AscendGemmaRMSNorm(hidden_size=2048)
    raw = torch.linspace(-1.5, 1.5, 2048)
    layer.load_state_dict({"weight": raw})
    with torch.inference_mode():
        layer.bfloat16()
    gamma = layer.residual_weight
    assert torch.equal(gamma, layer.weight + 1.0)
    layer.load_state_dict({"weight": -raw})
    assert layer.residual_weight is gamma
    assert torch.equal(gamma, layer.weight + 1.0)


def test_gemma_meta_weight():
    layer = AscendGemmaRMSNorm(hidden_size=8).to("meta")
    layer.process_weights_after_loading()
    assert "_residual_weight" not in dict(layer.named_buffers())
    layer.to_empty(device="cpu")
    raw = torch.arange(8, dtype=layer.weight.dtype)
    layer.load_state_dict({"weight": raw})
    assert torch.equal(layer.residual_weight, raw + 1.0)


@patch("torch_npu.npu_add_rms_norm", create=True, side_effect=mock_add_rms_norm)
def test_gemma_only_residual_path_uses_precomputed_weight(native):
    layer = AscendGemmaRMSNorm(hidden_size=8)
    layer.process_weights_after_loading()
    x = torch.randn(4, 8)
    layer.forward_oot(x, torch.zeros_like(x))
    assert native.call_args.args[2] is layer.residual_weight
    with patch.object(ascend_layernorm.DeviceOperator, "npu_gemma_rms_norm") as standalone:
        layer.forward_oot(x)
        assert standalone.call_args.args[1] is layer.weight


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
        token_indices=None,
    )


def test_FusedRMSNormGated_native_dispatch_disables_token_indices(default_vllm_config):
    default_vllm_config.compilation_config.custom_ops = ["none"]
    assert not FusedRMSNormGated(hidden_size=8).supports_token_indices


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_FusedRMSNormGated_reuses_token_indices(default_vllm_config, index_dtype):
    layer = FusedRMSNormGated(hidden_size=8, elementwise_affine=False, activation="sigmoid")
    assert layer.supports_token_indices
    x = torch.empty(1, 4, 2, 8)
    indices = torch.tensor([2, 0, 2], dtype=index_dtype)
    with patch("vllm_ascend.ops.triton.kda.kda.layer_norm_gated_fwd_kernel") as kernel:
        actual = layer(x, x, None, False, False, None, token_indices=indices)
    assert actual.shape == (1, 3, 2, 8)
    assert kernel.__getitem__.return_value.call_args.kwargs["token_indices"] is indices


def test_indexed_norm_rejects_invalid_inputs():
    x = torch.empty(1, 4, 2, 8)
    gate = torch.empty(4, 2, 8)
    for invalid in (torch.tensor([0.0]), torch.tensor([[0]])):
        with pytest.raises(ValueError, match="token vector"):
            rms_norm_gated(x, gate, None, None, token_indices=invalid)
    indices = torch.tensor([0])
    for residual, prenorm, out in ((x, False, None), (None, True, None), (None, False, x)):
        with pytest.raises(ValueError, match="separate output"):
            rms_norm_gated(x, gate, None, None, residual=residual, prenorm=prenorm, token_indices=indices, out=out)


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

    assert apply.call_args.args[-2:] == (activation, None)


def test_RMSNormGated_writes_directly_to_output(default_vllm_config):
    layer = AscendRMSNormGated(
        hidden_size=8,
        eps=1e-6,
        norm_before_gate=True,
        activation="sigmoid",
    )
    packed = torch.randn(5, 64)
    z = packed[:, 40:].view(5, 3, 8)
    x = torch.randn_like(z)
    output_buffer = torch.full((6, 3, 8), -1.0)
    out = output_buffer[:5]

    def write_out(*args, out, **kwargs):
        out.fill_(1.0)
        return out, None, None

    with patch(
        "vllm_ascend.ops.layernorm.layer_norm_fwd_npu",
        side_effect=write_out,
    ) as npu_kernel:
        actual = layer.forward_oot(x, z, out=out)

    assert actual is out
    assert not actual.requires_grad
    assert torch.all(out == 1.0) and torch.all(output_buffer[5:] == -1.0)
    assert npu_kernel.call_args.kwargs["out"].data_ptr() == out.data_ptr()
    assert npu_kernel.call_args.kwargs["activation"] == "sigmoid"
    forwarded = npu_kernel.call_args.kwargs["z"]
    assert forwarded.data_ptr() == z.data_ptr()
    assert forwarded.shape == z.shape
    assert forwarded.stride() == z.stride()


def test_RMSNormGated_rejects_output_that_requires_a_copy(default_vllm_config):
    layer = AscendRMSNormGated(hidden_size=8)
    x = torch.empty(2, 3, 8)
    out = torch.empty(3, 2, 8).transpose(0, 1)

    with (
        patch("vllm_ascend.ops.layernorm.layer_norm_fwd_npu") as npu_kernel,
        pytest.raises(RuntimeError, match="view size is not compatible"),
    ):
        layer.forward_oot(x, out=out)
    npu_kernel.assert_not_called()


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


def test_norm_bias_lookup_ignores_indexer_k_norm_bias(clean_norm_bias_cache):
    """GLM-5.2's indexer.k_norm.bias merely contains the "norm.bias" substring.

    Regression test: these keys flipped the global switch and made every
    AscendRMSNorm create a bias that the checkpoint never provides, which
    broke MTP draft loading with "weights were not initialized" errors.
    """
    quant_description = {
        "model.layers.0.self_attn.indexer.k_norm.bias": "FLOAT",
        "model.layers.1.self_attn.indexer.k_norm.bias": "FLOAT",
        "model.layers.0.self_attn.q_proj.weight": "W8A8",
    }

    assert ascend_layernorm._quant_description_has_norm_bias(quant_description) is False


def test_norm_bias_lookup_still_honors_real_norm_bias_alongside_k_norm(clean_norm_bias_cache):
    """A real RMSNorm bias must still enable the switch next to indexer keys."""
    quant_description = {
        "model.layers.0.self_attn.indexer.k_norm.bias": "FLOAT",
        "model.layers.0.input_layernorm.bias": "W8A8",
    }

    assert ascend_layernorm._quant_description_has_norm_bias(quant_description) is True


def test_RMSNorm_does_not_create_bias_for_indexer_k_norm(default_vllm_config):
    quant_config = MagicMock()
    quant_config.quant_description = {
        "model.layers.0.self_attn.indexer.k_norm.bias": "FLOAT",
    }
    default_vllm_config.quant_config = quant_config

    layer = RMSNorm(hidden_size=8, eps=1e-05)

    assert layer.bias is None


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
