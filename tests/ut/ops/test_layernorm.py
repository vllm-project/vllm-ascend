from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops import layernorm as ascend_layernorm
from vllm_ascend.ops.layernorm import (
    AscendFusedRMSNormGated,
    AscendGemmaRMSNorm,
    AscendRMSNorm,
    AscendRMSNormGated,
    LayerNormFn,
    gemma_weight_plus_one,
)
from vllm_ascend.ops.triton import layernorm_gated as ascend_layernorm_gated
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


@pytest.fixture
def gdn_3d_norm_enabled(default_vllm_config):
    default_vllm_config.model_config.hf_text_config.model_type = "qwen3_5_text"
    profile = MagicMock()
    profile.supports.side_effect = lambda capability: capability is HardwareCapability.GDN_GATED_RMSNORM_3D
    with patch("vllm_ascend.ops.layernorm.get_current_hardware_profile", return_value=profile):
        yield profile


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


def test_RMSNormGated_writes_directly_to_output(default_vllm_config, gdn_3d_norm_enabled):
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
        return out

    with patch(
        "vllm_ascend.ops.layernorm.layer_norm_fwd_3d_npu",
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


@pytest.fixture
def gemma_weight_cache_enabled(default_vllm_config):
    default_vllm_config.model_config.hf_text_config.model_type = "qwen3_5_text"
    with patch("vllm_ascend.ops.layernorm.DeviceOperator.gemma_rms_norm_uses_weight_plus_one", True):
        yield


def test_gemma_weight_plus_one_cache_lifecycle(default_vllm_config, gemma_weight_cache_enabled):
    norm = AscendGemmaRMSNorm(16)
    weight = torch.randn(16)
    norm.weight.weight_loader(norm.weight, weight)
    cached = gemma_weight_plus_one(norm)
    pointer = cached.data_ptr()
    torch.testing.assert_close(cached, 1.0 + weight)
    norm.weight.data.copy_(torch.full_like(norm.weight, 3.0))
    norm._ascend_refresh_after_weight_update()
    torch.testing.assert_close(cached, torch.full((16,), 4.0))
    assert gemma_weight_plus_one(norm).data_ptr() == pointer
    with torch.no_grad():
        norm.weight.add_(1.0)
    torch.testing.assert_close(gemma_weight_plus_one(norm), torch.full((16,), 5.0))
    assert gemma_weight_plus_one(norm).data_ptr() == pointer
    compiled = torch.compile(gemma_weight_plus_one, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(norm), torch.full((16,), 5.0))
    x = torch.randn(2, 16)
    fake_rms = MagicMock(return_value=(x * 2, None))
    with patch("torch_npu.npu_rms_norm", fake_rms, create=True):
        assert torch.equal(norm.forward_oot(x), x * 2)
    assert fake_rms.call_args[0][1].data_ptr() == pointer
    with patch("vllm_ascend.ops.layernorm.DeviceOperator.gemma_rms_norm_uses_weight_plus_one", False):
        assert not hasattr(AscendGemmaRMSNorm(8), "_gemma_weight_plus_one_cache")


def test_rms_norm_gated_3d_dispatch_and_fallback(default_vllm_config, gdn_3d_norm_enabled):
    layer = AscendRMSNormGated(hidden_size=8, eps=1e-6, norm_before_gate=True, activation="swish")
    x, z, expected = torch.randn(2, 3, 8), torch.randn(2, 3, 8), torch.empty(2, 3, 8)
    with patch("torch.ops.vllm.triton_layer_norm_gated_3d", return_value=expected) as op:
        assert layer.forward_oot(x, z) is expected
    op.assert_called_once_with(x, layer.weight, z, layer.eps, True, "swish")
    profile = MagicMock()
    profile.supports.return_value = False
    with (
        patch("vllm_ascend.ops.layernorm.get_current_hardware_profile", return_value=profile),
        patch("vllm_ascend.ops.layernorm.layer_norm_fwd_3d_npu") as npu_3d_kernel,
        patch.object(LayerNormFn, "apply", return_value=expected) as apply,
    ):
        fallback = AscendRMSNormGated(hidden_size=8, eps=1e-6, norm_before_gate=True, activation="swish")
        assert fallback.forward_oot(x, z, out=expected) is expected
    profile.supports.assert_called_once_with(HardwareCapability.GDN_GATED_RMSNORM_3D)
    npu_3d_kernel.assert_not_called()
    apply.assert_called_once()


def test_3d_gated_norm_ub_budget_detects_a5_usable_ub(monkeypatch):
    ub = SimpleNamespace(ub_size_in_kbytes_for_arch=lambda _: 256)
    target = SimpleNamespace(arch="Ascend950DT_9582")
    triton = SimpleNamespace(
        backends=SimpleNamespace(ascend=SimpleNamespace(utils=ub)),
        runtime=SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: target))),
    )
    monkeypatch.setattr(ascend_layernorm_gated, "triton", triton)
    assert ascend_layernorm_gated._get_ub_budget_bytes() == 248 * 1024
    assert ascend_layernorm_gated._select_flat_block_h(48, 128, ub_bytes=248 * 1024) == 48
    assert ascend_layernorm_gated._select_flat_block_h(48, 128, ub_bytes=128 * 1024) == 24
    triton.runtime.driver.active.get_current_target = lambda: SimpleNamespace(arch="Ascend910B1")
    with patch.object(ascend_layernorm_gated, "get_ub_size_bytes", return_value=192 * 1024):
        assert ascend_layernorm_gated._get_ub_budget_bytes() == 192 * 1024


@pytest.mark.parametrize(
    "target_type,draft_type,architectures,expected",
    [
        ("qwen3_5_moe_text", None, None, False),
        ("qwen3_5_text", "qwen3_5_moe_text", None, False),
        ("qwen3_5_text", None, None, False),
        ("qwen3_next", "qwen3_5_text", None, True),
        ("qwen3_5_text", "qwen3_5_mtp", ["Qwen3_5MTP"], True),
        ("qwen3_5_text", "qwen3_5_mtp", ["Qwen3_5MoeMTP"], False),
        ("qwen3_5_text", "qwen3_5_mtp", None, False),
    ],
)
def test_draft_decode_scope(
    default_vllm_config,
    gemma_weight_cache_enabled,
    gdn_3d_norm_enabled,
    target_type,
    draft_type,
    architectures,
    expected,
):
    from vllm_ascend.ascend_config import draft_config_context
    from vllm_ascend.ascend_forward_context import mrv2_draft_routing_context
    from vllm_ascend.models.qwen3_5_config import supports_dense_decode_optimizations as enabled

    config = default_vllm_config
    config.model_config.hf_text_config.model_type = target_type
    draft = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=draft_type, architectures=architectures))
    target = target_type == "qwen3_5_text"
    config.speculative_config = None
    with mrv2_draft_routing_context(SimpleNamespace(model_config=draft)):
        assert enabled(config) is expected == hasattr(AscendGemmaRMSNorm(8), "_gemma_weight_plus_one_cache")
        assert AscendRMSNormGated(8)._use_3d_gated_norm is expected
        assert enabled(config, draft=False) is target
    with draft_config_context():
        assert not enabled(config)
        config.speculative_config = SimpleNamespace(draft_model_config=draft)
        assert enabled(config) is expected
    assert enabled(config, draft=True) is expected and enabled(config) is target
