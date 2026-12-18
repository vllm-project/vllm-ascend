from unittest import TestCase
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from vllm_ascend.ops import layernorm as ascend_layernorm
from vllm_ascend.ops.layernorm import (
    AscendFusedRMSNormGated,
    AscendRMSNorm,
    AscendRMSNormGated,
    LayerNormFn,
)
from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
from vllm_ascend.utils import enable_custom_op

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


@pytest.mark.parametrize(
    "custom_ops,enforce_enable,indexed",
    [
        (["all"], False, True),
        (["none"], False, False),
        (["all", "-FusedRMSNormGated"], False, False),
        (["none", "+FusedRMSNormGated"], False, True),
        (["none"], True, True),
    ],
)
def test_FusedRMSNormGated_indexed_contract_follows_dispatch(default_vllm_config, custom_ops, enforce_enable, indexed):
    default_vllm_config.compilation_config.custom_ops = custom_ops
    layer = FusedRMSNormGated(
        hidden_size=8, elementwise_affine=False, activation="sigmoid", enforce_enable=enforce_enable
    )
    x = torch.randn(1, 4, 2, 8)
    gate = torch.zeros_like(x)

    assert layer.supports_token_indices is indexed
    if indexed:
        indices = torch.tensor([2, 0, 2])
        expected = torch.empty(1, 3, 2, 8)
        with patch("vllm_ascend.ops.fused_rms_norm_gated.rms_norm_gated", return_value=expected) as kernel:
            assert layer(x, gate, token_indices=indices) is expected
        assert kernel.call_args.kwargs["token_indices"] is indices
    else:
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + layer.eps) * 0.5
        with patch("vllm_ascend.ops.fused_rms_norm_gated.rms_norm_gated") as kernel:
            torch.testing.assert_close(layer(x, gate), expected)
        kernel.assert_not_called()


def test_FusedRMSNormGated_rejects_unknown_keywords_at_boundary(default_vllm_config):
    layer = FusedRMSNormGated(hidden_size=8)
    x = torch.randn(1, 4, 2, 8)
    with (
        patch("vllm_ascend.ops.fused_rms_norm_gated.rms_norm_gated") as kernel,
        pytest.raises(TypeError, match="unexpected keyword argument 'token_indicies'"),
    ):
        layer(x, x, token_indicies=torch.tensor([0]))
    kernel.assert_not_called()


def test_indexed_norm_fallback_preserves_batch_and_head_order():
    # Multiple batches take the generic normalization path. Only mock the device kernel.
    x = torch.zeros(2, 3, 2, 8)
    normalized = torch.arange(x.numel(), dtype=x.dtype).view_as(x)
    result = (normalized.flatten(0, 2), None, None, None)
    with patch("vllm_ascend.ops.triton.kda.kda.layer_norm_gated_fwd", return_value=result):
        actual = rms_norm_gated(x, x, None, None, token_indices=torch.tensor([-1, 0, 0, 1]))
    torch.testing.assert_close(actual, normalized[:, [2, 0, 0, 1]])


class TestIndexedNorm(TestCase):
    def test_index_width_covers_input_gate_and_output_spans(self):
        # Two 128-wide heads occupy 256 elements, or a 514-element stride in a packed BFG gate.
        for tokens, output_tokens, packed_gate, use_int64_index in (
            (7, 4, False, False),
            (2**31 // 256 - 1, 4, False, False),
            (2**31 // 256, 4, False, True),
            (2**31 // 514, 4, True, False),
            (2**31 // 514 + 1, 4, True, True),
            (7, 2**31 // 256, False, True),
        ):
            with self.subTest(tokens=tokens, output_tokens=output_tokens, packed_gate=packed_gate):
                # Meta tensors exercise large address spans without allocating device memory.
                x = torch.empty(1, tokens, 2, 128, device="meta")
                gate = torch.empty(tokens, 514, device="meta")[:, 258:].view(tokens, 2, 128) if packed_gate else x[0]
                indices = torch.empty(output_tokens, dtype=torch.int64, device="meta")
                with patch("vllm_ascend.ops.triton.kda.kda.layer_norm_gated_fwd_kernel") as kernel:
                    actual = rms_norm_gated(x, gate, None, None, token_indices=indices)
                self.assertEqual(actual.shape, (1, output_tokens, 2, 128))
                launch = kernel.__getitem__.return_value.call_args.kwargs
                self.assertIs(launch["USE_INT64_INDEX"], use_int64_index)
                self.assertIs(launch["token_indices"], indices)


def test_indexed_norm_empty_selection_and_invalid_inputs(default_vllm_config):
    layer = FusedRMSNormGated(hidden_size=8, eps=1e-6, activation="sigmoid")
    x = torch.randn(1, 4, 2, 8)
    gate = torch.randn(4, 2, 8)
    assert layer.supports_token_indices
    assert layer(x, gate, token_indices=torch.empty(0, dtype=torch.int64)).shape == (1, 0, 2, 8)
    for invalid in (torch.tensor([0.0]), torch.tensor([[0]])):
        with pytest.raises(ValueError, match="token vector"):
            rms_norm_gated(x, gate, None, None, token_indices=invalid)
    for options in ({"out": x}, {"residual": x}, {"prenorm": True}):
        with pytest.raises(ValueError, match="separate output"):
            rms_norm_gated(x, gate, None, None, token_indices=torch.tensor([0]), **options)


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
