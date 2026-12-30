from unittest.mock import MagicMock, Mock, patch

import torch
import torch_npu

from tests.ut.base import TestBase
from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import (
    DEFAULT_HIF8_ACT_QUANT_MODE,
    DEFAULT_HIF8_DST_TYPE_MAX,
    HIF8_ACT_QUANT_MODES,
    AscendW8A8HIF8FusedMoEMethod,
    AscendW8A8HIF8LinearMethod,
)

MODULE = "vllm_ascend.quantization.methods.w8a8.w8a8_hif8"


def _mock_quant_config(quant_description=None):
    vllm_config = Mock()
    vllm_config.quant_config = Mock()
    vllm_config.quant_config.quant_description = quant_description or {}
    return vllm_config


def _build_method(quant_description=None):
    """Build the scheme with the A5 gate satisfied and a chosen recipe."""
    with (
        patch(f"{MODULE}.require_hif8_weight_format"),
        patch(f"{MODULE}.get_current_vllm_config", return_value=_mock_quant_config(quant_description)),
    ):
        return AscendW8A8HIF8LinearMethod()


class TestHIF8Gate(TestBase):
    """T1: the scheme must refuse to construct off A5."""

    def test_rejects_hardware_without_hif8(self):
        profile = Mock()
        profile.supports_weight_format.return_value = False
        with (
            patch(
                f"{MODULE}.get_current_hardware_profile",
                return_value=profile,
            ),
            self.assertRaises(NotImplementedError) as ctx,
        ):
            AscendW8A8HIF8LinearMethod()
        self.assertIn("950", str(ctx.exception))
        profile.supports_weight_format.assert_called_once_with(WeightFormat.HIF8)

    def test_accepts_hardware_with_hif8(self):
        profile = Mock()
        profile.supports_weight_format.return_value = True
        with (
            patch(
                f"{MODULE}.get_current_hardware_profile",
                return_value=profile,
            ),
            patch(f"{MODULE}.get_current_vllm_config", return_value=_mock_quant_config()),
        ):
            method = AscendW8A8HIF8LinearMethod()
        self.assertEqual(method.act_quant_mode, DEFAULT_HIF8_ACT_QUANT_MODE)


class TestHIF8Options(TestBase):
    """T3: the activation recipe comes from the checkpoint metadata."""

    def test_defaults(self):
        method = _build_method()
        self.assertEqual(method.act_quant_mode, "dynamic_pertensor")
        self.assertEqual(method.dst_type_max, DEFAULT_HIF8_DST_TYPE_MAX)
        self.assertEqual(method.act_quant_type, torch_npu.hifloat8)

    def test_every_supported_mode_is_accepted(self):
        for mode in HIF8_ACT_QUANT_MODES:
            method = _build_method({"hif8_act_quant_mode": mode})
            self.assertEqual(method.act_quant_mode, mode)

    def test_only_per_tensor_recipes_exist(self):
        self.assertEqual(HIF8_ACT_QUANT_MODES, ("dynamic_pertensor", "cast"))

    def test_custom_dst_type_max(self):
        method = _build_method({"hif8_dst_type_max": 0})
        self.assertEqual(method.dst_type_max, 0.0)

    def test_illegal_mode_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _build_method({"hif8_act_quant_mode": "per_group"})
        self.assertIn("hif8_act_quant_mode", str(ctx.exception))

    def test_removed_modes_are_rejected(self):
        for mode in ("dynamic_pertoken", "static_pertensor"):
            with self.assertRaises(ValueError):
                _build_method({"hif8_act_quant_mode": mode})

    def test_dst_type_max_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            _build_method({"hif8_dst_type_max": 40000})

    def test_dst_type_max_not_a_number_raises(self):
        with self.assertRaises(ValueError):
            _build_method({"hif8_dst_type_max": "wide"})


class TestHIF8Params(TestBase):
    """T2: parameter shapes and dtypes."""

    def setUp(self):
        self.method = _build_method()

    def test_get_weight_is_uint8(self):
        for input_size, output_size in [(64, 128), (256, 512), (1024, 2048)]:
            weight = self.method.get_weight(input_size, output_size, torch.bfloat16)
            self.assertEqual(len(weight), 1)
            # torch has no HiFloat8 dtype; the payload travels as uint8.
            self.assertEqual(weight["weight"].dtype, torch.uint8)
            self.assertEqual(weight["weight"].shape, (output_size, input_size))

    def test_get_perchannel_param(self):
        for dtype in (torch.bfloat16, torch.float16):
            params = self.method.get_perchannel_param(128, dtype)
            self.assertEqual(params["weight_scale"].dtype, torch.float32)
            self.assertEqual(params["weight_scale"].shape, (128, 1))
            self.assertNotIn("weight_offset", params)

    def test_no_pertensor_param(self):
        # Nothing is calibrated offline, so there is no input_scale to load.
        self.assertEqual(self.method.get_pertensor_param(torch.bfloat16), {})

    def test_weight_switch_is_off(self):
        self.assertFalse(self.method.supports_weight_switch)


class TestHIF8Apply(TestBase):
    """Check the scale arguments for dynamic quantization and plain casts."""

    out_features = 256
    in_features = 128
    num_tokens = 32

    def _layer(self):
        layer = MagicMock()
        layer.weight = torch.zeros(self.in_features, self.out_features, dtype=torch.uint8)
        layer.weight_scale = torch.full((self.out_features,), 2.0, dtype=torch.float32)
        return layer

    def test_dynamic_pertensor_passes_separate_scales(self):
        method = _build_method({"hif8_act_quant_mode": "dynamic_pertensor", "hif8_dst_type_max": 16})
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.25], dtype=torch.float32)
        layer = self._layer()

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)) as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(layer, x)
            matmul_args = torch_npu.npu_quant_matmul.call_args.args
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        mock_quant.assert_called_once()
        quant_kwargs = mock_quant.call_args.kwargs
        self.assertEqual(quant_kwargs["quant_mode"], "pertensor")
        self.assertEqual(quant_kwargs["dst_type"], torch_npu.hifloat8)
        self.assertEqual(quant_kwargs["dst_type_max"], 16.0)
        self.assertIs(matmul_args[2], layer.weight_scale)
        torch.testing.assert_close(layer.weight_scale, torch.full((self.out_features,), 2.0, dtype=torch.float32))
        torch.testing.assert_close(matmul_kwargs["pertoken_scale"], scale)
        self.assertEqual(matmul_kwargs["x1_dtype"], torch_npu.hifloat8)
        self.assertEqual(matmul_kwargs["x2_dtype"], torch_npu.hifloat8)
        self.assertIsNone(matmul_kwargs["bias"])

    def test_cast_passes_the_weight_scale_untouched(self):
        method = _build_method({"hif8_act_quant_mode": "cast"})
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        layer = self._layer()

        with (
            patch("torch_npu.npu_dtype_cast", return_value=quantized, create=True) as mock_cast,
            patch("torch_npu.npu_dynamic_quant") as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(layer, x)
            matmul_args = torch_npu.npu_quant_matmul.call_args.args
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        mock_quant.assert_not_called()
        mock_cast.assert_called_once_with(x, torch_npu.hifloat8)
        self.assertIsNone(matmul_kwargs.get("pertoken_scale"))
        self.assertIs(matmul_args[2], layer.weight_scale)

    def test_per_row_activation_scale_is_refused(self):
        # The quantizer must return a single scale for either weight layout.
        method = _build_method()
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.rand(self.num_tokens, dtype=torch.float32)

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)),
            patch("torch_npu.npu_quant_matmul"),
            self.assertRaises(ValueError) as ctx,
        ):
            method.apply(self._layer(), x)
        self.assertIn("per-tensor activation scale", str(ctx.exception))

    def test_bias_is_added_outside_the_matmul(self):
        method = _build_method()
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.5], dtype=torch.float32)
        matmul_out = torch.ones(self.num_tokens, self.out_features)
        bias = torch.full((self.out_features,), 2.0)

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)),
            patch("torch_npu.npu_quant_matmul", return_value=matmul_out),
        ):
            output = method.apply(self._layer(), x, bias=bias)
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        self.assertIsNone(matmul_kwargs["bias"])
        self.assertTrue(torch.allclose(output, matmul_out + bias))

    def test_three_dim_input_is_flattened_and_restored(self):
        method = _build_method()
        x = torch.randn(2, self.num_tokens, self.in_features)
        rows = 2 * self.num_tokens
        quantized = torch.zeros(rows, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.25], dtype=torch.float32)
        layer = self._layer()

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)) as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(rows, self.out_features)),
        ):
            output = method.apply(layer, x)
            matmul_args = torch_npu.npu_quant_matmul.call_args.args
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        # The kernel only takes 2-D operands here, so the leading dimensions
        # are collapsed for the call and restored on the output.
        self.assertEqual(mock_quant.call_args.args[0].shape, (rows, self.in_features))
        self.assertEqual(matmul_args[0].shape, (rows, self.in_features))
        self.assertIs(matmul_args[1], layer.weight)
        self.assertIs(matmul_args[2], layer.weight_scale)
        torch.testing.assert_close(matmul_kwargs["pertoken_scale"], scale)
        self.assertEqual(output.shape, (2, self.num_tokens, self.out_features))

    def test_prepare_input_for_overlap(self):
        method = _build_method()
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.5], dtype=torch.float32)
        with patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)):
            prepared = method.prepare_input_for_overlap(self._layer(), x)
        self.assertIs(prepared.quantized, quantized)
        self.assertIs(prepared.scale, scale)
        self.assertEqual(prepared.output_dtype, x.dtype)

    def test_prepared_input_reuses_quantized_data_and_expands_scale_for_nz(self):
        method = _build_method()
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        prepared = PreparedLinearInput(quantized, torch.tensor(0.5, dtype=torch.bfloat16), torch.bfloat16)
        layer = self._layer()
        layer.weight = layer.weight.T.contiguous()
        layer.skip_weight_nz_conversion = False
        with (
            patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda weight: weight),
            patch(f"{MODULE}.is_internal_npu_format", return_value=True),
        ):
            method.process_weights_after_loading(layer)

        with (
            patch("torch_npu.npu_dynamic_quant") as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(layer, prepared)
            matmul_args = torch_npu.npu_quant_matmul.call_args.args
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        mock_quant.assert_not_called()
        self.assertIs(matmul_args[0], quantized)
        self.assertIs(matmul_args[2], layer.weight_scale)
        self.assertEqual(matmul_kwargs["output_dtype"], torch.bfloat16)
        self.assertTrue(matmul_kwargs["pertoken_scale"].is_contiguous())
        torch.testing.assert_close(
            matmul_kwargs["pertoken_scale"], torch.full((self.num_tokens,), 0.5, dtype=torch.float32)
        )

    def test_prepared_input_rejects_per_row_scale(self):
        method = _build_method()
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        prepared = PreparedLinearInput(quantized, torch.ones(self.num_tokens), torch.bfloat16)
        with patch("torch_npu.npu_quant_matmul") as matmul:
            with self.assertRaisesRegex(ValueError, "per-tensor activation scale"):
                method.apply(self._layer(), prepared)
            matmul.assert_not_called()

    def test_prepare_input_for_overlap_skips_3d(self):
        method = _build_method()
        self.assertIsNone(
            method.prepare_input_for_overlap(self._layer(), torch.randn(2, self.num_tokens, self.in_features))
        )


class TestHIF8ProcessWeights(TestBase):
    """T2: weights are cast to FRACTAL_NZ before the transpose, not after."""

    out_features = 256
    in_features = 128

    def _layer(self):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.zeros(self.out_features, self.in_features, dtype=torch.uint8), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(torch.rand(self.out_features, 1), requires_grad=False)
        layer.skip_weight_nz_conversion = False
        return layer

    def test_nz_cast_runs_before_the_transpose(self):
        # The order is the invariant: the DeepSeek-V4.1 prototype validated the
        # cast on the [out, in] codes, and swapping the two changes the buffer
        # npu_quant_matmul receives.
        method = _build_method()
        layer = self._layer()
        codes = layer.weight.data
        nz = torch.ones(self.out_features, self.in_features, dtype=torch.uint8)

        with (
            patch(f"{MODULE}.maybe_trans_nz", return_value=nz) as mock_nz,
            patch(f"{MODULE}.is_internal_npu_format", return_value=True),
        ):
            method.process_weights_after_loading(layer)

        cast_input = mock_nz.call_args.args[0]
        # Parameter.data hands out a fresh wrapper on every access, so the
        # storage is what identifies it, not the Python object.
        self.assertEqual(cast_input.data_ptr(), codes.data_ptr())
        self.assertEqual(cast_input.shape, (self.out_features, self.in_features))
        # A transposed view over the NZ buffer, never re-materialized.
        self.assertEqual(layer.weight.data.shape, (self.in_features, self.out_features))
        self.assertFalse(layer.weight.data.is_contiguous())
        self.assertEqual(layer.weight_scale.data.shape, (self.out_features,))
        self.assertEqual(layer.weight_scale_fp32.dtype, torch.float32)

    def test_nd_fallback_stays_contiguous(self):
        method = _build_method()
        layer = self._layer()

        with (
            patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda weight: weight),
            patch(f"{MODULE}.is_internal_npu_format", return_value=False),
        ):
            method.process_weights_after_loading(layer)

        # maybe_trans_nz declined, so the weight is the plain contiguous ND
        # buffer op-plugin's HiF8 tests use.
        self.assertEqual(layer.weight.data.shape, (self.in_features, self.out_features))
        self.assertEqual(layer.weight.data.dtype, torch.uint8)
        self.assertTrue(layer.weight.data.is_contiguous())

    def test_skip_weight_nz_conversion_is_honoured(self):
        method = _build_method()
        layer = self._layer()
        layer.skip_weight_nz_conversion = True

        with (
            patch(f"{MODULE}.maybe_trans_nz") as mock_nz,
            patch(f"{MODULE}.is_internal_npu_format", return_value=False),
        ):
            method.process_weights_after_loading(layer)

        mock_nz.assert_not_called()
        self.assertTrue(layer.weight.data.is_contiguous())

    def test_a_shape_changing_cast_is_rejected(self):
        method = _build_method()
        layer = self._layer()
        padded = torch.ones(self.out_features, self.in_features + 16, dtype=torch.uint8)

        with (
            patch(f"{MODULE}.maybe_trans_nz", return_value=padded),
            patch(f"{MODULE}.is_internal_npu_format", return_value=True),
            self.assertRaises(ValueError) as ctx,
        ):
            method.process_weights_after_loading(layer)
        self.assertIn("logical shape", str(ctx.exception))


class TestHIF8Registration(TestBase):
    """T2: ModelSlim dispatches the W8A8_HIF8 string to this scheme."""

    def test_registered_for_linear(self):
        from vllm_ascend.quantization.methods.registry import get_scheme_class

        self.assertIs(get_scheme_class("W8A8_HIF8", "linear"), AscendW8A8HIF8LinearMethod)

    def test_registered_for_moe(self):
        from vllm_ascend.quantization.methods.registry import get_scheme_class

        self.assertIs(get_scheme_class("W8A8_HIF8", "moe"), AscendW8A8HIF8FusedMoEMethod)
