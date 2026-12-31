from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu

from tests.ut.base import TestBase
from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.quantization.configs.modelslim_config import create_scheme_for_layer, get_quant_type_for_layer
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8 import w8a8_hif8


def _build_method(quant_type="W8A8_HIF8_DYNAMIC", **description):
    with (
        patch.object(w8a8_hif8, "get_current_hardware_profile") as profile,
        patch.object(w8a8_hif8, "get_current_vllm_config") as config,
    ):
        profile.return_value.supports_weight_format.return_value = True
        config.return_value.quant_config.quant_description = description
        return create_scheme_for_layer(quant_type, "proj", "linear")


class TestHIF8Config(TestBase):
    def test_modelslim_dispatch(self):
        description = {
            "gate_up_proj.weight": "W8A8_HIF8_CAST",
            "down_proj.weight": "W8A8_HIF8_DYNAMIC",
            "hif8_act_quant_mode": "cast",  # Legacy metadata must not override a layer's recipe.
        }
        for prefix, mode in (("gate_up_proj", "cast"), ("down_proj", "dynamic_pertensor")):
            with self.subTest(prefix=prefix):
                quant_type = get_quant_type_for_layer(description, prefix)
                self.assertEqual(_build_method(quant_type, **description).act_quant_mode, mode)

    def test_rejects_hardware_without_hif8(self):
        with patch.object(w8a8_hif8, "get_current_hardware_profile") as profile:
            profile.return_value.supports_weight_format.return_value = False
            with self.assertRaisesRegex(NotImplementedError, "950"):
                w8a8_hif8.AscendW8A8HIF8LinearMethod()
            profile.return_value.supports_weight_format.assert_called_once_with(WeightFormat.HIF8)

    def test_invalid_dst_type_max(self):
        for value in ("wide", -1, 40000):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "hif8_dst_type_max"):
                _build_method(hif8_dst_type_max=value)

    def test_checkpoint_parameters(self):
        method = _build_method()
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                weight = method.get_weight(64, 128, dtype)["weight"]
                self.assertEqual(weight.shape, (128, 64))
                self.assertEqual(weight.dtype, torch.uint8)
                params = method.get_perchannel_param(128, dtype)
                self.assertEqual(set(params), {"weight_scale"})
                self.assertEqual(params["weight_scale"].shape, (128, 1))
                self.assertEqual(params["weight_scale"].dtype, torch.float32)
                self.assertEqual(method.get_pertensor_param(dtype), {})


class TestHIF8Apply(TestBase):
    def setUp(self):
        self.layer = SimpleNamespace(
            weight=torch.zeros(8, 16, dtype=torch.uint8),
            weight_scale=torch.full((16,), 2.0),
        )

    def test_activation_and_weight_scales(self):
        x = torch.randn(4, 8)
        codes = torch.zeros_like(x, dtype=torch.uint8)
        scale = torch.tensor([0.25])
        for recipe, expected_max in (
            ({}, 16.0),
            ({"quant_type": "W8A8_HIF8_DYNAMIC", "hif8_dst_type_max": 0}, 0.0),
            ({"quant_type": "W8A8_HIF8_CAST"}, None),
        ):
            with (
                self.subTest(recipe=recipe),
                patch("torch_npu.npu_dynamic_quant", return_value=(codes, scale)) as dynamic,
                patch("torch_npu.npu_dtype_cast", return_value=codes, create=True) as cast,
                patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(4, 16)) as matmul,
            ):
                _build_method(**recipe).apply(self.layer, x)
                args, kwargs = matmul.call_args
                self.assertIs(args[0], codes)
                self.assertIs(args[1], self.layer.weight)
                self.assertIs(args[2], self.layer.weight_scale)
                torch.testing.assert_close(args[2], torch.full((16,), 2.0))
                self.assertEqual(kwargs["x1_dtype"], torch_npu.hifloat8)
                self.assertEqual(kwargs["x2_dtype"], torch_npu.hifloat8)
                if expected_max is None:
                    dynamic.assert_not_called()
                    cast.assert_called_once_with(x, torch_npu.hifloat8)
                    self.assertIsNone(kwargs["pertoken_scale"])
                else:
                    cast.assert_not_called()
                    dynamic.assert_called_once_with(
                        x, dst_type=torch_npu.hifloat8, quant_mode="pertensor", dst_type_max=expected_max
                    )
                    torch.testing.assert_close(kwargs["pertoken_scale"], scale)

    def test_graph_padding_is_excluded_only_in_dynamic_mode(self):
        # A NaN or a large value in a padded row must not affect the shared scale.
        pad = torch.tensor([False, True, False, True])
        x = torch.tensor([[1, -2], [float("nan"), 0], [-4, 3], [65536, 0]], dtype=torch.bfloat16).repeat(1, 4)
        original = x.clone()
        for quant_type in ("W8A8_HIF8_DYNAMIC", "W8A8_HIF8_CAST"):
            with (
                self.subTest(quant_type=quant_type),
                patch.object(w8a8_hif8, "is_forward_context_available", return_value=True),
                patch.object(w8a8_hif8, "get_forward_context", return_value=SimpleNamespace(is_padding=pad)),
                patch("torch_npu.npu_dynamic_quant", side_effect=lambda t, **kw: (t, t.abs().amax())),
                patch("torch_npu.npu_dtype_cast", side_effect=lambda t, dtype: t, create=True),
            ):
                method = _build_method(quant_type)
                prepared = method.prepare_input_for_overlap(self.layer, x)
                self.assertEqual(prepared.output_dtype, x.dtype)
                torch.testing.assert_close(x, original, equal_nan=True)
                if quant_type == "W8A8_HIF8_CAST":
                    self.assertIs(prepared.quantized, x)
                    self.assertIsNone(prepared.scale)
                else:
                    torch.testing.assert_close(prepared.scale, x[~pad].abs().amax())
                    torch.testing.assert_close(prepared.quantized[~pad], x[~pad])
                    torch.testing.assert_close(prepared.quantized[pad], torch.zeros_like(x[pad]))

    def test_per_row_scale_is_refused(self):
        method = _build_method()
        x = torch.randn(4, 8)
        codes = torch.zeros_like(x, dtype=torch.uint8)
        scale = torch.ones(4)
        for value in (x, PreparedLinearInput(codes, scale, x.dtype)):
            with (
                self.subTest(input_type=type(value)),
                patch("torch_npu.npu_dynamic_quant", return_value=(codes, scale)),
                patch("torch_npu.npu_quant_matmul") as matmul,
            ):
                with self.assertRaisesRegex(ValueError, "per-tensor activation scale"):
                    method.apply(self.layer, value)
                matmul.assert_not_called()

    def test_batched_input_and_bias(self):
        method = _build_method()
        x = torch.randn(2, 3, 8)
        self.assertIsNone(method.prepare_input_for_overlap(self.layer, x))
        codes = torch.zeros(6, 8, dtype=torch.uint8)
        result = torch.arange(6 * 16, dtype=x.dtype).reshape(6, 16)
        bias = torch.arange(16, dtype=x.dtype)
        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(codes, torch.tensor([0.25]))) as dynamic,
            patch("torch_npu.npu_quant_matmul", return_value=result) as matmul,
        ):
            output = method.apply(self.layer, x, bias=bias)
        torch.testing.assert_close(dynamic.call_args.args[0], x.flatten(0, 1))
        self.assertIs(matmul.call_args.args[0], codes)
        self.assertIsNone(matmul.call_args.kwargs["bias"])
        torch.testing.assert_close(output, result.view(2, 3, 16) + bias)


class TestHIF8ProcessWeights(TestBase):
    def _layer(self):
        return SimpleNamespace(
            weight=torch.nn.Parameter(torch.zeros(16, 8, dtype=torch.uint8), requires_grad=False),
            weight_scale=torch.nn.Parameter(torch.arange(16, dtype=torch.float32).view(-1, 1), requires_grad=False),
        )

    def test_loaded_layout_and_prepared_scale(self):
        codes = torch.zeros(4, 8, dtype=torch.uint8)
        prepared = PreparedLinearInput(codes, torch.tensor(0.5, dtype=torch.bfloat16), torch.bfloat16)
        for nz, skip in ((True, False), (False, False), (False, True)):
            with self.subTest(nz=nz, skip=skip):
                method = _build_method()
                layer = self._layer()
                layer.skip_weight_nz_conversion = skip
                weight = layer.weight.data
                converted = torch.ones_like(weight) if nz else weight
                with (
                    patch.object(w8a8_hif8, "maybe_trans_nz", return_value=converted) as convert,
                    patch.object(w8a8_hif8, "is_internal_npu_format", return_value=nz),
                ):
                    method.process_weights_after_loading(layer)
                if skip:
                    convert.assert_not_called()
                else:
                    # Convert the original [out, in] codes before transposing.
                    self.assertEqual(convert.call_args.args[0].shape, weight.shape)
                    self.assertEqual(convert.call_args.args[0].data_ptr(), weight.data_ptr())
                torch.testing.assert_close(layer.weight, converted.T)
                self.assertEqual(layer.weight.is_contiguous(), not nz)
                torch.testing.assert_close(layer.weight_scale, torch.arange(16, dtype=torch.float32))
                torch.testing.assert_close(layer.weight_scale_fp32, layer.weight_scale)

                with (
                    patch("torch_npu.npu_dynamic_quant") as dynamic,
                    patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(4, 16)) as matmul,
                ):
                    method.apply(layer, prepared)
                dynamic.assert_not_called()
                args, kwargs = matmul.call_args
                self.assertIs(args[0], codes)
                self.assertIs(args[2], layer.weight_scale)
                self.assertEqual(kwargs["output_dtype"], torch.bfloat16)
                scale = kwargs["pertoken_scale"]
                self.assertTrue(scale.is_contiguous())
                torch.testing.assert_close(scale, torch.full((4 if nz else 1,), 0.5))

    def test_a_shape_changing_cast_is_rejected(self):
        with (
            patch.object(w8a8_hif8, "maybe_trans_nz", return_value=torch.ones(16, 24, dtype=torch.uint8)),
            patch.object(w8a8_hif8, "is_internal_npu_format", return_value=True),
            self.assertRaisesRegex(ValueError, "logical shape"),
        ):
            _build_method().process_weights_after_loading(self._layer())
