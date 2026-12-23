#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Unit tests for the W4A8 HiFp4 (weight) x MXFP8 (activation) scheme.
#
# The scheme has a single execution path: the real operator chain
# (``npu_weight_quant_preprocess`` at load time + ``npu_quant_matmul`` /
# ``npu_grouped_matmul`` per forward). Covered here are that chain, the
# graph-mode layout contract (the layer parameters stay in their natural
# contiguous orientation and the transposed views the NZ dispatch keys off are
# rebuilt inside the forward, gated by ``x2_trans``), and the symbol gate.

from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn as nn
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEMxfpParams, MoEQuantParams
from vllm_ascend.quantization.methods.w4a8.w4a8_hif4_mxfp8 import (
    ACT_SCALE_DTYPE,
    AscendW4A8HIF4MXFP8DynamicFusedMoEMethod,
    AscendW4A8HIF4MXFP8DynamicLinearMethod,
    PreparedLinearInput,
    _moe_packed_weights,
    _w4a8_output_dtype,
    ensure_w4a8_hif4_mxfp8_linear_available,
    ensure_w4a8_hif4_mxfp8_moe_available,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import HIFLOAT4_SCALE_DTYPE, HIFLOAT4_X2_DTYPE
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

MODULE = "vllm_ascend.quantization.methods.w4a8.w4a8_hif4_mxfp8"
GROUP_SIZE = 64

NUM_EXPERTS, HIDDEN, INTER = 8, 128, 256


def _make_linear_layer(output_size=128, input_size=128):
    """Layer in the checkpoint / post-process natural orientation."""
    layer = nn.Module()
    layer.weight = nn.Parameter(
        torch.randint(0, 255, (output_size, input_size // 2), dtype=torch.uint8), requires_grad=False
    )
    layer.weight_scale = nn.Parameter(
        torch.rand(output_size, input_size // GROUP_SIZE, dtype=torch.float32), requires_grad=False
    )
    return layer


def _make_moe_layer():
    """Layer in the checkpoint orientation expected by process_weights_after_loading."""
    layer = nn.Module()
    layer.w13_weight = nn.Parameter(
        torch.randint(0, 255, (NUM_EXPERTS, 2 * INTER, HIDDEN // 2), dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = nn.Parameter(
        torch.randint(0, 255, (NUM_EXPERTS, HIDDEN, INTER // 2), dtype=torch.uint8), requires_grad=False
    )
    layer.w13_weight_scale = nn.Parameter(
        torch.rand(NUM_EXPERTS, 2 * INTER, HIDDEN // GROUP_SIZE, dtype=torch.float32), requires_grad=False
    )
    layer.w2_weight_scale = nn.Parameter(
        torch.rand(NUM_EXPERTS, HIDDEN, INTER // GROUP_SIZE, dtype=torch.float32), requires_grad=False
    )
    return layer


def _identity_format_cast(tensor, *args, **kwargs):
    """Stand-in for npu_format_cast: hand the tensor back unchanged."""
    return tensor


def _hif4_mxfp8_mlp_compute_input(
    *,
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None = None,
    use_bf16: bool = True,
    layer: torch.nn.Module | None = None,
    weights: MoEWeights | None = None,
    quant: MoEQuantParams | None = None,
) -> MoEMlpComputeInput:
    """Build the MLP-stage input the GMM hooks read.

    The weight shapes follow the post-``process_weights_after_loading`` layout:
    w13 is (E, K/2 packed, 2 * intermediate) and w2 is (E, intermediate/2
    packed, K), with the float32 HiFp4 scales carrying the trailing 1.
    """
    if weights is None:
        weights = MoEWeights(
            w1=torch.randint(0, 255, (NUM_EXPERTS, HIDDEN // 2, 2 * INTER), dtype=torch.uint8),
            w2=torch.randint(0, 255, (NUM_EXPERTS, INTER // 2, HIDDEN), dtype=torch.uint8),
            w1_scale=torch.rand(NUM_EXPERTS, HIDDEN // GROUP_SIZE, 2 * INTER, 1, dtype=torch.float32),
            w2_scale=torch.rand(NUM_EXPERTS, INTER // GROUP_SIZE, HIDDEN, 1, dtype=torch.float32),
        )
    if quant is None:
        quant = MoEQuantParams(
            quant_type=QuantType.W4A8HIF4MXFP8,
            mxfp=MoEMxfpParams(
                act_quant_type=torch.float8_e4m3fn,
                weight_quant_type=HIFLOAT4_X2_DTYPE,
                scale_dtype=HIFLOAT4_SCALE_DTYPE,
                per_token_scale_dtype=ACT_SCALE_DTYPE,
                use_bf16=use_bf16,
            ),
        )
    return MoEMlpComputeInput(
        hidden_states=hidden_states,
        group_list=torch.arange(NUM_EXPERTS + 1, dtype=torch.int64),
        group_list_type=1,
        dynamic_scale=dynamic_scale,
        topk_scales=None,
        weights=weights,
        quant=quant,
        fusion=False,
        activation=MoEActivation.SILU,
        layer=layer,
    )


class TestEnsureAvailability(TestBase):
    """The symbol gate: the full operator chain must be present."""

    def test_reports_missing_linear_gemm_symbols(self):
        fake_npu = Mock(spec=["hifloat4_x2", "hifloat4_scale", "npu_dynamic_mx_quant", "npu_weight_quant_preprocess"])
        with (
            patch(f"{MODULE}.torch_npu", fake_npu),
            self.assertRaises(RuntimeError) as ctx,
        ):
            ensure_w4a8_hif4_mxfp8_linear_available("W4A8_HIF4_MXFP8 linear quantization")
        self.assertIn("npu_quant_matmul", str(ctx.exception))

    def test_reports_missing_moe_gemm_symbols(self):
        fake_npu = Mock(spec=["hifloat4_x2", "hifloat4_scale", "npu_dynamic_mx_quant", "npu_grouped_matmul"])
        with (
            patch(f"{MODULE}.torch_npu", fake_npu),
            self.assertRaises(RuntimeError) as ctx,
        ):
            ensure_w4a8_hif4_mxfp8_moe_available("W4A8_HIF4_MXFP8 MoE quantization")
        self.assertIn("npu_swiglu", str(ctx.exception))

    def test_missing_base_symbols_are_all_reported(self):
        fake_npu = Mock(spec=["npu_dynamic_mx_quant"])
        with patch(f"{MODULE}.torch_npu", fake_npu), self.assertRaises(RuntimeError) as ctx:
            ensure_w4a8_hif4_mxfp8_linear_available("linear")
        message = str(ctx.exception)
        self.assertIn("hifloat4_x2", message)
        self.assertIn("hifloat4_scale", message)


class TestAscendW4A8HIF4MXFP8LinearMethod(TestBase):
    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.ensure_w4a8_hif4_mxfp8_linear_available")
    @patch(f"{MODULE}.get_current_vllm_config")
    def setUp(self, mock_vllm, mock_ensure, _mock_scale_alg):
        mock_vllm.return_value = create_mock_vllm_config(quant_description={"group_size": GROUP_SIZE})
        mock_ensure.return_value = None
        self.scheme = AscendW4A8HIF4MXFP8DynamicLinearMethod()

    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.ensure_w4a8_hif4_mxfp8_linear_available")
    @patch(f"{MODULE}.get_current_vllm_config")
    def test_init_pins_group_size_to_64_for_mixed_checkpoint(self, mock_vllm, mock_ensure, _mock_scale_alg):
        # Mixed checkpoints (e.g. MXFP8 + HiFloat4) carry the MXFP block size
        # (32) in the top-level group_size; HiFloat4 weights always use 64.
        mock_vllm.return_value = create_mock_vllm_config(quant_description={"group_size": 32})
        mock_ensure.return_value = None
        scheme = AscendW4A8HIF4MXFP8DynamicLinearMethod()
        self.assertEqual(scheme.group_size, GROUP_SIZE)
        scale_param = scheme.get_pergroup_param(256, 128, torch.bfloat16)
        self.assertEqual(scale_param["weight_scale"].shape, (128, 256 // GROUP_SIZE))

    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.ensure_w4a8_hif4_mxfp8_linear_available")
    @patch(f"{MODULE}.get_current_vllm_config")
    def test_init_defaults_group_size_to_64(self, mock_vllm, mock_ensure, _mock_scale_alg):
        mock_vllm.return_value = create_mock_vllm_config(quant_description={})
        mock_ensure.return_value = None
        scheme = AscendW4A8HIF4MXFP8DynamicLinearMethod()
        self.assertEqual(scheme.group_size, GROUP_SIZE)
        self.assertEqual(scheme.dynamic_mx_quant_scale_alg, 0)

    def test_get_weight_various_input_sizes(self):
        for input_size in [64, 128, 256, 512]:
            result = self.scheme.get_weight(input_size, 128, torch.bfloat16)
            self.assertEqual(result["weight"].shape, (128, input_size // 2))
            self.assertEqual(result["weight"].dtype, torch.uint8)

    def test_get_pergroup_param_uses_float32_scale(self):
        result = self.scheme.get_pergroup_param(256, 128, torch.bfloat16)
        self.assertEqual(result["weight_scale"].shape, (128, 256 // GROUP_SIZE))
        self.assertEqual(result["weight_scale"].dtype, torch.float32)

    def test_weight_switch_specs_follow_natural_orientation(self):
        # After process_weights_after_loading the packed K axis is dim 1, so the
        # input-sharded gather must run along dim 1 (not the legacy dim 0) and
        # the output-sharded gather along the leading N axis.
        specs = AscendW4A8HIF4MXFP8DynamicLinearMethod.weight_switch_gather_specs
        self.assertEqual([(s.attr_name, s.gather_dim) for s in specs], [("weight", 1), ("weight_scale", 1)])
        output_specs = AscendW4A8HIF4MXFP8DynamicLinearMethod.weight_switch_output_gather_specs
        self.assertEqual([(s.attr_name, s.gather_dim) for s in output_specs], [("weight", 0), ("weight_scale", 0)])
        self.assertTrue(AscendW4A8HIF4MXFP8DynamicLinearMethod.supports_weight_switch)

    @patch(f"{MODULE}.torch_npu")
    def test_process_weights_stores_natural_orientation_for_graph_mode(self, mock_npu):
        layer = _make_linear_layer(output_size=128, input_size=128)
        # What the preprocess returns on hardware: the FRACTAL_NZ weight as a
        # transposed (K/2, N) view and the scale as (K/64, N, 1).
        preprocessed_weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8).transpose(0, 1)
        preprocessed_scale = torch.rand(128, 2, 1, dtype=torch.float32).transpose(0, 1)
        mock_npu.npu_weight_quant_preprocess.return_value = (
            preprocessed_weight,
            preprocessed_scale,
            None,
            None,
        )

        self.scheme.process_weights_after_loading(layer)

        # `k_group_size` must be the -1 sentinel of the MXFP8 x HiFp4 data flow.
        args, kwargs = mock_npu.npu_weight_quant_preprocess.call_args
        self.assertEqual(tuple(args[0].shape), (64, 128))
        self.assertEqual(tuple(args[1].shape), (2, 128, 1))
        self.assertEqual(args[2], torch.float8_e4m3fn)
        self.assertEqual(args[3], HIFLOAT4_X2_DTYPE)
        self.assertEqual(args[4], HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(kwargs["x_scale_dtype"], ACT_SCALE_DTYPE)
        self.assertEqual(kwargs["k_group_size"], -1)

        # Non-contiguous preprocess output -> the parameters are stored in the
        # natural (N, K/2) / (N, K/64, 1) orientation and the forward rebuilds
        # the transposed views (graph mode needs contiguous parameters).
        self.assertTrue(self.scheme.x2_trans)
        self.assertEqual(tuple(layer.weight.shape), (128, 64))
        self.assertEqual(tuple(layer.weight_scale.shape), (128, 2, 1))
        self.assertEqual(layer.weight.data_ptr(), preprocessed_weight.data_ptr())
        self.assertEqual(layer.weight_scale.data_ptr(), preprocessed_scale.data_ptr())
        self.assertEqual(layer.weight_scale.dtype, torch.float32)

    @patch(f"{MODULE}.torch_npu")
    def test_process_weights_keeps_contiguous_preprocess_output(self, mock_npu):
        layer = _make_linear_layer(output_size=128, input_size=128)
        preprocessed_weight = torch.randint(0, 255, (64, 128), dtype=torch.uint8)
        preprocessed_scale = torch.rand(2, 128, 1, dtype=torch.float32)
        mock_npu.npu_weight_quant_preprocess.return_value = (
            preprocessed_weight,
            preprocessed_scale,
            None,
            None,
        )

        self.scheme.process_weights_after_loading(layer)

        # Already contiguous: storing it as-is needs no forward-side transpose.
        self.assertFalse(self.scheme.x2_trans)
        self.assertEqual(tuple(layer.weight.shape), (64, 128))
        self.assertEqual(tuple(layer.weight_scale.shape), (2, 128, 1))
        self.assertEqual(layer.weight.data_ptr(), preprocessed_weight.data_ptr())

    @patch(f"{MODULE}.torch_npu")
    def test_apply_with_prepared_input_restores_3d_shape(self, mock_npu):
        mock_npu.npu_quant_matmul.return_value = torch.randn(2, 3, 128, dtype=torch.bfloat16)
        layer = MagicMock()
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32)
        self.scheme.x2_trans = False
        x = PreparedLinearInput(
            quantized=torch.randint(0, 255, (2, 3, 128), dtype=torch.uint8),
            scale=torch.rand(2, 3, 2, dtype=torch.float32),
            output_dtype=torch.bfloat16,
        )

        output = self.scheme.apply(layer, x)

        self.assertEqual(tuple(output.shape), (2, 3, 128))
        self.assertEqual(output.dtype, torch.bfloat16)
        # The GEMM is the only producer of the output values.
        mock_npu.npu_quant_matmul.assert_called_once()

    @patch(f"{MODULE}.torch_npu")
    def test_apply_with_quantized_tuple(self, mock_npu):
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = MagicMock()
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32)
        self.scheme.x2_trans = False
        x = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )

        output = self.scheme.apply(layer, x)

        self.assertEqual(tuple(output.shape), (32, 128))
        self.assertEqual(output.dtype, torch.bfloat16)
        mock_npu.npu_quant_matmul.assert_called_once()

    @patch(f"{MODULE}.torch_npu")
    def test_apply_quantizes_3d_bf16_input(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = MagicMock()
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32)
        self.scheme.x2_trans = False
        x = torch.randn(16, 2, 128, dtype=torch.bfloat16)

        output = self.scheme.apply(layer, x)

        self.assertEqual(tuple(output.shape), (16, 2, 128))
        self.assertEqual(output.dtype, torch.bfloat16)
        quant_args, quant_kwargs = mock_npu.npu_dynamic_mx_quant.call_args
        # 3-D input is flattened to (M, K) before the MX quantizer
        self.assertEqual(tuple(quant_args[0].shape), (32, 128))
        self.assertEqual(quant_kwargs["dst_type"], torch.float8_e4m3fn)
        self.assertEqual(quant_kwargs["scale_alg"], self.scheme.dynamic_mx_quant_scale_alg)
        mock_npu.npu_quant_matmul.assert_called_once()

    @patch(f"{MODULE}.torch_npu")
    def test_apply_rebuilds_transposed_views_and_bias(self, mock_npu):
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = MagicMock()
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32)
        self.scheme.x2_trans = True
        x = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        bias = torch.randn(128, dtype=torch.bfloat16)

        output = self.scheme.apply(layer, x, bias=bias)

        self.assertEqual(tuple(output.shape), (32, 128))
        args, kwargs = mock_npu.npu_quant_matmul.call_args
        self.assertEqual(tuple(args[0].shape), (32, 128))
        # x1/x2/x2Scale are positional in the operator call.
        weight, weight_scale = args[1], args[2]
        # The transposed (K/2, N) / (K/64, N, 1) views the NZ dispatch keys off
        # are rebuilt here; the stored parameters stay in natural orientation.
        self.assertEqual(tuple(weight.shape), (64, 128))
        self.assertEqual(tuple(weight_scale.shape), (2, 128, 1))
        self.assertEqual(weight.stride(), (1, 64))
        self.assertIsNone(kwargs["offset"])
        self.assertIsNone(kwargs["y_scale"])
        self.assertEqual(tuple(kwargs["bias"].shape), (1, 128))
        self.assertEqual(kwargs["bias"].dtype, torch.bfloat16)
        self.assertEqual(kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(kwargs["x2_dtype"], HIFLOAT4_X2_DTYPE)
        self.assertEqual(kwargs["pertoken_scale_dtype"], ACT_SCALE_DTYPE)
        self.assertEqual(kwargs["scale_dtype"], HIFLOAT4_SCALE_DTYPE)
        # NPU_V2 flow: group_sizes must stay unset for MXFP8 x HiFp4.
        self.assertNotIn("group_sizes", kwargs)

    @patch(f"{MODULE}.torch_npu")
    def test_apply_without_transpose_passes_parameters_as_is(self, mock_npu):
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = MagicMock()
        weight = torch.randint(0, 255, (64, 128), dtype=torch.uint8)
        weight_scale = torch.rand(2, 128, 1, dtype=torch.float32)
        layer.weight = weight
        layer.weight_scale = weight_scale
        self.scheme.x2_trans = False
        x = PreparedLinearInput(
            quantized=torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            scale=torch.rand(32, 2, dtype=torch.float32),
            output_dtype=torch.bfloat16,
        )

        output = self.scheme.apply(layer, x)

        self.assertEqual(tuple(output.shape), (32, 128))
        args, kwargs = mock_npu.npu_quant_matmul.call_args
        self.assertEqual(args[1].data_ptr(), weight.data_ptr())
        self.assertEqual(args[2].data_ptr(), weight_scale.data_ptr())
        self.assertIsNone(kwargs["bias"])


class TestW4A8HIF4MXFP8Helpers(TestBase):
    def test_moe_packed_weights_prefers_the_layer(self):
        layer = _make_moe_layer()
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(
            hidden_states=torch.randn(4, HIDDEN, dtype=torch.bfloat16), layer=layer
        )
        packed = _moe_packed_weights(mlp_compute_input)
        self.assertIs(packed[0], layer.w13_weight)
        self.assertIs(packed[1], layer.w13_weight_scale)
        self.assertIs(packed[2], layer.w2_weight)
        self.assertIs(packed[3], layer.w2_weight_scale)

    def test_moe_packed_weights_falls_back_to_the_payload(self):
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(hidden_states=torch.randn(4, HIDDEN, dtype=torch.bfloat16))
        packed = _moe_packed_weights(mlp_compute_input)
        self.assertIs(packed[0], mlp_compute_input.weights.w1)
        self.assertIs(packed[2], mlp_compute_input.weights.w2)

    def test_output_dtype_follows_float_input(self):
        for dtype in (torch.bfloat16, torch.float16):
            mlp_compute_input = _hif4_mxfp8_mlp_compute_input(hidden_states=torch.randn(4, HIDDEN, dtype=dtype))
            self.assertEqual(_w4a8_output_dtype(mlp_compute_input), dtype)

    def test_output_dtype_never_follows_a_uint8_payload(self):
        payload = torch.randint(0, 255, (4, HIDDEN // 2), dtype=torch.uint8)
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(hidden_states=payload, use_bf16=True)
        self.assertEqual(_w4a8_output_dtype(mlp_compute_input), torch.bfloat16)

        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(hidden_states=payload, use_bf16=False)
        self.assertEqual(_w4a8_output_dtype(mlp_compute_input), torch.float16)

    def test_output_dtype_defaults_to_bf16_without_mxfp_params(self):
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(
            hidden_states=torch.randint(0, 255, (4, 2), dtype=torch.uint8),
            quant=MoEQuantParams(quant_type=QuantType.W4A8HIF4MXFP8, mxfp=None),
        )
        self.assertEqual(_w4a8_output_dtype(mlp_compute_input), torch.bfloat16)


class TestAscendW4A8HIF4MXFP8MoEMethod(TestBase):
    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.ensure_w4a8_hif4_mxfp8_moe_available")
    @patch(f"{MODULE}.get_current_vllm_config")
    def setUp(self, mock_vllm, mock_ensure, _mock_scale_alg):
        mock_vllm.return_value = create_mock_vllm_config(quant_description={"group_size": GROUP_SIZE})
        mock_ensure.return_value = None
        self.scheme = AscendW4A8HIF4MXFP8DynamicFusedMoEMethod()

    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.ensure_w4a8_hif4_mxfp8_moe_available")
    @patch(f"{MODULE}.get_current_vllm_config")
    def test_init_pins_group_size_to_64_for_mixed_checkpoint(self, mock_vllm, mock_ensure, _mock_scale_alg):
        # Mixed checkpoints (e.g. MXFP8 + HiFloat4) carry the MXFP block size
        # (32) in the top-level group_size; HiFloat4 weights always use 64.
        mock_vllm.return_value = create_mock_vllm_config(quant_description={"group_size": 32})
        mock_ensure.return_value = None
        scheme = AscendW4A8HIF4MXFP8DynamicFusedMoEMethod()
        self.assertEqual(scheme.group_size, GROUP_SIZE)
        scale_params = scheme.get_dynamic_quant_param(NUM_EXPERTS, INTER, HIDDEN, torch.bfloat16)
        self.assertEqual(tuple(scale_params["w13_weight_scale"].shape), (NUM_EXPERTS, 2 * INTER, HIDDEN // GROUP_SIZE))
        self.assertEqual(tuple(scale_params["w2_weight_scale"].shape), (NUM_EXPERTS, HIDDEN, INTER // GROUP_SIZE))

    def test_get_weight_packs_two_codes_per_byte(self):
        result = self.scheme.get_weight(NUM_EXPERTS, INTER, HIDDEN, torch.bfloat16)
        self.assertEqual(tuple(result["w13_weight"].shape), (NUM_EXPERTS, 2 * INTER, HIDDEN // 2))
        self.assertEqual(tuple(result["w2_weight"].shape), (NUM_EXPERTS, HIDDEN, INTER // 2))
        self.assertEqual(result["w13_weight"].dtype, torch.uint8)
        self.assertEqual(result["w2_weight"].dtype, torch.uint8)

    def test_get_dynamic_quant_param_uses_float32_scale(self):
        result = self.scheme.get_dynamic_quant_param(NUM_EXPERTS, INTER, HIDDEN, torch.bfloat16)
        self.assertEqual(tuple(result["w13_weight_scale"].shape), (NUM_EXPERTS, 2 * INTER, HIDDEN // GROUP_SIZE))
        self.assertEqual(tuple(result["w2_weight_scale"].shape), (NUM_EXPERTS, HIDDEN, INTER // GROUP_SIZE))
        self.assertEqual(result["w13_weight_scale"].dtype, torch.float32)
        self.assertEqual(result["w2_weight_scale"].dtype, torch.float32)

    def test_get_eplb_weight_views_are_expert_first_and_share_storage(self):
        # Build the parameters exactly as process_weights_after_loading does:
        # transposed views of contiguous checkpoint-shaped buffers.
        layer = nn.Module()
        layer.w13_weight = torch.randint(0, 255, (NUM_EXPERTS, 2 * INTER, HIDDEN // 2), dtype=torch.uint8).transpose(
            1, 2
        )
        layer.w2_weight = torch.randint(0, 255, (NUM_EXPERTS, HIDDEN, INTER // 2), dtype=torch.uint8).transpose(1, 2)
        layer.w13_weight_scale = torch.rand(NUM_EXPERTS, 2 * INTER, HIDDEN // GROUP_SIZE).transpose(1, 2).unsqueeze(-1)
        layer.w2_weight_scale = torch.rand(NUM_EXPERTS, HIDDEN, INTER // GROUP_SIZE).transpose(1, 2).unsqueeze(-1)

        views = self.scheme.get_eplb_weight_views(layer)

        self.assertEqual(tuple(views[0].shape), (NUM_EXPERTS, 2 * INTER, HIDDEN // 2))
        self.assertEqual(tuple(views[1].shape), (NUM_EXPERTS, HIDDEN, INTER // 2))
        self.assertEqual(tuple(views[2].shape), (NUM_EXPERTS, 2 * INTER, HIDDEN // GROUP_SIZE, 1))
        self.assertEqual(tuple(views[3].shape), (NUM_EXPERTS, HIDDEN, INTER // GROUP_SIZE, 1))
        for view, name in zip(views, ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")):
            self.assertEqual(view.data_ptr(), getattr(layer, name).data_ptr())
            # Slicing the leading expert axis must be an in-place swap target.
            self.assertTrue(view.is_contiguous())

    @patch(f"{MODULE}._EXTRA_CTX")
    def test_apply_builds_mxfp_hif4_fused_experts_input(self, mock_ctx):
        tokens = 4
        layer = nn.Module()
        layer.w13_weight = torch.randint(0, 255, (NUM_EXPERTS, HIDDEN // 2, 2 * INTER), dtype=torch.uint8)
        layer.w2_weight = torch.randint(0, 255, (NUM_EXPERTS, INTER // 2, HIDDEN), dtype=torch.uint8)
        layer.w13_weight_scale = torch.rand(NUM_EXPERTS, HIDDEN // GROUP_SIZE, 2 * INTER, 1)
        layer.w2_weight_scale = torch.rand(NUM_EXPERTS, INTER // GROUP_SIZE, HIDDEN, 1)
        layer.activation = "silu"
        layer.ascend_pertoken_scale = torch.randn(tokens)
        layer.apply_router_weight_on_input = True
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = None
        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16)
        mock_ctx.moe_comm_method = mock_comm

        result = self.scheme.apply(
            layer,
            torch.randn(tokens, HIDDEN, dtype=torch.bfloat16),
            torch.randn(tokens, 2),
            torch.randint(0, NUM_EXPERTS, (tokens, 2)),
            shared_experts=None,
            shared_experts_input=None,
        )

        self.assertIs(result, mock_comm.fused_experts.return_value)
        # The scheme must hand itself over; otherwise the MLP stage falls back
        # to the legacy comm-method MLP implementation.
        self.assertIs(mock_comm.fused_experts.call_args.kwargs["quant_method"], self.scheme)
        fused_experts_input = mock_comm.fused_experts.call_args.kwargs["fused_experts_input"]
        self.assertIs(fused_experts_input.layer, layer)
        self.assertEqual(fused_experts_input.quant.quant_type, QuantType.W4A8HIF4MXFP8)
        self.assertTrue(fused_experts_input.quant.is_mxfp)
        mxfp = fused_experts_input.quant.mxfp
        self.assertEqual(mxfp.act_quant_type, torch.float8_e4m3fn)
        self.assertEqual(mxfp.weight_quant_type, HIFLOAT4_X2_DTYPE)
        self.assertEqual(mxfp.scale_dtype, HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(mxfp.per_token_scale_dtype, ACT_SCALE_DTYPE)
        self.assertTrue(mxfp.use_bf16)
        # bf16 activations are converted to the dispatch dtype.
        self.assertEqual(fused_experts_input.topk_weights.dtype, torch.bfloat16)

    @patch(f"{MODULE}._EXTRA_CTX")
    def test_apply_keeps_fp8_topk_weights(self, mock_ctx):
        tokens = 4
        layer = nn.Module()
        layer.w13_weight = torch.randint(0, 255, (NUM_EXPERTS, HIDDEN // 2, 2 * INTER), dtype=torch.uint8)
        layer.w2_weight = torch.randint(0, 255, (NUM_EXPERTS, INTER // 2, HIDDEN), dtype=torch.uint8)
        layer.w13_weight_scale = torch.rand(NUM_EXPERTS, HIDDEN // GROUP_SIZE, 2 * INTER, 1)
        layer.w2_weight_scale = torch.rand(NUM_EXPERTS, INTER // GROUP_SIZE, HIDDEN, 1)
        layer.activation = "silu"
        layer.ascend_pertoken_scale = None
        layer.apply_router_weight_on_input = False
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = None
        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16)
        mock_ctx.moe_comm_method = mock_comm
        topk_weights = torch.randn(tokens, 2, dtype=torch.bfloat16)

        self.scheme.apply(
            layer,
            torch.randn(tokens, HIDDEN).to(torch.float8_e4m3fn),
            topk_weights,
            torch.randint(0, NUM_EXPERTS, (tokens, 2)),
            shared_experts=None,
            shared_experts_input=None,
        )

        fused_experts_input = mock_comm.fused_experts.call_args.kwargs["fused_experts_input"]
        self.assertIs(fused_experts_input.topk_weights, topk_weights)
        self.assertTrue(fused_experts_input.quant.mxfp.use_bf16)

    @patch(f"{MODULE}.torch_npu")
    def test_gmm1_quantizes_input_and_requantizes_swiglu(self, mock_npu):
        tokens = 4
        packed_input = torch.randint(0, 255, (tokens, HIDDEN // 2), dtype=torch.uint8)
        input_scale = torch.rand(tokens, HIDDEN // GROUP_SIZE, 1, dtype=torch.float32)
        packed_act = torch.randint(0, 255, (tokens, INTER // 2), dtype=torch.uint8)
        act_scale = torch.rand(tokens, INTER // GROUP_SIZE, 1, dtype=torch.float32)
        mock_npu.npu_dynamic_mx_quant.side_effect = [
            (packed_input, input_scale),
            (packed_act, act_scale),
        ]
        gmm1_out = torch.randn(tokens, 2 * INTER, dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.return_value = [gmm1_out]
        swiglu_out = torch.randn(tokens, INTER, dtype=torch.bfloat16)
        mock_npu.npu_swiglu.return_value = swiglu_out
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(
            hidden_states=torch.randn(tokens, HIDDEN, dtype=torch.bfloat16)
        )

        hidden_states, out_scale = self.scheme.apply_gmm1_act_quant(mlp_compute_input)

        self.assertIs(hidden_states, packed_act)
        self.assertIs(out_scale, act_scale)
        gmm1_kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIs(gmm1_kwargs["x"][0], packed_input)
        self.assertIs(gmm1_kwargs["weight"][0], mlp_compute_input.weights.w1)
        self.assertIs(gmm1_kwargs["antiquant_scale"][0], mlp_compute_input.weights.w1_scale)
        self.assertIs(gmm1_kwargs["per_token_scale"][0], input_scale)
        # The HiFp4 scale rides on antiquant_scale; the plain scales stay None.
        self.assertIsNone(gmm1_kwargs["scale"])
        self.assertIsNone(gmm1_kwargs["scale_dtype"])
        self.assertEqual(gmm1_kwargs["per_token_scale_dtype"], ACT_SCALE_DTYPE)
        self.assertEqual(gmm1_kwargs["split_item"], 2)
        self.assertEqual(gmm1_kwargs["group_type"], 0)
        self.assertEqual(gmm1_kwargs["group_list_type"], mlp_compute_input.group_list_type)
        self.assertIs(gmm1_kwargs["group_list"], mlp_compute_input.group_list)
        self.assertEqual(gmm1_kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(gmm1_kwargs["x_dtype"], torch.float8_e4m3fn)
        self.assertEqual(gmm1_kwargs["weight_dtype"], HIFLOAT4_X2_DTYPE)
        # SwiGLU runs before the requant; the requant is exact-rounding.
        mock_npu.npu_swiglu.assert_called_once_with(gmm1_out)
        requant_args, requant_kwargs = mock_npu.npu_dynamic_mx_quant.call_args_list[1]
        self.assertIs(requant_args[0], swiglu_out)
        self.assertEqual(requant_kwargs["round_mode"], "rint")

    @patch(f"{MODULE}.torch_npu")
    def test_gmm1_uses_dispatch_quantized_payload(self, mock_npu):
        tokens = 4
        dispatch_scale = torch.rand(tokens, HIDDEN // GROUP_SIZE, dtype=torch.float32)
        payload = torch.randint(0, 255, (tokens, HIDDEN // 2), dtype=torch.uint8)
        act_scale = torch.rand(tokens, INTER // GROUP_SIZE, 1, dtype=torch.float32)
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (tokens, INTER // 2), dtype=torch.uint8),
            act_scale,
        )
        mock_npu.npu_grouped_matmul.return_value = [torch.randn(tokens, 2 * INTER, dtype=torch.bfloat16)]
        mock_npu.npu_swiglu.return_value = torch.randn(tokens, INTER, dtype=torch.bfloat16)
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(hidden_states=payload, dynamic_scale=dispatch_scale)

        _, out_scale = self.scheme.apply_gmm1_act_quant(mlp_compute_input)

        self.assertIs(out_scale, act_scale)
        gmm1_kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIs(gmm1_kwargs["x"][0], payload)
        # The 2-D (M, Kb) dispatch scale is normalized to the trailing-1 layout.
        self.assertEqual(tuple(gmm1_kwargs["per_token_scale"][0].shape), (tokens, HIDDEN // GROUP_SIZE, 1))
        # Already quantized: only the swiglu requant calls the MX quantizer.
        self.assertEqual(mock_npu.npu_dynamic_mx_quant.call_count, 1)

    @patch(f"{MODULE}.torch_npu")
    def test_gmm2_dispatches_weight_quantized_gmm(self, mock_npu):
        tokens = 4
        gmm2_out = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.return_value = [gmm2_out]
        mlp_compute_input = _hif4_mxfp8_mlp_compute_input(
            hidden_states=torch.randn(tokens, HIDDEN, dtype=torch.bfloat16)
        )
        act_payload = torch.randint(0, 255, (tokens, INTER // 2), dtype=torch.uint8)
        act_scale = torch.rand(tokens, INTER // GROUP_SIZE, 1, dtype=torch.float32)

        output = self.scheme.apply_gmm2(mlp_compute_input, act_payload, act_scale)

        self.assertIs(output, gmm2_out)
        gmm2_kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIs(gmm2_kwargs["x"][0], act_payload)
        self.assertIs(gmm2_kwargs["weight"][0], mlp_compute_input.weights.w2)
        self.assertIs(gmm2_kwargs["antiquant_scale"][0], mlp_compute_input.weights.w2_scale)
        self.assertIs(gmm2_kwargs["per_token_scale"][0], act_scale)
        self.assertIsNone(gmm2_kwargs["scale"])
        self.assertIsNone(gmm2_kwargs["scale_dtype"])
        self.assertEqual(gmm2_kwargs["per_token_scale_dtype"], ACT_SCALE_DTYPE)
        self.assertEqual(gmm2_kwargs["split_item"], 2)
        self.assertEqual(gmm2_kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(gmm2_kwargs["weight_dtype"], HIFLOAT4_X2_DTYPE)

    @patch(f"{MODULE}.torch_npu")
    def test_process_weights_casts_to_fractal_nz(self, mock_npu):
        mock_npu.npu_format_cast.side_effect = _identity_format_cast
        layer = _make_moe_layer()

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(mock_npu.npu_format_cast.call_count, 2)
        for call in mock_npu.npu_format_cast.call_args_list:
            self.assertEqual(call.args[1], ACL_FORMAT_FRACTAL_NZ)
        # weight: (E, N, K/2) -> (E, K/2, N); scale: (E, N, K/64) -> (E, K/64, N, 1)
        self.assertEqual(tuple(layer.w13_weight.shape), (NUM_EXPERTS, HIDDEN // 2, 2 * INTER))
        self.assertEqual(tuple(layer.w2_weight.shape), (NUM_EXPERTS, INTER // 2, HIDDEN))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (NUM_EXPERTS, HIDDEN // GROUP_SIZE, 2 * INTER, 1))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (NUM_EXPERTS, INTER // GROUP_SIZE, HIDDEN, 1))
        self.assertEqual(layer.w13_weight.dtype, torch.uint8)
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)
