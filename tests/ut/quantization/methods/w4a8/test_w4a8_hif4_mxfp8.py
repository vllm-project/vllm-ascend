#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Unit tests for the W4A8 HiFp4 (weight) x MXFP8 (activation) linear scheme.
#
# The scheme has a single execution path: the real operator chain
# (``npu_weight_quant_preprocess`` at load time + ``npu_quant_matmul`` per
# forward). Covered here are that chain, the graph-mode layout contract (the
# layer parameters stay contiguous in either the natural (N, K/2) orientation
# or an already-contiguous k-major (K/2, N) preprocess output, with the layout
# recorded on the layer, and the transposed views the NZ dispatch keys off are
# rebuilt inside the forward).

from unittest.mock import patch

import torch
import torch.nn as nn
import torch_npu

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.methods.w4a8.w4a8_hif4_mxfp8 import (
    ACT_SCALE_DTYPE,
    HIFP4_X2_TRANS_ATTR,
    AscendW4A8HIF4MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.utils import get_hif4_scale_dtype, get_hif4_x2_dtype
from vllm_ascend.weight_switch import WeightSwitchConfig

MODULE = "vllm_ascend.quantization.methods.w4a8.w4a8_hif4_mxfp8"
GROUP_SIZE = 64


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


@patch.object(torch_npu, "hifloat4_x2", torch.uint8, create=True)
@patch.object(torch_npu, "hifloat4_scale", torch.float32, create=True)
class TestAscendW4A8HIF4MXFP8LinearMethod(TestBase):
    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.get_current_vllm_config")
    def setUp(self, mock_vllm, _mock_scale_alg):
        mock_vllm.return_value = create_mock_vllm_config(quant_description={"group_size": GROUP_SIZE})
        self.scheme = AscendW4A8HIF4MXFP8DynamicLinearMethod()

    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.get_current_vllm_config")
    def test_init_pins_group_size_to_64_for_mixed_checkpoint(self, mock_vllm, _mock_scale_alg):
        # Mixed checkpoints (e.g. MXFP8 + HiFloat4) carry the MXFP block size
        # (32) in the top-level group_size; HiFloat4 weights always use 64.
        mock_vllm.return_value = create_mock_vllm_config(quant_description={"group_size": 32})
        scheme = AscendW4A8HIF4MXFP8DynamicLinearMethod()
        self.assertEqual(scheme.group_size, GROUP_SIZE)
        scale_param = scheme.get_pergroup_param(256, 128, torch.bfloat16)
        self.assertEqual(scale_param["weight_scale"].shape, (128, 256 // GROUP_SIZE))

    @patch(f"{MODULE}.get_dynamic_mx_quant_scale_alg", return_value=0)
    @patch(f"{MODULE}.get_current_vllm_config")
    def test_init_defaults_group_size_to_64(self, mock_vllm, _mock_scale_alg):
        mock_vllm.return_value = create_mock_vllm_config(quant_description={})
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
        # The class defaults (also used for an unprocessed layer and for the
        # natural layout) put the packed K axis on dim 1, so the input-sharded
        # gather runs along dim 1 and the output-sharded gather along dim 0.
        specs = AscendW4A8HIF4MXFP8DynamicLinearMethod.weight_switch_gather_specs
        self.assertEqual([(s.attr_name, s.gather_dim) for s in specs], [("weight", 1), ("weight_scale", 1)])
        output_specs = AscendW4A8HIF4MXFP8DynamicLinearMethod.weight_switch_output_gather_specs
        self.assertEqual([(s.attr_name, s.gather_dim) for s in output_specs], [("weight", 0), ("weight_scale", 0)])
        self.assertTrue(AscendW4A8HIF4MXFP8DynamicLinearMethod.supports_weight_switch)

    def test_weight_switch_specs_follow_stored_layout(self):
        layer = nn.Module()
        input_config = WeightSwitchConfig(group=None, world_size=2, rank=0, shard_axis="input")
        output_config = WeightSwitchConfig(group=None, world_size=2, rank=0, shard_axis="output")

        def dims(specs):
            return [(s.attr_name, s.gather_dim) for s in specs]

        attrs = self.scheme._get_weight_switch_specs(layer, input_config)
        self.assertEqual(dims(attrs[0]), [("weight", 1), ("weight_scale", 1)])
        attrs = self.scheme._get_weight_switch_specs(layer, output_config)
        self.assertEqual(dims(attrs[0]), [("weight", 0), ("weight_scale", 0)])

        setattr(layer, HIFP4_X2_TRANS_ATTR, False)
        attrs = self.scheme._get_weight_switch_specs(layer, input_config)
        self.assertEqual(dims(attrs[0]), [("weight", 0), ("weight_scale", 0)])
        attrs = self.scheme._get_weight_switch_specs(layer, output_config)
        self.assertEqual(dims(attrs[0]), [("weight", 1), ("weight_scale", 1)])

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
        self.assertEqual(args[3], get_hif4_x2_dtype())
        self.assertEqual(args[4], get_hif4_scale_dtype())
        self.assertEqual(kwargs["x_scale_dtype"], ACT_SCALE_DTYPE)
        self.assertEqual(kwargs["k_group_size"], -1)

        # Non-contiguous preprocess output -> the parameters are stored in the
        # natural (N, K/2) / (N, K/64, 1) orientation and the forward rebuilds
        # the transposed views (graph mode needs contiguous parameters).
        self.assertTrue(getattr(layer, HIFP4_X2_TRANS_ATTR, False))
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
        self.assertFalse(getattr(layer, HIFP4_X2_TRANS_ATTR, True))
        self.assertEqual(tuple(layer.weight.shape), (64, 128))
        self.assertEqual(tuple(layer.weight_scale.shape), (2, 128, 1))
        self.assertEqual(layer.weight.data_ptr(), preprocessed_weight.data_ptr())

    @patch(f"{MODULE}.torch_npu")
    def test_apply_quantizes_3d_bf16_input(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = nn.Module()
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32)
        setattr(layer, HIFP4_X2_TRANS_ATTR, False)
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
    def test_apply_rebuilds_transposed_views(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = nn.Module()
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32)
        setattr(layer, HIFP4_X2_TRANS_ATTR, True)
        x = torch.randn(32, 128, dtype=torch.bfloat16)

        output = self.scheme.apply(layer, x)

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
        self.assertIsNone(kwargs["bias"])
        self.assertEqual(kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(kwargs["x2_dtype"], get_hif4_x2_dtype())
        self.assertEqual(kwargs["pertoken_scale_dtype"], ACT_SCALE_DTYPE)
        self.assertEqual(kwargs["scale_dtype"], get_hif4_scale_dtype())
        # NPU_V2 flow: group_sizes must stay unset for MXFP8 x HiFp4.
        self.assertNotIn("group_sizes", kwargs)

    @patch(f"{MODULE}.torch_npu")
    def test_apply_without_transpose_passes_parameters_as_is(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = nn.Module()
        weight = torch.randint(0, 255, (64, 128), dtype=torch.uint8)
        weight_scale = torch.rand(2, 128, 1, dtype=torch.float32)
        layer.weight = weight
        layer.weight_scale = weight_scale
        setattr(layer, HIFP4_X2_TRANS_ATTR, False)
        x = torch.randn(32, 128, dtype=torch.bfloat16)

        output = self.scheme.apply(layer, x)

        self.assertEqual(tuple(output.shape), (32, 128))
        args, kwargs = mock_npu.npu_quant_matmul.call_args
        self.assertEqual(args[1].data_ptr(), weight.data_ptr())
        self.assertEqual(args[2].data_ptr(), weight_scale.data_ptr())
        self.assertIsNone(kwargs["bias"])

    @patch(f"{MODULE}.torch_npu")
    def test_apply_rejects_bias(self, mock_npu):
        layer = nn.Module()
        x = torch.randn(32, 128, dtype=torch.bfloat16)

        with self.assertRaisesRegex(NotImplementedError, "does not support bias"):
            self.scheme.apply(layer, x, bias=torch.randn(128, dtype=torch.bfloat16))

        mock_npu.npu_dynamic_mx_quant.assert_not_called()
        mock_npu.npu_quant_matmul.assert_not_called()
