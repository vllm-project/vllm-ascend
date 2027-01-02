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
# forward). Covered here are that chain, storing the K-major (K/2, N) /
# (K/64, N, 1) preprocess output directly as the layer parameters, and passing
# those parameters through to the operator unchanged.

from unittest.mock import patch

import torch
import torch.nn as nn
import torch_npu

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.methods.w4a8.w4a8_hif4_mxfp8 import (
    ACT_SCALE_DTYPE,
    AscendW4A8HIF4MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import get_hif4_scale_dtype, get_hif4_x2_dtype
from vllm_ascend.weight_switch import WeightSwitchConfig

MODULE = "vllm_ascend.quantization.methods.w4a8.w4a8_hif4_mxfp8"
GROUP_SIZE = 64


def _make_linear_layer(output_size=128, input_size=128):
    """Layer in the checkpoint (N, K/2) / (N, K/64) orientation."""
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

    def test_declares_quant_type_for_shared_expert_dispatch(self):
        # Shared experts resolve their MLP recipe from this declaration; if it
        # is missing they inherit the routed type and may select a fused path
        # whose prepared inputs this scheme does not consume.
        self.assertEqual(self.scheme.quant_type, QuantType.W4A8HIF4MXFP8)

    def test_get_pergroup_param_uses_float32_scale(self):
        result = self.scheme.get_pergroup_param(256, 128, torch.bfloat16)
        self.assertEqual(result["weight_scale"].shape, (128, 256 // GROUP_SIZE))
        self.assertEqual(result["weight_scale"].dtype, torch.float32)

    def test_weight_switch_specs_follow_stored_k_major_orientation(self):
        # The stored layout is (K/2, N) / (K/64, N, 1), so input-sharded
        # gathers run along dim 0 and output-sharded gathers along dim 1.
        specs = AscendW4A8HIF4MXFP8DynamicLinearMethod.weight_switch_gather_specs
        self.assertEqual([(s.attr_name, s.gather_dim) for s in specs], [("weight", 0), ("weight_scale", 0)])
        output_specs = AscendW4A8HIF4MXFP8DynamicLinearMethod.weight_switch_output_gather_specs
        self.assertEqual([(s.attr_name, s.gather_dim) for s in output_specs], [("weight", 1), ("weight_scale", 1)])
        self.assertTrue(AscendW4A8HIF4MXFP8DynamicLinearMethod.supports_weight_switch)

    def test_enable_input_sharded_weight_switch_gathers_non_contiguous_weight_contiguously(self):
        layer = nn.Module()
        layer.input_size = 128
        layer.input_size_per_partition = 64
        layer.output_size = 128
        layer.output_size_per_partition = 128
        # Stored K-major views of natural contiguous checkpoint storage are
        # non-contiguous; all-gather still needs a contiguous input buffer.
        layer.weight = torch.randint(0, 255, (128, 64), dtype=torch.uint8).transpose(0, 1)
        layer.weight_scale = torch.rand(128, 2, 1, dtype=torch.float32).transpose(0, 1)
        config = WeightSwitchConfig(group=object(), world_size=2, rank=0, shard_axis="input")

        state = self.scheme.enable_weight_switch(layer, config)

        weight_part = state.gather_parts["weight"]
        scale_part = state.gather_parts["weight_scale"]
        self.assertTrue(weight_part.gather_input.is_contiguous())
        self.assertTrue(scale_part.gather_input.is_contiguous())
        self.assertEqual(tuple(weight_part.gather_input.shape), (64, 128))
        self.assertEqual(tuple(scale_part.gather_input.shape), (2, 128, 1))
        self.assertEqual(tuple(weight_part.full_tensor.shape), (128, 128))
        self.assertEqual(tuple(scale_part.full_tensor.shape), (4, 128, 1))
        self.assertEqual(weight_part.local_tensor.data_ptr(), layer.weight.data_ptr())
        self.assertEqual(scale_part.local_tensor.data_ptr(), layer.weight_scale.data_ptr())
        self.assertTrue(torch.equal(weight_part.gather_input, layer.weight))
        self.assertTrue(torch.equal(scale_part.gather_input, layer.weight_scale))

    @patch(f"{MODULE}.torch_npu")
    def test_process_weights_stores_preprocess_layout_as_is(self, mock_npu):
        cases = (
            (
                "transposed_view",
                torch.randint(0, 255, (128, 64), dtype=torch.uint8).transpose(0, 1),
                torch.rand(128, 2, 1, dtype=torch.float32).transpose(0, 1),
            ),
            (
                "contiguous",
                torch.randint(0, 255, (64, 128), dtype=torch.uint8),
                torch.rand(2, 128, 1, dtype=torch.float32),
            ),
        )
        for name, preprocessed_weight, preprocessed_scale in cases:
            with self.subTest(layout=name):
                layer = _make_linear_layer(output_size=128, input_size=128)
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

                # The preprocess output is stored as-is: no orientation flip
                # and no copy, so the FRACTAL_NZ storage descriptor stays
                # attached.
                self.assertEqual(tuple(layer.weight.shape), (64, 128))
                self.assertEqual(tuple(layer.weight_scale.shape), (2, 128, 1))
                self.assertEqual(layer.weight.data_ptr(), preprocessed_weight.data_ptr())
                self.assertEqual(layer.weight_scale.data_ptr(), preprocessed_scale.data_ptr())
                self.assertEqual(layer.weight.is_contiguous(), preprocessed_weight.is_contiguous())
                self.assertEqual(layer.weight_scale.is_contiguous(), preprocessed_scale.is_contiguous())
                self.assertEqual(layer.weight_scale.dtype, torch.float32)

    @patch(f"{MODULE}.torch_npu")
    def test_apply_quantizes_3d_bf16_input(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        layer = nn.Module()
        layer.weight = torch.randint(0, 255, (64, 128), dtype=torch.uint8)
        layer.weight_scale = torch.rand(2, 128, 1, dtype=torch.float32)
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
    def test_apply_passes_stored_k_major_parameters_through(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 2, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.bfloat16)
        cases = (
            (
                "transposed_view",
                torch.randint(0, 255, (128, 64), dtype=torch.uint8).transpose(0, 1),
                torch.rand(128, 2, 1, dtype=torch.float32).transpose(0, 1),
            ),
            (
                "contiguous",
                torch.randint(0, 255, (64, 128), dtype=torch.uint8),
                torch.rand(2, 128, 1, dtype=torch.float32),
            ),
        )
        for name, weight, weight_scale in cases:
            with self.subTest(layout=name):
                layer = nn.Module()
                layer.weight = weight
                layer.weight_scale = weight_scale
                x = torch.randn(32, 128, dtype=torch.bfloat16)

                output = self.scheme.apply(layer, x)

                self.assertEqual(tuple(output.shape), (32, 128))
                args, kwargs = mock_npu.npu_quant_matmul.call_args
                self.assertEqual(tuple(args[0].shape), (32, 128))
                # x1/x2/x2Scale are positional in the operator call.
                self.assertEqual(args[1].shape, weight.shape)
                self.assertEqual(args[2].shape, weight_scale.shape)
                self.assertEqual(args[1].stride(), weight.stride())
                self.assertEqual(args[2].stride(), weight_scale.stride())
                self.assertEqual(args[1].data_ptr(), weight.data_ptr())
                self.assertEqual(args[2].data_ptr(), weight_scale.data_ptr())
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
    def test_apply_rejects_bias(self, mock_npu):
        layer = nn.Module()
        x = torch.randn(32, 128, dtype=torch.bfloat16)

        with self.assertRaisesRegex(NotImplementedError, "does not support bias"):
            self.scheme.apply(layer, x, bias=torch.randn(128, dtype=torch.bfloat16))

        mock_npu.npu_dynamic_mx_quant.assert_not_called()
        mock_npu.npu_quant_matmul.assert_not_called()
