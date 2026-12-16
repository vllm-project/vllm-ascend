# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import RowParallelLinear

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig
from vllm_ascend.quantization.methods.w8a8.compressed_fp8_block import (
    CompressedNativeFp8BlockLinear,
    CompressedNativeFp8BlockMoE,
)

FP8 = "vllm_ascend.quantization.configs.fp8_config"
BLOCK = "vllm_ascend.quantization.methods.w8a8.fp8_block"


def recipe():
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {
            "block_fp8_w8a8": {
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "block",
                    "block_structure": [128, 128],
                    "dynamic": False,
                    "symmetric": True,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": True,
                    "symmetric": True,
                },
                "targets": [
                    r"re:(?:language_model\.)?model\.layers\.\d+\.self_attn\.(?:o_proj|linear_gate)$",
                    r"re:(?:language_model\.)?model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$",
                ],
            }
        },
        "ignore": ["lm_head"],
    }


class TestCompressedBlockFp8(TestBase):
    def test_published_recipe_selects_native_fp8_and_preserves_dense_projections(self):
        config = AscendCompressedTensorsConfig.from_config(recipe())
        layer = RowParallelLinear.__new__(RowParallelLinear)
        nn.Module.__init__(layer)
        runtime = create_mock_vllm_config()
        runtime.parallel_config.enable_eplb = False
        with (
            patch(f"{FP8}._require_fp8_weight_matmul"),
            patch(f"{FP8}.get_ascend_config", return_value=SimpleNamespace(fp8_mode="native", enable_fused_mc2=0)),
            patch(f"{FP8}.get_current_vllm_config", return_value=runtime),
            patch(f"{BLOCK}.get_current_vllm_config", return_value=create_mock_vllm_config()),
        ):
            for name in ("o_proj", "linear_gate"):
                with self.subTest(name=name):
                    method = config.get_quant_method(layer, f"model.layers.1.self_attn.{name}")
                    assert method is not None
                    self.assertIsInstance(method.quant_method, CompressedNativeFp8BlockLinear)
            dense = config._get_linear_scheme(layer, "model.layers.1.self_attn.kv_b_proj")
            self.assertIsNone(dense)
            experts = RoutedExperts.__new__(RoutedExperts)
            nn.Module.__init__(experts)
            experts.moe_config = MagicMock()
            method = config.get_quant_method(experts, "model.layers.1.mlp.experts")
            assert method is not None
            self.assertIsInstance(method.quant_method, CompressedNativeFp8BlockMoE)
            self.assertEqual(method.quant_method.act_quant_type, torch.float8_e4m3fn)
            config.target_scheme_map[next(iter(config.target_scheme_map))]["input_activations"].group_size = 32
            with self.assertRaisesRegex(NotImplementedError, "group-128"):
                config.get_quant_method(layer, "model.layers.1.self_attn.o_proj")

    def test_checkpoint_scale_names_preserve_fp8_bytes_and_multipliers(self):
        with patch(f"{BLOCK}.get_current_vllm_config", return_value=create_mock_vllm_config()):
            linear = CompressedNativeFp8BlockLinear((128, 128))
            moe = CompressedNativeFp8BlockMoE((128, 128), SimpleNamespace())
        specs = linear.get_pergroup_param(128, 256, torch.bfloat16)
        self.assertIn("weight_scale", specs)
        self.assertNotIn("weight_scale_inv", specs)
        self.assertEqual(specs["_block_quant_scale"], (128, 128))
        layer = nn.Module()
        layer.prefix = "model.layers.1.self_attn.o_proj"
        weight = torch.arange(256 * 128).reshape(256, 128).remainder(5).float().to(torch.float8_e4m3fn)
        scales = torch.tensor([[0.25], [2.0]])
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(scales.clone(), requires_grad=False)
        with patch(f"{BLOCK}.maybe_trans_nz", side_effect=lambda x: x):
            linear.process_weights_after_loading(layer)
        torch.testing.assert_close(layer.weight.float(), weight.float().t())
        torch.testing.assert_close(layer.weight_scale, scales.t())
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight_scale.runtime_name, "weight_scale")

        expert = nn.Module()
        originals = {}
        for name, value in {
            **moe.get_weight(2, 128, 256, torch.bfloat16),
            **moe.get_dynamic_quant_param(2, 128, 256, torch.bfloat16),
        }.items():
            value.fill_(0.5 if "scale" in name else 1.0)
            expert.register_parameter(name, nn.Parameter(value, requires_grad=False))
            originals[name] = value.float().clone()
        self.assertNotIn("w13_weight_scale_inv", originals)
        moe.process_weights_after_loading(expert)
        for name, value in originals.items():
            torch.testing.assert_close(getattr(expert, name).float(), value.transpose(-1, -2))
        self.assertEqual(expert.w13_weight.dtype, torch.float8_e4m3fn)
