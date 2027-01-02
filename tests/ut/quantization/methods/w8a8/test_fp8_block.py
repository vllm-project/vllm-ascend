#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import unittest
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from vllm.model_executor.utils import get_live_param, kernel_parameters

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import (
    AscendFp8BlockFusedMoEMethod,
    AscendFp8BlockLinearMethod,
    AscendNativeFp8BlockFusedMoEMethod,
    AscendNativeFp8BlockLinearMethod,
    _swap_block_axes,
    resolve_block_scales,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.weight_switch import (
    WeightSwitchConfig,
    WeightSwitchGatherSpec,
    WeightSwitchRepeatSpec,
)

MODULE = "vllm_ascend.quantization.methods.w8a8.fp8_block"
MX_MODULE = "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8"

# Elements per shared exponent produced by npu_dynamic_mx_quant.
MX_GROUP_SIZE = 32


def reference_resolve(weight, scale_inv, block_n, block_k, out_dtype):
    """Straightforward per-element expansion used as the numerical oracle."""
    out_features, in_features = weight.shape
    weight_fp32 = weight.to(torch.float32)
    resolved = torch.empty((out_features, in_features), dtype=out_dtype)
    for row in range(out_features):
        for col in range(in_features):
            resolved[row, col] = weight_fp32[row, col] * scale_inv[row // block_n, col // block_k]
    return resolved


def make_block_weight(out_features, in_features, block_n, block_k, seed=0):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, generator=generator).to(torch.float8_e4m3fn)
    scale_inv = torch.rand((out_features + block_n - 1) // block_n, (in_features + block_k - 1) // block_k) + 0.5
    return weight, scale_inv


class TestResolveBlockScales(TestBase):
    def test_matches_per_element_expansion(self):
        weight, scale_inv = make_block_weight(16, 12, 4, 3)
        resolved = resolve_block_scales(weight, scale_inv, 4, 3, torch.float32)
        expected = reference_resolve(weight, scale_inv, 4, 3, torch.float32)
        self.assertTrue(torch.equal(resolved, expected))

    def test_handles_blocks_that_do_not_divide_the_shape(self):
        weight, scale_inv = make_block_weight(10, 7, 4, 3, seed=1)
        resolved = resolve_block_scales(weight, scale_inv, 4, 3, torch.float32)
        expected = reference_resolve(weight, scale_inv, 4, 3, torch.float32)
        self.assertEqual(resolved.shape, (10, 7))
        self.assertTrue(torch.equal(resolved, expected))

    def test_row_chunking_does_not_change_the_result(self):
        weight, scale_inv = make_block_weight(10, 7, 2, 3, seed=2)
        expected = reference_resolve(weight, scale_inv, 2, 3, torch.float32)
        with patch(f"{MODULE}._ROWS_PER_DEQUANT_STEP", 4):
            resolved = resolve_block_scales(weight, scale_inv, 2, 3, torch.float32)
        self.assertTrue(torch.equal(resolved, expected))

    def test_scale_is_applied_in_float32(self):
        # A block's shared scale is applied before the result is rounded to the
        # model dtype, so a scale bfloat16 cannot represent is not itself lossy.
        weight = torch.ones(1, 1).to(torch.float8_e4m3fn)
        scale_inv = torch.tensor([[1.001953125]])
        resolved = resolve_block_scales(weight, scale_inv, 128, 128, torch.float32)
        self.assertEqual(resolved.item(), 1.001953125)

    def test_unpaired_scale_shape_is_rejected(self):
        weight = torch.randn(256, 256).to(torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            resolve_block_scales(weight, torch.ones(2, 3), 128, 128, torch.bfloat16)

    def test_non_2d_weight_is_rejected(self):
        weight = torch.randn(2, 256, 256).to(torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "2D"):
            resolve_block_scales(weight, torch.ones(2, 2, 2), 128, 128, torch.bfloat16)


class TestAscendFp8BlockLinearMethod(TestBase):
    def build_scheme(self, block_size=(128, 128)):
        with (
            patch(f"{MODULE}.get_current_vllm_config", return_value=create_mock_vllm_config()),
            patch(f"{MODULE}.AscendW8A8MXFP8DynamicLinearMethod") as mock_mxfp8,
        ):
            mock_mxfp8.return_value.dynamic_mx_quant_scale_alg = 0
            mock_mxfp8.return_value.group_size = MX_GROUP_SIZE
            scheme = AscendFp8BlockLinearMethod(block_size)
        return scheme

    @staticmethod
    def _get_weight_switch_specs(scheme, input_sharded):
        layer = SimpleNamespace(
            input_size=2,
            input_size_per_partition=1 if input_sharded else 2,
            output_size=2,
            output_size_per_partition=2 if input_sharded else 1,
        )
        config = WeightSwitchConfig(group=object(), world_size=2, rank=0)
        gather_specs, repeat_specs, _ = scheme._get_weight_switch_specs(layer, config)
        return gather_specs, repeat_specs

    def test_get_weight_is_fp8(self):
        scheme = self.build_scheme()
        weight = scheme.get_weight(512, 256, torch.bfloat16)["weight"]
        self.assertEqual(weight.shape, (256, 512))
        self.assertEqual(weight.dtype, torch.float8_e4m3fn)

    def test_weight_switch_specs_follow_mxfp8_execution_method(self):
        scheme = self.build_scheme(block_size=(4, 32))
        input_gather = (WeightSwitchGatherSpec("input_weight"),)
        output_gather = (WeightSwitchGatherSpec("output_weight", gather_dim=1),)
        input_repeat = (WeightSwitchRepeatSpec("input_scale"),)
        output_repeat = (WeightSwitchRepeatSpec("output_scale"),)
        scheme.mxfp8_method.weight_switch_gather_specs = input_gather
        scheme.mxfp8_method.weight_switch_output_gather_specs = output_gather
        scheme.mxfp8_method.weight_switch_repeat_specs = input_repeat
        scheme.mxfp8_method.weight_switch_output_repeat_specs = output_repeat
        layer, _, _ = self._make_layer()
        with patch(f"{MODULE}._mx_quantize") as mock_quantize:
            mock_quantize.return_value = (
                torch.zeros(8, 64, dtype=torch.float8_e4m3fn),
                torch.zeros(8, 2, dtype=torch.uint8),
            )
            scheme.process_weights_after_loading(layer)

        self.assertTrue(scheme.supports_weight_switch)
        self.assertEqual(
            self._get_weight_switch_specs(scheme, input_sharded=True),
            (input_gather, input_repeat),
        )
        self.assertEqual(
            self._get_weight_switch_specs(scheme, input_sharded=False),
            (output_gather, output_repeat),
        )

    def test_pergroup_param_declares_block_scale_and_loader_hints(self):
        scheme = self.build_scheme(block_size=(128, 64))
        params = scheme.get_pergroup_param(512, 256, torch.bfloat16)
        self.assertEqual(params["weight_scale_inv"].shape, (2, 8))
        self.assertEqual(params["weight_scale_inv"].dtype, torch.float32)
        # Loaders offset shards in weight elements and convert to scale entries,
        # so they need the block size to round that conversion up.
        self.assertEqual(params["_block_quant_scale"], (128, 64))
        # The bit-packing hints must stay absent: they make the loaders truncate.
        self.assertNotIn("_packed_dim", params)
        self.assertNotIn("_packed_factor", params)

    def test_pergroup_param_rounds_up_partial_blocks(self):
        scheme = self.build_scheme()
        params = scheme.get_pergroup_param(300, 200, torch.bfloat16)
        self.assertEqual(params["weight_scale_inv"].shape, (2, 3))

    def _make_layer(self, out_features=8, in_features=64, block=(4, 32)):
        weight, scale_inv = make_block_weight(out_features, in_features, block[0], block[1], seed=3)
        layer = nn.Module()
        layer.prefix = "model.layers.0.mlp.down_proj"
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale_inv = nn.Parameter(scale_inv, requires_grad=False)
        return layer, weight, scale_inv

    def test_requantizes_to_mxfp8(self):
        scheme = self.build_scheme(block_size=(4, 32))
        layer, _, _ = self._make_layer()
        num_groups = 64 // MX_GROUP_SIZE
        quantized = torch.zeros(8, 64).to(torch.float8_e4m3fn)
        # npu_dynamic_mx_quant hands back the group axis split in two.
        mx_scale = torch.zeros(8, num_groups // 2, 2, dtype=torch.uint8)

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_dynamic_mx_quant.return_value = (quantized, mx_scale)
            scheme.process_weights_after_loading(layer)

        mock_npu.npu_dynamic_mx_quant.assert_called_once()
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight_scale.dtype, torch.uint8)
        # The schemes consume one entry per group, not the split the operator emits.
        self.assertEqual(layer.weight_scale.shape, (8, num_groups))
        self.assertFalse(hasattr(layer, "weight_scale_inv"))
        self.assertEqual(set(kernel_parameters(layer)), {"weight", "weight_scale"})
        scheme.mxfp8_method.process_weights_after_loading.assert_called_once_with(layer)

    def test_kv_b_proj_is_left_dense_for_the_attention_backend(self):
        # SFA splits kv_b_proj into W_UK/W_UV and disposes of the layer, so it
        # never runs a matmul. Requantizing it would only destroy the dense
        # matrix the attention backend has to absorb.
        scheme = self.build_scheme(block_size=(4, 32))
        layer, weight, scale_inv = self._make_layer()
        layer.prefix = "model.layers.0.self_attn.kv_b_proj"

        with (
            patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda tensor: tensor),
            patch(f"{MODULE}.torch_npu") as mock_npu,
        ):
            scheme.process_weights_after_loading(layer)

        mock_npu.npu_dynamic_mx_quant.assert_not_called()
        self.assertFalse(scheme.use_mxfp8)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        expected = reference_resolve(weight, scale_inv, 4, 32, torch.bfloat16)
        self.assertTrue(torch.equal(layer.weight.data, expected))

    def test_falls_back_when_reduction_dim_is_not_mx_aligned(self):
        scheme = self.build_scheme(block_size=(4, 32))
        layer, weight, scale_inv = self._make_layer(out_features=8, in_features=48, block=(4, 32))
        with patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda tensor: tensor):
            scheme.process_weights_after_loading(layer)

        self.assertEqual(
            self._get_weight_switch_specs(scheme, input_sharded=True),
            ((WeightSwitchGatherSpec("weight", gather_dim=1),), ()),
        )
        self.assertEqual(
            self._get_weight_switch_specs(scheme, input_sharded=False),
            ((WeightSwitchGatherSpec("weight"),), ()),
        )
        self.assertFalse(scheme.use_mxfp8)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        expected = reference_resolve(weight, scale_inv, 4, 32, torch.bfloat16)
        self.assertTrue(torch.equal(layer.weight.data, expected))

    def test_mx_fallback_does_not_require_layer_prefix(self):
        # The 950 MX-aligned path never logs this warning; this only covers the
        # fallback log so a missing prefix cannot raise AttributeError.
        scheme = self.build_scheme(block_size=(4, 32))
        layer, _, _ = self._make_layer(out_features=8, in_features=48, block=(4, 32))
        delattr(layer, "prefix")

        with patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda tensor: tensor):
            scheme.process_weights_after_loading(layer)

        self.assertFalse(scheme.use_mxfp8)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)

    def test_apply_uses_unquantized_gemm_for_the_dense_fallback(self):
        scheme = self.build_scheme()
        scheme.use_mxfp8 = False
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randn(4, 8), requires_grad=False)
        x = torch.randn(2, 8)

        with patch("torch.ops.vllm.unquantized_gemm", return_value="gemm") as mock_gemm:
            self.assertEqual(scheme.apply(layer, x), "gemm")
        mock_gemm.assert_called_once_with(x, layer.weight, None)

    def test_apply_delegates_to_mxfp8_when_requantized(self):
        scheme = self.build_scheme()
        scheme.mxfp8_method.apply.return_value = "mxfp8"
        layer = nn.Module()
        x = torch.randn(2, 8)

        self.assertEqual(scheme.apply(layer, x, None, 0), "mxfp8")
        scheme.mxfp8_method.apply.assert_called_once_with(layer, x, None, 0)

    def test_prepare_input_for_overlap_follows_the_active_method(self):
        # A dense layer must not hand an MXFP8-prepared input to unquantized_gemm.
        scheme = self.build_scheme()
        scheme.mxfp8_method.prepare_input_for_overlap.return_value = "prepared"
        layer = nn.Module()
        x = torch.randn(2, 8)

        self.assertEqual(scheme.prepare_input_for_overlap(layer, x), "prepared")

        scheme.use_mxfp8 = False
        self.assertIsNone(scheme.prepare_input_for_overlap(layer, x))
        scheme.mxfp8_method.prepare_input_for_overlap.assert_called_once_with(layer, x)

    def test_process_weights_preserves_parameter_objects_and_loaders(self):
        loader = object()

        for case, prefix, in_features in (
            ("absorbed", "model.layers.0.self_attn.kv_b_proj", 64),
            ("unaligned", "model.layers.0.mlp.down_proj", 48),
        ):
            with self.subTest(case=case):
                scheme = self.build_scheme(block_size=(4, 32))
                layer, _, _ = self._make_layer(out_features=8, in_features=in_features, block=(4, 32))
                layer.prefix = prefix
                layer.weight.weight_loader = loader
                layer.weight.input_dim = 1
                layer.weight_scale_inv.weight_loader = loader
                orig_weight = layer.weight
                orig_scale_inv = layer.weight_scale_inv

                with patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda tensor: tensor):
                    scheme.process_weights_after_loading(layer)

                self.assertIs(layer.weight, orig_weight)
                self.assertIs(layer.weight.weight_loader, loader)
                self.assertEqual(layer.weight.input_dim, 1)
                self.assertFalse(layer.weight.requires_grad)
                self.assertIs(layer.weight_scale_inv, orig_scale_inv)
                self.assertTrue(getattr(layer.weight_scale_inv, "retired", False))
                self.assertIs(layer.weight_scale_inv.weight_loader, loader)
                self.assertIsNone(get_live_param(layer, "weight_scale_inv"))
                self.assertFalse(hasattr(layer, "weight_scale"))

        scheme = self.build_scheme(block_size=(4, 32))
        layer, _, scale_inv = self._make_layer(out_features=8, in_features=64, block=(4, 32))
        layer.weight.weight_loader = loader
        orig_weight = layer.weight
        orig_weight_ptr = layer.weight.data_ptr()
        num_groups = 64 // MX_GROUP_SIZE

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_dynamic_mx_quant.side_effect = [
                (
                    torch.zeros(8, 64, dtype=torch.float8_e4m3fn),
                    torch.full((8, num_groups // 2, 2), 1, dtype=torch.uint8),
                ),
                (
                    torch.ones(8, 64, dtype=torch.float8_e4m3fn),
                    torch.full((8, num_groups // 2, 2), 2, dtype=torch.uint8),
                ),
            ]
            scheme.process_weights_after_loading(layer)
            self.assertIs(layer.weight, orig_weight)
            self.assertIs(layer.weight.weight_loader, loader)
            self.assertEqual(layer.weight.data_ptr(), orig_weight_ptr)
            self.assertFalse(hasattr(layer, "weight_scale_inv"))
            orig_scale = layer.weight_scale
            orig_scale_ptr = layer.weight_scale.data_ptr()

            layer.weight_scale_inv = nn.Parameter(scale_inv.clone(), requires_grad=False)
            scheme.process_weights_after_loading(layer)

        self.assertIs(layer.weight, orig_weight)
        self.assertEqual(layer.weight.data_ptr(), orig_weight_ptr)
        self.assertFalse(hasattr(layer, "weight_scale_inv"))
        self.assertIs(layer.weight_scale, orig_scale)
        self.assertEqual(layer.weight_scale.data_ptr(), orig_scale_ptr)
        self.assertTrue(torch.equal(layer.weight_scale.data, torch.full((8, num_groups), 2, dtype=torch.uint8)))


class TestAscendFp8BlockFusedMoEMethod(TestBase):
    def build_scheme(self, block_size=(4, 32)):
        with (
            patch(f"{MODULE}.get_current_vllm_config", return_value=create_mock_vllm_config()),
            patch(f"{MODULE}.AscendW8A8MXFP8DynamicFusedMoEMethod") as mock_mxfp8,
        ):
            mock_mxfp8.return_value.dynamic_mx_quant_scale_alg = 0
            mock_mxfp8.return_value.group_size = MX_GROUP_SIZE
            mock_mxfp8.return_value.use_expert_weight_list = False
            moe_config = SimpleNamespace(
                tp_size=1,
                intermediate_size=256,
                intermediate_size_per_partition=256,
                hidden_dim=512,
                ep_size=1,
                is_lora_enabled=False,
                has_bias=False,
                tp_shard_with_padding=False,
            )
            scheme = AscendFp8BlockFusedMoEMethod(block_size, moe_config)
        return scheme

    def test_weights_are_fp8_and_scales_are_block_shaped(self):
        scheme = self.build_scheme(block_size=(128, 128))
        weights = scheme.get_weight(4, 256, 512, torch.bfloat16)
        self.assertEqual(weights["w13_weight"].shape, (4, 512, 512))
        self.assertEqual(weights["w2_weight"].shape, (4, 512, 256))
        self.assertEqual(weights["w13_weight"].dtype, torch.float8_e4m3fn)

        scales = scheme.get_dynamic_quant_param(4, 256, 512, torch.bfloat16)
        self.assertEqual(scales["w13_weight_scale_inv"].shape, (4, 4, 4))
        self.assertEqual(scales["w2_weight_scale_inv"].shape, (4, 4, 2))
        self.assertEqual(scales["w13_weight_scale_inv"].dtype, torch.float32)

    def test_group_size_makes_the_loader_shard_the_scales(self):
        # AscendFusedMoEMethod only tags a scale as group-wise, and therefore
        # narrows it per expert shard, when the scheme reports a group size.
        scheme = self.build_scheme(block_size=(128, 64))
        self.assertEqual(scheme.group_size, 64)

    def _make_moe_layer(self, num_experts=2, intermediate=8, hidden=64, block=(4, 32)):
        layer = nn.Module()
        layer.prefix = "model.layers.0.mlp.experts"
        w13, w13_scale = make_block_weight(num_experts * 2 * intermediate, hidden, block[0], block[1], seed=4)
        w2, w2_scale = make_block_weight(num_experts * hidden, intermediate, block[0], block[1], seed=5)
        layer.w13_weight = nn.Parameter(w13.reshape(num_experts, 2 * intermediate, hidden), requires_grad=False)
        layer.w2_weight = nn.Parameter(w2.reshape(num_experts, hidden, intermediate), requires_grad=False)
        layer.w13_weight_scale_inv = nn.Parameter(
            w13_scale.reshape(num_experts, -1, w13_scale.shape[1]), requires_grad=False
        )
        layer.w2_weight_scale_inv = nn.Parameter(
            w2_scale.reshape(num_experts, -1, w2_scale.shape[1]), requires_grad=False
        )
        return layer

    def test_eplb_rejects_unaligned_experts_before_converting_weights(self):
        scheme = self.build_scheme()
        scheme.mxfp8_method.use_expert_weight_list = True
        for hidden, error in [(48, "BF16 fallback is unsupported"), (96, "even number of MX groups")]:
            with self.subTest(hidden=hidden):
                layer = self._make_moe_layer(intermediate=64, hidden=hidden)
                with self.assertRaisesRegex(ValueError, error):
                    scheme.process_weights_after_loading(layer)
                self.assertEqual(layer.w13_weight.dtype, torch.float8_e4m3fn)
                self.assertTrue(hasattr(layer, "w13_weight_scale_inv"))
                self.assertTrue(hasattr(layer, "w2_weight_scale_inv"))

    def test_eplb_migrates_the_mxfp8_weights_and_scales_used_by_forward(self):
        for use_mega in (False, True):
            with self.subTest(use_mega=use_mega):
                self._check_eplb_expert_views(use_mega)

    def _check_eplb_expert_views(self, use_mega):
        config = create_mock_vllm_config(parallel_config=SimpleNamespace(enable_eplb=True))
        layer = self._make_moe_layer(intermediate=64, hidden=64)
        layer.local_num_experts = layer.w13_weight.shape[0]

        def quantize(resolved, scale_alg):
            rows, cols = resolved.shape
            return resolved.to(torch.float8_e4m3fn), torch.ones(rows, cols // MX_GROUP_SIZE, dtype=torch.uint8)

        with (
            patch(f"{MODULE}.get_current_vllm_config", return_value=config),
            patch(f"{MX_MODULE}.require_mx_weight_format"),
            patch(f"{MX_MODULE}.get_current_vllm_config", return_value=config),
            patch(f"{MX_MODULE}.use_cann_megamoe", return_value=use_mega),
            patch(f"{MODULE}._mx_quantize", side_effect=quantize),
        ):
            scheme = AscendFp8BlockFusedMoEMethod((4, 32), MagicMock())
            adapter = AscendFusedMoEMethod(scheme, scheme.moe_config)
            layer.quant_method = adapter
            self.assertIs(adapter.supports_eplb, True)  # Queried before loading the checkpoint.
            adapter.process_weights_after_loading(layer)

        self.assertIsNone(get_live_param(layer, "w13_weight_scale_inv"))
        self.assertIsNone(get_live_param(layer, "w2_weight_scale_inv"))
        registered = AscendRoutedExperts.get_expert_weights(layer)
        self.assertEqual(len(registered), 4)
        for group, weights in enumerate(registered):
            self.assertEqual(len(weights), layer.local_num_experts)
            byte_view = weights.view(torch.uint8)
            # Upstream allocates Gloo receive buffers from the registered byte views.
            spec = torch.empty_like(byte_view).nz_cast_spec
            if group < 2:  # Both paths pack w13 and w2 in NZ. Scales stay ND.
                self.assertIsNotNone(spec)
                self.assertEqual(spec.cast_kwargs(), {"customize_dtype": torch.float8_e4m3fn})
            else:
                self.assertIsNone(spec)
            for index, weight in enumerate(byte_view):
                weight.fill_(10 * (group + 1) + index)

        x = torch.ones(2, 64, dtype=torch.bfloat16)
        topk_ids = torch.tensor([[1], [0]])
        layer.ascend_expert_map = layer.ascend_mc2_mask = layer.ascend_pertoken_scale = None
        layer.apply_router_weight_on_input = False
        layer.global_redundant_expert_num = 0
        layer.activation = "silu"
        with patch(f"{MX_MODULE}._EXTRA_CTX") as context:
            fused = context.moe_comm_method.fused_experts
            self.assertIs(adapter.apply(layer, x, torch.ones(2, 1), topk_ids), fused.return_value)
        fused.assert_called_once()
        call = fused.call_args.kwargs
        inputs = call["fused_experts_input"]
        self.assertIs(inputs.topk_ids, topk_ids)
        weights = call["quant_method"].get_fused_mc2_weights(inputs.layer)
        for group, experts in enumerate((weights.w1, weights.w2, weights.w1_scale, weights.w2_scale)):
            for index, weight in enumerate(experts):
                self.assertTrue(torch.all(weight.view(torch.uint8) == 10 * (group + 1) + index))

    def test_resolves_every_expert_when_mx_unaligned(self):
        # The MXFP8 fallback that remains: an expert whose reduction dim is not
        # a multiple of the group size is served dense.
        scheme = self.build_scheme()
        layer = self._make_moe_layer(intermediate=32, hidden=48)
        original_w13 = layer.w13_weight.data.clone()
        original_scale = layer.w13_weight_scale_inv.data.clone()
        orig_w13_scale_inv = layer.w13_weight_scale_inv
        orig_w2_scale_inv = layer.w2_weight_scale_inv
        scheme._bf16_method = MagicMock()

        scheme.process_weights_after_loading(layer)

        self.assertFalse(scheme.use_mxfp8)
        with self.assertRaisesRegex(AssertionError, "Block-FP8 EPLB requires MXFP8"):
            scheme.get_eplb_weight_views(layer)
        self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)
        self.assertEqual(layer.w2_weight.dtype, torch.bfloat16)
        self.assertIs(layer.w13_weight_scale_inv, orig_w13_scale_inv)
        self.assertIs(layer.w2_weight_scale_inv, orig_w2_scale_inv)
        self.assertIsNone(get_live_param(layer, "w13_weight_scale_inv"))
        self.assertIsNone(get_live_param(layer, "w2_weight_scale_inv"))
        self.assertEqual(set(kernel_parameters(layer)), {"w13_weight", "w2_weight"})
        scheme._bf16_method.process_weights_after_loading.assert_called_once_with(layer)

        expected = reference_resolve(original_w13[0], original_scale[0], 4, 32, torch.bfloat16)
        self.assertTrue(torch.equal(layer.w13_weight.data[0], expected))

    def test_requantizes_every_expert(self):
        scheme = self.build_scheme()
        # Both weights need an even group count so the operator's split layout
        # is representable for each of them.
        layer = self._make_moe_layer(intermediate=64)
        num_experts = layer.w13_weight.shape[0]

        def fake_mx_quant(tensor, **kwargs):
            rows, cols = tensor.shape
            num_groups = cols // MX_GROUP_SIZE
            return (
                torch.zeros(rows, cols).to(torch.float8_e4m3fn),
                torch.zeros(rows, num_groups // 2, 2, dtype=torch.uint8),
            )

        orig_w13_scale_inv = layer.w13_weight_scale_inv
        orig_w2_scale_inv = layer.w2_weight_scale_inv
        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_dynamic_mx_quant.side_effect = fake_mx_quant
            scheme.process_weights_after_loading(layer)

        self.assertEqual(mock_npu.npu_dynamic_mx_quant.call_count, 2 * num_experts)
        self.assertEqual(layer.w13_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.w13_weight_scale.shape, (num_experts, 128, 64 // MX_GROUP_SIZE))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.uint8)
        self.assertIs(layer.w13_weight_scale_inv, orig_w13_scale_inv)
        self.assertIs(layer.w2_weight_scale_inv, orig_w2_scale_inv)
        self.assertIsNone(get_live_param(layer, "w13_weight_scale_inv"))
        self.assertIsNone(get_live_param(layer, "w2_weight_scale_inv"))
        self.assertEqual(
            set(kernel_parameters(layer)),
            {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"},
        )
        scheme.mxfp8_method.process_weights_after_loading.assert_called_once_with(layer)

    def test_apply_delegates_to_the_active_method(self):
        scheme = self.build_scheme()
        scheme.use_mxfp8 = False
        scheme._bf16_method = MagicMock()
        scheme._bf16_method.apply.return_value = "bf16"
        layer = nn.Module()

        result = scheme.apply(layer, torch.randn(2, 8), None, None, None, None)

        self.assertEqual(result, "bf16")
        scheme._bf16_method.apply.assert_called_once()

    def test_requantize_reuses_scale_parameters_on_reload(self):
        scheme = self.build_scheme()
        layer = self._make_moe_layer(intermediate=64)
        w13_inv = layer.w13_weight_scale_inv.data.clone()
        w2_inv = layer.w2_weight_scale_inv.data.clone()
        fill_value = 1

        def fake_mx_quant(tensor, **kwargs):
            rows, cols = tensor.shape
            num_groups = cols // MX_GROUP_SIZE
            return (
                torch.zeros(rows, cols, dtype=torch.float8_e4m3fn),
                torch.full((rows, num_groups // 2, 2), fill_value, dtype=torch.uint8),
            )

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_dynamic_mx_quant.side_effect = fake_mx_quant
            scheme.process_weights_after_loading(layer)
            orig_w13_scale = layer.w13_weight_scale
            orig_w2_scale = layer.w2_weight_scale
            orig_w13_ptr = orig_w13_scale.data_ptr()
            orig_w2_ptr = orig_w2_scale.data_ptr()

            fill_value = 3
            layer.w13_weight_scale_inv.data.copy_(w13_inv)
            layer.w2_weight_scale_inv.data.copy_(w2_inv)
            scheme.process_weights_after_loading(layer)

        self.assertIs(layer.w13_weight_scale, orig_w13_scale)
        self.assertIs(layer.w2_weight_scale, orig_w2_scale)
        self.assertEqual(layer.w13_weight_scale.data_ptr(), orig_w13_ptr)
        self.assertEqual(layer.w2_weight_scale.data_ptr(), orig_w2_ptr)
        self.assertTrue(torch.all(layer.w13_weight_scale.data == 3))
        self.assertTrue(torch.all(layer.w2_weight_scale.data == 3))


NATIVE_BLOCK = 128


class TestSwapBlockAxes(TestBase):
    """The G-B kernels read weight/scale orientation from the tensor strides."""

    def test_materializes_a_transposed_copy_with_canonical_strides(self):
        # A reduction dim holding exactly one 128-wide block is a typical TP
        # shard; torch skips size-1 dims when checking contiguity, so
        # .contiguous() would keep stride (N, 1, 1), read as a transposed scale.
        scale = torch.randn(2, 4, 1)
        weight = torch.randn(4, 8)

        self.assertEqual(tuple(_swap_block_axes(scale).stride()), (4, 4, 1))
        swapped = _swap_block_axes(weight)
        self.assertEqual(tuple(swapped.shape), (8, 4))
        self.assertTrue(torch.equal(swapped, weight.transpose(0, 1)))
        # A fresh copy, so the checkpoint tensor is left untouched.
        self.assertNotEqual(swapped.data_ptr(), weight.data_ptr())


class TestNativeFp8LinearMethod(TestBase):
    def setUp(self):
        patcher = patch(f"{MODULE}.maybe_trans_nz", side_effect=lambda tensor: tensor)
        patcher.start()
        self.addCleanup(patcher.stop)

    def build_scheme(self, block_size=(NATIVE_BLOCK, NATIVE_BLOCK)):
        with patch(f"{MODULE}.get_current_vllm_config", return_value=create_mock_vllm_config()):
            scheme = AscendNativeFp8BlockLinearMethod(block_size)
        return scheme

    @staticmethod
    def _make_layer(out_features=256, in_features=512):
        weight, scale_inv = make_block_weight(out_features, in_features, NATIVE_BLOCK, NATIVE_BLOCK, seed=6)
        layer = nn.Module()
        layer.prefix = "model.layers.0.mlp.down_proj"
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale_inv = nn.Parameter(scale_inv, requires_grad=False)
        return layer, weight, scale_inv

    def test_weight_switch_gathers_weight_and_scale_along_the_input_axis(self):
        # Processing leaves weight as [input, output] and weight_scale as
        # [input tiles, output tiles], so rebuilding a full projection must
        # gather both on the same axis as the shard they follow, for the
        # input-sharded and the output-sharded rebuild respectively.
        scheme = self.build_scheme()
        self.assertTrue(scheme.supports_weight_switch)
        self.assertEqual(
            [(spec.attr_name, spec.gather_dim) for spec in scheme.weight_switch_gather_specs],
            [("weight", 0), ("weight_scale", 0)],
        )
        self.assertEqual(
            [(spec.attr_name, spec.gather_dim) for spec in scheme.weight_switch_output_gather_specs],
            [("weight", 1), ("weight_scale", 1)],
        )

    @staticmethod
    def _shape_layer(tp_size, allow_mismatch, output_sizes):
        layer = SimpleNamespace(
            prefix="model.layers.0.self_attn.qkv_proj",
            tp_size=tp_size,
            output_sizes=list(output_sizes),
            allow_fp8_block_shape_mismatch=allow_mismatch,
        )
        return layer

    # One rank's view of a packed projection. ``axis`` names the dimension the
    # rejection must point at, or is ``None`` when the layout is loadable.
    ShapeCase = namedtuple(
        "ShapeCase",
        "tp_size allow_mismatch output_sizes input_size input_size_per_partition partitions axis",
    )

    _SHAPE_CASES = (
        # A replicated reduction dim owns whole tiles per rank even though 5120
        # is not 128 * 16.
        ShapeCase(16, False, (8192,), 5120, 5120, [512], None),
        ShapeCase(1, False, (8192,), 5000, 5000, [8192], "reduction dim"),
        # DeepSeek/GLM ``fused_qkv_a_proj`` packs a 576-wide replicated kv_a tail
        # behind a tile-aligned q_a_proj: upstream pads that tail's scales and G-B
        # still reads one scale per tile because only the packed tail is partial.
        ShapeCase(1, True, (1536, 576), 256, 256, [1536, 576], None),
        # Packed [256, 384] at TP=2 stores three scale rows globally while each
        # rank's 192 rows round up to two, so rank 1 would ask the loader for
        # rows 2-3 and over-read.
        ShapeCase(2, True, (256, 384), 256, 256, [128, 192], "output dim"),
        # The same partial tail stays loadable while it is replicated.
        ShapeCase(4, True, (512, 576), 256, 256, [128, 576], None),
        # A boundary that does not land on a tile boundary leaves the straddling
        # tile with one of the two sub-matrix scales, which G-B cannot tell apart.
        ShapeCase(1, True, (576, 1536), 256, 256, [576, 1536], "output dim"),
        # A TP=16 shard of an 8000-wide output owns 500 rows and ends mid-tile.
        ShapeCase(16, False, (8000,), 8192, 512, [500], "output dim"),
    )

    def test_weight_shapes_follow_the_tile_layout_of_each_rank(self):
        scheme = self.build_scheme()
        for case in self._SHAPE_CASES:
            with self.subTest(tp_size=case.tp_size, output_sizes=case.output_sizes, axis=case.axis):
                call = dict(
                    layer=self._shape_layer(case.tp_size, case.allow_mismatch, case.output_sizes),
                    input_size=case.input_size,
                    output_size=sum(case.output_sizes),
                    input_size_per_partition=case.input_size_per_partition,
                    output_partition_sizes=case.partitions,
                )
                if case.axis is None:
                    scheme.validate_weight_shapes(**call)
                else:
                    with self.assertRaisesRegex(ValueError, case.axis):
                        scheme.validate_weight_shapes(**call)

    def test_process_weights_transposes_weight_and_scale_for_gb(self):
        scheme = self.build_scheme()
        # A reduction dim holding a single block is what a TP shard looks like,
        # and the one layout a bare .t().contiguous() leaves with the strides it
        # arrived with, so the swap has to materialize a canonical copy.
        layer, _, _ = self._make_layer(in_features=NATIVE_BLOCK)
        orig_scale_inv = layer.weight_scale_inv
        orig_scale_ptr = orig_scale_inv.data_ptr()

        scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(layer.weight.shape), (NATIVE_BLOCK, 256))
        self.assertEqual(tuple(layer.weight.stride()), (256, 1))
        self.assertEqual(tuple(layer.weight_scale.shape), (1, 2))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertEqual(tuple(layer.weight_scale.stride()), (2, 1))
        self.assertIs(layer.weight_scale_inv, orig_scale_inv)
        self.assertIs(layer.weight_scale, orig_scale_inv)
        self.assertEqual(layer.weight_scale.data_ptr(), orig_scale_ptr)
        self.assertEqual(layer.weight_scale.runtime_name, "weight_scale")
        self.assertEqual(set(kernel_parameters(layer)), {"weight", "weight_scale"})

    def test_prepare_input_quantizes_2d_token_matrices_only(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_layer()
        scheme.process_weights_after_loading(layer)
        x = torch.randn(4, 512, dtype=torch.bfloat16)
        quantized = torch.zeros(4, 512).to(torch.float8_e4m3fn)
        block_scale = torch.ones(4, 4)

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_dynamic_block_quant.return_value = (quantized, block_scale)
            prepared = scheme.prepare_input_for_overlap(layer, x)
            # Anything but a 2D token matrix keeps applying its own layout in
            # apply() instead of being quantized ahead of the barrier.
            self.assertIsNone(scheme.prepare_input_for_overlap(layer, torch.randn(2, 3, 512)))

        mock_npu.npu_dynamic_block_quant.assert_called_once_with(x, dst_type=torch.float8_e4m3fn)
        self.assertIs(prepared.quantized, quantized)
        self.assertIs(prepared.scale, block_scale)
        self.assertEqual(prepared.output_dtype, torch.bfloat16)

    def test_apply_runs_the_gb_matmul_on_prepared_input(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_layer()
        scheme.process_weights_after_loading(layer)
        quantized = torch.zeros(4, 512).to(torch.float8_e4m3fn)
        block_scale = torch.ones(4, 4)
        prepared = PreparedLinearInput(quantized, block_scale, torch.bfloat16)

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_quant_matmul.return_value = torch.zeros(4, 256, dtype=torch.bfloat16)
            output = scheme.apply(layer, prepared)

        call = mock_npu.npu_quant_matmul.call_args
        self.assertIs(call.args[0], quantized)
        self.assertIs(call.args[1], layer.weight)
        self.assertIs(call.args[2], layer.weight_scale)
        self.assertIs(call.kwargs["pertoken_scale"], block_scale)
        self.assertEqual(call.kwargs["group_sizes"], [1, NATIVE_BLOCK, NATIVE_BLOCK])
        self.assertEqual(call.kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(tuple(output.shape), (4, 256))

    def test_apply_quantizes_raw_input_and_restores_the_leading_dims(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_layer()
        scheme.process_weights_after_loading(layer)
        x = torch.randn(2, 3, 512, dtype=torch.bfloat16)

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_dynamic_block_quant.return_value = (
                torch.zeros(6, 512).to(torch.float8_e4m3fn),
                torch.ones(6, 4),
            )
            mock_npu.npu_quant_matmul.return_value = torch.zeros(6, 256, dtype=torch.bfloat16)
            output = scheme.apply(layer, x)

        quantized_input = mock_npu.npu_dynamic_block_quant.call_args.args[0]
        self.assertEqual(tuple(quantized_input.shape), (6, 512))
        self.assertEqual(tuple(output.shape), (2, 3, 256))

    def test_bias_is_applied_outside_the_kernel(self):
        # The G-B kernel has no bias epilogue, so apply() must add it itself.
        scheme = self.build_scheme()
        layer, _, _ = self._make_layer()
        scheme.process_weights_after_loading(layer)
        prepared = PreparedLinearInput(torch.zeros(4, 512).to(torch.float8_e4m3fn), torch.ones(4, 4), torch.bfloat16)
        bias = torch.ones(256, dtype=torch.bfloat16)

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_quant_matmul.side_effect = lambda *args, **kwargs: torch.zeros(4, 256, dtype=torch.bfloat16)
            output = scheme.apply(layer, prepared, bias)

        self.assertNotIn("bias", mock_npu.npu_quant_matmul.call_args.kwargs)
        self.assertTrue(torch.equal(output, bias.expand(4, 256)))

    def test_kv_b_proj_still_resolves_for_the_attention_backend(self):
        scheme = self.build_scheme()
        layer, weight, scale_inv = self._make_layer()
        layer.prefix = "model.layers.0.self_attn.kv_b_proj"

        scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertFalse(hasattr(layer, "weight_scale"))
        reference = reference_resolve(weight, scale_inv, NATIVE_BLOCK, NATIVE_BLOCK, torch.bfloat16)
        self.assertTrue(torch.equal(layer.weight.data, reference))

    def test_preserves_absorbed_weight_parameter_and_reuses_scale_on_reload(self):
        scheme = self.build_scheme()
        loader = object()

        absorbed_layer, _, _ = self._make_layer()
        absorbed_layer.prefix = "model.layers.0.self_attn.kv_b_proj"
        absorbed_layer.weight.weight_loader = loader
        absorbed_layer.weight_scale_inv.weight_loader = loader
        orig_weight = absorbed_layer.weight
        orig_absorbed_scale_inv = absorbed_layer.weight_scale_inv
        scheme.process_weights_after_loading(absorbed_layer)
        self.assertIs(absorbed_layer.weight, orig_weight)
        self.assertIs(absorbed_layer.weight.weight_loader, loader)
        self.assertFalse(absorbed_layer.weight.requires_grad)
        self.assertIs(absorbed_layer.weight_scale_inv, orig_absorbed_scale_inv)
        self.assertIs(absorbed_layer.weight_scale_inv.weight_loader, loader)
        self.assertIsNone(get_live_param(absorbed_layer, "weight_scale_inv"))
        self.assertFalse(hasattr(absorbed_layer, "weight_scale"))

        gb_layer, _, scale_inv = self._make_layer(in_features=NATIVE_BLOCK)
        orig_w, w_shape = gb_layer.weight, tuple(gb_layer.weight.shape)
        orig_s = gb_layer.weight_scale_inv
        orig_w.weight_loader = orig_s.weight_loader = loader
        orig_w_ptr, orig_s_ptr = orig_w.data_ptr(), orig_s.data_ptr()
        scheme.process_weights_after_loading(gb_layer)
        self.assertEqual(
            (gb_layer.weight is orig_w, gb_layer.weight.data_ptr()),
            (True, orig_w_ptr),
        )
        self.assertEqual(
            (gb_layer.weight_scale is orig_s, gb_layer.weight_scale.data_ptr()),
            (True, orig_s_ptr),
        )
        captured_w = gb_layer.weight.data

        updated_w = (
            torch.arange(orig_w.numel(), dtype=torch.float32).fmod(7.0).add(1.0).reshape(w_shape).to(orig_w.dtype)
        )
        updated_inv = scale_inv + 1.0
        gb_layer.weight.data = gb_layer.weight.data.view(w_shape).copy_(updated_w)
        gb_layer.weight_scale_inv.data = gb_layer.weight_scale_inv.data.view(updated_inv.shape).copy_(updated_inv)
        scheme.process_weights_after_loading(gb_layer)
        expected_w, expected_s = _swap_block_axes(updated_w), _swap_block_axes(updated_inv)
        self.assertIs(gb_layer.weight, orig_w)
        self.assertIs(gb_layer.weight.weight_loader, loader)
        self.assertEqual((gb_layer.weight.data_ptr(), tuple(gb_layer.weight.shape)), (orig_w_ptr, expected_w.shape))
        self.assertTrue(torch.equal(gb_layer.weight.data, expected_w) and torch.equal(captured_w, expected_w))
        self.assertIs(gb_layer.weight_scale, orig_s)
        self.assertIs(gb_layer.weight_scale_inv, orig_s)
        self.assertIs(gb_layer.weight_scale.weight_loader, loader)
        self.assertEqual(
            (gb_layer.weight_scale.data_ptr(), tuple(gb_layer.weight_scale.shape)),
            (orig_s_ptr, expected_s.shape),
        )
        self.assertTrue(torch.equal(gb_layer.weight_scale.data, expected_s))


class TestNativeFp8MoEMethod(TestBase):
    def build_scheme(self, block_size=(NATIVE_BLOCK, NATIVE_BLOCK)):
        with patch(f"{MODULE}.get_current_vllm_config", return_value=create_mock_vllm_config()):
            scheme = AscendNativeFp8BlockFusedMoEMethod(block_size, MagicMock())
        return scheme

    @staticmethod
    def _make_moe_layer(num_experts=2, intermediate=NATIVE_BLOCK, hidden=NATIVE_BLOCK):
        layer = nn.Module()
        layer.prefix = "model.layers.0.mlp.experts"
        w13 = torch.randn(num_experts, 2 * intermediate, hidden).to(torch.float8_e4m3fn)
        w2 = torch.randn(num_experts, hidden, intermediate).to(torch.float8_e4m3fn)
        layer.w13_weight = nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = nn.Parameter(w2, requires_grad=False)
        layer.w13_weight_scale_inv = nn.Parameter(
            torch.rand(num_experts, 2 * intermediate // NATIVE_BLOCK, hidden // NATIVE_BLOCK) + 0.5,
            requires_grad=False,
        )
        layer.w2_weight_scale_inv = nn.Parameter(
            torch.rand(num_experts, hidden // NATIVE_BLOCK, intermediate // NATIVE_BLOCK) + 0.5,
            requires_grad=False,
        )
        return layer, w13, w2

    def test_process_weights_transposes_experts_for_gb(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_moe_layer(intermediate=256, hidden=256)
        orig_w13_scale_inv = layer.w13_weight_scale_inv
        orig_w2_scale_inv = layer.w2_weight_scale_inv

        scheme.process_weights_after_loading(layer)

        # Transposing the expert dim away would still leave square w2 intact,
        # so the w13 shape is what pins the axis order.
        self.assertEqual(layer.w13_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 256, 512))
        self.assertEqual(tuple(layer.w2_weight.shape), (2, 256, 256))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 2, 4))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 2, 2))
        self.assertIs(layer.w13_weight_scale_inv, orig_w13_scale_inv)
        self.assertIs(layer.w13_weight_scale, orig_w13_scale_inv)
        self.assertIs(layer.w2_weight_scale_inv, orig_w2_scale_inv)
        self.assertIs(layer.w2_weight_scale, orig_w2_scale_inv)
        self.assertEqual(layer.w13_weight_scale.runtime_name, "w13_weight_scale")
        self.assertEqual(layer.w2_weight_scale.runtime_name, "w2_weight_scale")
        self.assertEqual(
            set(kernel_parameters(layer)),
            {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"},
        )

    @staticmethod
    def _mlp_input(layer, dynamic_scale=None):
        return MoEMlpComputeInput(
            hidden_states=torch.randn(8, 256, dtype=torch.bfloat16),
            group_list=torch.tensor([4, 4], dtype=torch.int64),
            group_list_type=1,
            dynamic_scale=dynamic_scale,
            topk_scales=None,
            weights=MagicMock(),
            quant=MagicMock(),
            fusion=False,
            layer=layer,
        )

    def test_apply_gmm1_feeds_block_scales_to_the_grouped_matmul(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_moe_layer()
        scheme.process_weights_after_loading(layer)
        # MC2 reports a scale for a dispatch that block-wise FP8 leaves
        # unquantized, so gmm1 must quantize and pass its own block scale.
        mlp_input = self._mlp_input(layer, dynamic_scale=torch.ones(8, 2))
        hidden_states = mlp_input.hidden_states
        quantized = torch.zeros(8, 256).to(torch.float8_e4m3fn)
        block_scale = torch.ones(8, 2)

        with (
            patch(f"{MODULE}.torch_npu") as mock_npu,
            patch(f"{MODULE}.dispose_tensor") as mock_dispose,
        ):
            mock_npu.npu_dynamic_block_quant.return_value = (quantized, block_scale)
            mock_npu.npu_grouped_matmul.return_value = [torch.zeros(8, 512)]
            scheme.apply_gmm1(mlp_input)
            # The MC2 activation-quantization hook returns the same pair.
            self.assertEqual(scheme.apply_act_quant(mlp_input, hidden_states), (quantized, block_scale))

        call = mock_npu.npu_grouped_matmul.call_args
        self.assertIs(call.kwargs["x"][0], quantized)
        self.assertEqual(call.kwargs["weight"], [layer.w13_weight])
        self.assertEqual(call.kwargs["scale"], [layer.w13_weight_scale])
        self.assertIs(call.kwargs["per_token_scale"][0], block_scale)
        self.assertEqual(call.kwargs["split_item"], 2)
        self.assertEqual(call.kwargs["group_type"], 0)
        self.assertEqual(call.kwargs["group_list_type"], 1)
        mock_dispose.assert_called_once_with(hidden_states)

    def test_apply_gmm2_feeds_block_scales_to_the_grouped_matmul(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_moe_layer()
        scheme.process_weights_after_loading(layer)
        mlp_input = self._mlp_input(layer)

        with patch(f"{MODULE}.torch_npu") as mock_npu:
            mock_npu.npu_grouped_matmul.return_value = [torch.zeros(8, 256)]
            scheme.apply_gmm2(mlp_input, torch.zeros(8, 256).to(torch.float8_e4m3fn), torch.ones(8, 2))

        call = mock_npu.npu_grouped_matmul.call_args
        self.assertEqual(call.kwargs["weight"], [layer.w2_weight])
        self.assertEqual(call.kwargs["scale"], [layer.w2_weight_scale])
        self.assertEqual(call.kwargs["split_item"], 2)
        self.assertEqual(call.kwargs["group_type"], 0)

    def test_apply_dispatches_the_native_quant_type(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_moe_layer()
        scheme.process_weights_after_loading(layer)
        self.assertEqual(scheme.act_quant_type, torch.float8_e4m3fn)
        for name, value in (
            ("ascend_expert_map", None),
            ("global_redundant_expert_num", 0),
            ("ascend_mc2_mask", None),
            ("apply_router_weight_on_input", False),
            ("ascend_pertoken_scale", None),
            ("activation", "silu"),
        ):
            setattr(layer, name, value)

        with patch(f"{MODULE}._EXTRA_CTX") as mock_ctx:
            mock_ctx.moe_comm_method.fused_experts.return_value = "native-moe"
            output = scheme.apply(
                layer,
                torch.randn(4, 256),
                torch.rand(4, 2),
                torch.zeros(4, 2, dtype=torch.int64),
                None,
                None,
            )

        self.assertEqual(output, "native-moe")
        call = mock_ctx.moe_comm_method.fused_experts.call_args
        fused_experts_input = call.kwargs["fused_experts_input"]
        self.assertEqual(fused_experts_input.quant.quant_type, QuantType.W8A8FP8_BLOCK)
        self.assertIs(call.kwargs["quant_method"], scheme)

    def test_apply_rejects_a_partially_routed_input(self):
        scheme = self.build_scheme()
        with self.assertRaisesRegex(RuntimeError, "topk"):
            scheme.apply(nn.Module(), torch.randn(4, 256), None, None, None, None)

    def test_process_weights_reuses_scale_parameters_on_reload(self):
        scheme = self.build_scheme()
        layer, _, _ = self._make_moe_layer(intermediate=256, hidden=256)
        loader = object()
        saved = {}
        for name in ("w13_weight", "w2_weight"):
            w, s = getattr(layer, name), getattr(layer, f"{name}_scale_inv")
            w.weight_loader = s.weight_loader = loader
            saved[name] = (w, w.data_ptr(), tuple(w.shape), s, s.data_ptr(), s.data.clone())

        scheme.process_weights_after_loading(layer)
        captured, updated = {}, {}
        for idx, (name, (orig_w, orig_w_ptr, w_shape, orig_s, orig_s_ptr, s_data)) in enumerate(saved.items(), 1):
            w, s, s_inv = getattr(layer, name), getattr(layer, f"{name}_scale"), getattr(layer, f"{name}_scale_inv")
            self.assertEqual(
                (w is orig_w, w.data_ptr(), s is orig_s, s_inv is orig_s, s.data_ptr()),
                (True, orig_w_ptr, True, True, orig_s_ptr),
            )
            captured[name] = w.data
            new_w = torch.arange(w.numel(), dtype=torch.float32).fmod(7.0).add(idx).reshape(w_shape).to(w.dtype)
            new_s = s_data + float(idx)
            w.data = w.data.view(w_shape).copy_(new_w)
            s_inv.data = s_inv.data.view(new_s.shape).copy_(new_s)
            updated[name] = (new_w, new_s)

        scheme.process_weights_after_loading(layer)
        for name, (orig_w, orig_w_ptr, _, orig_s, orig_s_ptr, _) in saved.items():
            expected_w, expected_s = _swap_block_axes(updated[name][0]), _swap_block_axes(updated[name][1])
            w, s, s_inv = getattr(layer, name), getattr(layer, f"{name}_scale"), getattr(layer, f"{name}_scale_inv")
            self.assertIs(w, orig_w)
            self.assertIs(w.weight_loader, loader)
            self.assertEqual((w.data_ptr(), tuple(w.shape)), (orig_w_ptr, expected_w.shape))
            self.assertTrue(torch.equal(w.data, expected_w) and torch.equal(captured[name], expected_w))
            self.assertIs(s, orig_s)
            self.assertIs(s_inv, orig_s)
            self.assertIs(s.weight_loader, loader)
            self.assertEqual((s.data_ptr(), tuple(s.shape)), (orig_s_ptr, expected_s.shape))
            self.assertTrue(torch.equal(s.data, expected_s))


class TestFp8WeightShapeValidation(TestBase):
    def setUp(self):
        self.linear = AscendFp8BlockLinearMethod.__new__(AscendFp8BlockLinearMethod)
        self.linear.block_n = self.linear.block_k = 128
        self.moe = AscendFp8BlockFusedMoEMethod.__new__(AscendFp8BlockFusedMoEMethod)
        self.moe.block_n = 64
        self.moe.block_k = 128

    def test_rejects_misaligned_row_and_column_shards(self):
        layer = nn.Module()
        layer.tp_size = 4
        with patch(f"{MODULE}.get_tensor_model_parallel_world_size") as global_tp:
            with self.assertRaisesRegex(ValueError, "input_size_per_partition"):
                self.linear.validate_weight_shapes(layer, 768, 128, 192, [128])
            with self.assertRaisesRegex(ValueError, "output_partition_size"):
                self.linear.validate_weight_shapes(layer, 256, 768, 256, [192])
            self.linear.validate_weight_shapes(layer, 256, 1536, 256, [384])
            global_tp.assert_not_called()

    def test_packed_mismatch_respects_loader_allowance(self):
        layer = nn.Module()
        layer.tp_size = 8
        layer.output_sizes = [1536, 512]
        with self.assertRaisesRegex(ValueError, "output_partition_size"):
            self.linear.validate_weight_shapes(layer, 256, 2048, 256, [192, 64])
        layer.allow_fp8_block_shape_mismatch = True
        self.linear.validate_weight_shapes(layer, 256, 2048, 256, [192, 64])

    def test_replicated_final_projection_can_end_in_a_partial_tile(self):
        layer = nn.Module()
        layer.tp_size = 4
        layer.output_sizes = [512, 512, 256]
        layer.num_kv_head_replicas = 4
        self.linear.validate_weight_shapes(layer, 256, 1280, 256, [128, 128, 64])
        layer.num_kv_head_replicas = 1
        with self.assertRaisesRegex(ValueError, "output_partition_size"):
            self.linear.validate_weight_shapes(layer, 256, 1280, 256, [128, 128, 64])

    def test_moe_checks_block_k_only_when_tensor_sharded(self):
        layer = nn.Module()
        layer.tp_size = 4
        with self.assertRaisesRegex(ValueError, "block_n"):
            self.moe.validate_weight_shapes(layer, 160)
        with self.assertRaisesRegex(ValueError, "block_k"):
            self.moe.validate_weight_shapes(layer, 192)
        layer.tp_size = 1
        self.moe.validate_weight_shapes(layer, 192)

    def test_global_tp_fallback_and_replicated_merged_pair(self):
        layer = nn.Module()
        layer.output_sizes = [1536, 512]
        with patch(f"{MODULE}.get_tensor_model_parallel_world_size", return_value=8) as global_tp:
            self.linear.validate_weight_shapes(layer, 256, 2048, 256, [1536, 512])
            global_tp.assert_called_once_with()

    def test_sharded_final_projection_uses_its_own_global_size(self):
        layer = nn.Module()
        layer.tp_size = 4
        layer.output_sizes = [512, 768]
        with self.assertRaisesRegex(ValueError, "output_partition_size"):
            self.linear.validate_weight_shapes(layer, 256, 1280, 256, [128, 192])


class TestFp8BlockMoETPShardScales(TestBase):
    def _make_method(self, block=(128, 128)):
        method = AscendFp8BlockFusedMoEMethod.__new__(AscendFp8BlockFusedMoEMethod)
        method.block_n, method.block_k = block
        return method

    @staticmethod
    def _make_config(**overrides):
        config = SimpleNamespace(
            tp_size=2,
            intermediate_size=640,
            intermediate_size_per_partition=320,
            hidden_dim=2560,
            ep_size=1,
            is_lora_enabled=False,
            has_bias=False,
            tp_shard_with_padding=False,
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    def test_refines_unaligned_tp_shard_block_grid_without_padding(self):
        config = self._make_config()
        method = self._make_method()
        method._prepare_tp_shard_scales(config)
        self.assertEqual(method.weight_scale_refine, (2, 2))
        self.assertEqual((method.block_n, method.block_k), (64, 64))
        self.assertFalse(config.tp_shard_with_padding)
        self.assertEqual(config.intermediate_size_per_partition, 320)

        scales = method.get_dynamic_quant_param(4, 320, 2560, torch.bfloat16)
        self.assertEqual(scales["w13_weight_scale_inv"].shape, (4, 10, 40))
        self.assertEqual(scales["w2_weight_scale_inv"].shape, (4, 40, 5))

    def test_keeps_aligned_or_single_rank_block_grid(self):
        for overrides in (
            {"tp_size": 1, "intermediate_size_per_partition": 256, "intermediate_size": 512},
            {"intermediate_size": 768, "intermediate_size_per_partition": 384},
        ):
            config = self._make_config(**overrides)
            method = self._make_method()
            method._prepare_tp_shard_scales(config)
            self.assertIsNone(method.weight_scale_refine)
            self.assertEqual((method.block_n, method.block_k), (128, 128))
            self.assertFalse(config.tp_shard_with_padding)

    def test_falls_back_to_padding_when_refinement_is_impossible(self):
        config = self._make_config(intermediate_size_per_partition=300)
        method = self._make_method()
        method._prepare_tp_shard_scales(config)
        self.assertIsNone(method.weight_scale_refine)
        self.assertTrue(config.tp_shard_with_padding)
        self.assertEqual(config.intermediate_size_per_partition, 384)

    def test_rejects_shard_wider_than_global_intermediate(self):
        config = self._make_config(intermediate_size_per_partition=600, intermediate_size=512)
        with self.assertRaisesRegex(ValueError, "exceeds the global intermediate"):
            self._make_method()._prepare_tp_shard_scales(config)

    def test_constructor_applies_refined_grid_and_block_scale_tag(self):
        config = self._make_config()
        with (
            patch(f"{MODULE}.get_current_vllm_config", return_value=create_mock_vllm_config()),
            patch(f"{MODULE}.AscendW8A8MXFP8DynamicFusedMoEMethod") as mock_mxfp8,
        ):
            mock_mxfp8.return_value.dynamic_mx_quant_scale_alg = 0
            mock_mxfp8.return_value.group_size = MX_GROUP_SIZE
            scheme = AscendFp8BlockFusedMoEMethod((128, 128), config)
        self.assertEqual(scheme.weight_scale_refine, (2, 2))
        self.assertEqual((scheme.block_n, scheme.block_k, scheme.group_size), (64, 64, 64))
        self.assertEqual(scheme.moe_scale_quant_method, "block")


if __name__ == "__main__":
    unittest.main()
