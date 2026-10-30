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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.model_executor.layers.linear import LinearBase, RowParallelLinear
from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_processing
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.methods.online.int8 import (
    AscendInt8PerChannelOnlineLinearMethod,
    AscendInt8PerChannelOnlineMoEMethod,
    _check_shards,
    _linear_reduce_group,
    _moe_reduce_group,
    quantize_last_dim_to_int8,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    AscendW8A8DynamicLinearMethod,
)

MODULE = "vllm_ascend.quantization.methods.online.int8"
PROCESSED_FLAG = "_already_called_process_weights_after_loading"


class TestQuantizeLastDimToInt8(TestBase):
    def test_reconstruction_is_within_int8_resolution(self):
        torch.manual_seed(0)
        weight = torch.randn(16, 64, dtype=torch.bfloat16)

        qweight, scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.float32)

        self.assertEqual(qweight.dtype, torch.int8)
        self.assertEqual(qweight.shape, weight.shape)
        self.assertEqual(scale.shape, (16, 1))

        dequant = qweight.float() * scale
        # Symmetric per-output-channel int8: the error is bounded by half a
        # quantization step, i.e. amax / 254 per row.
        row_amax = weight.float().abs().amax(dim=1, keepdim=True)
        max_error = (dequant - weight.float()).abs().amax(dim=1, keepdim=True)
        self.assertTrue(torch.all(max_error <= row_amax / 254 + 1e-6))

    def test_scale_is_amax_over_127(self):
        weight = torch.tensor([[1.0, -0.5, 0.25], [2.0, 0.0, -2.0]], dtype=torch.float32)

        qweight, scale = quantize_last_dim_to_int8(weight)

        self.assertTrue(torch.allclose(scale.flatten(), torch.tensor([1.0 / 127, 2.0 / 127])))
        self.assertTrue(torch.allclose(qweight[0].float(), torch.tensor([127.0, -64.0, 32.0]), atol=1))
        self.assertTrue(torch.allclose(qweight[1].float(), torch.tensor([127.0, 0.0, -127.0]), atol=1))

    def test_zero_row_stays_zero(self):
        weight = torch.zeros(2, 8, dtype=torch.bfloat16)
        weight[1] = 1.0

        qweight, scale = quantize_last_dim_to_int8(weight)

        self.assertTrue(torch.all(qweight[0] == 0))
        self.assertEqual(scale[0].item(), 0.0)
        self.assertGreater(scale[1].item(), 0.0)

    def test_tiny_nonzero_bf16_row_keeps_its_scale(self):
        # bf16 has enough exponent range for the same row, so it is not flushed.
        weight = torch.tensor([[2.0**-20, -(2.0**-21)]], dtype=torch.bfloat16)

        qweight, scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.bfloat16)

        self.assertGreater(scale[0].item(), 0.0)
        self.assertTrue(torch.any(qweight[0] != 0))

    def test_subnormal_bf16_scales_encode_against_stored_values(self):
        unit = 2.0**-133
        weight = torch.tensor([[127 * unit, -64 * unit], [254 * unit, 64 * unit], [unit, 0]], dtype=torch.bfloat16)
        q, scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.bfloat16)
        self.assertEqual(scale.flatten().tolist(), [unit, 2 * unit, 0])
        self.assertEqual(q.tolist(), [[127, -64], [127, 32], [0, 0]])

    def test_scale_dtype_follows_request(self):
        weight = torch.randn(4, 8, dtype=torch.bfloat16)

        _, bf16_scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.bfloat16)
        _, fp32_scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.float32)

        self.assertEqual(bf16_scale.dtype, torch.bfloat16)
        self.assertEqual(fp32_scale.dtype, torch.float32)

    def test_expert_stack_keeps_leading_dims(self):
        weight = torch.randn(3, 5, 8, dtype=torch.bfloat16)

        qweight, scale = quantize_last_dim_to_int8(weight)

        self.assertEqual(qweight.shape, (3, 5, 8))
        self.assertEqual(scale.shape, (3, 5, 1))

    def test_rejects_already_quantized_weight(self):
        with self.assertRaises(NotImplementedError):
            quantize_last_dim_to_int8(torch.zeros(4, 8, dtype=torch.int8))

    def test_all_reduces_amax_over_the_given_group(self):
        weight = torch.ones(4, 8, dtype=torch.float32)
        group = MagicMock()
        group.world_size = 2

        with patch("torch.distributed.all_reduce") as all_reduce:
            _, scale = quantize_last_dim_to_int8(weight, reduce_group=group)

        all_reduce.assert_called_once()
        self.assertEqual(all_reduce.call_args.kwargs["op"], torch.distributed.ReduceOp.MAX)
        self.assertAlmostEqual(scale[0].item(), 1.0 / 127, places=7)

    def test_chunked_quantization_matches_a_single_chunk(self):
        """The chunk loop must only bound memory, never change the result."""
        torch.manual_seed(0)
        weight = torch.randn(2, 6, 12, dtype=torch.bfloat16)

        qweight, scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.bfloat16)
        with patch(f"{MODULE}._QUANT_CHUNK_ELEMS", 8):
            chunked_qweight, chunked_scale = quantize_last_dim_to_int8(weight, scale_dtype=torch.bfloat16)

        self.assertTrue(torch.equal(qweight, chunked_qweight))
        self.assertTrue(torch.equal(scale, chunked_scale))

    def test_does_not_modify_the_input_weight(self):
        # `.float()` is a no-op view for an f32 input, so an in-place divide
        # would rewrite the caller's weight.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                weight = torch.randn(8, 16, dtype=dtype)
                original = weight.clone()

                quantize_last_dim_to_int8(weight, scale_dtype=dtype)

                self.assertTrue(torch.equal(weight, original))


class TestInt8PerChannelOnlineLinearMethod(TestBase):
    def _layer(self, weight=None):
        layer = SimpleNamespace(prefix="model.layers.0.mlp.down_proj", params_dtype=torch.bfloat16)
        layer.weight = torch.nn.Parameter(
            torch.randn(32, 64, dtype=torch.bfloat16) if weight is None else weight,
            requires_grad=False,
        )
        return layer

    def _method(self):
        # OnlineLinearBase.__init__ records the model dtype.
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
        with patch(
            "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
            return_value=vllm_config,
        ):
            return AscendInt8PerChannelOnlineLinearMethod()

    def test_reuses_the_offline_w8a8_dynamic_scheme(self):
        self.assertIs(AscendInt8PerChannelOnlineLinearMethod.scheme_cls, AscendW8A8DynamicLinearMethod)

    def test_process_weights_installs_scale_and_delegates_the_layout(self):
        method = self._method()
        layer = self._layer()

        scale_buffer = torch.empty(32, 1, dtype=torch.bfloat16)
        offset_buffer = torch.empty(32, 1, dtype=torch.bfloat16)
        with (
            patch(
                f"{MODULE}.AscendW8A8DynamicLinearMethod.get_perchannel_param",
                return_value={"weight_scale": scale_buffer, "weight_offset": offset_buffer},
            ),
            patch(f"{MODULE}.AscendW8A8DynamicLinearMethod.process_weights_after_loading") as layout,
            patch(f"{MODULE}._linear_reduce_group", return_value=None),
        ):
            method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(tuple(layer.weight.shape), (32, 64))
        self.assertEqual(tuple(layer.weight_scale.shape), (32, 1))
        self.assertTrue(torch.all(layer.weight_offset == 0))
        layout.assert_called_once_with(layer)
        self.assertTrue(getattr(layer, PROCESSED_FLAG))

    def test_fp16_linear_weights_are_rejected(self):
        method = self._method()
        layer = self._layer(torch.ones(32, 64, dtype=torch.float16))
        with self.assertRaisesRegex(ValueError, "BF16"):
            method.create_weights(layer, 64, [32], 64, 32, torch.float16)
        with self.assertRaisesRegex(ValueError, "BF16"):
            method.process_weights_after_loading(layer)

    def test_process_weights_is_idempotent(self):
        layer = self._layer()
        setattr(layer, PROCESSED_FLAG, True)

        with patch(f"{MODULE}.quantize_last_dim_to_int8") as quantize:
            self._method().process_weights_after_loading(layer)

        quantize.assert_not_called()

    def test_process_weights_rejects_non_2d_weight(self):
        layer = self._layer(weight=torch.randn(2, 8, 16, dtype=torch.bfloat16))

        with self.assertRaises(ValueError):
            self._method().process_weights_after_loading(layer)


class TestInt8PerChannelOnlineMoEMethod(TestBase):
    def _experts(self, hidden=8, intermediate=8, dtype=torch.bfloat16, *, loader=None):
        # Run the real routed weight loader. Global expert 1 belongs to a peer.
        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.layer_name = "model.layers.0.mlp.experts"
        layer.quant_config = layer.shared_expert_online_loader = None
        layer.expert_map_manager = SimpleNamespace(
            num_fused_shared_experts=0, map_global_to_local=(0, -1, 1).__getitem__
        )
        layer.moe_config = SimpleNamespace(
            num_experts=3,
            tp_size=1,
            tp_rank=0,
            moe_parallel_config=SimpleNamespace(tp_size=1),
            tp_shard_with_padding=False,
            is_act_and_mul=True,
            has_bias=False,
            w13_num_shards=2,
            hidden_dim=8,
            intermediate_size_per_partition=8,
            hidden_dim_unpadded=hidden,
            intermediate_size_per_partition_unpadded=intermediate,
        )
        # The scheme constructor probes MC2. Leave scale allocation and encoding real.
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "__init__", return_value=None):
            layer.quant_method = AscendInt8PerChannelOnlineMoEMethod(layer.moe_config)
        layer.quant_method.create_weights(
            layer, 2, 8, 8, dtype, weight_loader=layer.weight_loader if loader is None else loader
        )
        return layer

    @staticmethod
    def _load(layer, shard, expert, weight):
        name = "w2_weight" if shard == "w2" else "w13_weight"
        param = getattr(layer, name)
        param.weight_loader(param, weight, name, shard, expert)

    def test_reuses_the_offline_w8a8_dynamic_scheme(self):
        self.assertIs(AscendInt8PerChannelOnlineMoEMethod.scheme_cls, AscendW8A8DynamicFusedMoEMethod)

    def test_biased_moe_is_rejected_before_loading(self):
        with self.assertRaises(NotImplementedError) as raised:
            AscendInt8PerChannelOnlineMoEMethod(moe=SimpleNamespace(has_bias=True))

        self.assertIn("bias", str(raised.exception))

    def test_padded_experts_skip_nonlocal_shards_and_preserve_zero_weights(self):
        layer = self._experts(hidden=6, intermediate=4)
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "process_weights_after_loading") as layout:
            for expert in (1, 2, 0):
                weight = torch.full((4, 6), expert, dtype=torch.bfloat16)
                for shard in ("w1", "w3", "w2"):
                    self._load(layer, shard, expert, weight.t() if shard == "w2" else weight)
            self.assertTrue(layer.w2_weight.is_meta)
            finalize_layerwise_processing(layer, SimpleNamespace())
        self.assertEqual(layer.w13_weight.dtype, torch.int8)
        self.assertTrue(torch.all(layer.w13_weight[0] == 0))
        self.assertTrue(torch.all(layer.w13_weight[1, :4, :6] == 127))
        self.assertTrue(torch.all(layer.w13_weight[1, 4:8] == 0))
        self.assertTrue(torch.all(layer.w13_weight[1, 12:] == 0))
        self.assertTrue(torch.all(layer.w2_weight[1, :6, :4] == 127))
        self.assertTrue(torch.all(layer.w2_weight[1, :, 4:] == 0))
        self.assertTrue(torch.all(layer.w2_weight_offset == 0))
        layout.assert_called_once_with(layer)

    def test_incomplete_experts_fail_before_encoding(self):
        full = [(s, i) for i in (0, 2) for s in ("w1", "w3", "w2")]
        for pieces, error in (
            ([], "missing w1"),
            (full[:-1], "missing w2"),
            (full[:-1] + full[:1], "duplicate"),
        ):
            layer = self._experts()
            with self.subTest(error=error), patch(f"{MODULE}.quantize_last_dim_to_int8") as encode:
                with self.assertRaisesRegex(ValueError, error):
                    for shard, expert in pieces:
                        self._load(layer, shard, expert, torch.ones(8, 8, dtype=torch.bfloat16))
                    finalize_layerwise_processing(layer, SimpleNamespace())
                encode.assert_not_called()

    def test_short_projection_fails_before_encoding(self):
        # Padding-aware copies accept short sources. Check the logical dimensions too.
        for shard, shape in (("w1", (8, 7)), ("w3", (7, 8)), ("w2", (7, 8)), ("w2", (2, 8, 7))):
            with self.subTest(shard=shard, shape=shape), patch(f"{MODULE}.quantize_last_dim_to_int8") as encode:
                layer = self._experts()
                with self.assertRaisesRegex(ValueError, f"incomplete {shard} projection"):
                    grouped = len(shape) == 3
                    for expert in (0,) if grouped else (0, 2):
                        for key in ("w1", "w3", "w2"):
                            size = (2, 8, 8) if grouped else (8, 8)
                            if key == shard and expert == 0:
                                size = shape
                            self._load(layer, key, expert, torch.ones(size, dtype=torch.bfloat16))
                    finalize_layerwise_processing(layer, SimpleNamespace())
                encode.assert_not_called()

    def test_failed_local_load_does_not_count_towards_coverage(self):
        layer = self._experts()
        weight = torch.ones(8, 8, dtype=torch.bfloat16)
        for expert in (0, 2):
            for shard in ("w1", "w3"):
                self._load(layer, shard, expert, weight)
        self._load(layer, "w2", 0, weight)
        # An unrecognised name reaches the loader but does not write the local slot.
        param = layer.w2_weight
        loaded = param.weight_loader(param, weight, "unknown_tensor", "w2", 2, return_success=True)
        self.assertFalse(loaded)
        with (
            patch(f"{MODULE}.quantize_last_dim_to_int8") as encode,
            self.assertRaisesRegex(ValueError, "missing w2 for local expert 1"),
        ):
            finalize_layerwise_processing(layer, SimpleNamespace())
        encode.assert_not_called()

    def test_custom_loader_with_keyword_only_shards(self):
        # A wrapper may accept per-expert loads without copying the loader flag.
        def load(param, loaded_weight, *, weight_name, shard_id, expert_id, return_success=False):
            return layer.weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success)

        layer = self._experts(loader=load)
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "process_weights_after_loading") as layout:
            for expert in (0, 1, 2):
                for shard in ("w1", "w3", "w2"):
                    name = "w2_weight" if shard == "w2" else "w13_weight"
                    param = getattr(layer, name)
                    loaded = param.weight_loader(
                        param,
                        torch.ones(8, 8, dtype=param.dtype),
                        weight_name=name,
                        shard_id=shard,
                        expert_id=expert,
                        return_success=True,
                    )
                    self.assertIs(loaded, expert != 1)
            finalize_layerwise_processing(layer, SimpleNamespace())
        layout.assert_called_once_with(layer)
        self.assertTrue(torch.all(layer.w13_weight == 127))
        self.assertTrue(torch.all(layer.w2_weight == 127))

    def test_assembled_expert_tensors_follow_the_default_loader(self):
        layer = self._experts(loader=default_weight_loader)
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "process_weights_after_loading") as layout:
            for param in (layer.w13_weight, layer.w2_weight):
                param.weight_loader(param, torch.ones(param.shape, dtype=param.dtype))
            finalize_layerwise_processing(layer, SimpleNamespace())
        layout.assert_called_once_with(layer)
        self.assertTrue(torch.all(layer.w13_weight == 127))
        self.assertTrue(torch.all(layer.w2_weight == 127))

    def test_nonzero_padding_is_cleared_before_scale_calculation(self):
        layer = self._experts(hidden=6, intermediate=4)
        weight = torch.full((2, 8, 8), 100, dtype=torch.bfloat16)
        weight[:, :4, :6] = 1
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "process_weights_after_loading"):
            for shard in ("w1", "w3", "w2"):
                self._load(layer, shard, 0, weight.transpose(1, 2) if shard == "w2" else weight)
            finalize_layerwise_processing(layer, SimpleNamespace())
        self.assertTrue(torch.all(layer.w13_weight[:, :4, :6] == 127))
        self.assertTrue(torch.all(layer.w13_weight[:, 8:12, :6] == 127))
        self.assertTrue(torch.all(layer.w2_weight[:, :6, :4] == 127))
        self.assertTrue(torch.all(layer.w2_weight[:, :, 4:] == 0))

    def test_fp16_expert_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "BF16"):
            self._experts(dtype=torch.float16)

    def test_grouped_projection_load(self):
        layer = self._experts()
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "process_weights_after_loading"):
            for shard in ("w2", "w3", "w1"):
                self._load(layer, shard, 0, torch.ones(2, 8, 8, dtype=torch.bfloat16))
        for name in ("w13_weight", "w2_weight"):
            self.assertTrue(torch.all(getattr(layer, name) == 127))
            self.assertEqual(getattr(layer, name + "_scale").dtype, torch.bfloat16)

    def test_tensor_sharded_experts_spanning_dp_are_rejected(self):
        with self.assertRaises(NotImplementedError):
            _moe_reduce_group(SimpleNamespace(tp_size=8, dp_size=2, pcp_size=1))


class TestReduceGroupSelection(TestBase):
    def test_no_reduction_for_replicated_layers(self):
        layer = MagicMock(spec=LinearBase)
        layer.tp_size = 1
        layer.input_size = 64
        layer.input_size_per_partition = 64
        layer.prefix = "qkv_proj"
        self.assertIsNone(_linear_reduce_group(layer))

    def test_missing_group_is_valid_only_for_an_unsplit_input(self):
        layer = SimpleNamespace(tp_size=None, input_size=64, input_size_per_partition=64)
        self.assertIsNone(_linear_reduce_group(layer))
        layer.input_size_per_partition = 32
        with self.assertRaisesRegex(ValueError, "TP metadata"):
            _linear_reduce_group(layer)
        layer.tp_size = 2
        layer.custom_op = SimpleNamespace(comm_group=None)
        with self.assertRaisesRegex(ValueError, "TP group"):
            _linear_reduce_group(layer)

    def test_no_reduction_for_column_parallel_layers(self):
        layer = MagicMock(spec=LinearBase)
        layer.tp_size = 8
        layer.input_size = 64
        layer.input_size_per_partition = 64
        layer.prefix = "qkv_proj"
        self.assertIsNone(_linear_reduce_group(layer))

    def test_row_parallel_layer_reduces_over_the_tp_group(self):
        layer = MagicMock(spec=RowParallelLinear)
        layer.tp_size = 8
        layer.input_size = 64
        layer.input_size_per_partition = 8
        layer.prefix = "lm_head"
        tp_group = object()
        with patch(f"{MODULE}.get_tp_group", return_value=tp_group):
            self.assertIs(_linear_reduce_group(layer), tp_group)

    def test_reduction_uses_the_custom_ops_group(self):
        group = object()
        for prefix in ("self_attn.o_proj", "mlp.down_proj", "shared_experts.down_proj"):
            layer = SimpleNamespace(
                prefix=prefix,
                tp_size=2,
                input_size=64,
                input_size_per_partition=32,
                custom_op=SimpleNamespace(comm_group=group),
            )
            self.assertIs(_linear_reduce_group(layer), group)

    def test_remote_shard_error_stops_before_device_collective(self):
        group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
        layer = SimpleNamespace(prefix="proj", tp_size=2, tp_rank=0, input_size=64)

        def gather(peers, state, group):
            peers[:] = [state, (state[0], state[1], "invalid linear shard")]

        with (
            patch("torch.distributed.all_gather_object", side_effect=gather),
            self.assertRaisesRegex(ValueError, "invalid linear shard"),
        ):
            _check_shards(layer, group, (torch.ones(4, 32, dtype=torch.bfloat16),))

    def test_ep_does_not_reduce_different_experts(self):
        self.assertIsNone(_moe_reduce_group(SimpleNamespace(tp_size=1, ep_size=4)))

    def test_mismatched_expert_projections_fail_before_quantization(self):
        layer = SimpleNamespace(moe_config=SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "invalid gated expert"):
            _check_shards(
                layer, None, (torch.ones(2, 32, 64, dtype=torch.bfloat16), torch.ones(2, 64, 8, dtype=torch.bfloat16))
            )


class TestRequantizationIsRejected(TestBase):
    """vLLM's `resolve_quant_method` opens this path for a quantized checkpoint."""

    def test_linear_method_rejects_a_requantization_source(self):
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
        with patch(
            "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
            return_value=vllm_config,
        ):
            method = AscendInt8PerChannelOnlineLinearMethod()

        with self.assertRaises(NotImplementedError) as raised:
            method.set_requantization_source(MagicMock())

        self.assertIn("not supported", str(raised.exception))

    def test_moe_method_rejects_a_requantization_source(self):
        method = AscendInt8PerChannelOnlineMoEMethod.__new__(AscendInt8PerChannelOnlineMoEMethod)
        method.quant_method = MagicMock()

        with self.assertRaises(NotImplementedError):
            method.set_requantization_source(MagicMock())


if __name__ == "__main__":
    unittest.main()
