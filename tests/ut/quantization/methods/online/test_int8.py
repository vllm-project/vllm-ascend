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
"""CPU checks for online W8A8 conversion, TP synchronization and expert loading."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_processing
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.methods.online import int8
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod


class TestOnlineInt8(TestBase):
    def test_per_channel_encoding(self):
        weight = torch.tensor([[[1.0, -0.5, 0.25], [0.0, 0.0, 0.0]], [[2.0, 0.0, -2.0], [2**-20, 0.0, 0.0]]])
        source = weight.clone()
        # Force a separate tile per row, including a zero row and a tiny nonzero row.
        with patch.object(int8, "_QUANT_CHUNK_ELEMS", 3):
            codes, scale = int8.quantize_last_dim_to_int8(weight)
        torch.testing.assert_close(weight, source, rtol=0, atol=0)
        torch.testing.assert_close(scale, source.abs().amax(-1, keepdim=True) / 127, rtol=0, atol=0)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertEqual(codes.tolist(), [[[127, -64, 32], [0, 0, 0]], [[127, 0, -127], [127, 0, 0]]])
        self.assertTrue(torch.all((codes.float() * scale - source).abs() <= scale / 2 + 1e-7))

    def test_bf16_encodes_against_stored_scale(self):
        # A subnormal scale must either round-trip or encode a zero row when it underflows.
        unit = 2.0**-133
        weight = torch.tensor([[127 * unit, -64 * unit], [254 * unit, 64 * unit], [unit, 0]], dtype=torch.bfloat16)
        codes, scale = int8.quantize_last_dim_to_int8(weight, scale_dtype=torch.bfloat16)
        self.assertEqual(scale.dtype, torch.bfloat16)
        self.assertEqual(scale.flatten().tolist(), [unit, 2 * unit, 0])
        self.assertEqual(codes.tolist(), [[127, -64], [127, 32], [0, 0]])

    def test_reject_unsupported_sources(self):
        with set_current_vllm_config(SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))):
            method = int8.AscendInt8PerChannelOnlineLinearMethod()
        with self.assertRaisesRegex(ValueError, "BF16"):
            method.create_weights(None, 8, [8], 8, 8, torch.float16)
        for weight, error in (
            (torch.ones(8, 8, dtype=torch.float16), "BF16"),
            (torch.ones(2, 8, 8, dtype=torch.bfloat16), "invalid linear"),
        ):
            with self.subTest(shape=weight.shape), self.assertRaisesRegex(ValueError, error):
                method.process_weights_after_loading(SimpleNamespace(weight=weight))
        with self.assertRaisesRegex(NotImplementedError, "BF16"):
            method.set_requantization_source(MagicMock())
        with self.assertRaisesRegex(NotImplementedError, "already-int8"):
            int8.quantize_last_dim_to_int8(torch.ones(8, 8, dtype=torch.int8))

    def test_split_input_uses_the_owning_group(self):
        # Replicated and column-parallel inputs are both complete.
        for tp_size in (None, 1, 8):
            layer = SimpleNamespace(input_size=64, input_size_per_partition=64, tp_size=tp_size)
            self.assertIsNone(int8._linear_reduce_group(layer))
        layer = SimpleNamespace(input_size=64, input_size_per_partition=32, tp_size=None)
        with self.assertRaisesRegex(ValueError, "TP metadata"):
            int8._linear_reduce_group(layer)
        layer.tp_size = 2
        with patch.object(int8, "get_tp_group", return_value=object()) as tp:
            self.assertIs(int8._linear_reduce_group(layer), tp.return_value)
            self.assertIs(int8._moe_reduce_group(layer), tp.return_value)
        layer.custom_op = SimpleNamespace(comm_group=None)
        with self.assertRaisesRegex(ValueError, "TP group"):
            int8._linear_reduce_group(layer)

        layer.custom_op.comm_group = SimpleNamespace(world_size=2, device_group=object())

        def reduce(amax, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, layer.custom_op.comm_group.device_group)
            amax.fill_(254)  # The peer owns the row maximum.

        with patch("torch.distributed.all_reduce", reduce):
            codes, scale = int8.quantize_last_dim_to_int8(
                torch.ones(1, 32) * 126, reduce_group=int8._linear_reduce_group(layer)
            )
        self.assertEqual(scale.item(), 2)
        self.assertTrue(torch.all(codes == 63))

    def test_remote_shard_error_stops_before_device_collective(self):
        group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
        layer = SimpleNamespace(prefix="proj", tp_size=2, tp_rank=0, input_size=64)

        def gather(peers, state, group):
            peers[:] = [state, (state[0], state[1], "invalid linear shard")]

        with (
            patch("torch.distributed.all_gather_object", gather),
            self.assertRaisesRegex(ValueError, "invalid linear shard"),
        ):
            int8._check_shards(layer, group, (torch.ones(4, 32, dtype=torch.bfloat16),))

    def test_expert_sharding(self):
        self.assertIsNone(int8._moe_reduce_group(SimpleNamespace(tp_size=1, ep_size=4)))
        with self.assertRaises(NotImplementedError):
            int8._moe_reduce_group(SimpleNamespace(tp_size=8, dp_size=2))
        with self.assertRaisesRegex(ValueError, "invalid gated expert"):
            weights = (torch.ones(2, 32, 64, dtype=torch.bfloat16), torch.ones(2, 64, 8, dtype=torch.bfloat16))
            int8._check_shards(SimpleNamespace(moe_config=SimpleNamespace()), None, weights)

    def test_online_w8a16_linear_delegates_to_w8a16_scheme(self):
        with set_current_vllm_config(SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))):
            method = int8.AscendOnlineW8A16LinearMethod()
        self.assertNotIsInstance(method, int8.AscendInt8PerChannelOnlineLinearMethod)
        self.assertIsNone(method.activation_quant_key)
        layer = SimpleNamespace(
            weight=torch.nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16), requires_grad=False),
            output_size_per_partition=8,
            input_size=16,
            input_size_per_partition=16,
            skip_weight_nz_conversion=True,
        )
        with patch("vllm_ascend.quantization.methods.wna16.w8a16.maybe_trans_nz") as mock_nz:
            method.process_weights_after_loading(layer)
        mock_nz.assert_not_called()
        self.assertEqual(layer.weight.shape, (16, 8))
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight_scale.shape, (8,))
        self.assertEqual(layer.weight_scale.dtype, torch.bfloat16)
        self.assertEqual(layer.weight_offset.shape, (8,))
        self.assertFalse(layer.weight_offset.any())

        x = torch.randn(2, 16, dtype=torch.bfloat16)
        bias = torch.randn(8, dtype=torch.bfloat16)
        out = torch.randn(2, 8, dtype=torch.bfloat16)
        with patch("torch_npu.npu_weight_quant_batchmatmul", return_value=out) as mock_matmul:
            self.assertIs(method.apply(layer, x, bias), out)
        mock_matmul.assert_called_once_with(
            x=x,
            weight=layer.weight,
            antiquant_scale=layer.weight_scale,
            antiquant_offset=layer.weight_offset,
            bias=bias,
        )


class TestOnlineExperts(TestBase):
    def setUp(self):
        # Avoid the device layout conversion; use real loaders, scale buffers and encoding.
        layout = patch.object(AscendW8A8DynamicFusedMoEMethod, "process_weights_after_loading")
        self.layout = layout.start()
        self.addCleanup(layout.stop)

    @staticmethod
    def _experts(*, loader=None, dtype=torch.bfloat16, hidden=8, intermediate=8):
        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.layer_name = "model.layers.0.mlp.experts"
        layer.quant_config = layer.shared_expert_online_loader = None
        # Global expert 1 is remote; 0 and 2 map to the two local slots.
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
        with patch.object(AscendW8A8DynamicFusedMoEMethod, "__init__", return_value=None):
            layer.quant_method = int8.AscendInt8PerChannelOnlineMoEMethod(layer.moe_config)
        layer.quant_method.create_weights(layer, 2, 8, 8, dtype, weight_loader=loader or layer.weight_loader)
        return layer

    @staticmethod
    def _load(layer, shard, expert, weight, *, name=None):
        target = "w2_weight" if shard == "w2" else "w13_weight"
        param = getattr(layer, target)
        return param.weight_loader(param, weight, name or target, shard, expert, return_success=True)

    def _check_experts(self, layer, expected):
        finalize_layerwise_processing(layer, SimpleNamespace())
        self.layout.assert_called_once_with(layer)
        self.layout.reset_mock()
        for name, weight in (("w13_weight", torch.cat((expected, -expected), dim=1)), ("w2_weight", expected.mT)):
            torch.testing.assert_close(getattr(layer, name), (weight.sign() * 127).to(torch.int8))
            torch.testing.assert_close(getattr(layer, name + "_scale"), weight.abs().amax(-1, keepdim=True) / 127)
            self.assertFalse(getattr(layer, name + "_offset").any())

    def test_reject_unsupported_experts(self):
        with self.assertRaisesRegex(NotImplementedError, "bias"):
            int8.AscendInt8PerChannelOnlineMoEMethod(moe=SimpleNamespace(has_bias=True))
        with self.assertRaisesRegex(ValueError, "BF16"):
            self._experts(dtype=torch.float16)

    def test_local_projections_and_keyword_loader(self):
        # A custom loader may take keyword-only arguments without advertising supports_moe_loading.
        def load(param, weight, *, weight_name, shard_id, expert_id, return_success=False):
            return layer.weight_loader(param, weight, weight_name, shard_id, expert_id, return_success)

        for loader in (None, load):
            with self.subTest(loader=loader):
                layer = self._experts(loader=loader, hidden=6, intermediate=4)
                for expert in (1, 2, 0):
                    weight = torch.full((4, 6), expert, dtype=torch.bfloat16)
                    for shard, source in (("w1", weight), ("w3", -weight), ("w2", weight.t())):
                        self.assertIs(self._load(layer, shard, expert, source), expert != 1)
                self.assertTrue(layer.w2_weight.is_meta)
                expected = torch.zeros((2, 8, 8), dtype=torch.bfloat16)
                expected[1, :4, :6] = 2
                self._check_experts(layer, expected)

    def test_grouped_and_assembled_weights_clear_padding_before_scaling(self):
        for loader in (None, default_weight_loader):
            with self.subTest(loader=loader):
                layer = self._experts(loader=loader, hidden=6, intermediate=4)
                expected = torch.zeros((2, 8, 8), dtype=torch.bfloat16)
                expected[:, :4, :6] = 1
                weight = expected.masked_fill(expected == 0, 100)
                if loader is default_weight_loader:
                    layer.w13_weight.weight_loader(layer.w13_weight, torch.cat((weight, -weight), dim=1))
                    layer.w2_weight.weight_loader(layer.w2_weight, weight.mT)
                else:
                    for shard, source in (("w2", weight.mT), ("w3", -weight), ("w1", weight)):
                        self._load(layer, shard, 0, source)
                self._check_experts(layer, expected)

    @patch.object(int8, "quantize_last_dim_to_int8", side_effect=AssertionError)
    def test_missing_duplicate_and_failed_writes_do_not_count(self, _encode):
        full = [(s, i) for i in (0, 2) for s in ("w1", "w3", "w2")]
        for pieces, message in (
            ([], "missing w1"),
            (full[:-1], "missing w2 for local expert 1"),
            (full[:-1] + full[:1], "duplicate"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                layer = self._experts()
                weight = torch.ones(8, 8, dtype=torch.bfloat16)
                # A rejected write cannot fill the last local w2 slot.
                self.assertFalse(self._load(layer, "w2", 2, weight, name="unknown_tensor"))
                for shard, expert in pieces:
                    self._load(layer, shard, expert, weight)
                finalize_layerwise_processing(layer, SimpleNamespace())

    @patch.object(int8, "quantize_last_dim_to_int8", side_effect=AssertionError)
    def test_short_projection_is_not_padding(self, _encode):
        for shard, shape in (("w1", (8, 7)), ("w3", (7, 8)), ("w2", (7, 8)), ("w2", (2, 8, 7))):
            with (
                self.subTest(shard=shard, shape=shape),
                self.assertRaisesRegex(ValueError, f"incomplete {shard} projection"),
            ):
                layer = self._experts()
                full = (2, 8, 8) if len(shape) == 3 else (8, 8)
                for expert in (0,) if len(shape) == 3 else (0, 2):
                    for key in ("w1", "w3", "w2"):
                        size = shape if (key, expert) == (shard, 0) else full
                        self._load(layer, key, expert, torch.ones(size, dtype=torch.bfloat16))
                finalize_layerwise_processing(layer, SimpleNamespace())
