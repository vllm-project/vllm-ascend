import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import regex as re
import torch
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import identity
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w4a8 import w4a8
from vllm_ascend.quantization.methods.w4a8.w4a8 import (
    AscendW4A8DynamicFusedMoEMethod,
    AscendW4A8DynamicLinearMethod,
)
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD


class TestAscendW4A8DynamicFusedMoEMethod(TestBase):
    experts = 8
    input_size = 16
    output_size = 56

    def setUp(self):
        fusion_config = patch.object(w4a8, "enable_fusion_gmmswigluquant", return_value=True)
        fusion_config.start()
        self.addCleanup(fusion_config.stop)
        self.quant_method = self._create_quant_method()

    def _create_quant_method(self, **parallel_overrides):
        parallel = dict(
            enable_expert_parallel=True,
            enable_eplb=False,
            tensor_parallel_size=1,
            data_parallel_size=2,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
        )
        parallel.update(parallel_overrides)
        mock_vllm_config = Mock()
        mock_vllm_config.quant_config = Mock(quant_description={"group_size": 0})
        mock_vllm_config.quant_config.get_name.return_value = ASCEND_QUANTIZATION_METHOD
        tp_pcp = parallel["tensor_parallel_size"] * parallel["prefill_context_parallel_size"]
        mock_vllm_config.parallel_config = SimpleNamespace(
            **parallel, world_size=tp_pcp * parallel["pipeline_parallel_size"]
        )
        group = SimpleNamespace(world_size=tp_pcp * parallel["data_parallel_size"])
        mock_vllm_config.additional_config = {}
        mock_vllm_config.scheduler_config = Mock(
            max_num_batched_tokens=2048, max_model_len=2048, enable_chunked_prefill=False
        )
        with (
            patch.object(w4a8, "get_current_vllm_config", return_value=mock_vllm_config),
            patch.object(w4a8, "get_tensor_model_parallel_world_size", return_value=parallel["tensor_parallel_size"]),
            patch.object(w4a8, "get_ep_group", return_value=group),
            patch.object(w4a8, "get_mc2_group"),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            return AscendW4A8DynamicFusedMoEMethod()

    def test_shared_scale_matches_unsharded_activation_with_different_routing_orders(self):
        def dynamic_quant(hidden_states, dst_type):
            scale = hidden_states.abs().amax(dim=-1, keepdim=True) / 127
            quantized = (hidden_states / scale.clamp_min(torch.finfo(hidden_states.dtype).tiny)).round()
            return quantized.clamp(-127, 127).to(dst_type), scale.squeeze(-1)

        layouts = ((2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 4, 1), (2, 2, 1), (2, 1, 2), (1, 2, 2), (2, 2, 2))
        for tp, dp, pcp in layouts:
            quant_method = self._create_quant_method(
                enable_expert_parallel=False,
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                prefill_context_parallel_size=pcp,
            )
            shards = tp * dp * pcp
            # Each shard owns one row's largest magnitude. The last row is padding.
            rows = shards + 1
            activations = torch.ones(rows, shards, 2)
            activations[:-1, :, 0].diagonal().copy_(-torch.arange(2, rows + 1))
            activations[-1].zero_()
            reference, reference_scale = dynamic_quant(activations.flatten(1), torch.int8)
            maxima = activations.abs().amax(dim=-1)
            group = Mock(world_size=shards)
            group.all_gather.return_value = maxima.T.contiguous().flatten()
            with (
                self.subTest(tp=tp, dp=dp, pcp=pcp),
                override_forward_context(SimpleNamespace(additional_kwargs={"moe_comm_type": MoECommType.ALLGATHER})),
                patch.object(w4a8, "get_ep_group", return_value=group),
                patch.object(w4a8.torch_npu, "npu_dynamic_quant", side_effect=dynamic_quant),
            ):
                self.assertFalse(quant_method.supports_fused_activation(MoEActivation.SILU))
                for rank in range(shards):
                    sorted_rows = torch.arange(rows).roll(rank + 1)
                    # The dispatcher records the sorted position of each original assignment.
                    router_to_sorted = sorted_rows.argsort().to(torch.int32)
                    inputs = SimpleNamespace(activation=MoEActivation.SILU, expanded_row_idx=router_to_sorted)
                    for limit in (rows, rows - 1):
                        with (
                            self.subTest(rank=rank, limit=limit),
                            patch.object(w4a8, "_MAX_SORTED_ROUTING_ROWS", limit),
                        ):
                            quantized, scale = quant_method.apply_act_quant(inputs, activations[sorted_rows, rank])
                            torch.testing.assert_close(group.all_gather.call_args.args[0], maxima[:, rank])
                            self.assertEqual(group.all_gather.call_args.kwargs, {"dim": 0})
                            torch.testing.assert_close(quantized, reference.chunk(shards, dim=-1)[rank][sorted_rows])
                            torch.testing.assert_close(scale, reference_scale[sorted_rows])
                            self.assertTrue(quantized.is_contiguous())

    def test_shared_scale_skips_collective_outside_supported_layout_or_when_empty(self):
        for overrides, comm_type, rows, uses_fused in (
            ({"enable_expert_parallel": True}, MoECommType.ALLGATHER, 2, True),
            ({"data_parallel_size": 1}, MoECommType.ALLGATHER, 2, True),
            ({"data_parallel_size": 1, "pipeline_parallel_size": 2}, MoECommType.ALLGATHER, 2, True),
            ({}, MoECommType.ALLTOALL, 2, True),
            ({}, MoECommType.ALLGATHER, 0, False),
        ):
            parallel = {"enable_expert_parallel": False} | overrides
            quant_method = self._create_quant_method(**parallel)
            with (
                self.subTest(parallel=parallel, comm_type=comm_type, rows=rows),
                override_forward_context(SimpleNamespace(additional_kwargs={"moe_comm_type": comm_type})),
                patch.object(w4a8, "get_ep_group") as get_group,
                patch.object(w4a8.torch_npu, "npu_dynamic_quant") as quant,
            ):
                hidden_states = torch.zeros(rows, 2)
                inputs = SimpleNamespace(activation=MoEActivation.SILU)
                self.assertEqual(quant_method.supports_fused_activation(MoEActivation.SILU), uses_fused)
                self.assertIs(quant_method.apply_act_quant(inputs, hidden_states), quant.return_value)
                quant.assert_called_once_with(hidden_states, dst_type=torch.int8)
                get_group.assert_not_called()

    def test_shared_scale_skips_collective_without_forward_context(self):
        quant_method = self._create_quant_method(enable_expert_parallel=False)
        inputs = SimpleNamespace(activation=MoEActivation.SILU)
        hidden_states = torch.zeros(2, 2)

        with (
            override_forward_context(None),
            patch.object(w4a8, "get_ep_group") as get_group,
            patch.object(w4a8.torch_npu, "npu_dynamic_quant") as quant,
        ):
            self.assertTrue(quant_method.supports_fused_activation(MoEActivation.SILU))
            self.assertIs(quant_method.apply_act_quant(inputs, hidden_states), quant.return_value)
            quant.assert_called_once_with(hidden_states, dst_type=torch.int8)
            get_group.assert_not_called()

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_tensor_model_parallel_world_size")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config")
    def test_init_raise_error(self, get_current_vllm_config, mock_tp_size):
        # test init rejects per-group quantization
        mock_vllm_config = Mock()
        mock_vllm_config.quant_config = Mock(quant_description={"group_size": 256})
        mock_vllm_config.parallel_config = Mock(enable_expert_parallel=True)
        get_current_vllm_config.return_value = mock_vllm_config
        with self.assertRaisesRegex(ValueError, "no longer supported"):
            AscendW4A8DynamicFusedMoEMethod()

        # test init rejects tp>16 when use modelslim weights
        mock_vllm_config.quant_config = Mock(quant_description={})
        mock_vllm_config.quant_config.get_name.return_value = ASCEND_QUANTIZATION_METHOD
        mock_vllm_config.parallel_config = Mock(enable_expert_parallel=False)
        mock_tp_size.return_value = 32
        with self.assertRaisesRegex(ValueError, "tp>16"):
            AscendW4A8DynamicFusedMoEMethod()

    def test_get_weight(self):
        param_dict = self.quant_method.get_weight(self.experts, self.input_size, self.output_size, torch.bfloat16)
        self.assertEqual(param_dict["w13_weight"].dtype, torch.int8)
        self.assertEqual(param_dict["w13_weight"].shape, (self.experts, self.input_size, self.output_size))
        self.assertEqual(param_dict["w2_weight"].dtype, torch.int8)
        self.assertEqual(param_dict["w2_weight"].shape, (self.experts, self.output_size // 2, self.input_size))

    def test_get_weight_compressed_tensors(self):
        self.quant_method.quant_method = COMPRESSED_TENSORS_METHOD
        result = self.quant_method.get_weight(self.experts, self.input_size, self.output_size, torch.bfloat16)
        self.assertEqual(result["w13_weight"].dtype, torch.int8)
        self.assertEqual(result["w13_weight"].shape, (self.experts, 2 * self.input_size, self.output_size))
        self.assertEqual(result["w2_weight"].shape, (self.experts, self.output_size, self.input_size))

    def test_get_dynamic_quant_param(self):
        param_dict = self.quant_method.get_dynamic_quant_param(
            self.experts, self.input_size, self.output_size, torch.bfloat16
        )
        self.assertEqual(param_dict["w13_weight_scale"].dtype, torch.float32)
        self.assertEqual(param_dict["w13_weight_scale"].shape, (self.experts, 2 * self.input_size, 1))
        self.assertEqual(param_dict["w13_weight_offset"].dtype, torch.float32)
        self.assertEqual(param_dict["w13_weight_offset"].shape, (self.experts, 2 * self.input_size, 1))
        self.assertEqual(param_dict["w2_weight_scale"].dtype, torch.float32)
        self.assertEqual(param_dict["w2_weight_scale"].shape, (self.experts, self.output_size, 1))
        self.assertEqual(param_dict["w2_weight_offset"].dtype, torch.float32)
        self.assertEqual(param_dict["w2_weight_offset"].shape, (self.experts, self.output_size, 1))
        self.assertEqual(param_dict["w13_scale_bias"].dtype, torch.float32)
        self.assertEqual(param_dict["w13_scale_bias"].shape, (self.experts, 2 * self.input_size, 1))
        self.assertEqual(param_dict["w2_scale_bias"].dtype, torch.float32)
        self.assertEqual(
            param_dict["w2_scale_bias"].shape, (self.experts, self.output_size, 16 // self.quant_method.tp_size)
        )
        pergroup_param = [
            "w13_weight_scale_second",
            "w13_weight_offset_second",
            "w2_weight_scale_second",
            "w2_weight_offset_second",
        ]
        is_contains = any(key in param_dict for key in pergroup_param)
        self.assertFalse(is_contains)

    def test_get_dynamic_quant_param_compressed_tensors(self):
        self.quant_method.quant_method = COMPRESSED_TENSORS_METHOD
        result = self.quant_method.get_dynamic_quant_param(
            self.experts, self.input_size, self.output_size, torch.bfloat16
        )
        self.assertIn("w13_weight_scale", result)
        self.assertIn("w2_weight_scale", result)
        self.assertEqual(result["w13_weight_scale"].dtype, torch.bfloat16)
        self.assertEqual(result["w13_weight_scale"].shape, (self.experts, 2 * self.input_size, 1))
        self.assertEqual(result["w2_weight_scale"].dtype, torch.bfloat16)
        self.assertEqual(result["w2_weight_scale"].shape, (self.experts, self.output_size, 1))

    def build_layer(self):
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros((self.experts, self.input_size, self.output_size), dtype=torch.int8), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros((self.experts, self.output_size // 2, self.input_size), dtype=torch.int8),
            requires_grad=False,
        )
        w13_scale_bias = torch.zeros((self.experts, 2 * self.input_size, 1), dtype=torch.float32)
        layer.w13_scale_bias = torch.nn.Parameter(w13_scale_bias, requires_grad=False)
        w2_scale_bias = torch.zeros(
            (self.experts, self.output_size, 16 // self.quant_method.tp_size), dtype=torch.float32
        )
        layer.w2_scale_bias = torch.nn.Parameter(w2_scale_bias, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones((self.experts, 2 * self.input_size, 1), dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones((self.experts, self.output_size, 1), dtype=torch.float32), requires_grad=False
        )
        return layer

    def build_layer_compressed_tensors(self):
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros((self.experts, 2 * self.input_size, self.output_size), dtype=torch.int8), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros((self.experts, self.output_size, self.input_size), dtype=torch.int8), requires_grad=False
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones((self.experts, 2 * self.input_size, 1), dtype=torch.bfloat16), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones((self.experts, self.output_size, 1), dtype=torch.bfloat16), requires_grad=False
        )
        return layer

    def test_get_eplb_weight_views_matches_routed_compute_inputs(self):
        layer = self.build_layer()

        weight_views = self.quant_method.get_eplb_weight_views(layer)

        expected = [
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            layer.w13_scale_bias,
            layer.w2_scale_bias,
        ]
        self.assertEqual(len(weight_views), len(expected))
        for actual, expected_view in zip(weight_views, expected):
            self.assertIs(actual, expected_view)

    def test_get_eplb_weight_views_rejects_incomplete_scale_bias(self):
        layer = self.build_layer()
        del layer.w2_scale_bias

        with self.assertRaisesRegex(RuntimeError, "w13_scale_bias and w2_scale_bias to be present or absent together"):
            self.quant_method.get_eplb_weight_views(layer)

    def test_get_eplb_weight_views_rejects_incomplete_scale_bias_lists(self):
        layer = torch.nn.Module()
        layer.w13_weight_list = [torch.empty(2, 3) for _ in range(self.experts)]
        layer.w2_weight_list = [torch.empty(3, 2) for _ in range(self.experts)]
        layer.w13_weight_scale_list = [torch.empty(3) for _ in range(self.experts)]
        layer.w2_weight_scale_list = [torch.empty(2) for _ in range(self.experts)]
        layer.w13_scale_bias_list = [torch.empty(3) for _ in range(self.experts)]
        layer.w2_scale_bias_list = None

        with self.assertRaisesRegex(
            RuntimeError,
            "w13_scale_bias_list and w2_scale_bias_list to be present or absent together",
        ):
            self.quant_method.get_eplb_weight_views(layer)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config", new=lambda: None)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.use_cann_megamoe", new=lambda _: False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_format_cast")
    @patch("torch.Tensor.npu", new=lambda self: self, create=True)
    def test_process_weights_after_loading(self, mock_format_cast):
        mock_format_cast.side_effect = identity
        layer = self.build_layer()
        self.quant_method.process_weights_after_loading(layer)
        self.assertEqual(mock_format_cast.call_count, 2)
        self.assertTrue(all(call.args[1] == 29 for call in mock_format_cast.call_args_list))
        self.assertEqual(layer.w13_scale_bias.data.shape, (self.experts, 2 * self.input_size))
        self.assertEqual(layer.w13_scale_bias.data.dtype, torch.float32)
        self.assertEqual(layer.w2_scale_bias.data.shape, (self.experts, self.output_size))
        self.assertEqual(layer.w2_scale_bias.data.dtype, torch.float32)

        self.quant_method.use_expert_weight_list = True
        list_layer = self.build_layer()
        self.quant_method.process_weights_after_loading(list_layer)
        self.assertFalse(hasattr(list_layer, "w13_weight"))
        self.assertEqual(len(list_layer.w13_weight_list), self.experts)
        self.assertTrue(all(weight.storage_offset() == 0 for weight in list_layer.w13_weight_list))
        weight_views = self.quant_method.get_eplb_weight_views(list_layer)
        self.assertIs(weight_views[0], list_layer.w13_weight_list)
        self.assertIs(weight_views[-1], list_layer.w2_scale_bias_list)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config", new=lambda: None)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.use_cann_megamoe", new=lambda _: False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_format_cast")
    @patch("torch.Tensor.npu", new=lambda self: self, create=True)
    def test_process_weights_after_loading_compressed_tensors(self, mock_format_cast):
        mock_format_cast.side_effect = identity
        self.quant_method.quant_method = COMPRESSED_TENSORS_METHOD
        layer = self.build_layer_compressed_tensors()
        self.quant_method.process_weights_after_loading(layer)
        self.assertTrue(hasattr(layer, "w13_scale_bias"))
        self.assertEqual(layer.w13_scale_bias.data.shape, (self.experts, 2 * self.input_size))
        self.assertEqual(layer.w13_scale_bias.data.dtype, torch.float32)
        self.assertEqual(layer.w2_scale_bias.data.shape, (self.experts, self.output_size))

        self.quant_method.use_expert_weight_list = True
        list_layer = self.build_layer_compressed_tensors()
        self.quant_method.process_weights_after_loading(list_layer)
        self.assertFalse(hasattr(list_layer, "w13_weight"))
        self.assertEqual(len(list_layer.w13_weight_list), self.experts)
        self.assertEqual(list_layer.w13_weight_list[0].dtype, torch.int8)
        self.assertTrue(all(weight.storage_offset() == 0 for weight in list_layer.w13_weight_list))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config", new=lambda: None)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.use_cann_megamoe", new=lambda _: False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_format_cast", side_effect=identity)
    @patch("torch.Tensor.npu", new=lambda self: self, create=True)
    def test_process_weights_compressed_tensors_reuses_scale_bias_on_reload(self, _mock_format_cast):
        self.quant_method.quant_method = COMPRESSED_TENSORS_METHOD
        layer = self.build_layer_compressed_tensors()
        layer.w13_weight.data.fill_(1)
        layer.w2_weight.data.fill_(1)

        self.quant_method.process_weights_after_loading(layer)
        orig_w13_bias = layer.w13_scale_bias
        orig_w2_bias = layer.w2_scale_bias
        orig_w13_ptr = orig_w13_bias.data_ptr()
        orig_w2_ptr = orig_w2_bias.data_ptr()
        first_w13_bias = orig_w13_bias.data.clone()
        first_w2_bias = orig_w2_bias.data.clone()

        layer.w13_weight.data = torch.full((self.experts, 2 * self.input_size, self.output_size), 2, dtype=torch.int8)
        layer.w2_weight.data = torch.full((self.experts, self.output_size, self.input_size), 2, dtype=torch.int8)
        layer.w13_weight_scale.data = torch.ones((self.experts, 2 * self.input_size, 1), dtype=torch.bfloat16)
        layer.w2_weight_scale.data = torch.ones((self.experts, self.output_size, 1), dtype=torch.bfloat16)
        self.quant_method.process_weights_after_loading(layer)

        self.assertIs(layer.w13_scale_bias, orig_w13_bias)
        self.assertIs(layer.w2_scale_bias, orig_w2_bias)
        self.assertEqual(layer.w13_scale_bias.data_ptr(), orig_w13_ptr)
        self.assertEqual(layer.w2_scale_bias.data_ptr(), orig_w2_ptr)
        torch.testing.assert_close(layer.w13_scale_bias.data, first_w13_bias * 2)
        torch.testing.assert_close(layer.w2_scale_bias.data, first_w2_bias * 2)

    def test_pack_to_int32_asserts_packed_dim(self):
        weight = torch.zeros((self.experts, self.output_size, 10), dtype=torch.int8)
        expected_message = f"the last dim of weight needs to be divided by 4 but got shape {weight.shape}"

        with self.assertRaisesRegex(AssertionError, re.escape(expected_message)):
            self.quant_method._pack_to_int32(weight)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8._EXTRA_CTX")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.build_fused_experts_input")
    def test_apply_comprehensive(self, mock_build_input, mock_ctx):
        tokens = 4
        num_experts = self.experts
        hidden_size = self.output_size
        top_k = 2

        layer = self.build_layer()
        layer.swiglu_limit = 1000000
        x = torch.randn(tokens, hidden_size, dtype=torch.bfloat16)
        topk_weights = torch.randn(tokens, top_k, dtype=torch.float32)
        topk_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int64)
        expert_map = torch.randint(0, num_experts, (num_experts,), dtype=torch.int64)
        mc2_mask = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
        pertoken_scale = torch.randn(tokens, dtype=torch.float32)
        layer.ascend_expert_map = expert_map
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = mc2_mask
        layer.ascend_pertoken_scale = pertoken_scale
        layer.activation = "silu"
        layer.apply_router_weight_on_input = False
        layer.swiglu_alpha = 1.0
        layer.swiglu_beta = 0.0

        mock_fused_input = Mock()
        mock_fused_input.hidden_states = x
        mock_fused_input.topk_weights = topk_weights
        mock_fused_input.topk_ids = topk_ids
        mock_fused_input.activation = "silu"
        mock_build_input.return_value = mock_fused_input

        mock_comm = Mock()
        expected_output = torch.randn(tokens, hidden_size, dtype=torch.bfloat16)
        mock_comm.fused_experts.return_value = expected_output
        mock_ctx.moe_comm_method = mock_comm
        mock_ctx.use_mega_moe = False

        output = self.quant_method.apply(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )

        mock_build_input.assert_called_once()
        build_kwargs = mock_build_input.call_args.kwargs
        self.assertTrue(torch.equal(build_kwargs["hidden_states"], x))
        self.assertEqual(build_kwargs["quant_type"], self.quant_method.quant_type)
        self.assertTrue(build_kwargs["is_per_channel_weight"])
        self.assertEqual(build_kwargs["activation"], "silu")
        self.assertEqual(build_kwargs["apply_router_weight_on_input"], False)

        mock_comm.fused_experts.assert_called_once()
        self.assertEqual(mock_comm.fused_experts.call_args.kwargs["fused_experts_input"], mock_fused_input)
        self.assertTrue(torch.equal(output, expected_output))


class TestAscendW4A8DynamicLinearMethod(unittest.TestCase):
    def setUp(self):
        self.quant_config = SimpleNamespace(quant_description={}, get_name=lambda: "ascend")
        self.config_patch = patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config",
            return_value=SimpleNamespace(quant_config=self.quant_config),
        )
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        self.method = AscendW4A8DynamicLinearMethod()

    def test_reject_unsupported_checkpoint_formats(self):
        self.quant_config.quant_description = {"group_size": 32}
        with self.assertRaisesRegex(ValueError, "per-channel"):
            AscendW4A8DynamicLinearMethod()
        self.quant_config.quant_description = {}
        self.quant_config.get_name = lambda: "compressed-tensors"
        with self.assertRaisesRegex(ValueError, "ModelSlim"):
            AscendW4A8DynamicLinearMethod()

    def test_packed_weight_shape_and_alignment(self):
        params = self.method.get_weight(16, 80, torch.bfloat16)
        self.assertEqual(params["weight"].shape, (40, 16))
        self.assertEqual(params["weight"].dtype, torch.int8)
        self.assertEqual((params["_packed_dim"], params["_packed_factor"]), (0, 2))
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            self.method.get_weight(16, 79, torch.bfloat16)

    def test_row_parallel_scale_bias_partitions(self):
        with patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_tensor_model_parallel_world_size", return_value=8):
            params = self.method.get_pergroup_param(16, 80, torch.bfloat16, "row")
        self.assertEqual(params["scale_bias"].shape, (80, 2))
        self.assertEqual(params["_input_dim"], 1)
        with (
            patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_tensor_model_parallel_world_size", return_value=3),
            self.assertRaisesRegex(ValueError, "divide 16"),
        ):
            self.method.get_pergroup_param(16, 80, torch.bfloat16, "row")

    def test_nz_conversion_alignment_and_scale_bias_reduction(self):
        for input_size, output_size, use_nz in [(16, 64, True), (16, 80, False), (8, 64, False)]:
            with self.subTest(input_size=input_size, output_size=output_size):
                layer = torch.nn.Module()
                layer.weight = torch.nn.Parameter(
                    torch.zeros(output_size // 2, input_size, dtype=torch.int8), requires_grad=False
                )
                for name, value in {
                    "weight_scale": torch.ones(output_size, 1),
                    "weight_offset": torch.zeros(output_size, 1),
                    "scale_bias": torch.ones(output_size, 2),
                }.items():
                    layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
                with patch(
                    "vllm_ascend.quantization.methods.w4a8.w4a8.maybe_trans_nz",
                    side_effect=lambda x: x,
                ) as convert:
                    self.method.process_weights_after_loading(layer)
                self.assertEqual(convert.call_count, int(use_nz))
                if use_nz:
                    self.assertEqual(convert.call_args.args[0].shape, (1, input_size, output_size // 2))
                    self.assertIsNone(convert.call_args.args[0]._base)
                self.assertEqual(layer.weight.shape, (1, input_size, output_size // 8))
                self.assertEqual(layer.weight.dtype, torch.int32)
                expected_scale = torch.ones(output_size).view(torch.int32).to(torch.int64)
                torch.testing.assert_close(layer.weight_scale, expected_scale)
                torch.testing.assert_close(layer.scale_bias, torch.full((output_size,), 2.0))

    def test_reject_asymmetric_weight_offsets(self):
        layer = SimpleNamespace(weight=torch.empty(40, 16, dtype=torch.int8), weight_offset=torch.ones(80, 1))
        with self.assertRaisesRegex(ValueError, "symmetric"):
            self.method.process_weights_after_loading(layer)

    def test_meta_weights_are_left_unprocessed(self):
        layer = SimpleNamespace(weight=torch.empty(40, 16, device="meta"))
        self.method.process_weights_after_loading(layer)
        self.assertTrue(layer.weight.is_meta)

    def test_empty_input_does_not_call_quantization_or_matmul(self):
        layer = SimpleNamespace(weight_scale=torch.ones(80))
        with (
            patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_dynamic_quant", create=True) as quant,
            patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_grouped_matmul", create=True) as matmul,
        ):
            output = self.method.apply(layer, torch.empty(2, 0, 16, dtype=torch.bfloat16))
        self.assertEqual(output.shape, (2, 0, 80))
        self.assertEqual(output.dtype, torch.bfloat16)
        quant.assert_not_called()
        matmul.assert_not_called()

    def test_prepared_input_survives_mutating_matmul(self):
        original = torch.ones(2, 16, dtype=torch.int8)
        prepared = PreparedLinearInput(original.clone(), torch.ones(2), torch.bfloat16)
        layer = SimpleNamespace(weight=torch.zeros(1, 16, 8), weight_scale=torch.ones(64), scale_bias=torch.zeros(64))

        def mutating_matmul(**kwargs):
            kwargs["x"][0].zero_()
            return [torch.ones(2, 64, dtype=torch.bfloat16)]

        with patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_grouped_matmul",
            side_effect=mutating_matmul,
            create=True,
        ):
            for _ in range(2):
                output = self.method.apply(layer, prepared, bias=torch.ones(64, dtype=torch.bfloat16))
                torch.testing.assert_close(output, torch.full((2, 64), 2.0, dtype=torch.bfloat16))
                torch.testing.assert_close(prepared.quantized, original)
