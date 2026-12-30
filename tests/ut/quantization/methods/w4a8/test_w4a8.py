import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import regex as re
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import identity
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w4a8.w4a8 import (
    AscendW4A8DynamicFusedMoEMethod,
    AscendW4A8DynamicLinearMethod,
    _supports_official_gmm_swiglu_quant_v2,
)
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD


class TestAscendW4A8DynamicFusedMoEMethod(TestBase):
    experts = 8
    input_size = 16
    output_size = 56

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_mc2_group")
    @patch("torch.distributed.get_rank", return_value=0)
    def setUp(self, mock_get_rank, mock_get_mc2_group, get_current_vllm_config):
        mock_vllm_config = Mock()
        mock_vllm_config.quant_config = Mock(quant_description={"group_size": 0})
        mock_vllm_config.quant_config.get_name.return_value = ASCEND_QUANTIZATION_METHOD
        mock_vllm_config.parallel_config = Mock(enable_expert_parallel=True, enable_eplb=False)
        mock_vllm_config.scheduler_config = Mock(
            max_num_batched_tokens=2048, max_model_len=2048, enable_chunked_prefill=False
        )
        get_current_vllm_config.return_value = mock_vllm_config
        self.quant_method = AscendW4A8DynamicFusedMoEMethod()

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
        mock_vllm_config.parallel_config = Mock(
            enable_expert_parallel=False,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
        )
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

    def test_official_gmm_requires_matching_installation_manifests(self):
        cases = (
            ("9.3.0.P257", "9.3.0", "V100R001C13B076", True),
            ("9.3.0.P257", "9.3.0.P257", "V100R001C13SPC001B202", False),
            ("9.3.0.P257", "9.3.0", "V100R001C13B075", False),
            ("9.3.0.P258", "9.3.0", "V100R001C13B076", False),
            ("9.3.0.P257", "9.3.0", None, False),
        )
        for toolkit_version, ops_version, ops_build, expected in cases:
            with (
                self.subTest(toolkit=toolkit_version, ops_version=ops_version, ops_build=ops_build),
                TemporaryDirectory() as home,
            ):
                manifest_dir = Path(home) / "aarch64-linux"
                manifest_dir.mkdir()
                (manifest_dir / "ascend_toolkit_install.info").write_text(
                    f"package_name=Ascend-cann-toolkit\nversion={toolkit_version}\n",
                    encoding="utf-8",
                )
                if ops_build is not None:
                    (manifest_dir / "ascend_ops_install.info").write_text(
                        f"package_name=Ascend-cann-A3-ops\nversion={ops_version}\ninnerversion={ops_build}\n",
                        encoding="utf-8",
                    )
                self.assertEqual(_supports_official_gmm_swiglu_quant_v2(home), expected)
        self.assertFalse(_supports_official_gmm_swiglu_quant_v2(None))

    def test_official_gmm_only_routed_for_a3_silu_without_clamp(self):
        cases = (
            (AscendDeviceType.A3, True, True, MoEActivation.SILU, 0.0, True),
            (AscendDeviceType.A3, True, False, MoEActivation.SILU, 0.0, False),
            (AscendDeviceType.A3, False, True, MoEActivation.SILU, 0.0, False),
            (AscendDeviceType.A2, True, True, MoEActivation.SILU, 0.0, False),
            (AscendDeviceType.A5, True, True, MoEActivation.SILU, 0.0, False),
            (AscendDeviceType.A3, True, True, MoEActivation.SILU, 10.0, False),
            (AscendDeviceType.A3, True, True, MoEActivation.SITU, 0.0, False),
        )
        for hardware, matching_manifests, matching_schema, activation, limit, use_official in cases:
            with self.subTest(
                hardware=hardware,
                manifests=matching_manifests,
                schema=matching_schema,
                activation=activation,
                limit=limit,
            ):
                hidden = torch.zeros(2, self.input_size, dtype=torch.int8)
                scale = torch.ones(2)
                result = (hidden, scale)
                compute_input = SimpleNamespace(
                    hidden_states=hidden,
                    dynamic_scale=scale,
                    layer=self.build_layer(),
                    group_list=torch.tensor([2] + [0] * (self.experts - 1), dtype=torch.int64),
                    group_list_type=1,
                    activation=activation,
                    activation_situ_beta=None,
                    activation_situ_linear_beta=0.0,
                    swiglu_limit=limit,
                )
                argument_names = ("swiglu_limit", "use_official") if matching_schema else ("swiglu_limit",)
                schema = SimpleNamespace(arguments=[SimpleNamespace(name=name) for name in argument_names])
                kernel = Mock(return_value=result, default=SimpleNamespace(_schema=schema))
                with (
                    patch(
                        "vllm_ascend.quantization.methods.w4a8.w4a8.get_current_hardware_profile",
                        return_value=get_hardware_profile(hardware),
                    ),
                    patch(
                        "vllm_ascend.quantization.methods.w4a8.w4a8._supports_official_gmm_swiglu_quant_v2",
                        return_value=matching_manifests,
                    ),
                    patch("vllm_ascend.quantization.methods.w4a8.w4a8.dispose_tensor"),
                    patch.object(self.quant_method, "_quant_hidden_states", return_value=result),
                    patch.object(self.quant_method, "_apply_gmm1_situ_quant", return_value=result) as situ,
                    patch.object(
                        torch.ops._C_ascend, "grouped_matmul_swiglu_quant_v2", new=kernel, create=True
                    ),
                ):
                    output, output_scale = self.quant_method.apply_gmm1_act_quant(compute_input)
                self.assertIs(output, hidden)
                self.assertIs(output_scale, scale)
                if activation == MoEActivation.SITU:
                    situ.assert_called_once()
                    kernel.assert_not_called()
                    continue
                kernel.assert_called_once()
                self.assertEqual(kernel.call_args.kwargs["swiglu_limit"], limit)
                if use_official:
                    self.assertIs(kernel.call_args.kwargs["use_official"], True)
                else:
                    self.assertNotIn("use_official", kernel.call_args.kwargs)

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

    def test_apply_gmm2_tuning_config(self):
        mlp_input = SimpleNamespace(layer=self.build_layer(), group_list=torch.tensor([1]), group_list_type=1)
        scale = torch.empty(1)
        cases = [
            (6145, AscendDeviceType.A2, [0, 0, -1]),
            (8192, AscendDeviceType.A2, [0, 0, -1]),
            (6144, AscendDeviceType.A2, None),
            (6145, AscendDeviceType.A3, None),
        ]
        for rows, device_type, expected in cases:
            with self.subTest(rows=rows, device_type=device_type):
                with (
                    patch(
                        "vllm_ascend.quantization.methods.w4a8.w4a8.get_current_hardware_profile",
                        return_value=get_hardware_profile(device_type),
                    ),
                    patch(
                        "vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_grouped_matmul",
                        return_value=[torch.empty(rows, 4, dtype=torch.bfloat16)],
                        create=True,
                    ) as gmm,
                ):
                    self.quant_method.apply_gmm2(mlp_input, torch.empty(rows, 4, dtype=torch.int8), scale)
                self.assertEqual(gmm.call_args.kwargs["tuning_config"], expected)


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


class TestAscendW4A8DynamicFusedMoEEpFalseDpTp(TestBase):
    def _build_method(
        self,
        *,
        enable_expert_parallel: bool,
        tp_size: int = 1,
        dp_size: int = 1,
        pcp_size: int = 1,
    ) -> AscendW4A8DynamicFusedMoEMethod:
        mock_vllm_config = Mock()
        mock_vllm_config.quant_config = Mock(quant_description={"group_size": 0})
        mock_vllm_config.quant_config.get_name.return_value = ASCEND_QUANTIZATION_METHOD
        mock_vllm_config.parallel_config = Mock(
            enable_expert_parallel=enable_expert_parallel,
            enable_eplb=False,
            data_parallel_size=dp_size,
            prefill_context_parallel_size=pcp_size,
        )
        with (
            patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config", return_value=mock_vllm_config),
            patch(
                "vllm_ascend.quantization.methods.w4a8.w4a8.get_tensor_model_parallel_world_size",
                return_value=tp_size,
            ),
            patch("vllm_ascend.quantization.methods.w4a8.w4a8.get_mc2_group"),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            return AscendW4A8DynamicFusedMoEMethod()

    def test_tp_size_flattens_dp_and_pcp_when_ep_disabled(self):
        ep_true = self._build_method(enable_expert_parallel=True, tp_size=2, dp_size=4, pcp_size=2)
        self.assertEqual(ep_true.tp_size, 1)

        ep_false_dp2 = self._build_method(enable_expert_parallel=False, tp_size=1, dp_size=2, pcp_size=1)
        self.assertEqual(ep_false_dp2.tp_size, 2)
        params = ep_false_dp2.get_dynamic_quant_param(8, 56, 16, torch.bfloat16)
        self.assertEqual(params["w2_scale_bias"].shape, (8, 16, 8))

        ep_false_dp_tp_pcp = self._build_method(enable_expert_parallel=False, tp_size=2, dp_size=2, pcp_size=2)
        self.assertEqual(ep_false_dp_tp_pcp.tp_size, 8)

        with self.assertRaisesRegex(ValueError, "moe part tp>16"):
            self._build_method(enable_expert_parallel=False, tp_size=2, dp_size=16, pcp_size=1)

        with self.assertRaisesRegex(ValueError, "must divide 16"):
            self._build_method(enable_expert_parallel=False, tp_size=1, dp_size=3, pcp_size=1)

    def test_supports_fused_activation_disables_fused_silu_when_moe_tp_gt_1(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        with patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.enable_fusion_gmmswigluquant",
            return_value=True,
        ):
            ep_true = self._build_method(enable_expert_parallel=True, tp_size=2, dp_size=2)
            self.assertTrue(ep_true.supports_fused_activation(MoEActivation.SILU))

            dp1_ep_false = self._build_method(enable_expert_parallel=False, tp_size=1, dp_size=1)
            self.assertTrue(dp1_ep_false.supports_fused_activation(MoEActivation.SILU))

            dp2_ep_false = self._build_method(enable_expert_parallel=False, tp_size=1, dp_size=2)
            self.assertFalse(dp2_ep_false.supports_fused_activation(MoEActivation.SILU))
            self.assertFalse(dp2_ep_false.supports_fused_activation("silu"))
