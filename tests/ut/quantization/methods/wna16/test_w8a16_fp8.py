from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.methods.wna16.w8a16_fp8 import AscendW8A16FP8FusedMoEMethod, AscendW8A16FP8LinearMethod


class TestAscendW8A16FP8LinearMethod(TestBase):
    input_size = 128
    output_size = 256

    def setUp(self):
        vllm_patcher = patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.get_current_vllm_config")
        vllm_patcher.start().return_value = create_mock_vllm_config()
        self.addCleanup(vllm_patcher.stop)
        hardware_patcher = patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.get_current_hardware_profile")
        self.hardware = hardware_patcher.start().return_value
        self.addCleanup(hardware_patcher.stop)
        self.hardware.supports_weight_format.return_value = True
        self.scheme = AscendW8A16FP8LinearMethod()

    def test_rejects_unsupported_fp8_hardware(self):
        self.hardware.supports_weight_format.return_value = False
        with self.assertRaisesRegex(NotImplementedError, "FP8 weight matmul"):
            AscendW8A16FP8LinearMethod()

    def test_get_weight(self):
        result = self.scheme.get_weight(self.input_size, self.output_size, torch.bfloat16)
        self.assertEqual(result["weight"].dtype, torch.float8_e4m3fn)
        self.assertEqual(result["weight"].shape, (self.output_size, self.input_size))
        self.assertEqual(len(result), 1)

    def test_get_perchannel_param_matches_modelslim_contract(self):
        for output_size in (128, 256):
            result = self.scheme.get_perchannel_param(output_size, torch.bfloat16)
            self.assertEqual(result["weight_scale"].shape, (output_size, 1))
            self.assertEqual(result["weight_scale"].dtype, torch.float32)
            self.assertEqual(len(result), 1)

    def test_process_weights_transposes_and_flattens_scales(self):
        layer = nn.Module()
        layer.weight = nn.Parameter(
            torch.empty(self.output_size, self.input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.weight_scale = nn.Parameter(
            torch.ones(self.output_size, 1, dtype=torch.float32),
            requires_grad=False,
        )

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.shape, (self.input_size, self.output_size))
        self.assertTrue(layer.weight.data.is_contiguous())
        self.assertEqual(layer.weight_scale.shape, (self.output_size,))
        self.assertEqual(layer.weight_scale.dtype, torch.bfloat16)

    @patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.torch_npu")
    def test_apply_antiquant_matmul_without_offset(self, mock_npu):
        layer = nn.Module()
        layer.weight = nn.Parameter(
            torch.empty(self.input_size, self.output_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.weight_scale = nn.Parameter(torch.ones(self.output_size, dtype=torch.bfloat16), requires_grad=False)
        x = torch.randn(4, self.input_size, dtype=torch.bfloat16)
        expected = torch.randn(4, self.output_size, dtype=torch.bfloat16)
        mock_npu.npu_weight_quant_batchmatmul.return_value = expected

        output = self.scheme.apply(layer, x)

        self.assertTrue(torch.equal(output, expected))
        mock_npu.npu_weight_quant_batchmatmul.assert_called_once()
        call_kwargs = mock_npu.npu_weight_quant_batchmatmul.call_args.kwargs
        self.assertNotIn("antiquant_offset", call_kwargs)
        self.assertIsNone(call_kwargs["bias"])


class TestAscendW8A16FP8MoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256

    def setUp(self):
        vllm_patcher = patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.get_current_vllm_config")
        vllm_patcher.start().return_value = create_mock_vllm_config()
        self.addCleanup(vllm_patcher.stop)
        hardware_patcher = patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.get_current_hardware_profile")
        self.hardware = hardware_patcher.start().return_value
        self.addCleanup(hardware_patcher.stop)
        self.hardware.supports_weight_format.return_value = True
        megamoe_patcher = patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.use_cann_megamoe", return_value=False)
        megamoe_patcher.start()
        self.addCleanup(megamoe_patcher.stop)
        self.scheme = AscendW8A16FP8FusedMoEMethod()

    def build_layer(self, *, processed=False, scale_dtype=torch.bfloat16):
        layer = nn.Module()
        w13_shape = (
            (self.num_experts, self.hidden_size, 2 * self.intermediate_size)
            if processed
            else (self.num_experts, 2 * self.intermediate_size, self.hidden_size)
        )
        w2_shape = (
            (self.num_experts, self.intermediate_size, self.hidden_size)
            if processed
            else (self.num_experts, self.hidden_size, self.intermediate_size)
        )
        w13_scale_shape: tuple[int, ...] = (self.num_experts, 2 * self.intermediate_size)
        w2_scale_shape: tuple[int, ...] = (self.num_experts, self.hidden_size)
        if not processed:
            w13_scale_shape += (1,)
            w2_scale_shape += (1,)
            scale_dtype = torch.float32
        for name, weight_shape in (("w13_weight", w13_shape), ("w2_weight", w2_shape)):
            setattr(
                layer,
                name,
                nn.Parameter(torch.empty(weight_shape, dtype=torch.float8_e4m3fn), requires_grad=False),
            )
        for name, scale_shape in (("w13_weight_scale", w13_scale_shape), ("w2_weight_scale", w2_scale_shape)):
            setattr(
                layer,
                name,
                nn.Parameter(torch.ones(scale_shape, dtype=scale_dtype), requires_grad=False),
            )
        return layer

    def test_rejects_unsupported_fp8_hardware(self):
        self.hardware.supports_weight_format.return_value = False
        with self.assertRaisesRegex(NotImplementedError, "FP8 weight matmul"):
            AscendW8A16FP8FusedMoEMethod()

    @patch("vllm_ascend.quantization.methods.wna16.w8a16_fp8.use_cann_megamoe", return_value=True)
    def test_rejects_cann_megamoe(self, mock_megamoe):
        with self.assertRaisesRegex(NotImplementedError, "CANN MegaMoe"):
            AscendW8A16FP8FusedMoEMethod()

    def test_get_weight(self):
        result = self.scheme.get_weight(self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
        self.assertEqual(result["w13_weight"].dtype, torch.float8_e4m3fn)
        self.assertEqual(result["w2_weight"].dtype, torch.float8_e4m3fn)
        self.assertEqual(
            result["w13_weight"].shape,
            (self.num_experts, 2 * self.intermediate_size, self.hidden_size),
        )
        self.assertEqual(
            result["w2_weight"].shape,
            (self.num_experts, self.hidden_size, self.intermediate_size),
        )

    def test_get_dynamic_quant_param(self):
        result = self.scheme.get_dynamic_quant_param(
            self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
        )
        self.assertEqual(result["w13_weight_scale"].shape, (self.num_experts, 2 * self.intermediate_size, 1))
        self.assertEqual(result["w2_weight_scale"].shape, (self.num_experts, self.hidden_size, 1))
        self.assertEqual(result["w13_weight_scale"].dtype, torch.float32)
        self.assertEqual(result["w2_weight_scale"].dtype, torch.float32)

    def test_process_weights_transposes_weights(self):
        layer = self.build_layer()
        w13_data_ptr = layer.w13_weight.data_ptr()
        w2_data_ptr = layer.w2_weight.data_ptr()

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(
            layer.w13_weight.shape,
            (self.num_experts, self.hidden_size, 2 * self.intermediate_size),
        )
        self.assertEqual(
            layer.w2_weight.shape,
            (self.num_experts, self.intermediate_size, self.hidden_size),
        )
        self.assertEqual(layer.w13_weight_scale.shape, (self.num_experts, 2 * self.intermediate_size))
        self.assertEqual(layer.w2_weight_scale.shape, (self.num_experts, self.hidden_size))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.bfloat16)
        self.assertEqual(layer.w2_weight_scale.dtype, torch.bfloat16)
        # The MoE weights must keep their transposed strides: CANN derives
        # transposeWeight=True from them for the weight-only FP8 grouped
        # matmul. A contiguous copy would clear that metadata and make
        # aclnnGroupedMatmulV5 reject the call.
        self.assertFalse(layer.w13_weight.is_contiguous())
        self.assertFalse(layer.w2_weight.is_contiguous())
        self.assertEqual(layer.w13_weight.data_ptr(), w13_data_ptr)
        self.assertEqual(layer.w2_weight.data_ptr(), w2_data_ptr)
        self.assertTrue(layer.w13_weight_scale.is_contiguous())
        self.assertTrue(layer.w2_weight_scale.is_contiguous())

    @patch("vllm_ascend.quantization.methods.wna16.base.dispose_tensor")
    @patch("vllm_ascend.quantization.methods.wna16.base.torch_npu")
    def test_apply_gmm1_uses_activation_dtype(self, mock_npu, mock_dispose):
        layer = self.build_layer(processed=True, scale_dtype=torch.float16)
        mlp_compute_input = Mock()
        mlp_compute_input.layer = layer
        mlp_compute_input.hidden_states = torch.randn(4, self.hidden_size, dtype=torch.bfloat16)
        expected = torch.randn(4, 2 * self.intermediate_size, dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.return_value = [expected]

        output = self.scheme.apply_gmm1(mlp_compute_input)

        self.assertIs(output, expected)
        call_kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertEqual(call_kwargs["output_dtype"], torch.bfloat16)
        mock_dispose.assert_called_once_with(mlp_compute_input.hidden_states)

    @patch("vllm_ascend.quantization.methods.wna16.base._EXTRA_CTX")
    def test_apply_full_params(self, mock_ctx):
        tokens = 4
        layer = self.build_layer(processed=True)
        x = torch.randn(tokens, self.hidden_size, dtype=torch.bfloat16)
        topk_weights = torch.randn(tokens, 2)
        topk_ids = torch.randint(0, self.num_experts, (tokens, 2))
        layer.activation = "silu"
        layer.ascend_pertoken_scale = None
        layer.apply_router_weight_on_input = False
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = None
        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, self.hidden_size)
        mock_ctx.moe_comm_method = mock_comm

        self.scheme.apply(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )

        mock_comm.fused_experts.assert_called_once()
        fused_experts_input = mock_comm.fused_experts.call_args.kwargs["fused_experts_input"]
        self.assertEqual(fused_experts_input.quant.quant_type, self.scheme.quant_type)
        self.assertIs(fused_experts_input.layer, layer)
        quant_method = mock_comm.fused_experts.call_args.kwargs["quant_method"]
        self.assertIs(quant_method, self.scheme)
