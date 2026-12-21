from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.methods.wna16.w4a16_mxfp4 import (
    AscendW4A16MXFP4FusedMoEMethod,
    unpack_uint8_to_fp4_return_float32,
)


def test_unpack_mxfp4_all_byte_values():
    magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    values = torch.cat((magnitudes, -magnitudes))
    packed = torch.arange(256, dtype=torch.uint8).reshape(2, 8, 16).transpose(1, 2)
    expected = torch.empty((2, 16, 16), dtype=torch.float32)
    expected[..., 0::2] = values[(packed & 0x0F).long()]
    expected[..., 1::2] = values[(packed >> 4).long()]

    actual = unpack_uint8_to_fp4_return_float32(packed)
    assert actual.dtype == torch.float32
    # Compare bits to distinguish the two signed zeros.
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_unpack_mxfp4_empty_experts():
    packed = torch.empty((0, 16, 8), dtype=torch.uint8)
    assert unpack_uint8_to_fp4_return_float32(packed).shape == (0, 16, 16)


class TestAscendW4A16MXFP4MoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256

    @patch("vllm_ascend.quantization.methods.wna16.w4a16_mxfp4.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile")
        mx_profile.start().return_value.supports_weight_format.return_value = True
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW4A16MXFP4FusedMoEMethod()

    def test_get_weight_static_method(self):
        result = self.scheme.get_weight(self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
        self.assertEqual(result["w13_weight"].dtype, torch.uint8)
        self.assertEqual(result["w2_weight"].dtype, torch.uint8)
        self.assertEqual(
            result["w13_weight"].shape, (self.num_experts, 2 * self.intermediate_size, self.hidden_size // 2)
        )
        self.assertEqual(result["w2_weight"].shape, (self.num_experts, self.hidden_size, self.intermediate_size // 2))

    def test_get_dynamic_quant_param_based_on_group_size(self):
        group_sizes = [16, 32, 64]
        for gs in group_sizes:
            self.scheme.group_size = gs
            result = self.scheme.get_dynamic_quant_param(
                self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
            )
            self.assertEqual(result["w13_weight_scale"].shape[2], self.hidden_size // gs)
            self.assertEqual(result["w13_weight_scale"].dtype, torch.uint8)
            self.assertEqual(result["w2_weight_scale"].dtype, torch.uint8)

    @patch("vllm_ascend.quantization.nz.torch_npu")
    @patch("vllm_ascend.quantization.methods.wna16.w4a16_mxfp4.torch_npu")
    def test_process_weights_transposes_weights(self, mock_torch_npu, mock_nz_npu):
        # The BF16 recipe performs the cast in the shared nz module.
        mock_nz_npu.npu_format_cast.side_effect = lambda x, *args, **kwargs: x
        mock_torch_npu.npu_convert_weight_to_int4pack.side_effect = lambda x: x

        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 256, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 256, 4), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(torch.randint(0, 255, (8, 128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.shape, (8, 128, 256))
        self.assertEqual(layer.w13_weight_scale.shape, (8, 4, 256))
        self.assertEqual(layer.w2_weight.shape, (8, 256, 128))
        self.assertEqual(layer.w2_weight_scale.shape, (8, 8, 128))

    @patch("vllm_ascend.quantization.methods.wna16.w4a16_mxfp4.torch_npu")
    @patch("vllm_ascend.quantization.methods.wna16.w4a16_mxfp4._EXTRA_CTX")
    def test_apply_full_params(self, mock_ctx, mock_npu):
        tokens = 4
        layer = nn.Module()
        layer.swiglu_limit = 0.0
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 64, 256), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 64, 128, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 128, 64, 2), dtype=torch.uint8), requires_grad=False
        )
        x = torch.randn(tokens, self.hidden_size, dtype=torch.bfloat16)
        topk_weights = torch.randn(tokens, 2)
        topk_ids = torch.randint(0, self.num_experts, (tokens, 2))
        layer.activation = "silu"
        layer.ascend_pertoken_scale = torch.randn(tokens)
        layer.apply_router_weight_on_input = True
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = None
        layer.swiglu_alpha = 1.0
        layer.swiglu_beta = 0.0
        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, self.hidden_size)
        mock_ctx.moe_comm_method = mock_comm
        mock_ctx.moe_comm_type = Mock()
        self.scheme.apply(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        mock_comm.fused_experts.assert_called_once()
