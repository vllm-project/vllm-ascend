from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn as nn
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.linear import RowParallelLinear

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import (
    AscendW4A4MXFP4DynamicFusedMoEMethod,
    AscendW4A4MXFP4DynamicLinearMethod,
    _rename_packed_weight_parameter,
)
from vllm_ascend.utils import COMPRESSED_TENSORS_METHOD


class TestAscendW4A4MXFP4LinearMethod(TestBase):
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile")
        mx_profile.start().return_value.supports_weight_format.return_value = True
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW4A4MXFP4DynamicLinearMethod()

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def test_get_weight_various_input_sizes(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        for input_size in [64, 128, 256, 512]:
            result = self.scheme.get_weight(input_size, 128, torch.bfloat16)
            self.assertEqual(result["weight"].shape, (128, input_size // 2))
            self.assertEqual(result["weight"].dtype, torch.uint8)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def test_get_weight_compressed_tensors(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mock_vllm.return_value.quant_config.get_name.return_value = COMPRESSED_TENSORS_METHOD
        result = self.scheme.get_weight(128, 128, torch.bfloat16)
        self.assertIn("weight_packed", result)
        self.assertNotIn("weight", result)

    def test_rename_packed_weight_parameter(self):
        layer = nn.Module()
        layer.weight_packed = nn.Parameter(torch.empty(2, 2), requires_grad=False)
        _rename_packed_weight_parameter(layer, "weight")
        self.assertTrue(hasattr(layer, "weight"))
        self.assertFalse(hasattr(layer, "weight_packed"))

    def test_get_pergroup_param_based_on_group_size(self):
        group_sizes = [16, 32, 64]
        for gs in group_sizes:
            self.scheme.group_size = gs
            result = self.scheme.get_pergroup_param(256, 128, torch.bfloat16)
            self.assertEqual(result["weight_scale"].shape, (128, 256 // gs))
            self.assertEqual(result["weight_scale"].dtype, torch.uint8)

    def test_process_weights_after_loading_transposes(self):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randint(0, 255, (128, 128), dtype=torch.uint8), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, (128, 128))
        self.assertEqual(layer.weight_scale.shape[0], 4)

    @patch("vllm_ascend.utils._should_trans_nz", return_value=True)
    @patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
    def test_process_weights_preserves_unaligned_tp_group_phase(self, mock_cast, mock_should_trans_nz):
        layer = RowParallelLinear.__new__(RowParallelLinear)
        nn.Module.__init__(layer)
        original_weight = torch.randint(1, 255, (2, 264), dtype=torch.uint8)
        layer.weight = nn.Parameter(original_weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(1, 255, (2, 17), dtype=torch.uint8), requires_grad=False)
        layer.tp_rank = 3
        layer.input_size_per_partition = 528

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.mxfp4_tp_padding, (16, 0))
        self.assertEqual(layer.weight.shape, (272, 2))
        torch.testing.assert_close(layer.weight[:8], torch.zeros(8, 2, dtype=torch.uint8))
        torch.testing.assert_close(layer.weight[8:], original_weight.transpose(0, 1))
        # W4A4 stays in ND even when NZ conversion is enabled globally.
        mock_cast.assert_not_called()
        self.assertFalse(layer.weight.data.is_contiguous())
        self.assertFalse(layer.weight_scale.data.is_contiguous())

    @patch("vllm_ascend.utils._should_trans_nz", return_value=False)
    def test_process_weights_nz_disabled_keeps_pre_nz_layout(self, mock_should_trans_nz):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randint(0, 255, (128, 128), dtype=torch.uint8), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, (128, 128))
        self.assertEqual(layer.weight_scale.shape[0], 4)
        self.assertFalse(layer.weight.data.is_contiguous())
        self.assertFalse(layer.weight_scale.data.is_contiguous())

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu")
    def test_apply_3d_input(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.randint(0, 255, (32, 4), dtype=torch.uint8),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 1, 128)
        layer = MagicMock()
        layer.weight = MagicMock(data=torch.randint(0, 255, (128, 128), dtype=torch.uint8))
        layer.weight_scale = MagicMock(data=torch.randint(0, 255, (4, 128, 2), dtype=torch.uint8))
        x = torch.randn(32, 1, 256, dtype=torch.bfloat16)
        with patch.object(self.scheme, "group_size", 32):
            output = self.scheme.apply(layer, x)
        self.assertEqual(output.shape[0], 32)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu")
    def test_apply_pads_activation_with_weight_group_phase(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (torch.empty(2, 272, dtype=torch.uint8), torch.empty(2, 17))
        mock_npu.npu_quant_matmul.return_value = torch.empty(2, 4)
        layer = MagicMock()
        layer.mxfp4_tp_padding = (16, 0)
        x = torch.randn(2, 528)

        self.scheme.apply(layer, x)

        padded_x = mock_npu.npu_dynamic_mx_quant.call_args.args[0]
        self.assertEqual(padded_x.shape, (2, 544))
        torch.testing.assert_close(padded_x[:, :16], torch.zeros(2, 16))
        torch.testing.assert_close(padded_x[:, 16:], x)

    @patch("vllm.forward_context.is_forward_context_available", return_value=False)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    @patch("torch_npu.npu_dynamic_mx_quant", return_value=(torch.empty(2, 64), torch.empty(2, 4)))
    def test_quantize_input_uses_cached_fp4_scale_alg(self, mock_mx_quant, _mock_profile, _mock_fc):
        config = create_mock_vllm_config()
        config.model_config.architectures = ["MiniMaxM3SparseForCausalLM"]
        with set_current_vllm_config(config):
            scheme = AscendW4A4MXFP4DynamicLinearMethod()
        layer = MagicMock(mxfp4_tp_padding=(0, 0))
        with set_current_vllm_config(None):
            scheme._quantize_input(layer, torch.randn(2, 128))
        self.assertEqual(mock_mx_quant.call_args.kwargs["scale_alg"], 2)


class TestAscendW4A4MXFP4MoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile")
        mx_profile.start().return_value.supports_weight_format.return_value = True
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW4A4MXFP4DynamicFusedMoEMethod()

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def test_get_weight_static_method(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        result = self.scheme.get_weight(self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
        self.assertEqual(result["w13_weight"].dtype, torch.uint8)
        self.assertEqual(result["w2_weight"].dtype, torch.uint8)
        self.assertEqual(
            result["w13_weight"].shape, (self.num_experts, 2 * self.intermediate_size, self.hidden_size // 2)
        )
        self.assertEqual(result["w2_weight"].shape, (self.num_experts, self.hidden_size, self.intermediate_size // 2))

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def test_get_weight_compressed_tensors(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mock_vllm.return_value.quant_config.get_name.return_value = COMPRESSED_TENSORS_METHOD
        result = self.scheme.get_weight(self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
        self.assertIn("w13_weight_packed", result)
        self.assertIn("w2_weight_packed", result)
        self.assertNotIn("w13_weight", result)
        self.assertNotIn("w2_weight", result)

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

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.use_cann_megamoe", return_value=True)
    @patch(
        "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu.npu_format_cast",
        side_effect=lambda weight, _fmt, **_kwargs: weight.clone(),
    )
    # The w2 experts go through the shared FP4 recipe, which casts in its own
    # module and reads torch_npu's FP4 enum there.
    @patch("vllm_ascend.quantization.nz.torch_npu")
    def test_megamoe_uses_semantic_e8m0_scale_dtype(self, mock_nz_npu, _mock_cast, _mock_use_megamoe, mock_vllm):
        mock_nz_npu.npu_format_cast.side_effect = lambda weight, _fmt, **_kwargs: weight.clone()
        mock_vllm.return_value = create_mock_vllm_config()
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(
            torch.randint(
                0,
                255,
                (self.num_experts, 2 * self.intermediate_size, self.hidden_size // 2),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.w2_weight = nn.Parameter(
            torch.randint(0, 255, (self.num_experts, self.hidden_size, self.intermediate_size // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (self.num_experts, 2 * self.intermediate_size, 4), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight_scale = nn.Parameter(
            torch.randint(0, 255, (self.num_experts, self.hidden_size, 8), dtype=torch.uint8),
            requires_grad=False,
        )
        original_scales = (layer.w13_weight_scale.detach().clone(), layer.w2_weight_scale.detach().clone())

        self.scheme.process_weights_after_loading(layer)

        scale_lists = (
            layer.cann_mega_moe_w13_weight_scale_list,
            layer.cann_mega_moe_w2_weight_scale_list,
        )
        for original, expert_scales in zip(original_scales, scale_lists):
            for expert_scale, expected in zip(expert_scales, original.unbind(0)):
                expected = expected.reshape(expected.shape[0], -1, 2)
                self.assertEqual(expert_scale.dtype, torch.float8_e8m0fnu)
                torch.testing.assert_close(expert_scale.view(torch.uint8), expected, rtol=0, atol=0)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.use_cann_megamoe", return_value=False)
    def test_process_weights_transposes_weights(self, mock_use_cann_megamoe, mock_vllm):
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 256, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 256, 4), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(torch.randint(0, 255, (8, 128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.shape, (8, 64, 256))
        self.assertEqual(layer.w13_weight_scale.shape, (8, 2, 256, 2))

        weight_views = self.scheme.get_eplb_weight_views(layer)
        self.assertTrue(self.scheme.supports_eplb)
        self.assertEqual(len(weight_views), 4)
        for source, weight_view in zip(
            [layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale],
            weight_views,
        ):
            self.assertTrue(weight_view.is_contiguous())
            self.assertEqual(weight_view.shape[0], self.num_experts)
            self.assertEqual(weight_view.untyped_storage().data_ptr(), source.untyped_storage().data_ptr())

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.use_cann_megamoe", return_value=False)
    def test_process_weights_pads_odd_scale_groups(self, mock_use_cann_megamoe, mock_vllm):
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 256, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 256, 11), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 128, 11), dtype=torch.uint8), requires_grad=False
        )
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight_scale.shape, (8, 6, 256, 2))
        self.assertEqual(layer.w2_weight_scale.shape, (8, 6, 128, 2))

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4._EXTRA_CTX")
    def test_apply_full_params(self, mock_ctx, mock_npu):
        tokens = 4
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 64, 256), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 64, 128, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 128, 64, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.swiglu_limit = 0.0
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

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu")
    def test_apply_gmm1_passes_mxfp4_dtypes(self, mock_npu):
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 64, 256), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 64, 128, 2), dtype=torch.uint8), requires_grad=False
        )
        mock_npu.float4_e2m1fn_x2 = torch.uint8
        mock_npu.float8_e8m0fnu = torch.uint8
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (4, self.hidden_size), dtype=torch.uint8),
            torch.randint(0, 255, (4, 4), dtype=torch.uint8),
        )
        mock_npu.npu_grouped_matmul.return_value = [torch.randn(4, self.intermediate_size, dtype=torch.bfloat16)]
        mlp_compute_input = Mock()
        mlp_compute_input.hidden_states = torch.randn(4, self.hidden_size, dtype=torch.bfloat16)
        mlp_compute_input.dynamic_scale = None
        mlp_compute_input.layer = layer
        mlp_compute_input.group_list = torch.tensor([4], dtype=torch.int64)
        mlp_compute_input.group_list_type = 0

        self.scheme.apply_gmm1(mlp_compute_input)

        kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertEqual(kwargs["x_dtype"], mock_npu.float4_e2m1fn_x2)
        self.assertEqual(kwargs["weight_dtype"], mock_npu.float4_e2m1fn_x2)

    def _run_gmm1_releases_requantized_input_before_operator(self, fused):
        raw_hidden_states = torch.randn(4, self.hidden_size, dtype=torch.bfloat16)
        quantized_hidden_states = torch.randint(0, 255, (4, self.hidden_size), dtype=torch.uint8)
        mlp_compute_input = MagicMock(
            hidden_states=raw_hidden_states,
            dynamic_scale=None,
            layer=MagicMock(),
            group_list=torch.tensor([4], dtype=torch.int64),
            group_list_type=0,
        )
        events = []

        def grouped_matmul(**_kwargs):
            events.append("gmm")
            if fused:
                return torch.randn(4, self.intermediate_size), torch.ones(4)
            return [torch.randn(4, self.intermediate_size, dtype=torch.bfloat16)]

        def quantize_hidden_states(*_args, **_kwargs):
            events.append("quantize")
            return quantized_hidden_states, torch.ones(4)

        def dispose_raw_hidden_states(tensor):
            self.assertIs(tensor, raw_hidden_states)
            events.append("dispose")

        operator = "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4." + (
            "torch_npu.npu_grouped_matmul_swiglu_quant_v2" if fused else "torch_npu.npu_grouped_matmul"
        )
        with (
            patch.object(
                self.scheme,
                "_quant_hidden_states",
                side_effect=quantize_hidden_states,
            ),
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.dispose_tensor",
                side_effect=dispose_raw_hidden_states,
            ) as mock_dispose,
            patch(operator, side_effect=grouped_matmul),
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.maybe_normalize_mxfp_scale_layout",
                side_effect=lambda scale: scale,
            ),
        ):
            if fused:
                self.scheme.apply_gmm1_act_quant(mlp_compute_input)
            else:
                self.scheme.apply_gmm1(mlp_compute_input)

        mock_dispose.assert_called_once_with(raw_hidden_states)
        self.assertEqual(events, ["quantize", "dispose", "gmm"])

    def test_gmm1_releases_requantized_input_before_operator(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                self._run_gmm1_releases_requantized_input_before_operator(fused)

    def _run_gmm1_keeps_dispatch_quantized_input_until_operator(self, fused):
        hidden_states = torch.randint(0, 255, (4, self.hidden_size), dtype=torch.uint8)
        dynamic_scale = torch.ones(4)
        mlp_compute_input = MagicMock(
            hidden_states=hidden_states,
            dynamic_scale=dynamic_scale,
            layer=MagicMock(),
            group_list=torch.tensor([4], dtype=torch.int64),
            group_list_type=0,
        )
        events = []

        def grouped_matmul(**_kwargs):
            events.append("gmm")
            if fused:
                return torch.randn(4, self.intermediate_size), torch.ones(4)
            return [torch.randn(4, self.intermediate_size, dtype=torch.bfloat16)]

        def dispose_hidden_states(tensor):
            self.assertIs(tensor, hidden_states)
            events.append("dispose")

        operator = "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4." + (
            "torch_npu.npu_grouped_matmul_swiglu_quant_v2" if fused else "torch_npu.npu_grouped_matmul"
        )
        with (
            patch.object(self.scheme, "_quant_hidden_states", return_value=(hidden_states, dynamic_scale)),
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.dispose_tensor",
                side_effect=dispose_hidden_states,
            ) as mock_dispose,
            patch(operator, side_effect=grouped_matmul),
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.maybe_normalize_mxfp_scale_layout",
                side_effect=lambda scale: scale,
            ),
        ):
            if fused:
                self.scheme.apply_gmm1_act_quant(mlp_compute_input)
            else:
                self.scheme.apply_gmm1(mlp_compute_input)

        mock_dispose.assert_called_once_with(hidden_states)
        self.assertEqual(events, ["gmm", "dispose"])

    def test_gmm1_keeps_dispatch_quantized_input_until_operator(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                self._run_gmm1_keeps_dispatch_quantized_input_until_operator(fused)

    @patch("vllm.forward_context.is_forward_context_available", return_value=False)
    @patch(
        "vllm_ascend.quantization.utils.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_moe_quant_paths_use_cached_fp4_scale_alg(self, _mock_profile, _mock_fc):
        config = create_mock_vllm_config()
        config.model_config.architectures = ["MiniMaxM3SparseForCausalLM"]
        with set_current_vllm_config(config):
            scheme = AscendW4A4MXFP4DynamicFusedMoEMethod()

        hidden_states = torch.randn(4, self.hidden_size, dtype=torch.bfloat16)
        quantized = torch.empty(4, self.hidden_size // 2, dtype=torch.uint8)
        scale = torch.empty(4, self.hidden_size // 32, dtype=torch.uint8)
        mlp_compute_input = MagicMock(
            hidden_states=hidden_states,
            dynamic_scale=None,
            layer=MagicMock(),
            group_list=torch.tensor([4], dtype=torch.int64),
            group_list_type=0,
        )
        with (
            set_current_vllm_config(None),
            patch("torch_npu.npu_dynamic_mx_quant", return_value=(quantized, scale)) as mock_mx_quant,
            patch("torch_npu.npu_grouped_matmul", return_value=[hidden_states]),
            patch("torch_npu.npu_grouped_matmul_swiglu_quant_v2", return_value=(quantized, scale)),
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.dispose_tensor"),
        ):
            scheme.apply_gmm1(mlp_compute_input)
            scheme.apply_gmm1_act_quant(mlp_compute_input)
            scheme.apply_act_quant(mlp_compute_input, hidden_states)

        self.assertEqual(mock_mx_quant.call_count, 3)
        self.assertTrue(all(call.kwargs["scale_alg"] == 2 for call in mock_mx_quant.call_args_list))
