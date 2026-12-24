from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn as nn
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import RowParallelLinear

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.methods.base import AscendMoEScheme
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import (
    AscendW4A4MXFP4DynamicFusedMoEMethod,
    AscendW4A4MXFP4DynamicLinearMethod,
    _rename_packed_weight_parameter,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import (
    DynamicMXQuantScaleAlg,
    get_dynamic_mx_quant_round_mode,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, COMPRESSED_TENSORS_METHOD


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

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def test_quantize_input_round_mode_config(self, mock_vllm, mock_npu):
        mock_npu.float4_e2m1fn_x2 = "float4_e2m1fn_x2"
        mock_npu.npu_dynamic_mx_quant.return_value = (torch.empty(2, 16, dtype=torch.uint8), torch.empty(2, 1))
        layer = MagicMock()
        layer.mxfp4_tp_padding = (0, 0)
        x = torch.randn(2, 32, dtype=torch.bfloat16)

        # Default keeps "round" for backward compatibility.
        cfg_default = create_mock_vllm_config()
        cfg_default.additional_config = {}
        mock_vllm.return_value = cfg_default
        scheme_default = AscendW4A4MXFP4DynamicLinearMethod()
        scheme_default._quantize_input(layer, x)
        self.assertEqual(mock_npu.npu_dynamic_mx_quant.call_args.kwargs["round_mode"], "round")

        # Configurable via quant_description["round_mode"] = "rint".
        cfg_desc = create_mock_vllm_config()
        cfg_desc.quant_config.quant_description["round_mode"] = "rint"
        mock_vllm.return_value = cfg_desc
        scheme_rint = AscendW4A4MXFP4DynamicLinearMethod()
        scheme_rint._quantize_input(layer, x)
        self.assertEqual(mock_npu.npu_dynamic_mx_quant.call_args.kwargs["round_mode"], "rint")

        # Configurable via additional_config["mxfp4_round_mode"] = "rint" (e.g. compressed-tensors).
        cfg_add = create_mock_vllm_config()
        cfg_add.additional_config = {"mxfp4_round_mode": "rint"}
        mock_vllm.return_value = cfg_add
        scheme_add = AscendW4A4MXFP4DynamicLinearMethod()
        scheme_add._quantize_input(layer, x)
        self.assertEqual(mock_npu.npu_dynamic_mx_quant.call_args.kwargs["round_mode"], "rint")

        # Invalid round_mode raises ValueError.
        cfg_bad = create_mock_vllm_config()
        cfg_bad.quant_config.quant_description["round_mode"] = "invalid_mode"
        with self.assertRaises(ValueError):
            get_dynamic_mx_quant_round_mode(cfg_bad)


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
    def test_megamoe_exposes_runtime_weights_to_eplb(self, mock_nz_npu, _mock_cast, _mock_use_megamoe, mock_vllm):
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

        w13, w2, w13_scale, w2_scale = self.scheme.get_eplb_weight_views(layer)
        self.assertIs(w13, layer.cann_mega_moe_w13_weight_list)
        self.assertIs(w2[0], layer.cann_mega_moe_w2_weight_list[0])
        self.assertIs(w13_scale, scale_lists[0])
        self.assertIs(w2_scale, scale_lists[1])
        self.assertEqual(w2.nz_cast_spec.cast_kwargs(), mock_nz_npu.npu_format_cast.call_args.kwargs)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.use_cann_megamoe", return_value=False)
    def test_process_weights_transposes_weights(self, mock_use_cann_megamoe, mock_vllm):
        mock_vllm.return_value.parallel_config.enable_eplb = True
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

        # The shared activation quantizer resolves torch_npu in the base module.
        with patch("vllm_ascend.quantization.methods.base.torch_npu", mock_npu):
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

        def quantize_hidden_states(*_args):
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

    def _make_swiglu_oai_layer(
        self, *, num_experts: int = 8, n: int = 256, packed_k: int = 64, swiglu_limit: float = 7.0
    ):
        layer = nn.Module()
        layer.activation = MoEActivation.SWIGLUOAI_UNINTERLEAVE
        layer.moe_config = SimpleNamespace(swiglu_limit=swiglu_limit, swiglu_alpha=1.702, swiglu_beta=1.0)
        layer.w13_weight = nn.Parameter(
            torch.randint(0, 255, (num_experts, n, packed_k), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight = nn.Parameter(
            torch.randint(0, 255, (num_experts, 128, 128), dtype=torch.uint8), requires_grad=False
        )
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (num_experts, n, 2 * packed_k // 32), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(
            torch.randint(0, 255, (num_experts, 128, 8), dtype=torch.uint8), requires_grad=False
        )
        return layer

    def _make_swiglu_oai_vllm_config(self):
        config = create_mock_vllm_config()
        config.parallel_config.enable_eplb = False
        config.lora_config = None
        return config

    def test_gmm2_nz_before_transpose(self):
        module = AscendW4A4MXFP4DynamicFusedMoEMethod.__module__
        config = self._make_swiglu_oai_vllm_config()
        for mode, method, intermediate, expect_nz in (
            (0, "ascend", 128, False),
            (1, "ascend", 128, True),
            (2, COMPRESSED_TENSORS_METHOD, 128, True),
            (1, "ascend", 352, False),
        ):
            args = (2, intermediate, 128, torch.bfloat16)
            packed_k = intermediate // 2
            config.quant_config.get_name.return_value = method
            with (
                self.subTest(mode=mode, method=method, intermediate=intermediate),
                patch(f"{module}.get_current_vllm_config", return_value=config),
                patch(f"{module}.use_cann_megamoe", return_value=False),
                patch("vllm_ascend.utils.get_current_hardware_profile"),
                patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=mode)),
                patch("vllm_ascend.utils.torch_npu.npu_format_cast", side_effect=lambda w, fmt: w + 1) as cast,
            ):
                layer = nn.Module()
                params = self.scheme.get_weight(*args) | self.scheme.get_dynamic_quant_param(*args)
                for name, tensor in params.items():
                    setattr(layer, name, nn.Parameter(tensor.zero_(), requires_grad=False))
                self.scheme.process_weights_after_loading(layer)
                if expect_nz:
                    cast.assert_called_once()
                    weight, fmt = cast.call_args.args
                    self.assertEqual(weight.shape, (2, 128, packed_k))
                    self.assertEqual(fmt, ACL_FORMAT_FRACTAL_NZ)
                else:
                    cast.assert_not_called()
                self.assertEqual(layer.w2_weight.shape, (2, packed_k, 128))
                self.assertTrue(torch.all(layer.w2_weight == int(expect_nz)))
                self.assertEqual(layer.w2_weight.stride(), (128 * packed_k, 1, packed_k))
                self.assertEqual(layer.w2_weight_scale.shape, (2, (intermediate + 63) // 64, 128, 2))

    def test_swiglu_oai_fusion_falls_back_when_ineligible(self):
        cases: tuple[tuple[str, dict[str, Any], bool, DynamicMXQuantScaleAlg, bool], ...] = (
            ("zero_limit", {"swiglu_limit": 0.0}, False, DynamicMXQuantScaleAlg.CEIL, True),
            ("eplb", {}, True, DynamicMXQuantScaleAlg.CEIL, True),
            ("lora", {}, False, DynamicMXQuantScaleAlg.CEIL, True),
            ("non_ceil", {}, False, DynamicMXQuantScaleAlg.MAX_EXPONENT, True),
            ("no_custom_op", {}, False, DynamicMXQuantScaleAlg.CEIL, False),
            ("unaligned_n", {"n": 192, "packed_k": 64}, False, DynamicMXQuantScaleAlg.CEIL, True),
            ("unaligned_k", {"n": 256, "packed_k": 96}, False, DynamicMXQuantScaleAlg.CEIL, True),
            ("missing_moe_config_bare_layer_limit", {}, False, DynamicMXQuantScaleAlg.CEIL, True),
        )
        for name, layer_kwargs, enable_eplb, scale_alg, custom_op_enabled in cases:
            with self.subTest(case=name):
                layer = self._make_swiglu_oai_layer(**layer_kwargs)
                experts, n, packed_k = layer.w13_weight.shape
                if name == "missing_moe_config_bare_layer_limit":
                    layer.moe_config = None
                    layer.swiglu_limit = 7.0
                config = self._make_swiglu_oai_vllm_config()
                config.parallel_config.enable_eplb = enable_eplb
                if name == "lora":
                    config.lora_config = Mock()
                # Verify stale ready state is always cleared before checking the new layer.
                self.scheme._swiglu_oai_weight_ready = True
                with (
                    patch(
                        "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config", return_value=config
                    ),
                    patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.use_cann_megamoe", return_value=False),
                    patch(
                        "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
                        return_value=scale_alg,
                    ),
                    patch(
                        "vllm_ascend.quantization.utils.enable_custom_op",
                        return_value=custom_op_enabled,
                    ),
                    patch("vllm_ascend.quantization.nz.torch_npu.npu_format_cast") as mock_cast,
                    patch(
                        "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.maybe_trans_nz", side_effect=lambda w: w
                    ) as w2_cast,
                ):
                    self.scheme.process_weights_after_loading(layer)

                mock_cast.assert_not_called()
                # A global LoRA config disables W13 fusion but still allows standard W2 NZ.
                self.assertEqual(w2_cast.called, not enable_eplb)
                self.assertFalse(self.scheme._swiglu_oai_weight_ready)
                self.assertFalse(self.scheme.supports_fused_activation(MoEActivation.SWIGLUOAI_UNINTERLEAVE))
                self.assertEqual(layer.w13_weight.shape, (experts, packed_k, n))
                self.assertEqual(layer.w13_weight_scale.shape, (experts, packed_k // 32, n, 2))

    def test_swiglu_oai_fusion_prepares_weight_and_dispatches_op(self):
        layer = self._make_swiglu_oai_layer()
        config = self._make_swiglu_oai_vllm_config()
        with (
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config", return_value=config),
            patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile") as mock_profile,
        ):
            mock_profile.return_value.supports_weight_format.return_value = True
            scheme = AscendW4A4MXFP4DynamicFusedMoEMethod()

        # Calling the OAI fused path before weight preparation fails fast before touching inputs.
        unready_input = MagicMock(
            hidden_states=torch.empty((4, 64), dtype=torch.bfloat16),
            dynamic_scale=None,
            layer=layer,
            activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        )
        with (
            patch.object(scheme, "_quant_hidden_states") as mock_quant,
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.dispose_tensor") as mock_dispose,
        ):
            with self.assertRaises(RuntimeError):
                scheme.apply_gmm1_act_quant(unready_input)
            mock_quant.assert_not_called()
            mock_dispose.assert_not_called()

        with (
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config", return_value=config),
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.use_cann_megamoe", return_value=False),
            patch(
                "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
                return_value=DynamicMXQuantScaleAlg.CEIL,
            ),
            patch("vllm_ascend.quantization.utils.enable_custom_op", return_value=True),
            patch("vllm_ascend.utils._should_trans_nz", return_value=True),
            patch(
                "vllm_ascend.quantization.nz.torch_npu.npu_format_cast",
                side_effect=lambda weight, _fmt, **_kwargs: weight.clone(),
            ) as mock_cast,
        ):
            scheme.process_weights_after_loading(layer)

        w13_cast, w2_cast = mock_cast.call_args_list
        self.assertEqual(w13_cast.args[0].dtype, torch.int8)
        self.assertEqual(w13_cast.args[1], ACL_FORMAT_FRACTAL_NZ)
        self.assertEqual(w13_cast.kwargs, {"customize_dtype": torch.int8})
        self.assertEqual(w2_cast.args[0].dtype, torch.uint8)
        self.assertEqual(w2_cast.args[1], ACL_FORMAT_FRACTAL_NZ)
        self.assertEqual(w2_cast.kwargs, {})
        self.assertTrue(scheme._swiglu_oai_weight_ready)
        self.assertTrue(scheme.supports_fused_activation(MoEActivation.SWIGLUOAI_UNINTERLEAVE))
        self.assertEqual(layer.w13_weight.shape, (8, 256, 64))
        self.assertEqual(layer.w13_weight_scale.shape, (8, 256, 2, 2))

        for prequantized in (False, True):
            with self.subTest(prequantized=prequantized):
                self._assert_swiglu_oai_apply(scheme, layer, prequantized=prequantized)

    def _assert_swiglu_oai_apply(self, scheme, layer, prequantized: bool):
        raw_input = torch.randint(0, 255, (4, 64), dtype=torch.uint8)
        quant_input = raw_input if prequantized else torch.randint(0, 255, (4, 64), dtype=torch.uint8)
        pertoken_scale = torch.ones((4, 2, 2), dtype=torch.uint8)
        expected_out = torch.empty((4, 64), dtype=torch.uint8)
        expected_scale = torch.empty((4, 2, 2), dtype=torch.uint8)
        group_list = torch.tensor([4, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int64)
        mlp_compute_input = MagicMock(
            hidden_states=raw_input,
            dynamic_scale=pertoken_scale if prequantized else None,
            layer=layer,
            activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            group_list=group_list,
            group_list_type=0,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
        )
        events = []

        def run_fused_op(*_args):
            events.append("fused_op")
            return expected_out, expected_scale

        def record_dispose(tensor):
            self.assertIs(tensor, raw_input)
            events.append("dispose")

        fused_op = Mock(side_effect=run_fused_op)
        with (
            patch.object(scheme, "_quant_hidden_states", return_value=(quant_input, pertoken_scale)),
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.dispose_tensor", side_effect=record_dispose),
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.maybe_normalize_mxfp_scale_layout",
                side_effect=lambda scale: scale,
            ),
            patch.object(torch.ops._C_ascend, "gmm_swiglu_oai_mx_quant", create=True, new=fused_op),
        ):
            out, out_scale = scheme.apply_gmm1_act_quant(mlp_compute_input)

        self.assertIs(out, expected_out)
        self.assertIs(out_scale, expected_scale)
        fused_op.assert_called_once_with(
            quant_input,
            [layer.w13_weight],
            [layer.w13_weight_scale],
            pertoken_scale,
            group_list,
            0,
            7.0,
            1.702,
            1.0,
        )
        self.assertEqual(events, ["fused_op", "dispose"] if prequantized else ["dispose", "fused_op"])

    def test_quant_hidden_states_resolves_mx_scale_alg_and_reuses_scale(self):
        class _DummyFP8MoEScheme(AscendMoEScheme):
            quant_type = QuantType.W8A8MXFP
            act_quant_type = torch.float8_e4m3fn

            def get_weight(self, *args, **kwargs):
                return {}

            def get_dynamic_quant_param(self, *args, **kwargs):
                return {}

            def apply(self, *args, **kwargs):
                return torch.empty(0)

        fp8_scheme = _DummyFP8MoEScheme()
        x = torch.ones((4, 128), dtype=torch.bfloat16)
        raw_scale = torch.empty((4, 4), dtype=torch.uint8)
        cases = (
            ("fp4_ceil", self.scheme, self.scheme.act_quant_type, DynamicMXQuantScaleAlg.CEIL, 2),
            ("fp8_ceil", fp8_scheme, torch.float8_e4m3fn, DynamicMXQuantScaleAlg.CEIL, 1),
            ("fp4_default", self.scheme, self.scheme.act_quant_type, DynamicMXQuantScaleAlg.MAX_EXPONENT, 0),
            ("fp8_default", fp8_scheme, torch.float8_e4m3fn, DynamicMXQuantScaleAlg.MAX_EXPONENT, 0),
        )
        for name, scheme, expected_dtype, policy, expected_alg in cases:
            with self.subTest(case=name):
                scheme._act_quant_scale_alg = None
                quantized = torch.empty(
                    (4, 128 if expected_dtype == torch.float8_e4m3fn else 64),
                    dtype=torch.uint8,
                )
                with (
                    patch(
                        "vllm_ascend.quantization.utils.get_current_hardware_profile",
                        return_value=get_hardware_profile(AscendDeviceType.A5),
                    ),
                    patch("vllm.forward_context.is_forward_context_available", return_value=True),
                    patch(
                        "vllm.forward_context.get_forward_context",
                        return_value=SimpleNamespace(additional_kwargs={"dynamic_mx_quant_scale_alg": policy}),
                    ),
                    patch(
                        "vllm_ascend.quantization.methods.base.torch_npu.npu_dynamic_mx_quant",
                        return_value=(quantized, raw_scale),
                    ) as mock_quant,
                ):
                    out_x, out_scale = scheme._quant_hidden_states(x, dynamic_scale=None)
                with (
                    patch(
                        "vllm_ascend.quantization.methods.base.get_dynamic_mx_quant_scale_alg",
                        side_effect=AssertionError("should reuse cached scale_alg"),
                    ),
                    patch(
                        "vllm_ascend.quantization.methods.base.torch_npu.npu_dynamic_mx_quant",
                        return_value=(quantized, raw_scale),
                    ) as mock_cached_quant,
                ):
                    cached_x, cached_scale = scheme._quant_hidden_states(x, dynamic_scale=None)
                mock_quant.assert_called_once_with(x, dst_type=expected_dtype, scale_alg=expected_alg)
                mock_cached_quant.assert_called_once_with(x, dst_type=expected_dtype, scale_alg=expected_alg)
                self.assertIs(out_x, quantized)
                self.assertIs(cached_x, quantized)
                self.assertEqual(out_scale.shape, (4, 2, 2))
                self.assertEqual(cached_scale.shape, (4, 2, 2))

        existing_x = torch.empty((4, 64), dtype=torch.uint8)
        existing_scale_2d = torch.empty((4, 4), dtype=torch.uint8)
        existing_scale_3d = torch.empty((4, 2, 2), dtype=torch.uint8)
        self.scheme._act_quant_scale_alg = None
        with (
            patch(
                "vllm_ascend.quantization.methods.base.get_dynamic_mx_quant_scale_alg",
                side_effect=AssertionError("bypass should not resolve scale_alg"),
            ),
            patch("vllm_ascend.quantization.methods.base.torch_npu.npu_dynamic_mx_quant") as mock_quant,
        ):
            out_x_2d, out_scale_2d = self.scheme._quant_hidden_states(existing_x, dynamic_scale=existing_scale_2d)
            out_x_3d, out_scale_3d = self.scheme._quant_hidden_states(existing_x, dynamic_scale=existing_scale_3d)
        mock_quant.assert_not_called()
        self.assertIs(out_x_2d, existing_x)
        self.assertEqual(out_scale_2d.shape, (4, 2, 2))
        self.assertIs(out_x_3d, existing_x)
        self.assertIs(out_scale_3d, existing_scale_3d)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config")
    def test_moe_round_mode_propagation(self, mock_vllm):
        cfg = create_mock_vllm_config()
        cfg.additional_config = {"mxfp4_round_mode": "rint"}
        mock_vllm.return_value = cfg
        scheme = AscendW4A4MXFP4DynamicFusedMoEMethod()
        self.assertEqual(scheme.round_mode, "rint")

        x = torch.ones((4, 128), dtype=torch.bfloat16)
        quantized = torch.empty((4, 64), dtype=torch.uint8)
        raw_scale = torch.empty((4, 4), dtype=torch.uint8)

        with (
            patch(
                "vllm_ascend.quantization.utils.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
            patch("vllm.forward_context.is_forward_context_available", return_value=False),
            patch(
                "vllm_ascend.quantization.methods.base.torch_npu.npu_dynamic_mx_quant",
                return_value=(quantized, raw_scale),
            ) as mock_base_quant,
            patch(
                "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.torch_npu.npu_dynamic_mx_quant",
                return_value=(quantized, raw_scale),
            ) as mock_act_quant,
        ):
            scheme._quant_hidden_states(x, dynamic_scale=None)
            scheme.apply_act_quant(MagicMock(), x)

        self.assertEqual(mock_base_quant.call_args.kwargs["round_mode"], "rint")
        self.assertEqual(mock_act_quant.call_args.kwargs["round_mode"], "rint")
