from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import (
    create_mock_ascend_config,
    create_mock_vllm_config,
    create_moe_layer,
)
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    AscendW8A8DynamicLinearMethod,
)


class TestAscendW8A8DynamicLinearMethod(TestBase):
    def setUp(self):
        self.method = AscendW8A8DynamicLinearMethod()

    def test_get_weight_various_sizes(self):
        sizes = [(64, 128), (256, 512), (1024, 2048)]
        for input_size, output_size in sizes:
            weight = self.method.get_weight(input_size, output_size, torch.bfloat16)
            self.assertEqual(weight["weight"].dtype, torch.int8)
            self.assertEqual(weight["weight"].shape, (output_size, input_size))

    def test_get_perchannel_param_dtype_variations(self):
        dtypes = [torch.bfloat16, torch.float16]
        for dtype in dtypes:
            params = self.method.get_perchannel_param(128, dtype)
            self.assertEqual(params["weight_scale"].dtype, dtype)
            self.assertEqual(params["weight_offset"].dtype, dtype)
            self.assertEqual(params["weight_scale"].shape, (128, 1))
            self.assertEqual(params["weight_offset"].shape, (128, 1))

    def test_supports_shared_expert_a8_int_fusion(self):
        class DerivedDynamicMethod(AscendW8A8DynamicLinearMethod):
            pass

        layer = SimpleNamespace(
            weight=torch.ones(8, 16, dtype=torch.int8),
            weight_scale=torch.ones(16, dtype=torch.bfloat16),
            weight_scale_fp32=torch.ones(16, dtype=torch.float32),
            bias=None,
        )
        self.assertTrue(self.method.supports_shared_expert_a8_int_fusion(layer))

        missing = object()
        for field, value in (
            ("weight", object()),
            ("weight", layer.weight.int()),
            ("weight", layer.weight.bfloat16()),
            ("weight", layer.weight.unsqueeze(0)),
            ("weight_scale", missing),
            ("weight_scale", object()),
            ("weight_scale", layer.weight_scale.unsqueeze(1)),
            ("weight_scale", layer.weight_scale.long()),
            ("weight_scale_fp32", missing),
            ("weight_scale_fp32", object()),
            ("weight_scale_fp32", layer.weight_scale_fp32.unsqueeze(1)),
            ("weight_scale_fp32", layer.weight_scale_fp32.bfloat16()),
            ("bias", torch.ones(16)),
        ):
            with self.subTest(field=field, value=value):
                invalid_layer = SimpleNamespace(**vars(layer))
                if value is missing:
                    delattr(invalid_layer, field)
                else:
                    setattr(invalid_layer, field, value)
                self.assertFalse(self.method.supports_shared_expert_a8_int_fusion(invalid_layer))

        with patch.object(self.method, "act_quant_type", torch.float8_e4m3fn):
            self.assertFalse(self.method.supports_shared_expert_a8_int_fusion(layer))
        self.assertFalse(DerivedDynamicMethod().supports_shared_expert_a8_int_fusion(layer))

    @patch("torch_npu.npu_quant_matmul")
    @patch("torch_npu.npu_dynamic_quant")
    def test_apply_3d_input_with_squeeze(self, mock_dyn_quant, mock_matmul):
        mock_dyn_quant.return_value = (
            torch.randint(-128, 127, (32, 1, 128), dtype=torch.int8),
            torch.randn(32, 1, dtype=torch.float32),
        )
        mock_matmul.return_value = torch.randn(32, 1, 256)
        layer = MagicMock()
        layer.weight = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer.weight_scale = torch.randn(256, dtype=torch.float32)
        x = torch.randn(32, 1, 128, dtype=torch.bfloat16)
        output = self.method.apply(layer, x)
        mock_dyn_quant.assert_called_once()
        mock_matmul.assert_called_once()
        self.assertEqual(output.shape, (32, 1, 1, 256))

    def test_process_weights_after_loading(self):
        layer = MagicMock()
        layer.weight.data = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer.weight_scale.data = torch.randn(256, 1, dtype=torch.bfloat16)
        layer.weight_offset.data = torch.randn(256, 1, dtype=torch.bfloat16)
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda x: x):
            self.method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_scale_fp32.dtype, torch.float32)
        self.assertEqual(layer.weight_scale.data.shape, (256,))
        self.assertEqual(layer.weight_offset.data.shape, (256,))
        self.assertEqual(layer.weight.data.shape, (256, 128))

    @patch("torch_npu.npu_quant_matmul")
    @patch("torch_npu.npu_dynamic_quant")
    def test_apply_consumes_quantized_activation(self, mock_dyn_quant, mock_matmul):
        layer = SimpleNamespace(
            weight=torch.zeros(128, 256, dtype=torch.int8),
            weight_scale=torch.zeros(256, dtype=torch.float32),
        )
        qa = QuantizedActivation(
            data=torch.zeros(32, 128, dtype=torch.int8),
            scale=torch.zeros(32, 1, dtype=torch.float32),
            orig_dtype=torch.bfloat16,
            orig_shape=torch.Size((32, 128)),
            quant_key=kInt8DynamicTokenSym,
        )
        mock_matmul.return_value = torch.zeros(32, 256, dtype=torch.bfloat16)
        self.method.apply(layer, qa)

        mock_dyn_quant.assert_not_called()
        self.assertEqual(mock_matmul.call_args.kwargs["pertoken_scale"].numel(), 32)


class TestAscendW8A8FusedMoEEplbWeights(TestBase):
    num_experts = 8

    def _create_layer(self):
        layer = torch.nn.Module()
        layer.w13_weight = torch.empty(self.num_experts, 2, 3)
        layer.w2_weight = torch.empty(self.num_experts, 3, 2)
        layer.w13_weight_scale_fp32 = torch.empty(self.num_experts, 6)
        layer.w2_weight_scale = torch.empty(self.num_experts, 3)
        return layer

    def test_get_eplb_weight_views_include_fused_mc2_scales(self):
        layer = self._create_layer()
        layer.fused_w1_scale = torch.arange(self.num_experts * 6, dtype=torch.int64)
        layer.fused_w2_scale = torch.arange(self.num_experts * 3, dtype=torch.int64)

        weight_views = AscendW8A8DynamicFusedMoEMethod.get_eplb_weight_views(layer)

        self.assertEqual(len(weight_views), 6)
        self.assertEqual(weight_views[-2].shape, (self.num_experts, 6))
        self.assertEqual(weight_views[-1].shape, (self.num_experts, 3))
        self.assertEqual(weight_views[-2].data_ptr(), layer.fused_w1_scale.data_ptr())
        self.assertEqual(weight_views[-1].data_ptr(), layer.fused_w2_scale.data_ptr())

    def test_get_eplb_weight_views_reject_incomplete_fused_mc2_scales(self):
        layer = self._create_layer()
        layer.fused_w1_scale = torch.empty(self.num_experts * 6, dtype=torch.int64)

        with self.assertRaisesRegex(
            RuntimeError,
            "fused_w1_scale and fused_w2_scale to be present or absent together",
        ):
            AscendW8A8DynamicFusedMoEMethod.get_eplb_weight_views(layer)

    def test_get_eplb_weight_views_reject_incomplete_fused_mc2_scale_lists(self):
        layer = torch.nn.Module()
        layer.w13_weight_list = [torch.empty(2, 3) for _ in range(self.num_experts)]
        layer.w2_weight_list = [torch.empty(3, 2) for _ in range(self.num_experts)]
        layer.w13_weight_scale_fp32_list = [torch.empty(6) for _ in range(self.num_experts)]
        layer.w2_weight_scale_list = [torch.empty(3) for _ in range(self.num_experts)]
        layer.fused_w1_scale_list = [torch.empty(6, dtype=torch.int64) for _ in range(self.num_experts)]

        with self.assertRaisesRegex(
            RuntimeError,
            "fused_w1_scale_list and fused_w2_scale_list to be present or absent together",
        ):
            AscendW8A8DynamicFusedMoEMethod.get_eplb_weight_views(layer)


class TestAscendW8A8FusedMoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 128

    @patch("torch.distributed.get_rank")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_mc2_group")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_ascend_config")
    def setUp(self, mock_ascend, mock_mc2, mock_rank):
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_current_vllm_config") as mock_vllm:
            mock_vllm.return_value = create_mock_vllm_config()
            mock_ascend.return_value = create_mock_ascend_config()
            mock_mc2.return_value = MagicMock(
                device_group=Mock(
                    _get_backend=Mock(return_value=Mock(get_hccl_comm_name=Mock(return_value="test_comm")))
                )
            )
            mock_rank.return_value = 0
            self.quant_method = AscendW8A8DynamicFusedMoEMethod()

    def test_get_weight_various_expert_counts(self):
        expert_counts = [4, 8, 16, 32]
        for num_experts in expert_counts:
            param_dict = self.quant_method.get_weight(
                num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
            )
            self.assertEqual(param_dict["w13_weight"].shape[0], num_experts)
            self.assertEqual(param_dict["w2_weight"].shape[0], num_experts)

    def test_get_dynamic_quant_param_various_sizes(self):
        param_dict = self.quant_method.get_dynamic_quant_param(
            self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
        )
        self.assertEqual(param_dict["w13_weight_scale"].dtype, torch.bfloat16)
        self.assertEqual(param_dict["w13_weight_offset"].shape, (self.num_experts, 2 * self.intermediate_size, 1))
        self.assertEqual(param_dict["w2_weight_scale"].dtype, torch.bfloat16)
        self.assertEqual(param_dict["w2_weight_offset"].shape, (self.num_experts, self.hidden_size, 1))

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic._EXTRA_CTX")
    def test_apply_uses_explicit_dispatch_and_mlp_args(self, mock_extra_ctx):
        tokens = 4
        hidden_size = self.hidden_size
        layer = torch.nn.Module()
        layer.w13_weight = torch.randint(
            -8,
            8,
            (self.num_experts, 2 * self.intermediate_size, hidden_size),
            dtype=torch.int8,
        )
        layer.w2_weight = torch.randint(
            -8,
            8,
            (self.num_experts, hidden_size, self.intermediate_size),
            dtype=torch.int8,
        )
        layer.w13_weight_scale_fp32 = torch.ones(self.num_experts, 2 * self.intermediate_size, dtype=torch.float32)
        layer.w2_weight_scale = torch.ones(self.num_experts, hidden_size, dtype=torch.float32)
        layer.swiglu_limit = 1000000
        lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False))
        layer._ascend_moe_lora_context = lora_context

        x = torch.randn(tokens, hidden_size, dtype=torch.float32)
        topk_weights = torch.randn(tokens, 2, dtype=torch.float32)
        topk_ids = torch.randint(0, self.num_experts, (tokens, 2), dtype=torch.int64)
        mc2_mask = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
        pertoken_scale = torch.randn(tokens, dtype=torch.float32)
        layer.activation = "gelu"
        layer.apply_router_weight_on_input = True
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = mc2_mask
        layer.ascend_pertoken_scale = pertoken_scale
        layer.swiglu_alpha = 1.0
        layer.swiglu_beta = 0.0

        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, hidden_size, dtype=torch.float32)
        mock_extra_ctx.moe_comm_method = mock_comm
        mock_extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        self.quant_method.in_dtype = torch.float32

        self.quant_method.apply(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )

        fused_experts_input = mock_comm.fused_experts.call_args.kwargs["fused_experts_input"]
        self.assertEqual(fused_experts_input.activation, "gelu")
        self.assertTrue(fused_experts_input.routing.apply_router_weight_on_input)
        self.assertIs(fused_experts_input.routing.mc2_mask, mc2_mask)
        self.assertIs(fused_experts_input.routing.pertoken_scale, pertoken_scale)
        self.assertIs(fused_experts_input.topk_weights, topk_weights)
        self.assertEqual(fused_experts_input.topk_weights.dtype, torch.float32)
        self.assertIs(fused_experts_input.topk_ids, topk_ids)
        self.assertIs(fused_experts_input.lora_context, lora_context)

    @patch("torch_npu.npu_format_cast")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_ascend_config")
    def test_process_weights_after_loading(self, mock_get_config, mock_format_cast):
        mock_config = MagicMock()
        mock_config.enable_fused_mc2 = 1
        mock_get_config.return_value = mock_config
        self.quant_method.use_expert_weight_list = True
        mock_format_cast.return_value = torch.randint(
            -8, 8, (self.num_experts, self.hidden_size, 2 * self.intermediate_size), dtype=torch.int8
        )
        layer = create_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        self.quant_method.process_weights_after_loading(layer)
        self.assertTrue(hasattr(layer, "w13_weight_list"))
        self.assertFalse(hasattr(layer, "w13_weight_scale_fp32"))
        self.assertEqual(len(layer.w13_weight_list), self.num_experts)
        self.assertTrue(all(weight.storage_offset() == 0 for weight in layer.w13_weight_list))
        weight_views = self.quant_method.get_eplb_weight_views(layer)
        self.assertIs(weight_views[0], layer.w13_weight_list)
        self.assertIs(weight_views[1], layer.w2_weight_list)
        self.assertIs(weight_views[-2], layer.fused_w1_scale_list)
        self.assertIs(weight_views[-1], layer.fused_w2_scale_list)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.use_cann_megamoe", return_value=True)
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_ascend_config")
    def test_process_weights_after_loading_megamoe_keeps_fp32_scale(
        self, mock_get_config, mock_vllm_config, mock_megamoe
    ):
        mock_config = MagicMock()
        mock_config.enable_fused_mc2 = 1
        mock_get_config.return_value = mock_config
        self.quant_method.use_expert_weight_list = False
        layer = create_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda x: x):
            self.quant_method.process_weights_after_loading(layer)

        # Per-expert MegaMoe lists are built from the fused int64 scales.
        self.assertEqual(len(layer.cann_mega_moe_w13_weight_list), self.num_experts)
        self.assertEqual(len(layer.cann_mega_moe_w2_weight_list), self.num_experts)
        self.assertEqual(len(layer.cann_mega_moe_fused_w1_scale_list), self.num_experts)
        self.assertEqual(len(layer.cann_mega_moe_fused_w2_scale_list), self.num_experts)
        self.assertTrue(all(scale.dtype == torch.int64 for scale in layer.cann_mega_moe_fused_w1_scale_list))
        # The non-fused prefill path still reads the fp32 scale copy.
        self.assertTrue(hasattr(layer, "w13_weight_scale_fp32"))

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.use_cann_megamoe", return_value=True)
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.get_ascend_config")
    def test_process_weights_after_loading_megamoe_keeps_swigluoai_scale(
        self, mock_get_config, mock_vllm_config, mock_megamoe
    ):
        mock_config = MagicMock()
        mock_config.enable_fused_mc2 = 1
        mock_get_config.return_value = mock_config
        self.quant_method.use_expert_weight_list = False
        layer = create_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        layer.activation = "swigluoai_uninterleave"
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda x: x):
            self.quant_method.process_weights_after_loading(layer)

        # The non-fused activation path still consumes the fp32 scale copy.
        self.assertTrue(hasattr(layer, "w13_weight_scale_fp32"))
