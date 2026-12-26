# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.qwen4_exp import modelslim_moe as moe
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import MX_GROUP_SIZE, MX_SCALE_PACK_SIZE, MXFP4_VALUES_PER_BYTE
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


class TestQwenModelSlimMoE(TestBase):
    def setUp(self):
        self.config = create_mock_vllm_config()
        self.config.quant_config = AscendModelSlimConfig({"group_size": MX_GROUP_SIZE})
        self.config.model_config.hf_config.model_type = "qwen4_moe"
        self.config.model_config.hf_text_config = SimpleNamespace(hidden_size=2048, moe_intermediate_size=512)
        self.config.parallel_config = SimpleNamespace(tensor_parallel_size=1, enable_expert_parallel=False)
        self.config.cache_config.cache_dtype = "mxfp4"
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        for target in (
            "vllm_ascend.quantization.methods.base.get_current_hardware_profile",
            "vllm_ascend.models.qwen4_exp.modelslim_moe.get_current_hardware_profile",
        ):
            mocks.enter_context(patch(target, return_value=get_hardware_profile(AscendDeviceType.A5)))
        mocks.enter_context(
            patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4.get_current_vllm_config", return_value=self.config)
        )

    def test_selection_is_local_to_supported_blocks(self):
        config = self.config
        for cache, tp, ep, dims, enabled in (
            ("mxfp4", 1, False, (2048, 512), True),
            ("mxfp4", 2, True, (2048, 512), True),
            ("mxfp4", 2, True, (2560, 640), True),
            ("mxfp4", 4, False, (2560, 640), False),
            ("mxfp4", 4, True, (2048, 512), False),
            ("mxfp4", 1, True, (2048, 512), False),
            ("mxfp4", 2, False, (2048, 512), False),
            ("mxfp8", 1, False, (2048, 512), False),
            ("mxfp8", 4, True, (2560, 640), False),
            ("bfloat16", 1, False, (2048, 512), True),
            ("auto", 1, False, (2048, 512), True),
            ("bf16", 1, False, (2048, 512), True),
            ("auto", 2, True, (2048, 512), False),
            ("auto", 1, False, (2560, 640), False),
        ):
            with self.subTest(cache=cache, tp=tp, ep=ep, dims=dims):
                config.cache_config.cache_dtype = cache
                config.parallel_config = SimpleNamespace(tensor_parallel_size=tp, enable_expert_parallel=ep)
                text = config.model_config.hf_text_config
                text.hidden_size, text.moe_intermediate_size = dims
                local = moe.with_qwen_moe_quantization(config)
                self.assertEqual(isinstance(local.quant_config, moe.Qwen4ModelSlimConfig), enabled)
                self.assertIs(type(config.quant_config), AscendModelSlimConfig)

    def test_unsupported_recipe_keeps_original_config(self):
        config = self.config
        with patch.dict(config.quant_config.quant_description, group_size=64):
            self.assertIs(moe.with_qwen_moe_quantization(config), config)
        with patch.object(config.model_config, "dtype", torch.float16):
            self.assertIs(moe.with_qwen_moe_quantization(config), config)
        with patch.object(moe, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A3)):
            self.assertIs(moe.with_qwen_moe_quantization(config), config)

    def test_target_and_mtp_keep_modelslim_loader(self):
        for model_type, cache, expert_tp in (
            ("qwen4_moe", "auto", 1),
            ("qwen4_moe_mtp", "bfloat16", 1),
            ("qwen4_exp_mtp", "mxfp4", 1),
            ("qwen4_moe", "mxfp4", 2),  # DP/PCP folded into expert TP without EP.
        ):
            self.config.model_config.hf_config.model_type = model_type
            self.config.cache_config.cache_dtype = cache
            self._check_expert_method(expert_tp, enabled=expert_tp == 1)

    def test_next_uses_full_width_experts_across_ep_layouts(self):
        self.config.model_config.hf_config.model_type = "qwen4_exp"
        self.config.model_config.hf_text_config = SimpleNamespace(hidden_size=2560, moe_intermediate_size=640)
        module = "vllm.model_executor.layers.fused_moe.config"
        for tp, dp, pcp, ep, enabled in (
            (1, 1, 1, False, True),
            (2, 2, 1, True, True),
            (4, 1, 1, True, True),
            (1, 4, 2, True, True),
            (1, 4, 2, False, False),
        ):
            with (
                self.subTest(tp=tp, dp=dp, pcp=pcp, ep=ep),
                patch(f"{module}.get_tensor_model_parallel_rank", return_value=0),
                patch(f"{module}.get_dp_group", return_value=SimpleNamespace(rank_in_group=0)),
                patch(f"{module}.get_pcp_group", return_value=SimpleNamespace(rank_in_group=0)),
            ):
                parallel = MagicMock(
                    tensor_parallel_size=tp,
                    data_parallel_size=dp,
                    prefill_context_parallel_size=pcp,
                    enable_expert_parallel=ep,
                )
                self.config.parallel_config = parallel
                experts = FusedMoEParallelConfig.make(tp, pcp, dp, sp_size_=1, vllm_parallel_config=parallel)
                self._check_expert_method(experts.tp_size, enabled)

    def _check_expert_method(self, expert_tp, enabled):
        layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.moe_config = MagicMock(tp_size=expert_tp)
        layer.weight_loader = loader = Mock()
        local = moe.with_qwen_moe_quantization(self.config)
        module = "vllm_ascend.quantization.configs.modelslim_config"
        with (
            patch(f"{module}.get_current_vllm_config", return_value=self.config),
            patch(f"{module}.get_quant_type_for_layer", return_value="W4A4_MXFP4"),
        ):
            method = local.quant_config.get_quant_method(layer, "model.layers.0.mlp.experts")
        self.assertEqual(isinstance(method.quant_method, moe.Qwen4ModelSlimMXFP4MoE), enabled)
        self.assertEqual(method.quant_method.supports_fused_activation(MoEActivation.SILU), not enabled)
        self.assertIsNot(layer.weight_loader, loader)

    def test_allgather_quantization_does_not_switch_at_mode9_threshold(self):
        top_k, width = 8, 2048
        dispatcher = TokenDispatcherWithAllGather(top_k=top_k, num_local_experts=top_k)
        layer = Mock(ascend_expert_map=None, ascend_pertoken_scale=None, apply_router_weight_on_input=False)
        layer._ascend_moe_lora_context = None
        scheme = moe.Qwen4ModelSlimMXFP4MoE()

        def dispatch(fused_experts_input, quant_method):
            return dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused_experts_input))

        ctx = SimpleNamespace(
            moe_comm_type=MoECommType.ALLGATHER, moe_comm_method=SimpleNamespace(fused_experts=dispatch)
        )
        module = "vllm_ascend.ops.fused_moe.token_dispatcher"
        for tokens in (255, 256):
            x = torch.empty(tokens, width, dtype=torch.bfloat16, device="meta")
            ids = torch.empty(tokens, top_k, dtype=torch.int32, device="meta")
            packed = torch.empty(tokens, width // MXFP4_VALUES_PER_BYTE, dtype=torch.uint8, device="meta")
            pairs = width // (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE)
            scales = torch.empty(tokens, pairs, MX_SCALE_PACK_SIZE, dtype=torch.uint8, device="meta")
            with (
                self.subTest(tokens=tokens),
                patch.object(moe, "_EXTRA_CTX", ctx),
                patch("vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4._EXTRA_CTX", ctx),
                patch(f"{module}.get_dynamic_mx_quant_scale_alg", return_value=DynamicMXQuantScaleAlg.MAX_EXPONENT),
                patch.object(moe, "quantize_qwen_mxfp4", return_value=(packed, scales)),
                patch(
                    f"{module}.DeviceOperator.npu_moe_init_routing", return_value=(packed, ids, ids, scales)
                ) as route,
            ):
                result = scheme.apply(layer, x, ids.float(), ids, None, None)
                self.assertEqual(route.call_args.kwargs["quant_mode"], -1)
                self.assertIs(route.call_args.kwargs["scale"], scales)
                self.assertIs(result.dynamic_scale, scales)
                self.assertIsNone(layer.ascend_pertoken_scale)

    @patch("vllm_ascend.ops.qwen_mxfp4.torch_npu.npu_dynamic_mx_quant")
    def test_empty_expert_skips_quantization_and_reuses_scales(self, quantize):
        scheme = moe.Qwen4ModelSlimMXFP4MoE()
        packed, scales = scheme._quant_hidden_states(torch.empty(0, 2048, dtype=torch.bfloat16))
        dispatched, dispatch_scales = scheme._quant_hidden_states(packed, scales)
        quantize.assert_not_called()
        self.assertIs(dispatched, packed)
        self.assertIs(dispatch_scales, scales)

    @patch("vllm_ascend.ops.qwen_mxfp4.torch_npu.npu_dynamic_mx_quant")
    def test_next_reuses_packed_ep_input_and_flat_scales(self, quantize):
        width = 2560
        packed = torch.empty(1, width // MXFP4_VALUES_PER_BYTE, dtype=torch.uint8)
        scales = torch.arange(width // MX_GROUP_SIZE, dtype=torch.uint8).unsqueeze(0)
        x, scale = moe.Qwen4ModelSlimMXFP4MoE()._quant_hidden_states(packed, scales)
        quantize.assert_not_called()
        self.assertIs(x, packed)
        self.assertEqual(scale.data_ptr(), scales.data_ptr())
        torch.testing.assert_close(scale, scales.view(1, -1, MX_SCALE_PACK_SIZE))
