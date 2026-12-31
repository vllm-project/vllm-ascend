# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.config import set_current_vllm_config
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.qwen4_exp import modelslim_moe as moe
from vllm_ascend.models.qwen4_exp import mtp
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import MX_GROUP_SIZE, MX_SCALE_PACK_SIZE, MXFP4_VALUES_PER_BYTE
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig


@patch("vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(AscendDeviceType.A5))
class TestQwenModelSlimMoE(TestBase):
    def test_expert_selection_uses_effective_tp(self):
        qwen4 = SimpleNamespace(hidden_size=2048, moe_intermediate_size=512)
        next_model = SimpleNamespace(hidden_size=2560, moe_intermediate_size=640)
        for model, dims, cache, tp, ep, expert_tp, enabled in (
            ("qwen4_moe_mtp", qwen4, "auto", 1, False, 1, True),
            ("qwen4_moe", qwen4, "mxfp4", 2, True, 1, True),
            ("qwen4_moe", qwen4, "mxfp4", 4, True, 1, False),
            ("qwen4_exp", next_model, "mxfp4", 4, True, 1, True),
            ("qwen4_exp", next_model, "mxfp4", 1, True, 1, True),
            ("qwen4_exp", next_model, "mxfp4", 1, False, 1, True),
            # Without EP, vLLM can fold DP and PCP into expert TP even at global TP1.
            ("qwen4_exp", next_model, "mxfp4", 1, False, 8, False),
        ):
            with self.subTest(model=model, tp=tp, ep=ep, expert_tp=expert_tp):
                config = create_mock_vllm_config()
                is_mtp = model == "qwen4_moe_mtp"
                prefix = "mtp.layers.0.mlp.experts" if is_mtp else "model.layers.0.mlp.experts"
                config.quant_config = AscendModelSlimConfig({f"{prefix}.0.gate_proj.weight": "W4A4_MXFP4"})
                config.model_config.hf_config.model_type = model
                config.model_config.hf_text_config = dims
                config.cache_config.cache_dtype = cache
                config.parallel_config = SimpleNamespace(tensor_parallel_size=tp, enable_expert_parallel=ep)
                layer = Mock(spec=RoutedExperts, moe_config=SimpleNamespace(tp_size=expert_tp))
                loader = layer.weight_loader
                if is_mtp:
                    target = SimpleNamespace(speculative_config=None, cache_config=SimpleNamespace())
                    with patch.object(mtp, "_upstream_make_draft_vllm_config", return_value=config):
                        local = mtp._make_draft_vllm_config(target, mtp_start_layer_idx=40, num_mtp_layers=1)
                    prefix = "mtp.layers.40.mlp.experts"
                else:
                    local = moe.with_qwen_moe_quantization(config)
                self.assertIs(type(config.quant_config), AscendModelSlimConfig)
                with set_current_vllm_config(local):
                    method = local.quant_config.get_quant_method(layer, prefix)
                self.assertEqual(isinstance(method.quant_method, moe.Qwen4ModelSlimMXFP4MoE), enabled)
                self.assertEqual(method.quant_method.supports_fused_activation(MoEActivation.SILU), not enabled)
                self.assertIsNot(layer.weight_loader, loader)

    def test_allgather_quantization_does_not_switch_at_mode9_threshold(self):
        top_k, width = 8, 2048
        dispatcher = TokenDispatcherWithAllGather(top_k=top_k, num_local_experts=top_k)
        layer = Mock(ascend_expert_map=None, ascend_pertoken_scale=None, apply_router_weight_on_input=False)
        layer._ascend_moe_lora_context = None

        def dispatch(fused_experts_input, quant_method):
            return dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused_experts_input))

        ctx = SimpleNamespace(
            additional_kwargs={"moe_comm_type": MoECommType.ALLGATHER, "moe_comm_method": Mock(fused_experts=dispatch)}
        )
        with set_current_vllm_config(create_mock_vllm_config()), override_forward_context(ctx):
            scheme = moe.Qwen4ModelSlimMXFP4MoE()
            for tokens in (255, 256):
                x = torch.empty(tokens, width, dtype=torch.bfloat16, device="meta")
                ids = torch.empty(tokens, top_k, dtype=torch.int32, device="meta")
                packed = torch.empty(tokens, width // MXFP4_VALUES_PER_BYTE, dtype=torch.uint8, device="meta")
                pairs = width // (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE)
                scales = packed.new_empty((tokens, pairs, MX_SCALE_PACK_SIZE))
                with (
                    self.subTest(tokens=tokens),
                    patch.object(moe, "quantize_qwen_mxfp4", return_value=(packed, scales)),
                    patch(
                        "vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_init_routing",
                        return_value=(packed, ids, ids, scales),
                    ) as route,
                ):
                    result = scheme.apply(layer, x, ids.float(), ids, None, None)
                    self.assertEqual(route.call_args.kwargs["quant_mode"], -1)
                    self.assertIs(route.call_args.args[0], packed)
                    self.assertIs(route.call_args.kwargs["scale"], scales)
                    self.assertIs(result.dynamic_scale, scales)
                    self.assertIsNone(layer.ascend_pertoken_scale)
