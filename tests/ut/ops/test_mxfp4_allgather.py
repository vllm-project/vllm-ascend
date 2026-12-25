# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe import prepare_finalize as pf
from vllm_ascend.ops.fused_moe import routed_experts as re_mod
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendFusedTopKRouter,
    AscendGroupedTopKRouter,
    AscendRoutedExperts,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


def _quantize_rows(x, **kwargs):
    # Distinct row markers, including a nonzero scale for padded zeros.
    packed = x[:, ::2].contiguous().to(torch.uint8)
    scale = (x[:, 0].to(torch.uint8) + 127).reshape(-1, 1, 1).expand(-1, x.shape[1] // 64, 2).clone()
    return packed, scale


class TestMXFP4AllGather(TestCase):
    def _start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        self.layer = object.__new__(pf.PrepareAndFinalizeWithAllGather)
        self.layer.dynamic_mx_quant_scale_alg = DynamicMXQuantScaleAlg.MAX_EXPONENT
        self.layer.lora_context = None
        group = SimpleNamespace(all_gather=lambda t, dim: torch.cat((t, t + 1), dim=dim))
        self.layer.moe_config = SimpleNamespace(is_sequence_parallel=False, dp_size=2, pcp_size=1, dp_group=group)
        self.context = SimpleNamespace(max_tokens_across_dp=5, max_tokens_across_pcp=10)
        self._start_patch(patch.object(pf, "_EXTRA_CTX", self.context))
        self.quant = self._start_patch(
            patch.object(pf.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_rows, create=True)
        )

    def test_local_padded_rows_are_quantized_once_before_gather(self):
        self._start_patch(patch.object(pf, "_MXFP4_DP_MIN_ELEMENTS", 5 * 128))
        for rows in (0, 3, 5):
            with self.subTest(rows=rows):
                self.quant.reset_mock()
                x = torch.arange(rows * 128, dtype=torch.bfloat16).reshape(128, rows).T
                logits = torch.randn(rows, 8)
                actual = self.layer.prepare(x, logits, quant_type=QuantType.W4A4MXFP)
                padded = torch.nn.functional.pad(x, (0, 0, 0, 5 - rows))
                packed, scale = _quantize_rows(padded)
                scores = torch.nn.functional.pad(logits, (0, 0, 0, 5 - rows))
                self.quant.assert_called_once()
                self.assertTrue(self.quant.call_args.args[0].is_contiguous())
                torch.testing.assert_close(self.quant.call_args.args[0], padded)
                self.assertEqual(self.layer.num_tokens, rows)
                for result, local in (
                    (actual.hidden_states, packed),
                    (actual.router_logits, scores),
                    (actual.pertoken_scale, scale),
                ):
                    torch.testing.assert_close(result, torch.cat((local, local + 1)), rtol=0, atol=0)

    def test_threshold_uses_padded_elements_on_idle_rank(self):
        x = torch.empty(0, 4096, dtype=torch.bfloat16)
        for rows, packed in ((1535, False), (1536, True)):
            with self.subTest(rows=rows):
                self.context.max_tokens_across_dp = rows
                self.quant.reset_mock()
                result = self.layer.prepare(x, torch.empty(0, 8), quant_type=QuantType.W4A4MXFP)
                self.assertEqual(self.quant.call_count, int(packed))
                self.assertEqual(result.hidden_states.shape, (2 * rows, 2048 if packed else 4096))
                self.assertEqual(result.pertoken_scale is not None, packed)
                self.assertEqual(result.hidden_states.dtype, torch.uint8 if packed else torch.bfloat16)

    def test_floating_fallbacks(self):
        self._start_patch(patch.object(pf, "_MXFP4_DP_MIN_ELEMENTS", 1))
        for dp, pcp, dtype, size, alg in (
            (1, 1, torch.bfloat16, 5, DynamicMXQuantScaleAlg.MAX_EXPONENT),
            (2, 1, torch.float16, 5, DynamicMXQuantScaleAlg.MAX_EXPONENT),
            (2, 1, torch.bfloat16, 0, DynamicMXQuantScaleAlg.MAX_EXPONENT),
            (2, 1, torch.bfloat16, 5, DynamicMXQuantScaleAlg.CEIL),
            (2, 2, torch.bfloat16, 5, DynamicMXQuantScaleAlg.MAX_EXPONENT),
        ):
            with self.subTest(dp=dp, pcp=pcp, dtype=dtype, size=size, alg=alg):
                self.layer.moe_config.dp_size = dp
                self.layer.moe_config.pcp_size = pcp
                self.context.max_tokens_across_dp = size
                self.layer.dynamic_mx_quant_scale_alg = alg
                with patch.object(pf, "get_pcp_group", return_value=self.layer.moe_config.dp_group):
                    out = self.layer.prepare(
                        torch.ones(size, 128, dtype=dtype), torch.zeros(size, 8), quant_type=QuantType.W4A4MXFP
                    )
                self.assertEqual(out.hidden_states.dtype, dtype)
                self.assertEqual(out.hidden_states.shape, (size * dp * pcp, 128))
                self.assertIsNone(out.pertoken_scale)
                self.quant.assert_not_called()

    def test_router_requires_original_activations(self):
        router = AscendFusedTopKRouter(top_k=8, global_num_experts=288)
        layer = SimpleNamespace(router=router, _allow_mxfp4_dp_quant=True, apply_router_weight_on_input=False)
        self.assertTrue(AscendRoutedExperts._can_quantize_before_dp(layer))
        for name, value in (
            ("_allow_mxfp4_dp_quant", False),
            ("apply_router_weight_on_input", True),
            ("router", object()),
        ):
            with self.subTest(name=name), patch.object(layer, name, value):
                self.assertFalse(AscendRoutedExperts._can_quantize_before_dp(layer))
        router.custom_routing_function = lambda *args: None
        self.assertFalse(AscendRoutedExperts._can_quantize_before_dp(layer))

    def test_forward_with_preselected_comm_gates_mxfp4_prepare_quant_type(self):
        x = torch.ones(2, 64, dtype=torch.bfloat16)
        logits = torch.zeros(2, 8)

        class _CustomRouter(AscendFusedTopKRouter):
            pass

        cases = (
            ("fused_router", AscendFusedTopKRouter(top_k=2, global_num_experts=8), True, False, QuantType.W4A4MXFP),
            (
                "grouped_router",
                AscendGroupedTopKRouter(top_k=2, global_num_experts=8, num_expert_group=None, topk_group=None),
                True,
                False,
                QuantType.W4A4MXFP,
            ),
            (
                "custom_routing_function",
                AscendFusedTopKRouter(top_k=2, global_num_experts=8, custom_routing_function=lambda *args: None),
                True,
                False,
                QuantType.NONE,
            ),
            ("custom_router_subclass", _CustomRouter(top_k=2, global_num_experts=8), True, False, QuantType.NONE),
            (
                "apply_router_weight_on_input",
                AscendFusedTopKRouter(top_k=2, global_num_experts=8),
                True,
                True,
                QuantType.NONE,
            ),
            (
                "lora_or_disallowed_dp_quant",
                AscendFusedTopKRouter(top_k=2, global_num_experts=8),
                False,
                False,
                QuantType.NONE,
            ),
        )
        for case_name, router, allow_dp_quant, apply_weight, expected_quant_type in cases:
            with self.subTest(case=case_name):
                layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
                torch.nn.Module.__init__(layer)
                layer.quant_method = SimpleNamespace(
                    quant_method=SimpleNamespace(quant_type=QuantType.W4A4MXFP),
                    apply=lambda **kw: SimpleNamespace(routed_out=kw["x"]),
                )
                layer.moe_config = SimpleNamespace(is_sequence_parallel=False, pcp_size=1, num_experts=8)
                layer.router = router
                layer._allow_mxfp4_dp_quant = allow_dp_quant
                layer.apply_router_weight_on_input = apply_weight
                layer.enable_npugraph_ex_static_kernel = False
                layer.mix_placement = False
                layer.return_with_event = False
                layer._select_experts = Mock(return_value=(torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int32)))

                method = re_mod.AllGatherCommImpl.__new__(re_mod.AllGatherCommImpl)
                method.prepare = Mock(
                    return_value=SimpleNamespace(
                        hidden_states=x,
                        router_logits=logits,
                        mc2_mask=None,
                        padded_hidden_states_shape=None,
                        pertoken_scale=None,
                    )
                )
                method.finalize = lambda **kw: kw["hidden_states"]

                extra_ctx = SimpleNamespace(
                    moe_comm_type=MoECommType.ALLGATHER,
                    in_profile_run=False,
                    is_draft_model=False,
                    max_tokens_across_dp=2,
                    moe_comm_method=None,
                )
                with (
                    patch.object(re_mod, "_EXTRA_CTX", extra_ctx),
                    patch.object(re_mod, "get_forward_context", return_value=SimpleNamespace()),
                    patch.object(re_mod, "get_moe_comm_method", return_value=method),
                ):
                    layer._forward_with_preselected_comm(
                        x,
                        logits,
                        None,
                        None,
                        mega_gate=None,
                        prequantized_mx=None,
                    )

                method.prepare.assert_called_once()
                self.assertEqual(method.prepare.call_args.kwargs["quant_type"], expected_quant_type)
