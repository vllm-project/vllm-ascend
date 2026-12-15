# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W2A8 FusedMoE dispatch, comm selection, and routing contracts."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.ascend_forward_context import (
    MoECommType,
    is_w2a8_ep_enabled,
    select_moe_comm_method,
    w2a8_mc2_enabled,
)
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.quantization.methods.w2a8.w2a8 import AscendW2A8FusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


def _mock_vllm_config(
    *,
    w2a8: bool = True,
    ep: bool = True,
    tp: int = 2,
    dp: int = 1,
    pcp: int = 1,
    hidden_size: int = 4096,
):
    return NS(
        quant_config=NS(quant_description={"model_quant_type": "W2A8" if w2a8 else "W4A8_MXFP"}),
        parallel_config=NS(
            enable_expert_parallel=ep,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
        ),
        model_config=NS(hf_config=NS(hidden_size=hidden_size)),
        speculative_config=None,
        lora_config=None,
    )


class TestW2A8MoEIntegration(TestBase):
    def test_w2a8_comm_selection_rules(self):
        cfg_ep2 = _mock_vllm_config(w2a8=True, ep=True, tp=2)
        cfg_pcp2 = _mock_vllm_config(w2a8=True, ep=True, tp=1, pcp=2)
        cfg_w4a8 = _mock_vllm_config(w2a8=False, ep=True, tp=2)

        self.assertTrue(is_w2a8_ep_enabled(cfg_ep2))
        self.assertFalse(is_w2a8_ep_enabled(cfg_w4a8))

        ascend_cfg = NS(mc2_comm_alg=None, combine_quant_mode=0, enable_fused_mc2=False)
        hw = NS(supports=lambda cap: True, moe_comm_policy=None)
        with (
            patch("vllm_ascend.ascend_forward_context.is_moe_model", return_value=True),
            patch("vllm_ascend.ascend_forward_context.get_ascend_config", return_value=ascend_cfg),
            patch("vllm_ascend.ascend_forward_context.get_current_hardware_profile", return_value=hw),
            patch("vllm_ascend.ascend_forward_context.get_mc2_tokens_capacity", return_value=512),
        ):
            self.assertTrue(w2a8_mc2_enabled(cfg_ep2))
            self.assertFalse(w2a8_mc2_enabled(cfg_pcp2))
            self.assertEqual(select_moe_comm_method(num_tokens=64, vllm_config=cfg_ep2), MoECommType.MC2)
            self.assertEqual(select_moe_comm_method(num_tokens=1024, vllm_config=cfg_ep2), MoECommType.ALLGATHER)
            self.assertEqual(select_moe_comm_method(num_tokens=64, vllm_config=cfg_pcp2), MoECommType.ALLGATHER)

    def test_apply_moe_mlp_dispatches_w2a8_fused_mlp_and_validates(self):
        scheme = object.__new__(AscendW2A8FusedMoEMethod)
        output = torch.zeros((3, 64), dtype=torch.bfloat16)
        bank = NS(apply=Mock(return_value=(output, None)))
        mlp_in = NS(
            quant=NS(quant_type=QuantType.W2A8, is_quant=True),
            layer=NS(w2a8_weights=bank, global_redundant_expert_num=0),
            hidden_states=torch.zeros((3, 64), dtype=torch.bfloat16),
            group_list=torch.tensor([1, 0, 2]),
            group_list_type=1,
            dynamic_scale=None,
            dynamic_eplb=False,
            lora_context=None,
            activation="silu",
            swiglu_limit=10.0,
        )

        result, event = apply_moe_mlp(mlp_in, scheme)
        self.assertIs(result, output)
        self.assertIsNone(event)
        bank.apply.assert_called_once_with(
            mlp_in.hidden_states,
            mlp_in.group_list,
            1,
            10.0,
            dynamic_scale=None,
        )

        for field, bad_val in (("dynamic_eplb", True), ("lora_context", object()), ("activation", "gelu")):
            with self.subTest(fault=field), self.assertRaises(ValueError):
                bad_in = NS(**vars(mlp_in))
                setattr(bad_in, field, bad_val)
                scheme.apply_fused_mlp(bad_in)

    def test_shared_activation_overlap_before_mlp_flag(self):
        # Whole-FFN W2A8 schemes reuse before_dispatch_evt for shared expert overlap.
        self.assertTrue(AscendW2A8FusedMoEMethod.shared_activation_overlap_before_mlp)

    def test_grouped_topk_router_sqrtsoftplus_hash_and_tie_break(self):
        router = object.__new__(AscendGroupedTopKRouter)
        router.scoring_func = "sqrtsoftplus"
        router.use_grouped_topk = False
        router.num_expert_group = 1
        router.top_k = 2
        router.e_score_correction_bias = None
        router.routed_scaling_factor = 1.5
        router._renormalize_topk_weights = lambda w: w / w.sum(dim=-1, keepdim=True)

        # Hash routing with tid2eid (sentinel -1 maps to token 0).
        router.tid2eid = torch.tensor([[3, 1], [2, 0]], dtype=torch.int64)
        logits = torch.zeros((2, 4), dtype=torch.bfloat16)
        weights, ids = router._compute_routing(
            hidden_states=torch.zeros((2, 8), dtype=torch.bfloat16),
            router_logits=logits,
            indices_type=torch.int32,
            input_ids=torch.tensor([-1, 1], dtype=torch.int64),
        )
        self.assertTrue(torch.equal(ids, torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.full((2,), 1.5)))

        # Non-hash tie breaking picks lowest expert IDs [0, 1].
        router.tid2eid = None
        _, tie_ids = router._compute_routing(
            hidden_states=torch.zeros((1, 8), dtype=torch.bfloat16),
            router_logits=torch.zeros((1, 4), dtype=torch.float32),
            indices_type=torch.int32,
        )
        self.assertTrue(torch.equal(tie_ids, torch.tensor([[0, 1]], dtype=torch.int32)))
