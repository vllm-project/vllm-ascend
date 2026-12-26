# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the NPU MoE gating-top-k support gate.

Directly pins every branch of :func:`check_npu_moe_gating_top_k` and the
factory's router selection between the custom, fused and grouped paths.
The sigmoid factory wiring itself is covered by test_moe_gating_map_router.
"""

import unittest
from unittest.mock import MagicMock, patch

from vllm_ascend.ops.fused_moe.router import router_factory


def _patched_profile(supports_fused_moe: bool):
    profile = MagicMock()
    profile.supports.return_value = supports_fused_moe
    return patch.object(router_factory, "get_current_hardware_profile", return_value=profile)


class TestCheckNpuMoeGatingTopK(unittest.TestCase):
    def _check(self, **kwargs):
        return router_factory.check_npu_moe_gating_top_k(**kwargs)

    def test_supported_configurations(self):
        cases = {
            # Plain softmax needs no renormalization.
            "softmax_top_k_4": dict(top_k=4, renormalize=False),
            "softmax_top_k_1": dict(top_k=1, renormalize=True),
            # Sigmoid is supported only with renormalization.
            "sigmoid_renormalized": dict(top_k=2, renormalize=True, scoring_func="sigmoid"),
            "sqrtsoftplus": dict(top_k=2, renormalize=False, scoring_func="sqrtsoftplus"),
            # Missing group arguments default to a single group of one.
            "implicit_groups": dict(top_k=3, renormalize=True),
            "group_equals_expert_group": dict(
                top_k=2, renormalize=True, topk_group=8, num_expert_group=8
            ),
            "single_group_of_eight": dict(
                top_k=2, renormalize=True, topk_group=1, num_expert_group=8
            ),
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name):
                self.assertTrue(self._check(**kwargs))

    def test_unsupported_configurations(self):
        cases = {
            # Sigmoid without renormalization is not implemented.
            "sigmoid_unnormalized": dict(
                top_k=2, renormalize=False, scoring_func="sigmoid"
            ),
            "unknown_scoring_func": dict(top_k=2, renormalize=True, scoring_func="linear"),
            "custom_routing_rejected": dict(
                top_k=2, renormalize=True, custom_routing_function=lambda *args: None
            ),
            # Custom routing wins even when every other argument is valid.
            "custom_routing_with_bad_top_k": dict(
                top_k=0, renormalize=True, custom_routing_function=lambda *args: None
            ),
            "zero_top_k": dict(top_k=0, renormalize=True),
            "negative_top_k": dict(top_k=-1, renormalize=True),
            "zero_topk_group": dict(top_k=2, renormalize=True, topk_group=0),
            "negative_topk_group": dict(top_k=2, renormalize=True, topk_group=-2),
            "topk_group_exceeds_expert_group": dict(
                top_k=2, renormalize=True, topk_group=4, num_expert_group=2
            ),
            # Default topk_group of 1 cannot fit an empty group layout.
            "empty_expert_group": dict(top_k=2, renormalize=True, num_expert_group=0),
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name):
                self.assertFalse(self._check(**kwargs))


class TestCreateAscendFusedMoeRouter(unittest.TestCase):
    def test_custom_routing_selects_custom_router_first(self):
        def routing_fn(*args):
            return None

        with (
            _patched_profile(True),
            patch.object(router_factory, "CustomRoutingRouter") as custom,
            patch.object(router_factory, "AscendFusedMoERouter") as fused,
            patch.object(router_factory, "AscendGroupedTopKRouter") as grouped,
        ):
            eplb_state = MagicMock()
            router = router_factory.create_ascend_fused_moe_router(
                top_k=2,
                global_num_experts=64,
                renormalize=False,
                eplb_state=eplb_state,
                custom_routing_function=routing_fn,
            )
        self.assertIs(router, custom.return_value)
        custom.assert_called_once_with(
            top_k=2,
            global_num_experts=64,
            eplb_state=eplb_state,
            custom_routing_function=routing_fn,
            renormalize=False,
        )
        fused.assert_not_called()
        grouped.assert_not_called()

    def test_supported_gate_selects_fused_router_with_hash_arguments(self):
        hash_table = MagicMock()
        bias_vl = MagicMock()
        correction_bias = MagicMock()
        with (
            _patched_profile(False),
            patch.object(router_factory, "AscendFusedMoERouter") as fused,
            patch.object(router_factory, "AscendGroupedTopKRouter") as grouped,
        ):
            router = router_factory.create_ascend_fused_moe_router(
                top_k=4,
                global_num_experts=256,
                renormalize=True,
                num_expert_group=8,
                topk_group=2,
                scoring_func="softmax",
                num_logical_experts=128,
                hash_indices_table=hash_table,
                bias_vl=bias_vl,
                e_score_correction_bias=correction_bias,
                image_sentinel_lo=4096,
            )
        self.assertIs(router, fused.return_value)
        grouped.assert_not_called()
        kwargs = fused.call_args.kwargs
        self.assertEqual(kwargs["top_k"], 4)
        self.assertEqual(kwargs["num_expert_group"], 8)
        self.assertEqual(kwargs["topk_group"], 2)
        self.assertEqual(kwargs["num_logical_experts"], 128)
        self.assertIs(kwargs["tid2eid"], hash_table)
        self.assertIs(kwargs["bias_vl"], bias_vl)
        self.assertIs(kwargs["e_score_correction_bias"], correction_bias)
        self.assertEqual(kwargs["image_sentinel_lo"], 4096)

    def test_gate_rejection_falls_back_to_grouped_router(self):
        with (
            _patched_profile(False),
            patch.object(router_factory, "AscendFusedMoERouter") as fused,
            patch.object(router_factory, "AscendGroupedTopKRouter") as grouped,
        ):
            router = router_factory.create_ascend_fused_moe_router(
                top_k=0,
                global_num_experts=64,
                num_fused_shared_experts=2,
                use_grouped_topk=True,
            )
        self.assertIs(router, grouped.return_value)
        fused.assert_not_called()
        kwargs = grouped.call_args.kwargs
        self.assertEqual(kwargs["top_k"], 0)
        self.assertEqual(kwargs["num_fused_shared_experts"], 2)
        self.assertTrue(kwargs["use_grouped_topk"])

    def test_unknown_scoring_func_falls_back_to_grouped_router(self):
        with (
            _patched_profile(False),
            patch.object(router_factory, "AscendFusedMoERouter") as fused,
            patch.object(router_factory, "AscendGroupedTopKRouter") as grouped,
        ):
            router = router_factory.create_ascend_fused_moe_router(
                top_k=2, global_num_experts=64, scoring_func="linear"
            )
        self.assertIs(router, grouped.return_value)
        fused.assert_not_called()


if __name__ == "__main__":
    unittest.main()