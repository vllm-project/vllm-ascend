# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Keep upstream concrete constructors and metadata with Ascend routing kernels."""

import torch
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import RoutingSimulatorRouter
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter

from vllm_ascend.ops.fused_moe.router.eplb_router import AscendEplbRouter
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.ops.fused_moe.router.router_factory import check_npu_moe_gating_top_k


def _sync_ascend_router_state(router: AscendFusedTopKRouter, *, use_grouped_topk: bool = False) -> None:
    """Sync Ascend router fields after upstream concrete ``__init__`` finishes.

    Because the MRO runs ``AscendFusedTopKRouter.__init__`` before the upstream
    subclass assigns its own attributes, Ascend-specific aliases like
    ``tid2eid``, ``use_grouped_topk``, and ``num_logical_experts`` must be
    reconciled once ``super().__init__`` returns.
    """
    router.use_grouped_topk = use_grouped_topk
    router.tid2eid = getattr(router, "_hash_indices_table", None)
    if router.e_score_correction_bias is not None:
        router.num_logical_experts = router.e_score_correction_bias.numel()
    if router.bias_vl is None and not hasattr(router, "_hash_indices_table"):
        router.image_sentinel_lo = 0


def _compute_routing(
    self: AscendFusedTopKRouter,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    indices_type: torch.dtype | None,
    *,
    input_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not check_npu_moe_gating_top_k(
        self.top_k, self.renormalize, self.topk_group, self.num_expert_group, self.scoring_func
    ):
        return AscendGroupedTopKRouter._compute_routing(
            self, hidden_states, router_logits, indices_type, input_ids=input_ids
        )
    return AscendFusedTopKRouter._compute_routing(self, hidden_states, router_logits, indices_type, input_ids=input_ids)


class AscendTopKRouter(FusedTopKRouter, AscendFusedTopKRouter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _sync_ascend_router_state(self)

    _compute_routing = _compute_routing


class AscendGroupedRouter(GroupedTopKRouter, AscendFusedTopKRouter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _sync_ascend_router_state(self, use_grouped_topk=True)

    _compute_routing = _compute_routing


class AscendBiasRouter(FusedTopKBiasRouter, AscendFusedTopKRouter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _sync_ascend_router_state(self)

    _compute_routing = _compute_routing


class AscendCustomRouter(AscendEplbRouter, CustomRoutingRouter):
    pass


class AscendSimulatorRouter(AscendEplbRouter, RoutingSimulatorRouter):
    pass


class AscendZeroExpertRouter(AscendEplbRouter, ZeroExpertRouter):
    pass
