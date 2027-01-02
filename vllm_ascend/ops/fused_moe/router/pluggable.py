# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Keep upstream concrete constructors and metadata with Ascend routing kernels."""

from typing import cast

import torch
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import RoutingSimulatorRouter
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter

from vllm_ascend.ops.fused_moe.router.eplb_router import AscendEplbRouter
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter


class _AscendFusedRouterMixin:
    """Reconcile Ascend router fields after upstream concrete ``__init__`` finishes.

    Because the MRO runs ``AscendFusedTopKRouter.__init__`` before the upstream
    subclass assigns its own attributes, Ascend-specific aliases like
    ``tid2eid``, ``use_grouped_topk``, and ``num_logical_experts`` must be
    reconciled once ``super().__init__`` returns.
    """

    _default_use_grouped_topk: bool = False
    e_score_correction_bias: torch.Tensor | None
    bias_vl: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_grouped_topk = self._default_use_grouped_topk
        self.tid2eid = getattr(self, "_hash_indices_table", None)
        if self.e_score_correction_bias is not None:
            self.num_logical_experts = self.e_score_correction_bias.numel()
        if self.bias_vl is None and self.tid2eid is None:
            self.image_sentinel_lo = 0

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return AscendFusedTopKRouter._compute_routing(
            cast(AscendFusedTopKRouter, self),
            hidden_states,
            router_logits,
            indices_type,
            input_ids=input_ids,
        )


class AscendTopKRouter(_AscendFusedRouterMixin, FusedTopKRouter, AscendFusedTopKRouter):
    pass


class AscendGroupedRouter(_AscendFusedRouterMixin, GroupedTopKRouter, AscendFusedTopKRouter):
    _default_use_grouped_topk = True


class AscendBiasRouter(_AscendFusedRouterMixin, FusedTopKBiasRouter, AscendFusedTopKRouter):
    pass


class AscendCustomRouter(AscendEplbRouter, CustomRoutingRouter):
    pass


class AscendSimulatorRouter(AscendEplbRouter, RoutingSimulatorRouter):
    pass


class AscendZeroExpertRouter(AscendEplbRouter, ZeroExpertRouter):
    pass
