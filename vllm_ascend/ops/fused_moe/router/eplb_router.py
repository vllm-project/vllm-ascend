# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from typing import Any

import torch
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops.fused_moe.eplb import use_allgather_eplb_routing


class AscendEplbRouter(BaseRouter):
    """Keep Ascend EPLB state and mapping with the router that consumes them."""

    _eplb_state: Any = None

    @property
    def eplb_state(self) -> Any:  # type: ignore[override]
        return self._eplb_state

    @eplb_state.setter
    def eplb_state(self, state: Any) -> None:
        if isinstance(state, EplbLayerState) and not isinstance(state, AscendEplbLayerState):
            state = AscendEplbLayerState.from_upstream(state)
        self._eplb_state = state

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        # Preserve BaseRouter's selection flow when TopK already returned physical IDs.
        if getattr(self, "_use_gating_top_k_with_map", False):
            return topk_ids
        eplb_state = self.eplb_state
        if eplb_state is None:
            return topk_ids
        self._validate_eplb_state()
        routing_table = eplb_state.expert_replica_routing_table
        if use_allgather_eplb_routing():
            routing_table = eplb_state.allgather_expert_replica_routing_table
        if routing_table is None:
            raise RuntimeError("Ascend EPLB expert replica routing table is not initialized.")
        return torch.ops.vllm.ascend_eplb_map_to_physical(topk_ids, routing_table)
