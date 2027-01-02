from collections.abc import Callable

import torch
import torch.nn.functional as F
from vllm import distributed
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.config import (
    RoutingMethodType,
    get_routing_method_type,
)
from vllm.triton_utils import HAS_TRITON

from vllm_ascend import ascend_forward_context as ctx
from vllm_ascend.model_executor.expert_pool import CONTRIBUTOR, RESTRICTED, ExpertPoolState
from vllm_ascend.ops.fused_moe.router.eplb_router import AscendEplbRouter


class AscendGroupedTopKRouter(AscendEplbRouter):
    expert_pool_state: ExpertPoolState | None = None
    native_only_token_range: tuple[int, int] | None = None

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        use_grouped_topk: bool = False,
        renormalize: bool = True,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        num_fused_shared_experts: int = 0,
        eplb_state: EplbLayerState | None = None,
    ):
        super().__init__(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
        )
        self.num_logical_experts = global_num_experts
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.renormalize = renormalize
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self.e_score_correction_bias = e_score_correction_bias
        self.num_fused_shared_experts = num_fused_shared_experts
        self.use_grouped_topk = use_grouped_topk

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return get_routing_method_type(
            scoring_func=self.scoring_func,
            top_k=self.top_k,
            renormalize=self.renormalize,
            num_expert_group=self.num_expert_group if self.use_grouped_topk else None,
            has_e_score_bias=self.e_score_correction_bias is not None,
        )

    def _renormalize_topk_weights(
        self,
        topk_weights: torch.Tensor,
    ):
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights

    @staticmethod
    def _expert_group_mask(
        scores: torch.Tensor,
        num_expert_group: int,
        topk_group: int,
        *,
        sum_top_two: bool = False,
    ) -> torch.Tensor:
        rows, experts = scores.shape
        grouped = scores.reshape(rows, num_expert_group, experts // num_expert_group)
        if sum_top_two and grouped.shape[-1] >= 2:
            group_scores = grouped.topk(2, dim=-1, sorted=False).values.sum(dim=-1)
        else:
            group_scores = grouped.max(dim=-1).values
        group_ids = group_scores.to(torch.float32).topk(topk_group, dim=-1, sorted=False).indices
        mask = torch.zeros_like(group_scores)
        mask.scatter_(1, group_ids, 1)
        return mask.unsqueeze(-1).expand_as(grouped).reshape_as(scores).bool()

    def _native_grouped_topk(
        self,
        topk_weights: torch.Tensor,
    ):
        topk_group = 0 if self.topk_group is None else self.topk_group
        num_expert_group = 0 if self.num_expert_group is None else self.num_expert_group
        mask = self._expert_group_mask(topk_weights, num_expert_group, topk_group)
        return topk_weights.masked_fill(~mask, 0.0)

    @property
    def triton_pool_experts(self) -> int | None:
        if HAS_TRITON and self.num_expert_group in (None, 1) and self.topk_group in (None, 1):
            return self.num_logical_experts
        return None

    def supports_expert_pool(self, suffix_experts: int) -> bool:
        if self.eplb_state is not None or not 0 < self.top_k <= self.num_logical_experts or suffix_experts > self.top_k:
            return False
        # Only sigmoid has a reference path when Triton cannot handle the layout.
        if self.scoring_func == "sqrtsoftplus":
            return self.renormalize and self.triton_pool_experts is not None and self._supports_pool_scores()
        return self.scoring_func == "sigmoid" and self._supports_pool_scores()

    def _supports_pool_scores(self, logits: torch.Tensor | None = None) -> bool:
        # Keep non-grouped routing with a correction bias on the native path by default.
        return self.use_grouped_topk or self.e_score_correction_bias is None

    def _expert_pool_group_mask(self, scores: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        num_groups = self.num_expert_group or 1
        topk_group = self.topk_group or 1
        if not self.use_grouped_topk or topk_group == num_groups:
            return torch.ones_like(scores, dtype=torch.bool)
        return self._expert_group_mask(scores, num_groups, topk_group)

    def _apply_sigmoid_expert_pool(
        self,
        router_logits: torch.Tensor,
        native_weights: torch.Tensor,
        native_ids: torch.Tensor,
        suffix_experts: int,
        *,
        contributors: torch.Tensor,
        restricted: torch.Tensor,
        reduce_votes: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, experts = router_logits.shape
        native_compatible = native_ids.shape == (rows, self.top_k) and native_weights.shape == native_ids.shape
        raw_scores = router_logits.float().sigmoid()
        bias = self.e_score_correction_bias
        scores = raw_scores if bias is None else raw_scores + bias.float()
        eligible = self._expert_pool_group_mask(scores, router_logits) & torch.isfinite(scores)

        votes = torch.zeros(experts, dtype=torch.int32, device=router_logits.device)
        if native_compatible:
            # The anchor votes for the experts it actually selected. A suffix
            # votes for its best E eligible candidates before testing the pool.
            native_valid = (native_ids >= 0) & (native_ids < experts)
            anchor_votes = contributors & native_valid
            anchor_ids = native_ids.clamp(0, experts - 1).to(torch.int64).flatten()
            votes.scatter_add_(0, anchor_ids, anchor_votes.int().flatten())
            if suffix_experts:
                proposed = scores.masked_fill(~eligible, -torch.inf).topk(suffix_experts, dim=-1, sorted=False).indices
                suffix_votes = restricted & eligible.gather(1, proposed)
                votes.scatter_add_(0, proposed.flatten(), suffix_votes.int().flatten())

        # A shard without local votes still participates in the TP reduction.
        if reduce_votes is not None:
            votes = reduce_votes(votes)
        if not native_compatible:
            return native_weights, native_ids

        eligible = eligible & (votes > 0)
        ids = scores.masked_fill(~eligible, -torch.inf).topk(self.top_k, dim=-1, sorted=False).indices
        use_pool = restricted & eligible.gather(1, ids).all(dim=-1, keepdim=True)
        weights = raw_scores.gather(1, ids)
        if self.renormalize:
            denom = weights.sum(dim=-1, keepdim=True)
            normalizable = denom > 0
            use_pool = use_pool & normalizable
            weights = weights / torch.where(normalizable, denom, 1.0)
        weights = weights * self.routed_scaling_factor
        return (
            torch.where(use_pool, weights.to(native_weights.dtype), native_weights),
            torch.where(use_pool, ids.to(native_ids.dtype), native_ids),
        )

    def _compute_pool_routing(
        self,
        state: ExpertPoolState,
        hidden_states: torch.Tensor,
        logits: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        context = ctx._EXTRA_CTX
        if (
            context.is_draft_model
            or context.in_profile_run
            or context.moe_comm_method is None
            or (
                not state.active
                and not state.capturing
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
            )
            or logits.ndim != 2
            or logits.shape[1] != self.num_logical_experts
            or logits.shape[0] == 0
        ):
            return None
        roles = context.moe_comm_method.prepare_finalize.expert_pool_roles(state, logits.shape[0])
        if roles is None:
            return None
        reduce_votes = distributed.tensor_model_parallel_all_reduce if state.token_shards > 1 else None
        scratch = None
        if logits.dtype == torch.float32 and (experts := self.triton_pool_experts) is not None:
            scratch = state.triton_scratch.get(experts)
        if self.scoring_func == "sqrtsoftplus" and (scratch is None or not self._supports_pool_scores(logits)):
            return None

        native_weights, native_ids = self._compute_native_routing(hidden_states, logits, None, input_ids=input_ids)
        native_shape = (logits.shape[0], self.top_k)
        if (
            scratch is not None
            and native_weights.shape == native_ids.shape == native_shape
            and native_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and native_ids.dtype in (torch.int32, torch.int64)
        ):
            # Load the Triton kernels only on workers that use this path.
            from vllm_ascend.ops.triton.deepseek_expert_pool import route_experts

            raw, votes, zero_bias = scratch
            bias = self.e_score_correction_bias
            return route_experts(
                logits,
                roles,
                zero_bias if bias is None else bias.to(dtype=torch.float32).contiguous(),
                raw[: logits.shape[0]],
                votes,
                state.suffix_experts,
                self.routed_scaling_factor,
                reduce_votes=reduce_votes,
                top_k=self.top_k,
                scoring_func=self.scoring_func,
                renormalize=self.renormalize,
                native_weights=native_weights.contiguous(),
                native_ids=native_ids.contiguous(),
            )
        if self.scoring_func == "sigmoid":
            return self._apply_sigmoid_expert_pool(
                logits,
                native_weights,
                native_ids,
                state.suffix_experts,
                contributors=roles[:, None] == CONTRIBUTOR,
                restricted=roles[:, None] == RESTRICTED,
                reduce_votes=reduce_votes,
            )
        return native_weights, native_ids

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.expert_pool_state is not None:
            routed = self._compute_pool_routing(self.expert_pool_state, hidden_states, router_logits, input_ids)
            if routed is not None:
                return routed
        return self._compute_native_routing(hidden_states, router_logits, indices_type, input_ids=input_ids)

    def _compute_native_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scoring_func == "softmax":
            topk_weights = router_logits.softmax(dim=-1)
        elif self.scoring_func == "sigmoid":
            topk_weights = router_logits.sigmoid()
        elif self.scoring_func == "sqrtsoftplus":
            topk_weights = F.softplus(router_logits).sqrt()
        else:
            raise ValueError(f"Unsupported scoring function: {self.scoring_func}")

        if self.use_grouped_topk:
            if self.e_score_correction_bias is not None:
                # Store original scores before applying correction bias. We use biased
                # scores for expert selection but original scores for routing weights
                original_weights = topk_weights
                topk_weights = topk_weights + self.e_score_correction_bias.unsqueeze(0)

            # TODO: Change to npu_group_topk when the latest CANN and NNAL is available
            # >>> torch_npu._npu_group_topk(topk_weights, group_num=num_expert_group, k=topk_group)
            topk_weights = self._native_grouped_topk(topk_weights)
            # TODO bfloat16 is not supported in torch.topk with ge graph.
            if self.e_score_correction_bias is not None:
                topk_ids = torch.topk(topk_weights.to(torch.float32), k=self.top_k, dim=-1, sorted=False)[1]
                # Use original unbiased scores for the routing weights
                topk_weights = original_weights.gather(1, topk_ids)
            else:
                topk_weights, topk_ids = torch.topk(topk_weights.to(torch.float32), k=self.top_k, dim=-1, sorted=False)
            topk_ids = topk_ids.to(torch.int32)
            topk_weights = self._renormalize_topk_weights(topk_weights)
            return topk_weights * self.routed_scaling_factor, topk_ids

        if self.e_score_correction_bias is not None:
            # Use biased scores only to select expert IDs and gather weights
            # from the original unbiased scores, matching the grouped path.
            original_weights = topk_weights
            scores_for_choice = topk_weights + self.e_score_correction_bias
            topk_ids = torch.topk(scores_for_choice.to(torch.float32), k=self.top_k, dim=-1)[1]
            topk_weights = original_weights.gather(1, topk_ids)
        else:
            topk_weights, topk_ids = topk_weights.topk(self.top_k, dim=-1)

        # Required by npu_moe_init_routing
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = self._renormalize_topk_weights(topk_weights)
        topk_weights = topk_weights * self.routed_scaling_factor

        return topk_weights, topk_ids
