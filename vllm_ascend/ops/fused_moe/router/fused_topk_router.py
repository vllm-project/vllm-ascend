#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.utils.math_utils import round_up

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.eplb import use_allgather_eplb
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.utils import enable_custom_op

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import LayerOffloadBinding

DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID = 129257
DEEPSEEK_V4_IMAGE_SENTINEL_COUNT = 5
MOE_GATING_EXPERT_GROUP_ALIGNMENT = 32
MOE_GATING_MAX_ALIGNED_EXPERTS = 2048


def deepseek_v4_image_token_mask(input_ids: torch.Tensor, image_sentinel_lo: int) -> torch.Tensor:
    image_hi = image_sentinel_lo + DEEPSEEK_V4_IMAGE_SENTINEL_COUNT
    return (input_ids >= image_sentinel_lo) & (input_ids < image_hi)


def select_deepseek_v4_vision_experts(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor | None,
    bias_vl: torch.Tensor | None,
    text_bias: torch.Tensor | None,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
    image_sentinel_lo: int = DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
    bias_alt: torch.Tensor | None = None,
    alt_token_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select text experts and apply per-row vision/alternate routing biases.

    DeepSeek-V4 vision checkpoints borrow five consecutive in-vocabulary
    sentinel ids for IMAGE_START..IMAGE_END. When ``bias_alt`` is provided,
    rows whose raw token ID equals ``alt_token_id`` (>= 0) use ``bias_alt``
    before draft/padding ``-1`` IDs are mapped to 0.
    """
    scores = torch.nn.functional.softplus(router_logits).sqrt()
    raw_input_ids = input_ids.to(torch.int64)
    safe_input_ids = torch.where(raw_input_ids == -1, 0, raw_input_ids)
    image_mask = (
        deepseek_v4_image_token_mask(safe_input_ids, image_sentinel_lo)
        if bias_vl is not None
        else torch.zeros_like(raw_input_ids, dtype=torch.bool)
    )
    row_bias = text_bias.to(scores.dtype).unsqueeze(0) if text_bias is not None else torch.zeros_like(scores)
    if bias_vl is not None:
        row_bias = torch.where(image_mask.unsqueeze(-1), bias_vl.to(scores.dtype).unsqueeze(0), row_bias)
    if bias_alt is not None and alt_token_id >= 0:
        alt_mask = (raw_input_ids == alt_token_id).unsqueeze(-1)
        row_bias = torch.where(alt_mask, bias_alt.to(scores.dtype).unsqueeze(0), row_bias)
    dynamic_ids = torch.topk(
        scores + row_bias,
        k=top_k,
        dim=-1,
        sorted=True,
    ).indices
    if tid2eid is None:
        topk_ids = dynamic_ids
    else:
        lookup_ids = torch.where(image_mask, 0, safe_input_ids)
        text_ids = tid2eid[lookup_ids].to(torch.int64)
        topk_ids = torch.where(image_mask.unsqueeze(-1), dynamic_ids, text_ids)
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(topk_weights.dtype).tiny
        )
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights, topk_ids


class AscendFusedTopKRouter(AscendGroupedTopKRouter):
    """Router adapter that uses Ascend's existing expert-selection path."""

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        eplb_state: EplbLayerState | None = None,
        num_logical_experts: int | None = None,
        tid2eid: torch.Tensor | None = None,
        bias_vl: torch.Tensor | None = None,
        image_sentinel_lo: int = DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
        select_experts_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        super().__init__(
            top_k=top_k,
            global_num_experts=global_num_experts,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            eplb_state=eplb_state,
        )
        self.renormalize = renormalize
        self.use_grouped_topk = use_grouped_topk
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.custom_routing_function = custom_routing_function
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self.e_score_correction_bias = e_score_correction_bias
        self.num_logical_experts = num_logical_experts if num_logical_experts is not None else global_num_experts
        self.tid2eid = tid2eid
        self.bias_vl = bias_vl
        self.e_score_correction_bias_non_bos: torch.Tensor | None = None
        self.bias_vl_non_bos: torch.Tensor | None = None
        self.non_bos_guard_bos_token_id: int = 0
        self.image_sentinel_lo = image_sentinel_lo
        self._expert_pool_binding: LayerOffloadBinding | None = None
        # Model routing configuration (including capture) must be finalized before the first call.
        self._use_gating_top_k_with_map: bool | None = None
        self.routing_input_ids_buffer: torch.Tensor | None = None
        self.is_routing_input_ids_producer = False

    def _prepare_routing_input_ids(self, input_ids: torch.Tensor, num_tokens: int) -> torch.Tensor:
        comm_type = _EXTRA_CTX.moe_comm_type
        buffer = self.routing_input_ids_buffer if comm_type == MoECommType.ALLGATHER else None
        if buffer is not None:
            # Both supported ID widths share one graph-stable allocation.
            buffer = buffer.view(input_ids.dtype)[:num_tokens]
            if not self.is_routing_input_ids_producer:
                return buffer

        if comm_type == MoECommType.ALLGATHER:
            prepare_finalize = _EXTRA_CTX.moe_comm_method.prepare_finalize
            input_ids = prepare_finalize.all_gather_input_ids(input_ids)
        else:
            input_ids = _EXTRA_CTX.moe_comm_method.pad_and_split_input_ids(input_ids)
            if input_ids.numel() != num_tokens:
                # Match the TP chunk when communication has not already
                # aligned the IDs with the local router rows.
                input_ids = sequence_parallel_chunk(input_ids.reshape(-1, 1)).reshape(-1)
        if buffer is not None:
            # The first consuming layer overwrites these rows on every call.
            buffer.copy_(input_ids)
            return buffer
        return input_ids

    def is_fused_supported(
        self,
        router_logits: torch.Tensor,
    ) -> bool:
        topk_group = self.topk_group if self.topk_group is not None else 1
        num_expert_group = self.num_expert_group if self.num_expert_group is not None else 1
        if not 1 <= topk_group <= num_expert_group:
            return False
        experts_per_group, remainder = divmod(router_logits.shape[-1], num_expert_group)
        return (
            remainder == 0
            and experts_per_group > 2
            and 1 <= self.top_k <= experts_per_group * topk_group
            and round_up(experts_per_group, MOE_GATING_EXPERT_GROUP_ALIGNMENT) * num_expert_group
            <= MOE_GATING_MAX_ALIGNED_EXPERTS
        )

    def _can_fuse_gating_map(self) -> bool:
        if self.eplb_state is None or self.capture_fn is not None:
            return False
        if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "moe_gating_top_k_hash"):
            return False
        if self.scoring_func == "sqrtsoftplus":
            return (
                self.num_expert_group in (None, 1)
                and self.topk_group in (None, 1)
                and (
                    (self.bias_vl is None and self.e_score_correction_bias_non_bos is None)
                    or get_current_hardware_profile().supports(HardwareCapability.MOE_GATING_TOP_K_HASH_VISION)
                )
            )
        return True

    def clear_non_bos_expert_guard(self) -> None:
        self.e_score_correction_bias_non_bos = None
        self.bias_vl_non_bos = None
        self.non_bos_guard_bos_token_id = 0
        self._use_gating_top_k_with_map = None

    def configure_non_bos_expert_guard(
        self,
        expert_ids: tuple[int, ...] | list[int],
        *,
        mask_value: float = -10000.0,
        bos_token_id: int = 0,
    ) -> None:
        if self.e_score_correction_bias is None:
            raise ValueError("Non-BOS expert guard requires e_score_correction_bias.")
        idx = list(expert_ids)
        bias_non_bos = self.e_score_correction_bias.detach().clone()
        bias_non_bos[idx] = mask_value
        self.e_score_correction_bias_non_bos = bias_non_bos.contiguous()
        if self.bias_vl is not None:
            bias_vl_non_bos = self.bias_vl.detach().clone()
            bias_vl_non_bos[idx] = mask_value
            self.bias_vl_non_bos = bias_vl_non_bos.contiguous()
        else:
            self.bias_vl_non_bos = None
        self.non_bos_guard_bos_token_id = int(bos_token_id)
        self._use_gating_top_k_with_map = None

    def _get_gating_map_table(self) -> torch.Tensor | None:
        if not self._use_gating_top_k_with_map:
            return None
        table = (
            self.eplb_state.allgather_expert_replica_routing_table
            if use_allgather_eplb()
            else self.eplb_state.expert_replica_routing_table
        )
        if table is None:
            raise RuntimeError("Fused EPLB mapping requires an initialized expert replica routing table.")
        return table

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        binding = self._expert_pool_binding
        pool = binding.dspark_expert_pool if binding is not None else None
        if pool is not None and pool.active and (not _EXTRA_CTX.in_profile_run) and (not _EXTRA_CTX.is_draft_model):
            routed = pool.route(self, router_logits)
            if not pool.has_native_rows:
                return routed
            native = self._compute_native_routing(hidden_states, router_logits, indices_type, input_ids=input_ids)
            return pool.merge_native(routed, native)
        return self._compute_native_routing(hidden_states, router_logits, indices_type, input_ids=input_ids)

    def _compute_native_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
        input_ids_are_local: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused_supported = self.is_fused_supported(router_logits)
        # The expert count and group layout are fixed for this router, so
        # changes in the token count do not affect the cached gating-map choice.
        if self._use_gating_top_k_with_map is None:
            self._use_gating_top_k_with_map = fused_supported and self._can_fuse_gating_map()
        guard_active = self.e_score_correction_bias_non_bos is not None
        if self.bias_vl is None and not guard_active and not fused_supported:
            return super()._compute_routing(
                hidden_states=hidden_states,
                router_logits=router_logits,
                indices_type=indices_type,
                input_ids=input_ids,
            )

        topk_group = self.topk_group if self.topk_group is not None else 1
        num_expert_group = self.num_expert_group if self.num_expert_group is not None else 1
        renorm = int(self.renormalize)
        if self.scoring_func == "sqrtsoftplus":
            if self.tid2eid is not None or self.bias_vl is not None or guard_active:
                if input_ids is None:
                    raise ValueError("DeepSeek V4 vision/hash/guarded MoE routing requires input_ids.")
                if not input_ids_are_local:
                    input_ids = self._prepare_routing_input_ids(input_ids, router_logits.shape[0])
                tid2eid_ones = self.tid2eid.to(torch.int32) if self.tid2eid is not None else None
            else:
                input_ids = None
                tid2eid_ones = None
            text_bias = self.e_score_correction_bias_non_bos if guard_active else self.e_score_correction_bias
            bias_vl = self.bias_vl_non_bos if (guard_active and self.bias_vl is not None) else self.bias_vl
            bias_alt = self.e_score_correction_bias if guard_active else None
            alt_token_id = self.non_bos_guard_bos_token_id if guard_active else -1
            fused_row_bias = fused_supported and get_current_hardware_profile().supports(
                HardwareCapability.MOE_GATING_TOP_K_HASH_VISION
            )
            if (bias_vl is not None or guard_active) and input_ids is not None and not fused_row_bias:
                topk_weights, topk_ids = select_deepseek_v4_vision_experts(
                    router_logits=router_logits,
                    input_ids=input_ids,
                    tid2eid=tid2eid_ones,
                    bias_vl=bias_vl,
                    text_bias=text_bias,
                    top_k=self.top_k,
                    renormalize=self.renormalize,
                    routed_scaling_factor=self.routed_scaling_factor,
                    image_sentinel_lo=self.image_sentinel_lo,
                    bias_alt=bias_alt,
                    alt_token_id=alt_token_id,
                )
                return topk_weights.to(torch.float32), topk_ids.to(
                    torch.int32 if indices_type is None else indices_type
                )
            if bias_vl is not None and bias_vl.dtype != router_logits.dtype:
                bias_vl = bias_vl.to(router_logits.dtype)
            if text_bias is not None and text_bias.dtype != router_logits.dtype:
                text_bias = text_bias.to(router_logits.dtype)
            if bias_alt is not None and bias_alt.dtype != router_logits.dtype:
                bias_alt = bias_alt.to(router_logits.dtype)
            expert_replica_routing_table = self._get_gating_map_table()
            alt_kwargs: dict[str, object] = (
                {"bias_alt": bias_alt, "alt_token_id": alt_token_id} if bias_alt is not None else {}
            )
            topk_weights, topk_ids, _ = torch.ops._C_ascend.moe_gating_top_k_hash(
                x=router_logits,
                k=self.top_k,
                bias=text_bias,
                input_ids=input_ids,
                tid2eid=tid2eid_ones,
                k_group=topk_group,
                group_count=num_expert_group,
                routed_scaling_factor=self.routed_scaling_factor,
                eps=1e-20,
                group_select_mode=1,
                # Keep the legacy sqrtsoftplus normalization contract.
                renorm=0,
                norm_type=2,
                out_flag=False,
                bias_vl=bias_vl,
                image_sentinel_lo=self.image_sentinel_lo,
                image_sentinel_count=DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
                expert_replica_routing_table=expert_replica_routing_table,
                **alt_kwargs,
            )
            return topk_weights.to(torch.float32), topk_ids.to(torch.int32 if indices_type is None else indices_type)
        norm_type = 0 if self.scoring_func == "softmax" else 1
        if self.e_score_correction_bias is not None and self.e_score_correction_bias.dtype != router_logits.dtype:
            self.e_score_correction_bias = self.e_score_correction_bias.to(router_logits.dtype)
        if self._use_gating_top_k_with_map:
            topk_weights, topk_ids, _ = torch.ops._C_ascend.moe_gating_top_k_hash(
                x=router_logits,
                k=self.top_k,
                k_group=topk_group,
                group_count=num_expert_group,
                group_select_mode=1,
                renorm=renorm,
                norm_type=norm_type,
                out_flag=False,
                routed_scaling_factor=self.routed_scaling_factor,
                eps=1e-20,
                bias=self.e_score_correction_bias,
                expert_replica_routing_table=self._get_gating_map_table(),
            )
            return topk_weights, topk_ids
        topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k(
            router_logits,
            k=self.top_k,
            k_group=topk_group,
            group_count=num_expert_group,
            group_select_mode=1,
            renorm=renorm,
            norm_type=norm_type,  # 0: softmax; 1: sigmoid
            out_flag=False,
            routed_scaling_factor=self.routed_scaling_factor,
            eps=1e-20,
            bias=self.e_score_correction_bias,
        )

        return topk_weights, topk_ids
