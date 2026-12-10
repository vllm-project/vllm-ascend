#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

# Patch vllm's MoE factory to use AscendMoERunner by default.
#
# vLLM v0.26.0 exports the factory as FusedMoE, while vLLM main renamed it
# to FusedMoEFactory. We patch the exact binding for the active version lane
# in both the package __init__ and layer module before any model is imported.
#
# Import order in worker.__init__:
#   1. adapt_patch()  ->  this file runs  ->  MoE factory patched
#   2. from vllm_ascend import ops
#   3. model loading  ->  deepseek_v2 imported  ->  gets patched factory  ✓

import sys
from collections.abc import Callable
from functools import cache
from inspect import signature
from types import MethodType, SimpleNamespace
from typing import Any

import torch
import vllm.model_executor.layers.fused_moe as _fused_moe_pkg
import vllm.model_executor.layers.fused_moe.layer as _fused_moe_layer
from vllm.distributed import get_ep_group
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.distributed.eplb.lplb import lplb_redirect
from vllm_ascend.distributed.eplb.lplb.route_override import active as _route_override_active
from vllm_ascend.distributed.eplb.lplb.route_override import apply as _route_override_apply
from vllm_ascend.ops.fused_moe.eplb import use_allgather_eplb
from vllm_ascend.ops.fused_moe.router.router_factory import create_ascend_fused_moe_router
from vllm_ascend.utils import vllm_version_is

_EPLB_ROUTER_ADAPTED = "_vllm_ascend_eplb_router_adapted"

# Capture the real original before fused_moe.py's module-level code runs.
_original_FusedMoE = _fused_moe_layer.FusedMoEFactory


@cache
def _adapt_routed_experts_cls(routed_experts_cls: Any | None) -> Any | None:
    if routed_experts_cls is None:
        return None

    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

    if issubclass(routed_experts_cls, AscendRoutedExperts):
        return routed_experts_cls

    # vLLM #52209 passes GptOssRoutedExperts explicitly. PluggableLayer's OOT
    # dispatch is class-name based, so an explicit subclass bypasses the
    # registered AscendRoutedExperts implementation. Compose both contracts:
    # keep the model-specific loading overrides first in the MRO while using
    # AscendRoutedExperts for initialization and device execution.
    return type(
        f"Ascend{routed_experts_cls.__name__}",
        (routed_experts_cls, AscendRoutedExperts),
        {"__module__": __name__},
    )


def _ascend_apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
    # Preserve BaseRouter's selection flow when TopK already returned physical IDs.
    if getattr(self, "_use_gating_top_k_with_map", False):
        return topk_ids
    eplb_state = self.eplb_state
    if eplb_state is None:
        return topk_ids
    self._validate_eplb_state()
    if _route_override_active():
        # Measurement hook (VLLM_ASCEND_ROUTE_OVERRIDE): scripted hotspot
        # workloads. Applied on logical ids so both LPLB arms see the same
        # forced load.
        topk_ids = _route_override_apply(topk_ids, getattr(self, "layer_name", ""))
    if getattr(self, "_lplb_enabled", False):
        # LPLB：逻辑 id 经 LP/Relief 动态分流（count→solve→map）；
        # 返回 None（无表/空批/门控拒绝）时回退上游副本路由表。
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        redirected = lplb_redirect(_LplbRouterLayerView(self), topk_ids, _EXTRA_CTX.in_profile_run)
        if redirected is not None:
            return redirected
    expert_replica_routing_table = eplb_state.expert_replica_routing_table
    if use_allgather_eplb():
        expert_replica_routing_table = eplb_state.allgather_expert_replica_routing_table
    if expert_replica_routing_table is None:
        raise RuntimeError("Ascend EPLB expert replica routing table is not initialized.")
    return torch.ops.vllm.ascend_eplb_map_to_physical(
        topk_ids,
        expert_replica_routing_table,
    )


class _LplbRouterLayerView:
    """Adapter feeding ``lplb_redirect`` from a router.

    ``lplb_redirect`` reads ``eplb_layer_index`` and ``moe_config.ep_group``
    off its layer argument; the router carries neither natively.
    """

    __slots__ = ("eplb_layer_index", "moe_config")

    def __init__(self, router) -> None:
        self.eplb_layer_index = getattr(router, "lplb_layer_index", -1)
        self.moe_config = SimpleNamespace(ep_group=get_ep_group())


_LPLB_LAYER_SEQ = 0


def _adapt_eplb_router(router, enable_eplb: bool) -> None:
    """Attach only the Ascend EPLB state and mapping operation."""
    global _LPLB_LAYER_SEQ
    if not enable_eplb or getattr(router, _EPLB_ROUTER_ADAPTED, False):
        return

    if router.eplb_state is None:
        router.eplb_state = AscendEplbLayerState()
    elif not isinstance(router.eplb_state, AscendEplbLayerState):
        router.eplb_state = AscendEplbLayerState.from_upstream(router.eplb_state)

    original_apply_mapping = type(router)._apply_eplb_mapping
    if tuple(signature(original_apply_mapping).parameters) != ("self", "topk_ids"):
        raise RuntimeError(
            f"Unsupported vLLM MoE router contract: {type(router).__name__}._apply_eplb_mapping signature changed."
        )
    router._apply_eplb_mapping = MethodType(_ascend_apply_eplb_mapping, router)
    # LPLB：给本 MoE 层发确定性序号（与旧 VllmEplbAdaptor.register_layer 同语义，
    # planner 的层表按此索引存取）。
    router.lplb_layer_index = _LPLB_LAYER_SEQ
    _LPLB_LAYER_SEQ += 1
    try:
        lplb_on = bool(get_ascend_config().eplb_config.enable_lplb)
    except RuntimeError:
        # Ascend config not initialized (e.g. unit tests constructing FusedMoE
        # directly): LPLB stays off, matching the pre-LPLB behaviour.
        lplb_on = False
    if lplb_on and get_ascend_config().enable_force_eplb:
        logger.warning_once("enable_lplb conflicts with enable_force_eplb; LPLB disabled")
        lplb_on = False
    router._lplb_enabled = lplb_on
    setattr(router, _EPLB_ROUTER_ADAPTED, True)


def _ascend_FusedMoE(
    num_experts: int,
    top_k: int,
    *args,
    renormalize: bool = True,
    use_grouped_topk: bool = False,
    num_expert_group: int | None = None,
    topk_group: int | None = None,
    custom_routing_function: Callable | None = None,
    router: FusedMoERouter | None = None,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    enable_eplb: bool = False,
    num_redundant_experts: int = 0,
    n_shared_experts: int | None = None,
    apply_routed_scale_to_output: bool = False,
    divide_shared_output_in_fp16: bool = False,
    routed_scale_mode: Any | None = None,
    hash_indices_table: torch.Tensor | None = None,
    runner_cls: Any | None = None,
    runner_args: dict[str, Any] | None = None,
    routed_experts_cls: Any | None = None,
    routed_experts_args: dict[str, Any] | None = None,
    hash: Any | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 129257,
    **kwargs,
):
    # Ascend-owned model callers retain the release booleans; native main
    # callers pass the enum introduced by vLLM #66859. Normalize before
    # constructing either the router or the native factory to scale once.
    scaling_kwargs: dict[str, Any]
    if vllm_version_is("0.34.0"):
        scaling_kwargs = {"apply_routed_scale_to_output": apply_routed_scale_to_output}
    else:
        from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode

        if routed_scale_mode is None:
            routed_scale_mode = (
                RoutedScaleMode.OUTPUT_FP16_GUARD
                if apply_routed_scale_to_output and divide_shared_output_in_fp16
                else RoutedScaleMode.OUTPUT
                if apply_routed_scale_to_output
                else RoutedScaleMode.ROUTER
            )
        apply_routed_scale_to_output = routed_scale_mode.scales_output
        scaling_kwargs = {"routed_scale_mode": routed_scale_mode}
    if router is None:
        router = create_ascend_fused_moe_router(
            top_k=top_k,
            global_num_experts=num_experts + num_redundant_experts,
            renormalize=renormalize,
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor if not apply_routed_scale_to_output else 1.0,
            e_score_correction_bias=e_score_correction_bias,
            num_logical_experts=num_experts,
            hash_indices_table=hash_indices_table,
            bias_vl=bias_vl,
            image_sentinel_lo=image_sentinel_lo,
            eplb_state=AscendEplbLayerState() if enable_eplb else None,
        )
    routed_experts_cls = _adapt_routed_experts_cls(routed_experts_cls)
    routed_experts_args = dict(routed_experts_args) if routed_experts_args is not None else {}
    routed_experts_args["n_shared_experts"] = n_shared_experts
    runner = _original_FusedMoE(
        *args,
        num_experts=num_experts,
        top_k=top_k,
        renormalize=renormalize,
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        custom_routing_function=custom_routing_function,
        router=router,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        e_score_correction_bias=e_score_correction_bias,
        enable_eplb=enable_eplb,
        num_redundant_experts=num_redundant_experts,
        n_shared_experts=n_shared_experts,
        **scaling_kwargs,
        hash_indices_table=hash_indices_table,
        runner_cls=runner_cls,
        runner_args=runner_args,
        routed_experts_cls=routed_experts_cls,
        routed_experts_args=routed_experts_args,
        **kwargs,
    )
    _adapt_eplb_router(runner.router, enable_eplb)
    if enable_eplb:
        from vllm_ascend.ops.triton.eplb import _EPLB_MAP_KERNEL

        # The model runner holds its JIT registry window during construction.
        _EPLB_MAP_KERNEL.register_warmup(num_experts, top_k)
    return runner


_fused_moe_layer.FusedMoEFactory = _ascend_FusedMoE
_fused_moe_pkg.FusedMoEFactory = _ascend_FusedMoE


for module_name, module in list(sys.modules.items()):
    if not module_name.startswith("vllm.model_executor.models") or module is None:
        continue
    if module.__dict__.get("FusedMoEFactory") is _original_FusedMoE:
        module.__dict__["FusedMoEFactory"] = _ascend_FusedMoE
