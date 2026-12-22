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
from inspect import Parameter, signature
from types import MethodType
from typing import Any

import torch
import vllm.model_executor.layers.fused_moe as _fused_moe_pkg
import vllm.model_executor.layers.fused_moe.layer as _fused_moe_layer
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter

from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops.fused_moe.eplb import use_allgather_eplb
from vllm_ascend.ops.fused_moe.router.router_factory import create_ascend_fused_moe_router

_EPLB_ROUTER_ADAPTED = "_vllm_ascend_eplb_router_adapted"

# Capture the real original before fused_moe.py's module-level code runs.
_original_FusedMoE = _fused_moe_layer.FusedMoEFactory


@cache
def _compose_routed_experts_cls(routed_experts_cls: type, oot_cls: type) -> type:
    # vLLM #52209 passes GptOssRoutedExperts explicitly. PluggableLayer's OOT
    # dispatch is class-name based, so an explicit subclass bypasses the
    # registered OOT RoutedExperts implementation. Compose both contracts:
    # keep the model-specific loading overrides first in the MRO while using
    # the registered Ascend RoutedExperts class for initialization and execution.
    return type(
        f"Ascend{routed_experts_cls.__name__}",
        (routed_experts_cls, oot_cls),
        {"__module__": __name__},
    )


def _adapt_routed_experts_cls(routed_experts_cls: Any | None) -> Any | None:
    if routed_experts_cls is None or not isinstance(routed_experts_cls, type):
        return routed_experts_cls

    # Respect an explicit class's own OOT registration before composing it with
    # the default RoutedExperts OOT class (renaming would bypass its lookup).
    if maybe_get_oot_by_class(routed_experts_cls) is not routed_experts_cls:
        return routed_experts_cls

    oot_cls = maybe_get_oot_by_class(RoutedExperts)
    if oot_cls is RoutedExperts or issubclass(routed_experts_cls, oot_cls) or issubclass(oot_cls, routed_experts_cls):
        return routed_experts_cls

    return _compose_routed_experts_cls(routed_experts_cls, oot_cls)


def _get_loaded_ascend_routed_experts_cls() -> type | None:
    # Avoid importing vllm_ascend.ops in non-worker processes; if an Ascend
    # RoutedExperts class is active, its defining module is already loaded.
    mod = sys.modules.get("vllm_ascend.ops.fused_moe.routed_experts")
    ascend_cls = getattr(mod, "AscendRoutedExperts", None) if mod is not None else None
    return ascend_cls if isinstance(ascend_cls, type) else None


def _accepts_n_shared_experts_kwarg(routed_experts_cls: type) -> bool:
    for base in routed_experts_cls.__mro__:
        init = base.__dict__.get("__init__")
        if init is None:
            continue
        try:
            params = signature(init).parameters
        except (TypeError, ValueError):
            return False
        param = params.get("n_shared_experts")
        if param is not None:
            return param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        if not any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
            return False
    return False


def _uses_expert_substitution(
    num_experts: int,
    top_k: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> bool:
    make_sub = getattr(_fused_moe_layer, "make_expert_substitution", None)
    if make_sub is None:
        return False

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False

    try:
        bound = signature(_original_FusedMoE).bind_partial(num_experts, top_k, *args, **kwargs)
    except TypeError:
        return False

    prefix = bound.arguments.get("prefix", "")
    hidden_size = bound.arguments.get("hidden_size")
    params_dtype = bound.arguments.get("params_dtype")
    if not isinstance(prefix, str) or not isinstance(hidden_size, int):
        return False

    try:
        return make_sub(vllm_config.model_config, prefix, num_experts, hidden_size, params_dtype) is not None
    except Exception:
        return False


def _should_forward_n_shared_experts(
    routed_experts_cls: Any | None,
    *,
    num_experts: int,
    top_k: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> bool:
    if routed_experts_cls in (None, RoutedExperts) and _uses_expert_substitution(num_experts, top_k, args, kwargs):
        return False

    target_cls = RoutedExperts if routed_experts_cls is None else routed_experts_cls
    if not isinstance(target_cls, type):
        return False

    effective_cls = maybe_get_oot_by_class(target_cls)
    if not isinstance(effective_cls, type):
        return False

    ascend_cls = _get_loaded_ascend_routed_experts_cls()
    if ascend_cls is None or not issubclass(effective_cls, ascend_cls):
        return False

    return _accepts_n_shared_experts_kwarg(effective_cls)


def _ascend_apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
    # Preserve BaseRouter's selection flow when TopK already returned physical IDs.
    if getattr(self, "_use_gating_top_k_with_map", False):
        return topk_ids
    eplb_state = self.eplb_state
    if eplb_state is None:
        return topk_ids
    self._validate_eplb_state()
    expert_replica_routing_table = eplb_state.expert_replica_routing_table
    if use_allgather_eplb():
        expert_replica_routing_table = eplb_state.allgather_expert_replica_routing_table
    if expert_replica_routing_table is None:
        raise RuntimeError("Ascend EPLB expert replica routing table is not initialized.")
    return torch.ops.vllm.ascend_eplb_map_to_physical(
        topk_ids,
        expert_replica_routing_table,
    )


def _adapt_eplb_router(router, enable_eplb: bool) -> None:
    """Attach only the Ascend EPLB state and mapping operation."""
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
    if n_shared_experts is not None and _should_forward_n_shared_experts(
        routed_experts_cls,
        num_experts=num_experts,
        top_k=top_k,
        args=args,
        kwargs=kwargs,
    ):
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
        routed_scale_mode=routed_scale_mode,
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
