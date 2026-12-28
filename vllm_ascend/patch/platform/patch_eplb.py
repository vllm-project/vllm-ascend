# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Narrow vLLM EPLB construction, execution, and commit adapters for Ascend."""

from collections.abc import Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from inspect import signature
from typing import Any, Literal, get_args

import numpy as np
import torch
from pydantic.dataclasses import rebuild_dataclass
from vllm.config import get_current_vllm_config
from vllm.config import parallel as _parallel_config
from vllm.distributed import get_eplb_group
from vllm.distributed.eplb import async_worker as _async_worker
from vllm.distributed.eplb import eplb_communicator as _eplb_communicator
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import routed_experts as _routed_experts
from vllm.model_executor.model_loader import base_loader as _base_loader
from vllm.model_executor.model_loader import default_loader as _default_loader
from vllm.model_executor.model_loader import ep_weight_filter as _ep_weight_filter
from vllm.model_executor.model_loader import utils as _loader_utils
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from vllm_ascend.distributed.eplb.eplb_communicator import (
    AscendGlooEplbCommunicator,
    AscendHixlEplbCommunicator,
)
from vllm_ascend.distributed.eplb.eplb_state import (
    ASYNC_EPLB_CYCLE_COMMITTED_LOG,
    EXPERT_MAPPING_EP_SIZE,
    AscendEplbState,
    refresh_model_routing_tables,
)
from vllm_ascend.distributed.eplb.explicit_transfer import stage_explicit_layer_transfer
from vllm_ascend.distributed.eplb.hixl_migration import (
    _AscendAsyncLayerResult,
    _commit_ascend_maps_for_layer,
    _prepare_commit_maps,
    _publish_noop_cycle_ack,
    _run_direct_layer_waves,
    _zero_copy_wave_schedule,
    _ZeroCopyTransferMetadata,
)
from vllm_ascend.distributed.eplb.placement import ACTIVE_STATIC_CONTROLLER
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.zero_copy_planner import ZeroCopyInfeasibleError

_PATCH_MARKER = "_vllm_ascend_eplb_patch"
# Old async APIs pass one target layer at a time. Preserve the augmented full
# target on its per-model communicator until the last workspace commit.
_EXPLICIT_TRANSFER_TARGET_ATTR = "_vllm_ascend_explicit_transfer_target"
_ASCEND_EPLB_POLICIES = ("default", "stair")
# Sentinel telling build_expert_params_mapping to omit redundant weight aliases
# when static EPLB maps logical expert IDs directly to local slots.
_STATIC_EXPERT_MAPPING_EP_SIZE = -1
_STATIC_FILTER_IDS: ContextVar[set[int] | None] = ContextVar("vllm_ascend_static_eplb_filter_ids", default=None)


class _DeferredConsumedEvent:
    """Delay the worker acknowledgement until Ascend commit hooks finish."""

    def __init__(self, consumed_event) -> None:
        self._consumed_event = consumed_event
        self._recorded = False
        self._stream = None

    def record(self, stream=None) -> None:
        if self._recorded:
            raise RuntimeError("EPLB result consumption was acknowledged more than once.")
        self._recorded = True
        self._stream = stream

    def flush(self) -> None:
        if not self._recorded:
            raise RuntimeError("Upstream EPLB workspace move did not acknowledge the pending result.")
        self._consumed_event.record(self._stream)


class _CudaAlikeEplbPlatformProxy:
    """Delegate platform operations while exposing EPLB validation capability."""

    def __init__(self, platform) -> None:
        self._platform = platform

    def is_cuda_alike(self) -> bool:
        return _is_npu_platform(self._platform) or self._platform.is_cuda_alike()

    def supports_eplb(self) -> bool:
        return _is_npu_platform(self._platform) or self._platform.supports_eplb()

    def __getattr__(self, name):
        return getattr(self._platform, name)


def _is_npu_platform(platform) -> bool:
    return getattr(platform, "device_type", None) == "npu"


def _probe_local_hixl_binding() -> tuple[str, str | None]:
    """Return the locally usable HIXL binding and why HIXL is unavailable.

    The binding is ``official`` (the ``hixl`` Python package shipped with
    CANN) or ``none``.
    """
    try:
        import hixl  # type: ignore[import-not-found]

        if hasattr(hixl, "Hixl"):
            return "official", None
        return "none", "the hixl package has no Hixl binding"
    except ImportError as error:
        return "none", str(error) or "the hixl package is missing"


_BINDING_CONSENSUS_RANK = {"none": 0, "official": 1}
_STAIR_TRANSFER_LIMIT_KEYS = ("rank_transfer_limit", "cross_node_transfer_limit")


def _group_hixl_binding_consensus() -> str:
    """Reduce the per-rank HIXL bindings to one group-wide decision.

    Returns ``official`` when every rank resolved the official package and
    ``none`` when at least one rank has no usable HIXL binding. ``none``
    degrades the whole group to torch_gloo: HIXL engines only interoperate
    over one CANN line protocol, and the sender/receiver roles must agree
    on the transfer path.
    """
    local_binding, local_reason = _probe_local_hixl_binding()
    group = get_eplb_group().cpu_group
    local_rank = _BINDING_CONSENSUS_RANK[local_binding]
    lowest_flag = torch.tensor([local_rank], dtype=torch.int32)
    torch.distributed.all_reduce(lowest_flag, group=group, op=torch.distributed.ReduceOp.MIN)
    lowest = int(lowest_flag.item())
    if local_reason is not None and local_binding == "none":
        logger.info("HIXL EPLB unavailable on this rank (%s).", local_reason)
    return "official" if lowest == 1 else "none"


def _clamp_stair_limits_for_gloo_fallback(ascend_eplb_config) -> Any:
    """Clamp only the STAIR transfer limits the user left unset.

    An automatic Gloo fallback must not override explicitly configured
    limits (for example ``cross_node_transfer_limit: 0`` disables
    cross-node transfers on purpose); unset limits default to unlimited
    and are clamped to one because CPU-staged transfers cannot sustain a
    migration storm.
    """
    vllm_config = get_current_vllm_config()
    additional_config = vllm_config.additional_config if isinstance(vllm_config.additional_config, dict) else {}
    eplb_config = additional_config.get("eplb_config", {})
    stair_config = eplb_config.get("stair_config", {}) if isinstance(eplb_config, dict) else {}
    stair_config = stair_config if isinstance(stair_config, dict) else {}
    unset_keys = [key for key in _STAIR_TRANSFER_LIMIT_KEYS if key not in stair_config]
    if unset_keys:
        stair_config = {**stair_config, **dict.fromkeys(unset_keys, 1)}
        eplb_config = {**eplb_config, "stair_config": stair_config}
        vllm_config.additional_config = {**additional_config, "eplb_config": eplb_config}
        logger.info(
            "Ascend EPLB fell back to torch_gloo; STAIR %s clamped to 1.",
            " and ".join(unset_keys),
        )
    preserved_keys = [key for key in _STAIR_TRANSFER_LIMIT_KEYS if key not in unset_keys]
    if preserved_keys:
        logger.warning(
            "Ascend EPLB fell back to torch_gloo; keeping the explicitly configured STAIR %s.",
            " and ".join(preserved_keys),
        )
    clamped_fields = {key: 1 for key in unset_keys}
    if clamped_fields:
        return replace(ascend_eplb_config.stair_config, **clamped_fields)
    return ascend_eplb_config.stair_config


# Provisional auto-selection marker set on an EPLBConfig instance by the
# ParallelConfig post-init hook (config stage, per-process probe). The
# worker-stage consensus in resolve_ascend_eplb_communicator() consumes it:
# auto-selected communicators are re-validated group-wide, explicit user
# settings are never touched.
_AUTO_SELECTED_ATTRIBUTE = "_vllm_ascend_eplb_auto_selected"


def _mark_auto_selected(eplb_config) -> None:
    eplb_config.__dict__.pop(_AUTO_SELECTED_ATTRIBUTE, None)
    eplb_config.__dict__[_AUTO_SELECTED_ATTRIBUTE] = True


def _clear_auto_selected(eplb_config) -> None:
    eplb_config.__dict__.pop(_AUTO_SELECTED_ATTRIBUTE, None)


def resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config) -> Any:
    """Confirm or correct the provisional communicator by group consensus.

    Called once per rank before the EPLB policy and state are built, when
    the EPLB group exists but neither the policy nor the communicator has
    been constructed. The config stage already set a provisional decision
    (marked auto-selected) from the local probe; this consensus re-validates
    it group-wide because HIXL engines only interoperate over one CANN line
    protocol and the transfer path must agree on every rank. An explicit
    ``communicator`` setting (no marker) skips the consensus entirely.
    Falls back to torch_gloo, clamping the STAIR transfer limits the user
    left unset, when any rank lacks the official hixl package.
    """
    eplb_config = parallel_config.eplb_config
    auto_selected = bool(getattr(eplb_config, _AUTO_SELECTED_ATTRIBUTE, False))
    if eplb_config.communicator is not None and not auto_selected:
        return ascend_eplb_config.stair_config
    _clear_auto_selected(eplb_config)
    binding = _group_hixl_binding_consensus()
    if binding == "official":
        if eplb_config.communicator != "hixl":
            logger.info(
                "Ascend EPLB consensus corrected communicator %s -> hixl: "
                "every EPLB rank resolved the official hixl package.",
                eplb_config.communicator,
            )
        eplb_config.communicator = "hixl"
        logger.info("Ascend EPLB selected hixl: every EPLB rank resolved the official hixl package.")
        return ascend_eplb_config.stair_config
    eplb_config.communicator = "torch_gloo"
    logger.info("Ascend EPLB selected torch_gloo: HIXL is unavailable on at least one EPLB rank.")
    return _clamp_stair_limits_for_gloo_fallback(ascend_eplb_config)


def select_provisional_eplb_communicator(eplb_config) -> None:
    binding, reason = _probe_local_hixl_binding()
    if binding != "none":
        eplb_config.communicator = "hixl"
        logger.info(
            "Ascend EPLB provisionally selected hixl (%s binding); pending group-wide consensus at worker init.",
            binding,
        )
    else:
        eplb_config.communicator = "torch_gloo"
        logger.info(
            "Ascend EPLB provisionally selected torch_gloo: HIXL is unavailable (%s); "
            "pending group-wide consensus at worker init.",
            reason,
        )
    _mark_auto_selected(eplb_config)


def _patch_parallel_config() -> None:
    platform = _parallel_config.current_platform
    if not isinstance(platform, _CudaAlikeEplbPlatformProxy):
        _parallel_config.current_platform = _CudaAlikeEplbPlatformProxy(platform)

    original_post_init = _parallel_config.ParallelConfig.__post_init__
    if getattr(original_post_init, _PATCH_MARKER, False):
        return

    @wraps(original_post_init)
    def _post_init(config):
        if (
            _is_npu_platform(_parallel_config.current_platform)
            and config.enable_eplb
            and config.eplb_config.communicator is None
        ):
            # Provisional per-process decision; must precede the upstream
            # auto-selection below so it is not preempted by nixl/gloo.
            select_provisional_eplb_communicator(config.eplb_config)
        original_post_init(config)

    setattr(_post_init, _PATCH_MARKER, True)
    _parallel_config.ParallelConfig.__post_init__ = _post_init
    rebuild_dataclass(_parallel_config.ParallelConfig, force=True)


def _patch_eplb_policy_config() -> None:
    """Extend the upstream policy field while preserving its validation."""
    config_cls = _parallel_config.EPLBConfig
    policy_field = getattr(config_cls, "__dataclass_fields__", {}).get("policy")
    if policy_field is None:
        raise RuntimeError("Unsupported vLLM EPLB contract: policy field is missing.")
    policy_type = Literal["default", "stair"]
    if get_args(policy_field.type) == _ASCEND_EPLB_POLICIES and policy_field.default == "stair":
        return

    decorators = getattr(config_cls, "__pydantic_decorators__", None)
    validator = None if decorators is None else decorators.model_validators.get("_validate_eplb_config")
    if validator is None:
        raise RuntimeError("Unsupported vLLM EPLB contract: policy validator is missing.")
    original_validator = validator.func

    @wraps(original_validator)
    def _validate_with_stair(config):
        if config.policy != "stair":
            return original_validator(config)
        config.policy = "default"
        try:
            return original_validator(config)
        finally:
            config.policy = "stair"

    validator.func = _validate_with_stair

    _parallel_config.EPLBPolicyOption = policy_type  # type: ignore[misc]
    config_cls.__annotations__["policy"] = policy_type
    policy_field.type = policy_type
    policy_field.default = "stair"


def _patch_eplb_communicator_config() -> None:
    """Add HIXL to the upstream selector while retaining automatic selection."""
    config_cls = _parallel_config.EPLBConfig
    communicator_field = getattr(config_cls, "__dataclass_fields__", {}).get("communicator")
    if communicator_field is None:
        raise RuntimeError("Unsupported vLLM EPLB contract: communicator field is missing.")
    communicator_type = Literal["torch_nccl", "torch_gloo", "nixl", "pynccl", "hixl"] | None
    if communicator_field.type == communicator_type and communicator_field.default is None:
        return

    if communicator_field.type != communicator_type:
        _parallel_config.EPLBCommunicatorBackend = Literal["torch_nccl", "torch_gloo", "nixl", "pynccl", "hixl"]
        config_cls.__annotations__["communicator"] = communicator_type
        communicator_field.type = communicator_type
    communicator_field.default = None
    rebuild_dataclass(config_cls, force=True)
    rebuild_dataclass(_parallel_config.ParallelConfig, force=True)


def _wrap_communicator_factory(original_factory):
    factory_signature = signature(original_factory)
    if "group_coordinator" not in factory_signature.parameters:
        raise RuntimeError("Unsupported vLLM EPLB contract: communicator factory has no group_coordinator parameter.")

    @wraps(original_factory)
    def _create_eplb_communicator(*args, **kwargs):
        bound = factory_signature.bind(*args, **kwargs)
        backend = bound.arguments["backend"]
        if backend == "torch_gloo":
            return AscendGlooEplbCommunicator(
                cpu_group=bound.arguments["group_coordinator"].cpu_group,
                # Host staging has to rebuild an NZ source for each receive
                # destination, which needs the cast behind the buffer it
                # receives into. The weights come along so that layers of
                # another expert layout get their own receive buffer.
                expert_buffer=bound.arguments["expert_buffer"],
                all_expert_weights=bound.arguments["expert_weights"],
            )
        if backend == "hixl":
            return AscendHixlEplbCommunicator(
                cpu_group=bound.arguments["group_coordinator"].cpu_group,
                all_expert_weights=bound.arguments["expert_weights"],
                expert_buffer=bound.arguments["expert_buffer"],
            )
        return original_factory(*bound.args, **bound.kwargs)

    setattr(_create_eplb_communicator, _PATCH_MARKER, True)
    return _create_eplb_communicator


def _patch_communicator_factory() -> None:
    original_factory = _eplb_communicator.create_eplb_communicator
    if getattr(original_factory, _PATCH_MARKER, False):
        return
    wrapped_factory = _wrap_communicator_factory(original_factory)
    _eplb_communicator.create_eplb_communicator = wrapped_factory
    _eplb_state.create_eplb_communicator = wrapped_factory


def _build_distributed_initial_expert_map(
    num_routed_experts: int,
    num_redundant_experts: int,
    ep_size: int | None = None,
) -> Sequence[int]:
    """Spread initial redundant experts across EP ranks."""
    if ep_size is None:
        ep_size = EXPERT_MAPPING_EP_SIZE.get()
    if num_redundant_experts == 0:
        return list(range(num_routed_experts))
    num_physical_experts = num_routed_experts + num_redundant_experts
    if num_routed_experts < 1 or ep_size < 1 or num_physical_experts % ep_size:
        raise ValueError("Physical experts must be divisible by a positive EP size")

    slots_per_rank = num_physical_experts // ep_size
    result: list[int] = []
    primary_begin = 0
    for rank in range(ep_size):
        redundant_count = num_redundant_experts // ep_size + (rank < num_redundant_experts % ep_size)
        primary_end = primary_begin + slots_per_rank - redundant_count
        result.extend(range(primary_begin, primary_end))
        result.extend((primary_end + index) % num_routed_experts for index in range(redundant_count))
        primary_begin = primary_end
    return result


def _with_expert_mapping_ep_size(original, ep_size_getter):
    @wraps(original)
    def wrapped(*args, **kwargs):
        token = EXPERT_MAPPING_EP_SIZE.set(ep_size_getter(*args, **kwargs))
        try:
            return original(*args, **kwargs)
        finally:
            EXPERT_MAPPING_EP_SIZE.reset(token)

    setattr(wrapped, _PATCH_MARKER, True)
    return wrapped


def _patch_initial_expert_layout() -> None:
    build_map = _eplb_state.EplbState.build_initial_global_physical_to_logical_map
    if "ep_size" not in signature(build_map).parameters:
        _eplb_state.EplbState.build_initial_global_physical_to_logical_map = staticmethod(
            _build_distributed_initial_expert_map
        )
    routed_experts = _routed_experts.RoutedExperts

    original_build = routed_experts.build_expert_params_mapping
    if not getattr(original_build, _PATCH_MARKER, False):
        build_signature = signature(original_build)

        @wraps(original_build)
        def _build_expert_params_mapping(*args, **kwargs):
            if EXPERT_MAPPING_EP_SIZE.get() == _STATIC_EXPERT_MAPPING_EP_SIZE:
                bound = build_signature.bind(*args, **kwargs)
                bound.arguments["num_redundant_experts"] = 0
                return original_build(*bound.args, **bound.kwargs)
            return original_build(*args, **kwargs)

        setattr(_build_expert_params_mapping, _PATCH_MARKER, True)
        routed_experts.build_expert_params_mapping = staticmethod(_build_expert_params_mapping)

    original_get = routed_experts.get_expert_mapping
    if not getattr(original_get, _PATCH_MARKER, False):
        routed_experts.get_expert_mapping = _with_expert_mapping_ep_size(
            original_get,
            lambda self, *_args, **_kwargs: (
                _STATIC_EXPERT_MAPPING_EP_SIZE
                if getattr(self, "_static_logical_to_local_slot", None) is not None
                else self.moe_config.ep_size
            ),
        )

    original_make = routed_experts.make_expert_params_mapping
    if not getattr(original_make, _PATCH_MARKER, False):
        make_signature = signature(original_make)

        def model_ep_size(*args, **kwargs):
            bound = make_signature.bind(*args, **kwargs)
            model = bound.arguments["model"]
            modules = [module for module in model.modules() if isinstance(module, routed_experts)]
            if any(getattr(module, "_static_logical_to_local_slot", None) is not None for module in modules):
                return _STATIC_EXPERT_MAPPING_EP_SIZE
            if not bound.arguments.get("num_redundant_experts", 0):
                return 1
            ep_sizes = {module.moe_config.ep_size for module in modules}
            if len(ep_sizes) > 1:
                raise RuntimeError("MRV2 redundant expert loading requires one EP size")
            return ep_sizes.pop() if ep_sizes else 1

        routed_experts.make_expert_params_mapping = staticmethod(
            _with_expert_mapping_ep_size(original_make, model_ep_size)
        )


def _has_explicit_sources(target) -> bool:
    return hasattr(target, "source_rank_ids") and hasattr(target, "source_slot_ids")


def _clear_transfer_target(communicator, target=None) -> None:
    if target is None or getattr(communicator, _EXPLICIT_TRANSFER_TARGET_ATTR, None) is target:
        communicator.__dict__.pop(_EXPLICIT_TRANSFER_TARGET_ATTR, None)


def _wrap_async_rebalance(original_rebalance):
    rebalance_signature = signature(original_rebalance)
    stream_parameter = "stream" if "stream" in rebalance_signature.parameters else "cuda_stream"
    required = {
        "model_state",
        "eplb_state",
        "physical_to_logical_map_cpu",
        stream_parameter,
    }
    if not required.issubset(rebalance_signature.parameters):
        raise RuntimeError("Unsupported vLLM EPLB contract: asynchronous rebalance signature changed.")

    @wraps(original_rebalance)
    def _async_rebalance(*args, **kwargs):
        bound = rebalance_signature.bind(*args, **kwargs)
        model_state = bound.arguments["model_state"]
        eplb_state = bound.arguments["eplb_state"]
        communicator = model_state.communicator
        _clear_transfer_target(communicator)
        prepared_stats = getattr(model_state, "_policy_load_stats", None)
        eplb_stats = model_state.eplb_stats
        if (
            prepared_stats is None
            or eplb_stats is None
            or prepared_stats.values is not eplb_stats.global_expert_load_window
        ):
            target = original_rebalance(*bound.args, **bound.kwargs)
        else:
            stream = bound.arguments[stream_parameter]
            with stream if stream is not None else nullcontext():
                cpu_stats = PreparedLoadStats(
                    prepared_stats.values.cpu(),
                    prepared_stats.sample_counts,
                )
            current_mapping = bound.arguments["physical_to_logical_map_cpu"]
            rank_node_ids = eplb_state.get_rank_node_ids()
            target = eplb_state.policy.rebalance_experts(
                cpu_stats,
                eplb_stats.num_replicas,
                eplb_stats.num_groups,
                eplb_stats.num_nodes,
                eplb_stats.num_gpus,
                current_mapping,
                last_committed_mean_ratios=model_state._last_committed_mean_ratios,
                rank_node_ids=rank_node_ids,
            )
            if target.device.type != "cpu":
                raise RuntimeError("EPLB policy returned a non-CPU expert mapping")
            target.changed_layer_count = int((target != current_mapping).any(dim=1).sum().item())
            target.rank_node_ids = rank_node_ids
        if _has_explicit_sources(target):
            setattr(communicator, _EXPLICIT_TRANSFER_TARGET_ATTR, target)
        return target

    setattr(_async_rebalance, _PATCH_MARKER, True)
    return _async_rebalance


def _can_fallback_to_staged_hixl(model_state: Any, changed_layers: Sequence[int]) -> bool:
    """Return True iff the communicator holds registered staged buffers for every changed layer."""
    communicator = model_state.communicator
    checker = getattr(communicator, "can_use_staged_fallback", None)
    if callable(checker):
        return bool(checker(changed_layers))
    if not getattr(communicator, "_expert_buffer", ()):
        return False
    return all(bool(_receive_buffer_for_layer(model_state, int(layer_idx))) for layer_idx in changed_layers)


def _wrap_async_transfer(original_transfer):
    transfer_signature = signature(original_transfer)
    stream_parameter = "stream" if "stream" in transfer_signature.parameters else "cuda_stream"
    required = {"old_layer_indices", "new_layer_indices", "expert_weights", "expert_weights_buffer"}
    required.update({"ep_group", "communicator", "is_profile", stream_parameter, "rank_mapping", "layer_idx"})
    if not required.issubset(transfer_signature.parameters):
        raise RuntimeError("Unsupported vLLM EPLB contract: asynchronous transfer signature changed.")

    @wraps(original_transfer)
    def _async_transfer(*args, **kwargs):
        bound = transfer_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        communicator = values["communicator"]
        if (
            isinstance(communicator, AscendHixlEplbCommunicator)
            and communicator._direct_slot_mode
            and not getattr(communicator, "_staged_fallback_active", False)
        ):
            if values["is_profile"]:
                return _ZeroCopyTransferMetadata()
            if values["rank_mapping"] is not None:
                logger.warning("Falling back to staged transfer for rank_mapping in direct-HIXL mode")
                return original_transfer(*bound.args, **bound.kwargs)
            raise RuntimeError("Direct-slot HIXL must execute through _run_direct_layer_waves()")
        full_target = getattr(communicator, _EXPLICIT_TRANSFER_TARGET_ATTR, None)
        if full_target is None or not _has_explicit_sources(full_target):
            return original_transfer(*bound.args, **bound.kwargs)
        layer_idx = values["layer_idx"]
        try:
            if values["is_profile"] or values["rank_mapping"] is not None:
                return original_transfer(*bound.args, **bound.kwargs)
            layer_target = full_target[layer_idx]
            if not torch.equal(layer_target, values["new_layer_indices"]):
                raise RuntimeError("EPLB explicit transfer target does not match the current layer")
            return stage_explicit_layer_transfer(
                old_layer_indices=values["old_layer_indices"],
                new_layer_indices=layer_target,
                source_rank_ids=full_target.source_rank_ids[layer_idx],
                source_slot_ids=full_target.source_slot_ids[layer_idx],
                expert_weights=values["expert_weights"],
                expert_weight_buffers=values["expert_weights_buffer"],
                ep_group=values["ep_group"],
                communicator=communicator,
                stream=values[stream_parameter],
                layer_idx=layer_idx,
            )
        except Exception:
            _clear_transfer_target(communicator, full_target)
            raise

    setattr(_async_transfer, _PATCH_MARKER, True)
    return _async_transfer


def _patch_explicit_transfer_execution() -> None:
    original_rebalance = _async_worker.run_rebalance_experts
    if not getattr(original_rebalance, _PATCH_MARKER, False):
        _async_worker.run_rebalance_experts = _wrap_async_rebalance(original_rebalance)
    original_async_transfer = _async_worker.transfer_layer
    if not getattr(original_async_transfer, _PATCH_MARKER, False):
        _async_worker.transfer_layer = _wrap_async_transfer(original_async_transfer)


def _wrap_async_worker(original_worker):
    worker_signature = signature(original_worker)
    worker_stream_parameter = "stream" if "stream" in worker_signature.parameters else "cuda_stream"
    transfer_signature = signature(_async_worker.transfer_layer)
    transfer_stream_parameter = "stream" if "stream" in transfer_signature.parameters else "cuda_stream"

    def _run(state, stream, is_profile):
        rank = _async_worker.get_eplb_group().device_group.rank()
        while state.wait_for_rearrangement(stream):
            eplb_group = _async_worker.get_eplb_group().device_group
            eplb_cpu_group = _async_worker.get_eplb_group().cpu_group
            for model_state in state.model_states.values():
                model_state.communicator.set_stream(stream)
                previous_consumed_event = None
                with stream if stream is not None else nullcontext():
                    old_mapping = model_state.physical_to_logical_map.cpu()
                new_mapping = _async_worker.run_rebalance_experts(model_state, state, old_mapping, stream)
                if old_mapping.shape != new_mapping.shape:
                    raise ValueError("EPLB planner changed the mapping shape")
                direct_communicator = (
                    isinstance(model_state.communicator, AscendHixlEplbCommunicator)
                    and model_state.communicator._direct_slot_mode
                )
                use_direct_for_cycle = direct_communicator
                staged_fallback_for_cycle = False
                if direct_communicator:
                    requested_mapping = new_mapping
                    new_mapping = _zero_copy_wave_schedule(old_mapping, new_mapping, model_state, eplb_group)
                    plan_error = getattr(model_state.communicator, "_zero_copy_plan_error", None)
                    infeasible_flag = torch.tensor([int(plan_error is not None)], dtype=torch.int32, device="cpu")
                    torch.distributed.all_reduce(infeasible_flag, group=eplb_cpu_group)
                    staged_fallback_for_cycle = int(infeasible_flag.item()) > 0
                    if staged_fallback_for_cycle:
                        new_mapping = requested_mapping
                changed_layers = torch.nonzero((old_mapping != new_mapping).any(dim=1)).flatten().tolist()
                if not changed_layers:
                    _publish_noop_cycle_ack(model_state, eplb_cpu_group, stream)
                    continue
                if staged_fallback_for_cycle:
                    detail = plan_error or "peer_rank_zero_copy_infeasible"
                    local_staged_ok = _can_fallback_to_staged_hixl(model_state, changed_layers)
                    missing_buf_flag = torch.tensor([int(not local_staged_ok)], dtype=torch.int32, device="cpu")
                    torch.distributed.all_reduce(missing_buf_flag, group=eplb_cpu_group)
                    if int(missing_buf_flag.item()) == 0:
                        logger.warning(
                            "Zero-copy direct-HIXL plan infeasible (%s); falling back to staged HIXL for this cycle.",
                            detail,
                        )
                        use_direct_for_cycle = False
                    else:
                        logger.warning(
                            "Zero-copy direct-HIXL plan infeasible (%s) with no staged buffer; skipping cycle.",
                            detail,
                        )
                        _publish_noop_cycle_ack(model_state, eplb_cpu_group, stream)
                        continue

                # Pinning may replace the tensor, and the foreground clears the
                # communicator's target before acknowledging the last result.
                cycle_target = new_mapping
                new_logical_map = None
                new_replica_count = None
                if not use_direct_for_cycle:
                    new_mapping, new_logical_map, new_replica_count = _prepare_commit_maps(
                        model_state,
                        new_mapping,
                    )

                if staged_fallback_for_cycle:
                    model_state.communicator._staged_fallback_active = True
                try:
                    for index, layer_idx in enumerate(changed_layers):
                        if use_direct_for_cycle:
                            try:
                                ok, previous_consumed_event = _run_direct_layer_waves(
                                    model_state=model_state,
                                    old_layer_indices=old_mapping[layer_idx],
                                    new_layer_indices=new_mapping[layer_idx],
                                    layer_idx=layer_idx,
                                    is_last_layer=(index == len(changed_layers) - 1),
                                    ep_group=eplb_group,
                                    eplb_cpu_group=eplb_cpu_group,
                                    stream=stream,
                                    is_profile=is_profile,
                                )
                            except ZeroCopyInfeasibleError as error:
                                logger.warning(
                                    "Zero-copy direct-HIXL layer %d infeasible (%s); aborting remaining waves.",
                                    layer_idx,
                                    error,
                                )
                                _publish_noop_cycle_ack(model_state, eplb_cpu_group, stream)
                                break
                            if not ok:
                                break
                            if index == len(changed_layers) - 1 and rank == 0:
                                logger.info(
                                    "%s: model=%s",
                                    ASYNC_EPLB_CYCLE_COMMITTED_LOG,
                                    model_state.model_name,
                                )
                            continue
                        flag = torch.tensor([int(model_state.rebalanced)], dtype=torch.int32, device="cpu")
                        torch.distributed.all_reduce(flag, group=eplb_cpu_group)
                        if int(flag.item()) != eplb_cpu_group.size():
                            model_state.rebalanced = False
                            break
                        transfer_kwargs = {
                            "old_layer_indices": old_mapping[layer_idx],
                            "new_layer_indices": new_mapping[layer_idx],
                            "expert_weights": model_state.model.expert_weights[layer_idx],
                            "expert_weights_buffer": _receive_buffer_for_layer(model_state, layer_idx),
                            "communicator": model_state.communicator,
                            "ep_group": eplb_group,
                            "is_profile": is_profile,
                            "layer_idx": layer_idx,
                            transfer_stream_parameter: stream,
                        }
                        communicator = model_state.communicator
                        if isinstance(communicator, AscendHixlEplbCommunicator):
                            communicator.set_consumed_event(previous_consumed_event)
                        try:
                            metadata = _async_worker.transfer_layer(**transfer_kwargs)
                        finally:
                            if isinstance(communicator, AscendHixlEplbCommunicator):
                                communicator.set_consumed_event(None)
                        with gpu_sync_allowed():
                            stream.record_event().synchronize()
                        consumed_event = _async_worker.CpuGpuEvent()
                        assert new_logical_map is not None and new_replica_count is not None
                        model_state.pending_result = _AscendAsyncLayerResult(
                            layer_idx=layer_idx,
                            new_physical_to_logical_map=new_mapping[layer_idx],
                            new_logical_to_physical_map=new_logical_map[layer_idx],
                            new_logical_replica_count=new_replica_count[layer_idx],
                            transfer_metadata=metadata,
                            consumed_event=consumed_event,
                            is_last_result=index == len(changed_layers) - 1,
                            is_zero_copy=bool(getattr(metadata, "is_zero_copy", False)),
                        )
                        consumed_event.wait(stream=stream)
                        assert model_state.pending_result is None
                        if isinstance(communicator, AscendHixlEplbCommunicator):
                            previous_consumed_event = consumed_event._event
                        if index == len(changed_layers) - 1 and rank == 0:
                            if not _has_explicit_sources(cycle_target):
                                logger.info(
                                    "%s: model=%s",
                                    ASYNC_EPLB_CYCLE_COMMITTED_LOG,
                                    model_state.model_name,
                                )
                            else:
                                source_ranks = np.asarray(cycle_target.source_rank_ids)
                                destination_ranks = np.arange(source_ranks.shape[-2])[None, :, None]
                                rank_transfers = np.count_nonzero(source_ranks != destination_ranks)
                                imbalance = getattr(cycle_target, "predicted_imbalance_summary", None)
                                rank_node_ids = getattr(cycle_target, "rank_node_ids", None)
                                if imbalance is None or rank_node_ids is None:
                                    logger.info(
                                        "%s: model=%s rank_transfers=%d",
                                        ASYNC_EPLB_CYCLE_COMMITTED_LOG,
                                        model_state.model_name,
                                        rank_transfers,
                                    )
                                else:
                                    rank_node_ids = np.asarray(rank_node_ids)
                                    cross_node_transfers = np.count_nonzero(
                                        rank_node_ids[source_ranks] != rank_node_ids[destination_ranks]
                                    )
                                    mean_before, p95_before, mean_after, p95_after = imbalance
                                    logger.info(
                                        "%s: model=%s mean=%.4f->%.4f p95=%.4f->%.4f changed_layers=%d "
                                        "rank_transfers=%d cross_node_transfers=%d",
                                        ASYNC_EPLB_CYCLE_COMMITTED_LOG,
                                        model_state.model_name,
                                        mean_before,
                                        mean_after,
                                        p95_before,
                                        p95_after,
                                        len(changed_layers),
                                        rank_transfers,
                                        cross_node_transfers,
                                    )
                finally:
                    if staged_fallback_for_cycle:
                        model_state.communicator._staged_fallback_active = False

    @wraps(original_worker)
    def _transfer_run_periodically(*args, **kwargs):
        bound = worker_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        state = bound.arguments["state"]
        stream = bound.arguments[worker_stream_parameter]
        is_profile = bound.arguments["is_profile"]
        if not isinstance(state, AscendEplbState) or is_profile:
            return original_worker(*bound.args, **bound.kwargs)
        try:
            return _run(state, stream, is_profile)
        except Exception as error:
            if state._hixl_session is not None:
                # Context restoration and the final stream synchronization also
                # belong to the migration. Preserve ownership on any failure.
                session = state._hixl_session
                if session._error is None:
                    session._error = error
                session._usable = False
            raise

    setattr(_transfer_run_periodically, _PATCH_MARKER, True)
    return _transfer_run_periodically


def _receive_buffer_for_layer(model_state, layer_idx: int) -> Sequence[Any]:
    """Return the receive buffer that ``layer_idx`` transfers its experts through.

    Ascend communicators pick a buffer by the expert layout of the layer. The
    communicators of other backends have no such method and keep the single
    buffer that every layer shares.
    """
    communicator = model_state.communicator
    expert_buffer_for_layer = getattr(communicator, "expert_buffer_for_layer", None)
    if expert_buffer_for_layer is None:
        if isinstance(communicator, (AscendGlooEplbCommunicator, AscendHixlEplbCommunicator)):
            raise RuntimeError(
                f"{type(communicator).__name__} must implement expert_buffer_for_layer(): "
                "the layers of a mixed-quantization model cannot share one receive buffer"
            )
        # Upstream communicators only rearrange models whose layers share the
        # layout of the first one, so the shared buffer is the right one there.
        logger.debug("EPLB communicator %s shares one expert buffer across layers", type(communicator).__name__)
        return model_state.expert_buffer
    return expert_buffer_for_layer(layer_idx)


def _move_changed_layer_to_workspace(model_state, ep_rank: int) -> None:
    result = model_state.pending_result
    assert result is not None
    if result.layer_idx is not None:
        assert result.new_physical_to_logical_map is not None
        assert result.new_logical_to_physical_map is not None
        assert result.new_logical_replica_count is not None
        if not getattr(result, "is_zero_copy", False):
            _eplb_state.move_from_buffer(
                expert_weights=model_state.model.expert_weights[result.layer_idx],
                expert_weights_buffers=_receive_buffer_for_layer(model_state, result.layer_idx),
                transfer_metadata=result.transfer_metadata,
                new_indices=result.new_physical_to_logical_map.numpy(),
                ep_rank=ep_rank,
            )
        _commit_ascend_maps_for_layer(
            model_state,
            result.new_physical_to_logical_map,
            result.new_logical_to_physical_map,
            result.new_logical_replica_count,
            result.layer_idx,
        )
    if result.is_last_result:
        model_state.rebalanced = False
    model_state.pending_result = None
    result.consumed_event.record()


def _patch_changed_layer_transfer() -> None:
    original_worker = _async_worker.transfer_run_periodically
    if not getattr(original_worker, _PATCH_MARKER, False):
        _async_worker.transfer_run_periodically = _wrap_async_worker(original_worker)


def _wrap_move_to_workspace(original_move, model_state_parameter: str = "model_state"):
    move_signature = signature(original_move)
    if not {model_state_parameter, "ep_rank"}.issubset(move_signature.parameters):
        raise RuntimeError("Unsupported vLLM EPLB contract: async workspace move signature changed.")

    @wraps(original_move)
    def _move_to_workspace(*args, **kwargs):
        bound = move_signature.bind(*args, **kwargs)
        model_state = bound.arguments[model_state_parameter]
        pending_result = model_state.pending_result
        layer_idx = pending_result.layer_idx if pending_result is not None else None
        is_last_result = (
            getattr(
                pending_result,
                "is_last_result",
                layer_idx == model_state.model.num_moe_layers - 1,
            )
            if pending_result is not None
            else False
        )
        full_target = getattr(model_state.communicator, _EXPLICIT_TRANSFER_TARGET_ATTR, None)

        deferred_event = None
        consumed_event = None
        if pending_result is not None:
            consumed_event = pending_result.consumed_event
            deferred_event = _DeferredConsumedEvent(consumed_event)
            pending_result.consumed_event = deferred_event
        result = None
        try:
            if isinstance(pending_result, _AscendAsyncLayerResult):
                _move_changed_layer_to_workspace(
                    model_state,
                    bound.arguments["ep_rank"],
                )
            else:
                result = original_move(*bound.args, **bound.kwargs)
            if layer_idx is not None:
                refresh_model_routing_tables(model_state, layer_idx)
                if not getattr(pending_result, "is_wave_quiesce", False):
                    export_map = getattr(model_state, "_placement_export_map", None)
                    committed_layer_map = getattr(pending_result, "new_physical_to_logical_map", None)
                    if export_map is not None and committed_layer_map is not None:
                        export_map[layer_idx].copy_(committed_layer_map)
                        on_committed = getattr(model_state, "_on_placement_layer_committed", None)
                        if on_committed is not None:
                            on_committed()
                    if full_target is not None and hasattr(full_target, "predicted_mean_ratios"):
                        predicted_ratio = full_target.predicted_mean_ratios[layer_idx]
                        if np.isfinite(predicted_ratio):
                            model_state._last_committed_mean_ratios[layer_idx] = predicted_ratio
            if is_last_result:
                _clear_transfer_target(model_state.communicator)
                hixl_timings = getattr(model_state.communicator, "_eplb_hixl_phase_timings", [])
                if hixl_timings and bound.arguments["ep_rank"] == 0:
                    logger.info(
                        "HIXL EPLB transfer: model=%s rank=%d launch_ms=%.3f background_transfer_ms=%.3f "
                        "confirmation_ms=%.3f foreground_wait_ms=%.3f requests=%d bytes=%d layers=%d "
                        "migration_span_steps=%d migration_deferred_steps=%d",
                        model_state.model_name,
                        bound.arguments["ep_rank"],
                        sum(timing.launch_ms for timing in hixl_timings),
                        sum(timing.transfer_ms for timing in hixl_timings),
                        sum(timing.confirmation_ms for timing in hixl_timings),
                        getattr(model_state, "_eplb_foreground_wait_ms", 0.0),
                        sum(timing.request_count for timing in hixl_timings),
                        sum(timing.transfer_bytes for timing in hixl_timings),
                        len(hixl_timings),
                        getattr(model_state, "_eplb_migration_span_steps", 0),
                        getattr(model_state, "_eplb_migration_deferred_steps", 0),
                    )
                model_state.communicator.__dict__.pop("_eplb_hixl_phase_timings", None)
                model_state.__dict__.pop("_eplb_migration_span_steps", None)
                model_state.__dict__.pop("_eplb_migration_deferred_steps", None)
                model_state.__dict__.pop("_eplb_foreground_wait_ms", None)
        finally:
            if pending_result is not None and consumed_event is not None:
                pending_result.consumed_event = consumed_event
        if deferred_event is not None:
            deferred_event.flush()
        return result

    setattr(_move_to_workspace, _PATCH_MARKER, True)
    return _move_to_workspace


def _patch_static_weight_loading() -> None:
    original_init = _loader_utils.initialize_model
    if not getattr(original_init, _PATCH_MARKER, False):
        init_signature = signature(original_init)

        @wraps(original_init)
        def _initialize_model(*args, **kwargs):
            controller = ACTIVE_STATIC_CONTROLLER.get()
            if controller is None:
                return original_init(*args, **kwargs)
            token = ACTIVE_STATIC_CONTROLLER.set(None)
            try:
                model = original_init(*args, **kwargs)
            finally:
                ACTIVE_STATIC_CONTROLLER.reset(token)
            bound = init_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            vllm_config = bound.arguments["vllm_config"]
            model_config = bound.arguments["model_config"] or vllm_config.model_config
            controller.bind_model_for_static_load(model, vllm_config, model_config)
            return model

        setattr(_initialize_model, _PATCH_MARKER, True)
        _loader_utils.initialize_model = _initialize_model
        _base_loader.initialize_model = _initialize_model

    default_cls = _default_loader.DefaultModelLoader
    original_filter = getattr(default_cls, "_init_ep_weight_filter", None)
    if original_filter is not None and not getattr(original_filter, _PATCH_MARKER, False):

        @wraps(original_filter)
        def _init_ep_weight_filter(self, model, model_config):
            slots = [s for m in model.modules() if (s := getattr(m, "_static_logical_to_local_slot", None)) is not None]
            if not slots:
                return original_filter(self, model, model_config)
            token = _STATIC_FILTER_IDS.set({eid for s in slots for eid in s})
            try:
                return original_filter(self, model, model_config)
            finally:
                _STATIC_FILTER_IDS.reset(token)

        setattr(_init_ep_weight_filter, _PATCH_MARKER, True)
        default_cls._init_ep_weight_filter = _init_ep_weight_filter  # type: ignore[method-assign]

    original_compute = _ep_weight_filter.compute_eplb_local_expert_ids
    if not getattr(original_compute, _PATCH_MARKER, False):

        @wraps(original_compute)
        def _compute_eplb_local_expert_ids(num_experts, num_redundant_experts, ep_size, ep_rank):
            static_ids = _STATIC_FILTER_IDS.get()
            if static_ids is not None:
                return static_ids if ep_size > 1 else None
            token = EXPERT_MAPPING_EP_SIZE.set(ep_size)
            try:
                return original_compute(num_experts, num_redundant_experts, ep_size, ep_rank)
            finally:
                EXPERT_MAPPING_EP_SIZE.reset(token)

        setattr(_compute_eplb_local_expert_ids, _PATCH_MARKER, True)
        _ep_weight_filter.compute_eplb_local_expert_ids = _compute_eplb_local_expert_ids
        _default_loader.compute_eplb_local_expert_ids = _compute_eplb_local_expert_ids


def _patch_async_move_to_workspace() -> None:
    base_state = _eplb_state.EplbState.model_state_cls
    if getattr(base_state._move_to_workspace, _PATCH_MARKER, False):
        return

    class AscendEplbModelState(_eplb_state.EplbModelState):
        # Ascend attaches routing and transfer bookkeeping to each model.
        _move_to_workspace = _wrap_move_to_workspace(base_state._move_to_workspace, model_state_parameter="self")

    _eplb_state.EplbState.model_state_cls = AscendEplbModelState


_patch_initial_expert_layout()
_patch_communicator_factory()
_patch_explicit_transfer_execution()
_patch_changed_layer_transfer()
_patch_async_move_to_workspace()
_patch_static_weight_loading()
