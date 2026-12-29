# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Narrow vLLM EPLB construction, execution, and commit adapters for Ascend."""

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from inspect import signature
from typing import Any, Literal, get_args

import torch
from pydantic.dataclasses import rebuild_dataclass
from vllm.config import get_current_vllm_config
from vllm.config import parallel as _parallel_config
from vllm.distributed import get_eplb_group
from vllm.distributed.eplb import async_worker as _async_worker
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import routed_experts as _routed_experts
from vllm.model_executor.model_loader import base_loader as _base_loader
from vllm.model_executor.model_loader import default_loader as _default_loader
from vllm.model_executor.model_loader import ep_weight_filter as _ep_weight_filter
from vllm.model_executor.model_loader import utils as _loader_utils

from vllm_ascend.distributed.eplb.async_transfer import transfer_cycle
from vllm_ascend.distributed.eplb.eplb_state import (
    EXPERT_MAPPING_EP_SIZE,
    AscendEplbState,
)
from vllm_ascend.distributed.eplb.placement import ACTIVE_STATIC_CONTROLLER
from vllm_ascend.utils import vllm_version_is

_PATCH_MARKER = "_vllm_ascend_eplb_patch"
_ASCEND_EPLB_POLICIES = ("default", "stair")
# Sentinel telling build_expert_params_mapping to omit redundant weight aliases
# when static EPLB maps logical expert IDs directly to local slots.
_STATIC_EXPERT_MAPPING_EP_SIZE = -1
_STATIC_FILTER_IDS: ContextVar[set[int] | None] = ContextVar("vllm_ascend_static_eplb_filter_ids", default=None)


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


def _patch_changed_layer_transfer() -> None:
    # TODO: remove the cycle override when vLLM can schedule sparse plans,
    # coordinate cancellation before distributed planning and ACK empty plans.
    # Core owns the outer wait, thread lifetime, stop and FT error recovery.
    original = _async_worker._transfer_cycle
    if getattr(original, _PATCH_MARKER, False):
        return

    @wraps(original)
    def _transfer_cycle(state, stream, is_profile, *args, **kwargs):
        if not isinstance(state, AscendEplbState) or is_profile:
            return original(state, stream, is_profile, *args, **kwargs)
        if vllm_version_is("0.36.0"):
            # v0.36.0 release only passes the first three arguments; core records the
            # publication epoch and group on the state before consuming it.
            epoch = getattr(state, "rearrange_epoch", state.ft_reset_epoch)
            group = getattr(state, "rearrange_cpu_group", None)
        else:
            # Main captures the publication epoch and group before consuming
            # the device signal and passes them to the cycle.
            epoch = args[0] if args else kwargs["reset_epoch"]
            group = args[1] if len(args) > 1 else kwargs["eplb_cpu_group"]
        if group is None:
            group = get_eplb_group().cpu_group
        try:
            return transfer_cycle(state, stream, epoch, group)
        except Exception as error:
            if (
                vllm_version_is("0.36.0")
                and getattr(getattr(state, "parallel_config", None), "enable_fault_tolerance", False)
                and not isinstance(error, EplbPolicyProcessError)
            ):
                # v0.36.0's worker loop logs and continues after a recoverable
                # transfer error under FT without recording it. Keep an
                # epoch-tagged copy so the foreground readiness vote reports it.
                state.async_worker_recoverable_error = (error, epoch)
                if state.ft_reset_epoch != epoch:
                    state.async_worker_recoverable_error = None
            session = getattr(state, "_hixl_session", None)
            if session is not None:
                session._error = session._error or error
                session._usable = False
            raise

    setattr(_transfer_cycle, _PATCH_MARKER, True)
    _async_worker._transfer_cycle = _transfer_cycle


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


_patch_initial_expert_layout()
_patch_changed_layer_transfer()
_patch_static_weight_loading()
