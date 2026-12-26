# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Weight-resident FULL_DECODE_ONLY ACLGraph release and recapture helpers for V2."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.v1.worker import workspace
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
from vllm.v1.worker.gpu.lora_utils import create_lora_capture_hook
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager
from vllm_ascend.worker.v2.utils import communicator_switch, torch_cuda_wrapper

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

_SPECULATOR_MANAGER_ATTRS: tuple[str, ...] = (
    "prefill_cudagraph_manager",
    "decode_cudagraph_manager",
    "query_cudagraph_manager",
    "cudagraph_manager",
)

_GraphRefMap = dict[BatchExecutionDescriptor, weakref.ReferenceType[torch.npu.NPUGraph]]


@dataclass(frozen=True)
class _SpeculatorManagerPlan:
    name: str
    owner: BaseSpeculator
    manager: AutoRegressiveAclGraphManager | DFlashAclGraphManager
    descriptors: list[BatchExecutionDescriptor]


@dataclass(frozen=True)
class _RecaptureScope:
    target_manager: ModelAclGraphManager | None
    target_descriptors: list[BatchExecutionDescriptor]
    active_speculators: list[_SpeculatorManagerPlan]
    all_speculators: list[tuple[str, CudaGraphManager]]


@contextmanager
def _temporary_workspace_unlock() -> Iterator[None]:
    """Temporarily unlock the global workspace manager across graph recapture."""
    ws_mgr = workspace._manager
    was_locked = ws_mgr is not None and ws_mgr._locked
    if ws_mgr is not None and was_locked:
        ws_mgr.unlock()
    try:
        yield
    finally:
        if ws_mgr is not None and was_locked and not ws_mgr._locked:
            ws_mgr.lock()


def _collect_released_graphs() -> None:
    """Collect released NPUGraph cycles even when GC heap freeze is enabled."""
    was_frozen = gc.get_freeze_count() > 0
    if was_frozen:
        gc.unfreeze()
    try:
        gc.collect()
    finally:
        if was_frozen:
            gc.freeze()


def _planned_descriptors(manager: CudaGraphManager) -> list[BatchExecutionDescriptor]:
    return [desc for descs in manager._capture_descs.values() for desc in descs]


def parse_rpc_bool(value: bool | str, *, name: str) -> bool:
    """Parse native booleans or ``/collective_rpc`` stringified booleans."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return lowered == "true"
    raise ValueError(f"Expected a boolean for '{name}', got {value!r}.")


def _discover_speculator_graph_managers_with_owners(
    speculator: BaseSpeculator | None,
) -> list[tuple[str, BaseSpeculator, CudaGraphManager]]:
    """Return ``(dotted_name, owner, manager)`` for direct and nested speculators."""
    if speculator is None:
        return []
    discovered: list[tuple[str, BaseSpeculator, CudaGraphManager]] = []
    seen_mgr_ids: set[int] = set()
    seen_spec_ids: set[int] = set()

    def _walk(node: BaseSpeculator, prefix: str) -> None:
        if id(node) in seen_spec_ids:
            return
        seen_spec_ids.add(id(node))
        node_vars = vars(node) if hasattr(node, "__dict__") else {}
        attr_names = (*_SPECULATOR_MANAGER_ATTRS, *(k for k in sorted(node_vars) if not k.startswith("_")))
        seen_attrs: set[str] = set()
        for attr in attr_names:
            if attr in seen_attrs:
                continue
            seen_attrs.add(attr)
            value = getattr(node, attr, None)
            if isinstance(value, CudaGraphManager):
                if id(value) not in seen_mgr_ids:
                    seen_mgr_ids.add(id(value))
                    discovered.append((f"{prefix}{attr}", node, value))
            elif isinstance(value, BaseSpeculator):
                _walk(value, f"{prefix}{attr}.")

    _walk(speculator, "")
    return discovered


def discover_speculator_graph_managers(
    speculator: BaseSpeculator | None,
) -> list[tuple[str, CudaGraphManager]]:
    """Return ``(name, manager)`` pairs for all graph managers on ``speculator``.

    Traverses nested ``BaseSpeculator`` children (e.g., composite DMTP
    speculators combining an autoregressive first-token drafter and a DFlash
    tail drafter) using dotted attribute paths.
    """
    return [(name, manager) for name, _, manager in _discover_speculator_graph_managers_with_owners(speculator)]


def _is_active_speculator_manager(manager: CudaGraphManager) -> bool:
    return (
        manager.needs_capture()
        or bool(manager.graphs)
        or manager.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
    )


def validate_full_decode_manager(
    manager: CudaGraphManager,
    *,
    label: str,
) -> list[BatchExecutionDescriptor]:
    """Validate that a graph manager is strictly in FULL_DECODE_ONLY mode."""
    if manager.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise NotImplementedError(f"{label} currently supports FULL_DECODE_ONLY only, got {manager.cudagraph_mode}.")
    if manager.use_breakable_cg:
        raise NotImplementedError(f"{label} does not support breakable piecewise ACLGraphs.")
    descriptors = _planned_descriptors(manager)
    if not descriptors:
        raise RuntimeError(f"No captured graph descriptors configured for {label}.")
    if any(desc.cg_mode != CUDAGraphMode.FULL for desc in descriptors):
        raise NotImplementedError(f"{label} only supports FULL decode descriptors.")
    return descriptors


def _speculator_expects_capture(
    speculator: BaseSpeculator,
    name: str,
    manager: CudaGraphManager,
    vllm_config: VllmConfig,
) -> bool:
    """Return whether ``speculator.capture()`` is expected to capture ``manager``.

    Autoregressive speculators skip ``decode_cudagraph_manager`` when
    ``num_spec_tokens_for_verification <= 1`` because draft prefill already
    produces the sole draft token.
    """
    if not manager.needs_capture():
        return False
    if name.rsplit(".", 1)[-1] == "decode_cudagraph_manager":
        owner_steps = getattr(speculator, "num_speculative_steps", None)
        if owner_steps is not None and owner_steps <= 1:
            return False
        width = (
            owner_steps
            if vllm_version_is("0.34.0")
            else getattr(vllm_config, "num_spec_tokens_for_verification", owner_steps)
        )
        if width is not None and width <= 1:
            return False
    return True


def _manager_graph_state(manager: CudaGraphManager) -> dict[str, Any]:
    return {
        "cudagraph_mode": str(manager.cudagraph_mode),
        "graphs_captured": bool(manager._graphs_captured),
        "captured_graphs": len(manager.graphs),
        "planned_descriptors": len(_planned_descriptors(manager)),
        "captured_token_counts": [int(t) for t in manager.captured_token_counts()],
    }


def get_runner_aclgraph_state(runner: NPUModelRunner) -> dict[str, Any]:
    """Return a JSON-serializable ACLGraph state summary for target and speculator."""
    target = runner.cudagraph_manager
    speculator = runner.speculator
    return {
        "cudagraph_mode": str(runner.compilation_config.cudagraph_mode),
        "target": _manager_graph_state(target) if target is not None else None,
        "speculator_class": type(speculator).__name__ if speculator is not None else None,
        "speculator": {name: _manager_graph_state(mgr) for name, mgr in discover_speculator_graph_managers(speculator)},
    }


def validate_recapture_scope(
    runner: NPUModelRunner,
    *,
    include_target: bool,
    include_speculator: bool,
) -> _RecaptureScope:
    """Validate runtime safety and FULL_DECODE_ONLY scope for target/speculator recapture."""
    if not include_target and not include_speculator:
        raise ValueError("At least one of include_target or include_speculator must be True.")
    if runner.execute_model_state is not None:
        raise RuntimeError("Cannot modify ACL graphs while an execute_model step is in flight.")
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Cannot modify ACL graphs while an NPU stream is capturing.")

    target_manager: ModelAclGraphManager | None = None
    target_descs: list[BatchExecutionDescriptor] = []
    if include_target:
        if not isinstance(runner.cudagraph_manager, ModelAclGraphManager):
            raise RuntimeError("Main-model ACLGraph recapture requires a V2 ModelAclGraphManager.")
        target_manager = runner.cudagraph_manager
        cg_mode = runner.compilation_config.cudagraph_mode
        if cg_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            raise NotImplementedError(
                f"Main-model ACLGraph recapture currently supports FULL_DECODE_ONLY only, got {cg_mode}."
            )
        if runner.model_state.supports_mm_inputs and runner.model_state.encoder_runner.has_cudagraph():
            raise NotImplementedError("Main-model ACLGraph recapture does not yet support multimodal encoder graphs.")
        target_descs = validate_full_decode_manager(target_manager, label="Main-model ACLGraph recapture")

    all_speculators_with_owners = _discover_speculator_graph_managers_with_owners(runner.speculator)
    all_speculators = [(name, manager) for name, _, manager in all_speculators_with_owners]
    active_speculators: list[_SpeculatorManagerPlan] = []
    if include_speculator:
        for name, owner, manager in all_speculators_with_owners:
            if not _is_active_speculator_manager(manager):
                continue
            if not isinstance(manager, (AutoRegressiveAclGraphManager, DFlashAclGraphManager)):
                raise NotImplementedError(
                    f"Speculator ACLGraph manager '{name}' ({type(manager).__name__}) is not yet supported "
                    "for ACLGraph recapture; only AutoRegressiveAclGraphManager and DFlashAclGraphManager "
                    "are currently supported."
                )
            descs = validate_full_decode_manager(manager, label=f"Speculator ACLGraph manager '{name}'")
            if (
                isinstance(manager, AutoRegressiveAclGraphManager)
                and not getattr(manager, "is_draft_model_prefill", False)
                and any(hasattr(desc, "num_speculative_tokens") for desc in descs)
            ):
                raise NotImplementedError(
                    f"Speculator ACLGraph manager '{name}' already contains dynamic-K specialized "
                    "descriptors (num_speculative_tokens), which cannot be safely recaptured in place "
                    "without rebuilding unspecialized base descriptors."
                )
            active_speculators.append(
                _SpeculatorManagerPlan(name=name, owner=owner, manager=manager, descriptors=descs)
            )
        if not include_target and not active_speculators:
            raise RuntimeError("No active speculator ACLGraph managers are configured.")

    return _RecaptureScope(
        target_manager=target_manager,
        target_descriptors=target_descs,
        active_speculators=active_speculators,
        all_speculators=all_speculators,
    )


def _rebind_pool(managers: Sequence[CudaGraphManager | None], pool: Any) -> None:
    for manager in managers:
        if manager is not None and (manager.pool is not None or manager.cudagraph_mode != CUDAGraphMode.NONE):
            manager.pool = pool


def _reset_or_isolate_pools(
    runner: NPUModelRunner,
    scope: _RecaptureScope,
    *,
    can_reset_global_pool: bool,
) -> tuple[bool, bool]:
    if can_reset_global_pool:
        current_platform.reset_global_graph_pool()
        fresh_pool = current_platform.get_global_graph_pool()
        _rebind_pool([runner.cudagraph_manager, *(mgr for _, mgr in scope.all_speculators)], fresh_pool)
        ACLGraphWrapper.rebind_global_graph_pool(fresh_pool)
        for wrapper in list(BreakableACLGraphWrapper._all_instances):
            wrapper.graph_pool = fresh_pool
        return True, False

    isolated_pool = current_platform.graph_pool_handle()
    _rebind_pool([scope.target_manager, *(plan.manager for plan in scope.active_speculators)], isolated_pool)
    return True, True


def _release_scope(
    runner: NPUModelRunner,
    scope: _RecaptureScope,
    *,
    reset_global_pool: bool,
    include_target: bool,
    include_speculator: bool,
) -> dict[str, Any]:
    untouched_target_live = (
        not include_target and runner.cudagraph_manager is not None and bool(runner.cudagraph_manager.graphs)
    )
    untouched_spec_live = not include_speculator and any(bool(mgr.graphs) for _, mgr in scope.all_speculators)
    can_reset_global_pool = not (untouched_target_live or untouched_spec_live)

    torch.npu.synchronize()
    cleared_wrappers = ACLGraphWrapper.clear_all_graphs() if can_reset_global_pool else 0

    target_released = 0
    if scope.target_manager is not None:
        target_released = len(scope.target_manager.graphs)
        scope.target_manager.release_graphs()

    spec_summary: dict[str, dict[str, Any]] = {}
    spec_released_total = 0
    spec_planned_total = 0
    for plan in scope.active_speculators:
        released = len(plan.manager.graphs)
        plan.manager.release_graphs()
        spec_released_total += released
        spec_planned_total += len(plan.descriptors)
        spec_summary[plan.name] = {
            "cudagraph_mode": str(plan.manager.cudagraph_mode),
            "released_graphs": released,
            "planned_descriptors": len(plan.descriptors),
        }

    _collect_released_graphs()

    pool_reset, pool_isolated = (
        _reset_or_isolate_pools(runner, scope, can_reset_global_pool=can_reset_global_pool)
        if reset_global_pool
        else (False, False)
    )
    return {
        "cudagraph_mode": str(runner.compilation_config.cudagraph_mode),
        "released_graphs": target_released + spec_released_total,
        "target_released_graphs": target_released,
        "speculator_released_graphs": spec_released_total,
        "cleared_wrappers": cleared_wrappers,
        "pool_reset": pool_reset,
        "pool_isolated": pool_isolated,
        "planned_descriptors": len(scope.target_descriptors) + spec_planned_total,
        "speculator": spec_summary,
    }


def release_runner_aclgraphs(
    runner: NPUModelRunner,
    *,
    reset_global_pool: bool = True,
    include_target: bool = True,
    include_speculator: bool = True,
) -> dict[str, Any]:
    """Synchronize NPU, release target/speculator ACLGraphs, and refresh graph pool."""
    scope = validate_recapture_scope(
        runner,
        include_target=include_target,
        include_speculator=include_speculator,
    )
    return _release_scope(
        runner,
        scope,
        reset_global_pool=reset_global_pool,
        include_target=include_target,
        include_speculator=include_speculator,
    )


def _measure_capture(capture_fn: Callable[[], None]) -> int:
    with torch_cuda_wrapper(), communicator_switch(), freeze_gc_for_cudagraph_capture():
        torch.npu.empty_cache()
        start_free = int(torch.npu.mem_get_info()[0])
        capture_fn()
        torch.npu.empty_cache()
        end_free = int(torch.npu.mem_get_info()[0])
    return max(0, start_free - end_free)


def _capture_target_only(runner: NPUModelRunner) -> int:
    assert runner.cudagraph_manager is not None

    def _run() -> None:
        assert runner.cudagraph_manager is not None
        with runner.maybe_setup_dummy_loras(runner.lora_config):
            input_buffers = runner.pcp_manager.input_buffers if runner.pcp_manager is not None else runner.input_buffers
            runner.cudagraph_manager.capture(
                runner.model,
                runner.model_state,
                input_buffers,
                runner.intermediate_tensors,
                runner.block_tables,
                runner.attn_groups,
                runner.kv_cache_config,
                pcp_manager=runner.pcp_manager,
                use_aux_hidden_state_outputs=runner.use_aux_hidden_state_outputs,
                lora_capture_hook=create_lora_capture_hook(runner.lora_config, runner),
                pp_handler=runner.pp_handler,
            )
            runner.model_state.capture_inner_cudagraphs(
                input_buffers,
                runner.block_tables,
                runner.attn_groups,
                runner.kv_cache_config,
                runner.cudagraph_manager.capture_stream,
            )
            runner.kv_connector.reset_capture_state()

    return _measure_capture(_run)


def _capture_speculator_only(runner: NPUModelRunner) -> int:
    assert runner.speculator is not None

    def _run() -> None:
        assert runner.speculator is not None
        with runner.draft_context():
            runner.speculator.capture()

    return _measure_capture(_run)


def _cleanup_after_failed_capture(scope: _RecaptureScope) -> None:
    if torch.npu.is_current_stream_capturing():
        return
    for manager in (scope.target_manager, *(plan.manager for plan in scope.active_speculators)):
        if manager is not None:
            manager.release_graphs()
    _collect_released_graphs()


def _verify_recaptured_manager(
    manager: CudaGraphManager,
    expected_descriptors: Sequence[BatchExecutionDescriptor],
    old_graph_refs: _GraphRefMap,
    *,
    label: str,
) -> None:
    if _planned_descriptors(manager) != list(expected_descriptors) or not manager._graphs_captured:
        raise RuntimeError(f"{label} recapture failed to rebuild the expected capture plan.")
    if not set(expected_descriptors).issubset(manager.graphs):
        raise RuntimeError(f"{label} recapture left missing descriptors.")
    for desc in expected_descriptors:
        old_ref = old_graph_refs.get(desc)
        old_graph = old_ref() if old_ref is not None else None
        if old_graph is not None and manager.graphs[desc] is old_graph:
            raise RuntimeError(f"{label} recapture retained a stale graph handle for descriptor {desc}.")


@torch.inference_mode()
def recapture_runner_aclgraphs(
    runner: NPUModelRunner,
    *,
    reset_global_pool: bool = True,
    include_target: bool = True,
    include_speculator: bool = True,
) -> dict[str, Any]:
    """Release and recapture FULL_DECODE_ONLY target and/or speculator ACLGraphs."""
    scope = validate_recapture_scope(
        runner,
        include_target=include_target,
        include_speculator=include_speculator,
    )
    old_target_refs: _GraphRefMap = (
        {d: weakref.ref(g) for d, g in scope.target_manager.graphs.items()} if scope.target_manager is not None else {}
    )
    old_spec_refs: dict[str, _GraphRefMap] = {
        plan.name: {d: weakref.ref(g) for d, g in plan.manager.graphs.items()} for plan in scope.active_speculators
    }
    spec_has_active = any(_is_active_speculator_manager(mgr) for _, mgr in scope.all_speculators)

    release_info = _release_scope(
        runner,
        scope,
        reset_global_pool=reset_global_pool,
        include_target=include_target,
        include_speculator=include_speculator,
    )

    try:
        with set_current_vllm_config(runner.vllm_config), _temporary_workspace_unlock():
            if include_target and (include_speculator or not spec_has_active):
                graph_memory_bytes = runner.capture_model()
            elif include_target:
                graph_memory_bytes = _capture_target_only(runner)
            else:
                graph_memory_bytes = _capture_speculator_only(runner)
            torch.npu.synchronize()

        if scope.target_manager is not None:
            _verify_recaptured_manager(
                scope.target_manager,
                scope.target_descriptors,
                old_target_refs,
                label="Main-model ACLGraph",
            )

        spec_results: dict[str, dict[str, Any]] = {}
        spec_recaptured_total = 0
        for plan in scope.active_speculators:
            assert runner.speculator is not None
            if (
                _speculator_expects_capture(plan.owner, plan.name, plan.manager, runner.vllm_config)
                or old_spec_refs[plan.name]
            ):
                _verify_recaptured_manager(
                    plan.manager,
                    plan.descriptors,
                    old_spec_refs[plan.name],
                    label=f"Speculator ACLGraph '{plan.name}'",
                )
            recaptured = len(plan.manager.graphs)
            spec_recaptured_total += recaptured
            spec_results[plan.name] = {
                "cudagraph_mode": str(plan.manager.cudagraph_mode),
                "released_graphs": release_info["speculator"][plan.name]["released_graphs"],
                "recaptured_graphs": recaptured,
                "captured_token_counts": [int(t) for t in plan.manager.captured_token_counts()],
            }
    except Exception:
        logger.exception("ACLGraph recapture failed; releasing partially captured graphs.")
        _cleanup_after_failed_capture(scope)
        raise

    target_recaptured = len(scope.target_manager.graphs) if scope.target_manager is not None else 0
    target_tokens = (
        [int(t) for t in scope.target_manager.captured_token_counts()] if scope.target_manager is not None else []
    )
    return {
        "cudagraph_mode": str(runner.compilation_config.cudagraph_mode),
        "released_graphs": release_info["released_graphs"],
        "recaptured_graphs": target_recaptured + spec_recaptured_total,
        "target_released_graphs": release_info["target_released_graphs"],
        "target_recaptured_graphs": target_recaptured,
        "speculator_released_graphs": release_info["speculator_released_graphs"],
        "speculator_recaptured_graphs": spec_recaptured_total,
        "cleared_wrappers": release_info["cleared_wrappers"],
        "pool_reset": release_info["pool_reset"],
        "pool_isolated": release_info["pool_isolated"],
        "graph_memory_bytes": int(graph_memory_bytes),
        "captured_token_counts": target_tokens,
        "speculator": spec_results,
    }
