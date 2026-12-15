# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Weight-resident FULL_DECODE_ONLY ACLGraph release and recapture helpers for V2."""

from __future__ import annotations

import json
import weakref
from collections.abc import Iterator, Mapping, Sequence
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
    manager: AutoRegressiveAclGraphManager | DFlashAclGraphManager
    descriptors: list[BatchExecutionDescriptor]


@dataclass(frozen=True)
class _RecaptureScope:
    target_manager: ModelAclGraphManager | None
    target_descriptors: list[BatchExecutionDescriptor]
    active_speculators: list[_SpeculatorManagerPlan]
    all_speculators: list[tuple[str, CudaGraphManager]]


@contextmanager
def temporary_workspace_unlock() -> Iterator[None]:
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


def parse_rpc_bool(value: bool | str, *, name: str) -> bool:
    """Parse native booleans or ``/collective_rpc`` JSON-stringified booleans."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        lowered = stripped.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Expected a boolean for '{name}', got {value!r}.") from exc
        if isinstance(parsed, bool):
            return parsed
        raise ValueError(f"Expected a boolean for '{name}', got {value!r}.")
    raise ValueError(f"Expected a boolean for '{name}', got {type(value).__name__}.")


def discover_speculator_graph_managers(
    speculator: BaseSpeculator | None,
) -> list[tuple[str, CudaGraphManager]]:
    """Return ``(attr_name, manager)`` pairs for all graph managers on ``speculator``."""
    if speculator is None:
        return []
    discovered: list[tuple[str, CudaGraphManager]] = []
    seen_ids: set[int] = set()
    for attr in _SPECULATOR_MANAGER_ATTRS:
        manager = getattr(speculator, attr, None)
        if isinstance(manager, CudaGraphManager) and id(manager) not in seen_ids:
            seen_ids.add(id(manager))
            discovered.append((attr, manager))
    for attr in sorted(vars(speculator)):
        if attr.startswith("_"):
            continue
        val = vars(speculator)[attr]
        if isinstance(val, CudaGraphManager) and id(val) not in seen_ids:
            seen_ids.add(id(val))
            discovered.append((attr, val))
    return discovered


def _is_active_speculator_manager(manager: CudaGraphManager) -> bool:
    if manager.needs_capture() or manager.graphs:
        return True
    return manager.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)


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
    descriptors = [desc for descs in manager._capture_descs.values() for desc in descs]
    if not descriptors:
        raise RuntimeError(f"No captured graph descriptors configured for {label}.")
    if any(desc.cg_mode != CUDAGraphMode.FULL for desc in descriptors):
        raise NotImplementedError(f"{label} only supports FULL decode descriptors.")
    return descriptors


def speculator_manager_expects_capture(
    speculator: BaseSpeculator,
    name: str,
    manager: CudaGraphManager,
    vllm_config: VllmConfig,
) -> bool:
    """Return whether ``speculator.capture()`` is expected to capture ``manager``.

    Autoregressive speculators (MTP/Eagle/Gemma4/StandaloneAR) initialize
    ``decode_cudagraph_manager`` with FULL_DECODE_ONLY descriptors, but skip
    capturing it when ``num_spec_tokens_for_verification <= 1`` because draft
    prefill already produces the only draft token.
    """
    if not manager.needs_capture():
        return False
    if name == "decode_cudagraph_manager":
        verification_width = (
            getattr(speculator, "num_speculative_steps", None)
            if vllm_version_is("0.34.0")
            else vllm_config.num_spec_tokens_for_verification
        )
        if verification_width is not None and verification_width <= 1:
            return False
    return True


def manager_graph_state(manager: CudaGraphManager) -> dict[str, Any]:
    """Build a JSON-serializable state snapshot for one graph manager."""
    descriptors = [desc for descs in manager._capture_descs.values() for desc in descs]
    return {
        "cudagraph_mode": str(manager.cudagraph_mode),
        "graphs_captured": bool(manager._graphs_captured),
        "captured_graphs": len(manager.graphs),
        "planned_descriptors": len(descriptors),
        "captured_token_counts": [int(t) for t in manager.captured_token_counts()],
    }


def get_runner_aclgraph_state(runner: NPUModelRunner) -> dict[str, Any]:
    """Return a JSON-serializable ACLGraph state summary for target and speculator."""
    target_manager = runner.cudagraph_manager
    speculator = runner.speculator
    spec_managers = discover_speculator_graph_managers(speculator)
    return {
        "cudagraph_mode": str(runner.compilation_config.cudagraph_mode),
        "target": manager_graph_state(target_manager) if target_manager is not None else None,
        "speculator_class": type(speculator).__name__ if speculator is not None else None,
        "speculator": {name: manager_graph_state(mgr) for name, mgr in spec_managers},
    }


def _release_single_manager(manager: CudaGraphManager) -> int:
    released = len(manager.graphs)
    manager.release_graphs()
    return released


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

    all_speculators = discover_speculator_graph_managers(runner.speculator)
    active_speculators: list[_SpeculatorManagerPlan] = []
    if include_speculator:
        for name, manager in all_speculators:
            if _is_active_speculator_manager(manager):
                if not isinstance(manager, (AutoRegressiveAclGraphManager, DFlashAclGraphManager)):
                    raise NotImplementedError(
                        f"Speculator ACLGraph manager '{name}' ({type(manager).__name__}) is not yet supported "
                        "for ACLGraph recapture; only AutoRegressiveAclGraphManager and DFlashAclGraphManager "
                        "are currently supported."
                    )
                descs = validate_full_decode_manager(manager, label=f"Speculator ACLGraph manager '{name}'")
                active_speculators.append(_SpeculatorManagerPlan(name=name, manager=manager, descriptors=descs))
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
        if manager is None:
            continue
        if manager.pool is not None or manager.cudagraph_mode != CUDAGraphMode.NONE:
            manager.pool = pool


def _reset_or_isolate_pools(
    runner: NPUModelRunner,
    scope: _RecaptureScope,
    *,
    can_reset_global_pool: bool,
) -> tuple[bool, bool]:
    if can_reset_global_pool:
        spec_only_managers = [mgr for _, mgr in scope.all_speculators]
        if scope.target_manager is not None:
            scope.target_manager.reset_graph_pool(extra_managers=spec_only_managers)
        else:
            current_platform.reset_global_graph_pool()
            fresh_pool = current_platform.get_global_graph_pool()
            _rebind_pool([runner.cudagraph_manager, *spec_only_managers], fresh_pool)
            ACLGraphWrapper.rebind_global_graph_pool(fresh_pool)
            for wrapper in list(BreakableACLGraphWrapper._all_instances):
                wrapper.graph_pool = fresh_pool
        return True, False

    isolated_pool = current_platform.graph_pool_handle()
    released_managers: list[CudaGraphManager] = []
    if scope.target_manager is not None:
        released_managers.append(scope.target_manager)
    released_managers.extend(plan.manager for plan in scope.active_speculators)
    _rebind_pool(released_managers, isolated_pool)
    return True, True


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
    untouched_target_live = (
        not include_target and runner.cudagraph_manager is not None and bool(runner.cudagraph_manager.graphs)
    )
    untouched_spec_live = not include_speculator and any(bool(mgr.graphs) for _, mgr in scope.all_speculators)
    can_reset_global_pool = not (untouched_target_live or untouched_spec_live)

    torch.npu.synchronize()
    cleared_wrappers = ACLGraphWrapper.clear_all_graphs() if can_reset_global_pool else 0

    target_released = _release_single_manager(scope.target_manager) if scope.target_manager is not None else 0
    spec_summary: dict[str, dict[str, Any]] = {}
    spec_released_total = 0
    spec_planned_total = 0
    for plan in scope.active_speculators:
        released = _release_single_manager(plan.manager)
        spec_released_total += released
        spec_planned_total += len(plan.descriptors)
        spec_summary[plan.name] = {
            "cudagraph_mode": str(plan.manager.cudagraph_mode),
            "released_graphs": released,
            "planned_descriptors": len(plan.descriptors),
        }

    ModelAclGraphManager._collect_released_graphs()

    pool_reset = False
    pool_isolated = False
    if reset_global_pool:
        pool_reset, pool_isolated = _reset_or_isolate_pools(
            runner,
            scope,
            can_reset_global_pool=can_reset_global_pool,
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


def _capture_target_only(runner: NPUModelRunner) -> int:
    assert runner.cudagraph_manager is not None
    with torch_cuda_wrapper(), communicator_switch(), freeze_gc_for_cudagraph_capture():
        torch.npu.empty_cache()
        start_free = int(torch.npu.mem_get_info()[0])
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
        torch.npu.empty_cache()
        end_free = int(torch.npu.mem_get_info()[0])
    return max(0, start_free - end_free)


def _capture_speculator_only(runner: NPUModelRunner) -> int:
    assert runner.speculator is not None
    with torch_cuda_wrapper(), communicator_switch(), freeze_gc_for_cudagraph_capture():
        torch.npu.empty_cache()
        start_free = int(torch.npu.mem_get_info()[0])
        with runner.draft_context():
            runner.speculator.capture()
        torch.npu.empty_cache()
        end_free = int(torch.npu.mem_get_info()[0])
    return max(0, start_free - end_free)


def _cleanup_after_failed_capture(scope: _RecaptureScope) -> None:
    if torch.npu.is_current_stream_capturing():
        return
    if scope.target_manager is not None and scope.target_manager.graphs:
        _release_single_manager(scope.target_manager)
    for plan in scope.active_speculators:
        if plan.manager.graphs:
            _release_single_manager(plan.manager)
    ModelAclGraphManager._collect_released_graphs()


def _snapshot_graph_refs(
    graphs: Mapping[BatchExecutionDescriptor, torch.npu.NPUGraph],
) -> _GraphRefMap:
    """Record weak references so released graphs can be GC'd before recapture."""
    return {desc: weakref.ref(graph) for desc, graph in graphs.items()}


def _verify_recaptured_manager(
    manager: CudaGraphManager,
    expected_descriptors: Sequence[BatchExecutionDescriptor],
    old_graph_refs: _GraphRefMap,
    *,
    label: str,
) -> None:
    rebuilt = [desc for descs in manager._capture_descs.values() for desc in descs]
    if rebuilt != list(expected_descriptors) or not manager._graphs_captured:
        raise RuntimeError(f"{label} recapture failed to rebuild the expected capture plan.")
    if not set(expected_descriptors).issubset(manager.graphs):
        raise RuntimeError(f"{label} recapture left missing descriptors.")
    for desc in expected_descriptors:
        old_ref = old_graph_refs.get(desc)
        if old_ref is not None:
            old_graph = old_ref()
            if old_graph is not None and manager.graphs[desc] is old_graph:
                raise RuntimeError(f"{label} recapture retained a stale graph handle for descriptor {desc}.")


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
    old_target_refs = _snapshot_graph_refs(scope.target_manager.graphs) if scope.target_manager is not None else {}
    old_spec_refs = {plan.name: _snapshot_graph_refs(plan.manager.graphs) for plan in scope.active_speculators}
    spec_has_active = any(_is_active_speculator_manager(mgr) for _, mgr in scope.all_speculators)

    release_info = release_runner_aclgraphs(
        runner,
        reset_global_pool=reset_global_pool,
        include_target=include_target,
        include_speculator=include_speculator,
    )

    with set_current_vllm_config(runner.vllm_config), temporary_workspace_unlock():
        try:
            if include_target and (include_speculator or not spec_has_active):
                graph_memory_bytes = runner.capture_model()
            elif include_target:
                graph_memory_bytes = _capture_target_only(runner)
            else:
                graph_memory_bytes = _capture_speculator_only(runner)
            torch.npu.synchronize()
        except Exception:
            logger.exception("ACLGraph recapture failed; releasing partially captured graphs.")
            _cleanup_after_failed_capture(scope)
            raise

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
        expects_capture = speculator_manager_expects_capture(
            runner.speculator,
            plan.name,
            plan.manager,
            runner.vllm_config,
        )
        if expects_capture or old_spec_refs[plan.name]:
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

    target_recaptured = len(scope.target_manager.graphs) if scope.target_manager is not None else 0
    target_token_counts = (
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
        "captured_token_counts": target_token_counts,
        "speculator": spec_results,
    }
