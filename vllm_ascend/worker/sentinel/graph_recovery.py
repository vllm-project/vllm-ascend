# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rebuild ACL graphs after a coordinated worker retry."""

import torch
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed.parallel_state import get_dp_group
from vllm.logger import logger
from vllm.platforms import current_platform

from vllm_ascend.compilation import acl_graph
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager, HcclSleepWakeupManager
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.utils import vllm_version_is


def validate_graph_recovery(worker, dead_dp_ranks) -> None:
    """Reject unsupported recovery before transfers or communicator teardown."""
    if dead_dp_ranks:
        # MC2 must retain the original EP slots, but dead ranks cannot join its rebuild.
        raise RuntimeError("Retry recovery after scale-down requires engine restart")

    runner = worker.model_runner
    if runner.model_state.supports_mm_inputs and runner.model_state.encoder_runner.has_cudagraph():
        raise RuntimeError("Retry recovery does not support encoder graphs yet")


@torch.inference_mode()
def recover_acl_graphs(worker, request_id: str) -> None:
    """Rebuild MC2 and recapture ACL graphs after a coordinated worker retry."""
    validate_graph_recovery(worker, get_dp_group().dead_dp_ranks)
    runner = worker.model_runner
    if runner.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
        with set_current_vllm_config(runner.vllm_config):
            _rebuild_mc2_after_recovery(worker, request_id)
        return
    _recover_v2_graphs(worker, request_id)


def _recapture_model(runner) -> int:
    # Reuse existing cost tables without profiling writes to live KV.
    profile_override = vars(runner).get("profile_adaptive_verification")
    runner.profile_adaptive_verification = lambda: None
    try:
        return runner.capture_model()
    finally:
        if profile_override is None:
            del runner.profile_adaptive_verification
        else:
            runner.profile_adaptive_verification = profile_override


def _recover_v2_graphs(worker, request_id: str) -> None:
    """Rebuild the original V2 capture plan, retaining replay checks for uniform decode plans."""
    runner = worker.model_runner
    graph_manager = runner.cudagraph_manager
    if graph_manager is None:
        raise RuntimeError("Retry graph recovery requires a V2 graph manager")
    if vllm_version_is("0.36.0"):
        descriptor_map = graph_manager._capture_descs  # type: ignore[attr-defined]
        draft_maps = [
            (gm, gm._capture_descs, gm._graphs_captured)  # type: ignore[attr-defined]
            for gm in _iter_speculator_graph_managers(runner)
        ]
    else:
        descriptor_map = graph_manager.prepare_capture().capture_descs  # type: ignore[attr-defined]
        draft_maps = [
            (gm, gm.prepare_capture().capture_descs, gm._graphs_captured)  # type: ignore[attr-defined]
            for gm in _iter_speculator_graph_managers(runner)
        ]
    descriptors = [desc for descs in descriptor_map.values() for desc in descs]
    draft_plans = [
        (gm, [desc for descs in mapping.values() for desc in descs], captured) for gm, mapping, captured in draft_maps
    ]
    # _dummy_run cannot reproduce arbitrary descriptor shapes, LoRA counts
    # or microbatch layouts. Its limitations must not restrict recapture.
    verify_decode_replay = bool(descriptors) and all(
        desc.cg_mode == CUDAGraphMode.FULL
        and desc.num_ubatches == 1
        and desc.num_active_loras == 0
        and desc.uniform_token_count == runner.decode_query_len
        for desc in descriptors
    )

    logger.info("[FT] Invalidating V2 ACL graphs during retry: request_id=%s rank=%s", request_id, worker.rank)
    with set_current_vllm_config(runner.vllm_config):
        torch.npu.synchronize()
        manager = AclGraphSleepWakeupManager(runner.vllm_config, lambda: runner)
        manager.sleep()
        _rebuild_mc2_after_recovery(worker, request_id)
        _renew_graph_pool(runner)
        # These are graph-pool output aliases; capture installs fresh outputs.
        graph_manager.hidden_states = None
        graph_manager.aux_hidden_states = []
        graph_manager.intermediate_tensors = None
        for spec_gm, _, _ in draft_plans:
            if hasattr(spec_gm, "hidden_states"):
                spec_gm.hidden_states = None
            if hasattr(spec_gm, "aux_hidden_states"):
                spec_gm.aux_hidden_states = []
            if hasattr(spec_gm, "intermediate_tensors"):
                spec_gm.intermediate_tensors = None
        try:
            _recapture_model(runner)
            torch.npu.synchronize()
            if vllm_version_is("0.36.0"):
                rebuilt_map = graph_manager._capture_descs  # type: ignore[attr-defined]
            else:
                rebuilt_map = graph_manager.prepare_capture().capture_descs  # type: ignore[attr-defined]
            rebuilt = [desc for descs in rebuilt_map.values() for desc in descs]
            if rebuilt != descriptors or (descriptors and not graph_manager._graphs_captured):
                raise RuntimeError("Retry recovery did not rebuild the original V2 capture plan")
            full_descriptors = {desc for desc in descriptors if desc.cg_mode == CUDAGraphMode.FULL}
            if not full_descriptors.issubset(graph_manager.graphs):
                raise RuntimeError("Retry recovery is missing recaptured V2 FULL graphs")
            for spec_gm, plan, was_captured in draft_plans:
                if not was_captured:
                    continue
                if vllm_version_is("0.36.0"):
                    spec_map = spec_gm._capture_descs  # type: ignore[attr-defined]
                else:
                    spec_map = spec_gm.prepare_capture().capture_descs  # type: ignore[attr-defined]
                rebuilt = [desc for descs in spec_map.values() for desc in descs]
                if rebuilt != plan or (plan and not spec_gm._graphs_captured):
                    raise RuntimeError("Retry recovery did not rebuild the original draft capture plan")
                full_descriptors = {desc for desc in plan if desc.cg_mode == CUDAGraphMode.FULL}
                if not full_descriptors.issubset(spec_gm.graphs):
                    raise RuntimeError("Retry recovery is missing recaptured draft FULL graphs")
            if verify_decode_replay:
                graph_manager.recovery_replayed_graphs = set()
                for desc in descriptors:
                    # Live ring pages can still back healthy DP prefix entries.
                    # Dummy verification must not zero or update those pages.
                    runner._dummy_run(desc.num_tokens, uniform_decode=True, skip_eplb=True)
                    torch.npu.synchronize()
                if not set(descriptors).issubset(graph_manager.recovery_replayed_graphs):
                    raise RuntimeError("Retry recovery did not replay all recaptured V2 graphs")
        finally:
            graph_manager.recovery_replayed_graphs = None
    logger.info(
        "[FT] V2 ACL graphs recaptured: request_id=%s rank=%s descriptors=%s decode_replay_verified=%s",
        request_id,
        worker.rank,
        len(descriptors),
        verify_decode_replay,
    )


def _renew_graph_pool(runner) -> None:
    """Replace the retired graph pool for every owner without moving model or KV storage."""
    # The old pool handle is retired at use_count == 0 and cannot be reused.
    current_platform.reset_global_graph_pool()
    if not vllm_version_is("0.36.0"):
        # Main wrappers and graph managers resolve the global pool at capture.
        return
    pool = current_platform.get_global_graph_pool()
    for wrapper in list(acl_graph._acl_graph_wrappers):
        wrapper.graph_pool = pool
    # Breakable wrappers use a separate registry from ACLGraphWrapper.
    for wrapper in list(BreakableACLGraphWrapper._all_instances):
        wrapper.graph_pool = pool
    graph_manager = getattr(runner, "cudagraph_manager", None)
    if graph_manager is not None:
        graph_manager.pool = pool
    for spec_gm in _iter_speculator_graph_managers(runner):
        spec_gm.pool = pool


def _iter_speculator_graph_managers(runner):
    """Yield unique CUDA/ACL graph managers owned by runner.speculator (e.g. DSpark/DFlash)."""
    speculator = getattr(runner, "speculator", None)
    if speculator is None:
        return []
    managers = []
    for attr in (
        "query_cudagraph_manager",
        "prefill_cudagraph_manager",
        "decode_cudagraph_manager",
        "cudagraph_manager",
    ):
        gm = getattr(speculator, attr, None)
        if gm is not None and gm not in managers:
            managers.append(gm)
    return managers


def _rebuild_mc2_after_recovery(worker, request_id: str) -> None:
    """Retire interrupted MC2 state that graph disposal alone cannot clear.

    Rebuild only MC2, preserving other groups and the EP dead-rank mask.
    """
    if not HcclSleepWakeupManager.prepare_moe_hccl_teardown():
        raise RuntimeError("Retry recovery could not retire MC2 runtime state")
    group = get_mc2_group()
    # Synchronize peers independently of the device communicator being replaced.
    torch.distributed.barrier(group=group.cpu_group)
    logger.info("[FT] Rebuilding MC2 communicator: request_id=%s rank=%s", request_id, worker.rank)
    if not group.destroy_hccl():
        raise RuntimeError("Retry recovery could not destroy the MC2 communicator")
    if not group.restore_hccl():
        raise RuntimeError("Retry recovery could not restore the MC2 communicator")
    HcclSleepWakeupManager.refresh_moe_hccl_groups()
    HcclSleepWakeupManager.refresh_moe_hccl_runtime_state()
    torch.distributed.barrier(group=group.cpu_group)
    logger.info("[FT] MC2 communicator rebuilt: request_id=%s rank=%s", request_id, worker.rank)
