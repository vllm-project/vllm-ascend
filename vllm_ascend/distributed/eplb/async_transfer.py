# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Sparse layer transfers inside the upstream EPLB worker lifecycle."""

from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.distributed.eplb import async_worker as _async_worker
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_ascend.distributed.eplb.eplb_state import (
    ASYNC_EPLB_CYCLE_COMMITTED_LOG,
    PublicationOutcome,
    _AscendAsyncLayerResult,
    _receive_buffer_for_layer,
)
from vllm_ascend.distributed.eplb.explicit_transfer import stage_explicit_layer_transfer
from vllm_ascend.distributed.eplb.policy import AscendEplbStats


@dataclass(frozen=True)
class _MigrationPlan:
    mapping: torch.Tensor
    layers: list[int]
    sources: Any
    node_ids: np.ndarray | None


def _worker_stopping(state) -> bool:
    stop = getattr(state, "async_worker_stop", None)
    return stop is not None and stop.is_set()


def _pin_host_map(src: torch.Tensor) -> torch.Tensor:
    if PIN_MEMORY and src.is_cpu and not src.is_pinned():
        return src.pin_memory()
    return src


def _prepare_commit_maps(
    model_state,
    physical_map: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logical_map, replica_count = _eplb_state.compute_logical_maps(
        physical_map,
        model_state.logical_to_physical_map.shape[1],
    )
    padding = model_state.logical_to_physical_map.shape[-1] - logical_map.shape[-1]
    if padding < 0:
        raise ValueError("Async EPLB produced more replicas than the configured capacity")
    if padding:
        logical_map = torch.nn.functional.pad(logical_map, (0, padding), value=-1)
    return _pin_host_map(physical_map), _pin_host_map(logical_map), _pin_host_map(replica_count)


def _publish_layer_result(state, model_state, result: _AscendAsyncLayerResult, epoch: int, stream) -> bool:
    # Core discards pending results on reset. Check both sides of the store
    # so a reset between the checks cannot leave us waiting for a stale ACK.
    if state.ft_reset_epoch != epoch or _worker_stopping(state):
        return False
    model_state.pending_result = result
    if result.layer_idx is not None:
        model_state.worker_progress = 2 * result.layer_idx + 1
    if state.ft_reset_epoch != epoch or _worker_stopping(state):
        model_state.pending_result = None
        return False
    while not result.consumed_event.wait(stream=stream, timeout=0.1):
        if _worker_stopping(state):
            return False
    assert model_state.pending_result is None
    return state.ft_reset_epoch == epoch


def _publish_noop(state, model_state, epoch: int, stream) -> bool:
    """Retire skipped models through the same foreground ACK as an unchanged plan."""
    # TODO: retire this sentinel when upstream can acknowledge an empty
    # plan on every rank before releasing the shared receive buffer.
    result = _AscendAsyncLayerResult(
        layer_idx=None,
        new_physical_to_logical_map=None,
        new_logical_to_physical_map=None,
        new_logical_replica_count=None,
        transfer_metadata=None,
        consumed_event=_async_worker.CpuGpuEvent(),
        is_last_result=True,
    )
    return _publish_layer_result(state, model_state, result, epoch, stream)


def _vote(state, epoch, group, active: bool, policy_error: EplbPolicyProcessError | None = None) -> bool:
    """Join the upstream-compatible continue/policy-error vote while the group is active."""
    # TODO: drop custom vote coordination once upstream async_worker supports
    # sparse layer scheduling and general FT planning/transfer error votes
    # (https://github.com/vllm-project/vllm/pull/79023).
    if epoch != state.ft_reset_epoch and group is not _async_worker.get_eplb_group().cpu_group:
        return False
    stopping = _worker_stopping(state)
    current = epoch == state.ft_reset_epoch and not stopping
    flag = torch.tensor(
        [int(active and current and policy_error is None), int(policy_error is not None and not stopping)],
        dtype=torch.int32,
        device="cpu",
    )
    torch.distributed.all_reduce(flag, group=group)
    if flag[1].item():
        raise EplbPolicyProcessError("EPLB policy process failed on at least one rank") from policy_error
    return flag[0].item() == group.size()


def _stage_inputs(model, prepared: AscendEplbStats | None, stream):
    # Keep the full-window copies and their original stream ordering.
    with stream if stream is not None else nullcontext():
        old = model.physical_to_logical_map.cpu()
        cpu_stats = None
        if prepared is not None:
            cpu_stats = copy(prepared)
            cpu_stats.global_expert_load_window = prepared.global_expert_load_window.cpu()
    return old, cpu_stats


def _plan_model(
    state, model, stream, epoch: int, group
) -> tuple[torch.Tensor | None, _MigrationPlan | None, EplbPolicyProcessError | None]:
    # TODO: use upstream staging when it can copy counts and mapping together.
    if epoch != state.ft_reset_epoch or _worker_stopping(state):
        return None, None, None
    model.communicator.set_stream(stream)
    snapshot = getattr(model, "eplb_stats", None)
    prepared = snapshot if isinstance(snapshot, AscendEplbStats) else None
    old, cpu_stats = _stage_inputs(model, prepared, stream)
    try:
        if cpu_stats is not None:
            # Custom stats carry the worker CPU group for policies that shard
            # planning across ranks (upstream EplbPolicyProcess has no group).
            cpu_stats.cpu_group = group
            plan_worker = getattr(state.policy, "plan_worker_rebalance", None)
            if callable(plan_worker):
                result = plan_worker(cpu_stats, old)
                target, sources = result.mapping, result.plan
            else:
                target, sources = state.policy.rebalance_experts(cpu_stats, old), None
        else:
            target = _async_worker.run_rebalance_experts(model, state, old, stream)
            sources = None
    except EplbPolicyProcessError as error:
        return old, None, error
    if target.device.type != "cpu" or target.shape != old.shape:
        raise ValueError("EPLB planner must return a CPU mapping with unchanged shape")
    layers = torch.nonzero((old != target).any(dim=1)).flatten().tolist()
    node_ids = prepared.rank_node_ids if prepared is not None else None
    return old, _MigrationPlan(target, layers, sources, node_ids), None


def _transfer_layer(model, old, new, plan: _MigrationPlan, layer: int, device_group, stream, previous):
    comm = model.communicator
    buffer = _receive_buffer_for_layer(model, layer)
    weights = model.model.expert_weights[layer]
    dependency = getattr(comm, "set_consumed_event", None)
    if dependency is not None:
        dependency(previous)
    try:
        if plan.sources is None:
            metadata = _async_worker.transfer_layer(
                old_layer_indices=old[layer],
                new_layer_indices=new[layer],
                expert_weights=weights,
                expert_weights_buffer=buffer,
                communicator=comm,
                ep_group=device_group,
                is_profile=False,
                layer_idx=layer,
                stream=stream,
            )
        else:
            # TODO: use transfer_layer directly when it accepts per-slot source ranks and slots.
            metadata = stage_explicit_layer_transfer(
                old_layer_indices=old[layer],
                new_layer_indices=new[layer],
                source_rank_ids=plan.sources.source_rank_ids[layer],
                source_slot_ids=plan.sources.source_slot_ids[layer],
                expert_weights=weights,
                expert_weight_buffers=buffer,
                ep_group=device_group,
                communicator=comm,
                stream=stream,
                layer_idx=layer,
            )
    finally:
        if dependency is not None:
            dependency(None)
    # TODO: remove this wait when upstream's async worker fences publication
    # with stream events for every backend.
    with gpu_sync_allowed():
        stream.record_event().synchronize()
    return metadata


def _log_cycle(model_state, plan: _MigrationPlan) -> None:
    if plan.sources is None:
        logger.info("%s: model=%s", ASYNC_EPLB_CYCLE_COMMITTED_LOG, model_state.model_name)
        return
    source_ranks = np.asarray(plan.sources.source_rank_ids)
    destination_ranks = np.arange(source_ranks.shape[-2])[None, :, None]
    rank_transfers = np.count_nonzero(source_ranks != destination_ranks)
    imbalance, rank_node_ids = plan.sources.imbalance_ratios, plan.node_ids
    if imbalance is None or rank_node_ids is None:
        logger.info(
            "%s: model=%s rank_transfers=%d", ASYNC_EPLB_CYCLE_COMMITTED_LOG, model_state.model_name, rank_transfers
        )
        return
    cross_node_transfers = np.count_nonzero(rank_node_ids[source_ranks] != rank_node_ids[destination_ranks])
    mean_before, p95_before, mean_after, p95_after = np.mean(imbalance, axis=0)
    logger.info(
        "%s: model=%s mean=%.4f->%.4f p95=%.4f->%.4f changed_layers=%d rank_transfers=%d cross_node_transfers=%d",
        ASYNC_EPLB_CYCLE_COMMITTED_LOG,
        model_state.model_name,
        mean_before,
        mean_after,
        p95_before,
        p95_after,
        len(plan.layers),
        rank_transfers,
        cross_node_transfers,
    )


def transfer_cycle(state, stream, epoch: int, cpu_group) -> None:
    """Execute one published cycle, retaining the group across cancellation points."""
    device_group = _async_worker.get_eplb_group().device_group
    outcome = state.owner_stats_ready(epoch, cpu_group)
    if outcome is PublicationOutcome.CANCEL:
        state.cancel_publication(epoch)
        return
    for model in state.model_states.values():
        if outcome is PublicationOutcome.ACK_NOOP:
            if _worker_stopping(state):
                return
            if model.rebalanced and not _publish_noop(state, model, epoch, stream):
                if not _worker_stopping(state):
                    state.cancel_publication(epoch)
                return
            continue

        old, plan, policy_error = _plan_model(state, model, stream, epoch, cpu_group)
        if not _vote(state, epoch, cpu_group, model.rebalanced and plan is not None, policy_error):
            state.cancel_publication(epoch)
            return
        assert old is not None and plan is not None
        if not plan.layers:
            if not _publish_noop(state, model, epoch, stream):
                if not _worker_stopping(state):
                    state.cancel_publication(epoch)
                return
            continue

        new, logical, replicas = _prepare_commit_maps(model, plan.mapping)
        previous = None
        # TODO: delegate sparse scheduling when upstream accepts changed
        # layer IDs and an explicit last-result marker for each model.
        for index, layer in enumerate(plan.layers):
            if index and not _vote(state, epoch, cpu_group, model.rebalanced):
                state.cancel_publication(epoch)
                return
            if epoch == state.ft_reset_epoch:
                model.worker_progress = 2 * layer
            metadata = _transfer_layer(model, old, new, plan, layer, device_group, stream, previous)
            event = _async_worker.CpuGpuEvent()
            result = _AscendAsyncLayerResult(
                layer_idx=layer,
                new_physical_to_logical_map=new[layer],
                new_logical_to_physical_map=logical[layer],
                new_logical_replica_count=replicas[layer],
                transfer_metadata=metadata,
                consumed_event=event,
                is_last_result=index == len(plan.layers) - 1,
                predicted_ratio=None if plan.sources is None else plan.sources.predicted_mean_ratios[layer],
            )
            published = _publish_layer_result(state, model, result, epoch, stream)
            if published:
                previous = getattr(event, "_event", None)
                if result.is_last_result and device_group.rank() == 0:
                    _log_cycle(model, plan)
            elif _worker_stopping(state):
                return
