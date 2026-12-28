# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend HIXL zero-copy wave scheduling and foreground commit acknowledgements."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from vllm.distributed.eplb import async_worker as _async_worker
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_ascend.ascend_config import EplbConfig
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator
from vllm_ascend.distributed.eplb.zero_copy_planner import (
    ZeroCopyInfeasibleError,
    assert_wave_targets_detached,
    plan_multilayer_zero_copy,
    plan_zero_copy_migration,
)


@dataclass(frozen=True)
class HixlTransferPolicy:
    """Group-agreed HIXL transfer mode derived from typed Ascend EplbConfig."""

    direct: bool
    keep_buffer: bool


def resolve_hixl_transfer_policy(config: EplbConfig, redundant_experts: int, cpu_group: Any) -> HixlTransferPolicy:
    """Resolve direct-slot mode across all EPLB ranks before creating communicators."""
    direct = bool(config.zero_copy) and redundant_experts > 0
    keep_buffer = bool(config.zero_copy_fallback_buffer) if direct else True
    fields = [int(direct), int(keep_buffer), int(redundant_experts)]
    local = torch.tensor(fields, dtype=torch.int64, device="cpu")
    gathered = [torch.empty_like(local) for _ in range(cpu_group.size())]
    torch.distributed.all_gather(gathered, local, group=cpu_group)
    for rank, row in enumerate(gathered):
        if not torch.equal(row, gathered[0]):
            raise ValueError(
                "Inconsistent HIXL EPLB settings (direct, fallback_buffer, redundant_experts): "
                f"rank 0={gathered[0].tolist()}, rank {rank}={row.tolist()}"
            )
    return HixlTransferPolicy(direct=direct, keep_buffer=keep_buffer)


@dataclass
class _AscendAsyncLayerResult:
    layer_idx: int | None
    new_physical_to_logical_map: torch.Tensor | None
    new_logical_to_physical_map: torch.Tensor | None
    new_logical_replica_count: torch.Tensor | None
    transfer_metadata: Any
    consumed_event: Any
    is_last_result: bool
    is_zero_copy: bool = False
    is_wave_quiesce: bool = False
    is_wave_activate: bool = False
    discarded_by_drain: bool = False


@dataclass(frozen=True)
class _ZeroCopyTransferMetadata:
    is_zero_copy: bool = True


def _copy_host_map(src: torch.Tensor, dst: torch.Tensor) -> None:
    if not src.is_cpu or src.is_pinned():
        dst.copy_(src, non_blocking=True)
    else:
        with gpu_sync_allowed():
            dst.copy_(src, non_blocking=False)


def _commit_ascend_maps_for_layer(
    model_state,
    physical_to_logical_map: torch.Tensor,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    layer_idx: int,
) -> None:
    physical_dst = model_state.physical_to_logical_map[layer_idx]
    if physical_to_logical_map.shape != physical_dst.shape:
        raise ValueError("Async EPLB cannot change the number of physical experts")
    logical_dst = model_state.logical_to_physical_map[layer_idx]
    if logical_to_physical_map.shape != logical_dst.shape:
        raise ValueError("Prepared logical map does not match the configured capacity")
    replica_dst = model_state.logical_replica_count[layer_idx]
    if logical_replica_count.shape != replica_dst.shape:
        raise ValueError("Prepared replica count does not match the logical expert count")
    _copy_host_map(physical_to_logical_map, physical_dst)
    _copy_host_map(logical_to_physical_map, logical_dst)
    _copy_host_map(logical_replica_count, replica_dst)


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
    return (
        _pin_host_map(physical_map),
        _pin_host_map(logical_map),
        _pin_host_map(replica_count),
    )


def _zero_copy_wave_schedule(
    old_mapping: torch.Tensor,
    new_mapping: torch.Tensor,
    model_state: Any,
    ep_group: Any,
) -> torch.Tensor:
    """Plan all changed layers for multi-wave zero-copy migration and cache plans on the communicator."""
    world = int(ep_group.size())
    expert_weights = model_state.model.expert_weights
    local_slots = int(expert_weights[0][0].shape[0])
    current = old_mapping.detach().cpu().reshape(-1, world, local_slots).tolist()
    target = new_mapping.detach().cpu().reshape(-1, world, local_slots).tolist()
    num_logical = int(model_state.model.num_logical_experts)
    rank_node_ids = getattr(model_state, "rank_node_ids", None)
    effective_mapping = new_mapping
    plans_by_layer: dict[int, Any] = {}
    plan_error: str | None = None
    try:
        _schedule, plans = plan_multilayer_zero_copy(
            current,
            target,
            num_logical,
            allow_rank_slot_relabel=True,
            rank_node_ids=rank_node_ids,
        )
        eff_rows = []
        for plan in plans:
            plans_by_layer[int(plan.layer_idx)] = plan
            eff_rows.append([eid for rank_slots in plan.effective_target_placement for eid in rank_slots])
        effective_mapping = torch.tensor(eff_rows, dtype=new_mapping.dtype, device=new_mapping.device)
    except (ZeroCopyInfeasibleError, ValueError) as error:
        plan_error = f"{type(error).__name__}: {error}"
        logger.warning("Direct-HIXL zero-copy planner could not plan this mapping: %s", plan_error)
    model_state.communicator._zero_copy_layer_plans = plans_by_layer
    model_state.communicator._zero_copy_num_logical = num_logical
    model_state.communicator._zero_copy_plan_error = plan_error
    return effective_mapping


def _publish_noop_cycle_ack(model_state: Any, eplb_cpu_group: Any, stream: Any) -> None:
    """Acknowledge a no-op/skipped cycle cleanly so foreground resets model_state.rebalanced."""
    flag = torch.tensor([int(model_state.rebalanced)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, group=eplb_cpu_group)
    if int(flag.item()) != eplb_cpu_group.size():
        model_state.rebalanced = False
        return
    consumed_event = _async_worker.CpuGpuEvent()
    model_state.pending_result = _AscendAsyncLayerResult(
        layer_idx=None,
        new_physical_to_logical_map=None,
        new_logical_to_physical_map=None,
        new_logical_replica_count=None,
        transfer_metadata=None,
        consumed_event=consumed_event,
        is_last_result=True,
    )
    consumed_event.wait(stream=stream)
    assert model_state.pending_result is None


def _commit_zero_copy_wave_map(
    *,
    model_state: Any,
    layer_idx: int,
    placement_2d: Sequence[Sequence[int]],
    map_dtype: torch.dtype,
    is_wave_quiesce: bool,
    is_last_result: bool,
    stream: Any,
    eplb_cpu_group: Any,
    check_rebalanced: bool = True,
    is_wave_activate: bool = False,
    rollback_placement_2d: Sequence[Sequence[int]] | None = None,
) -> tuple[bool, Any]:
    """Commit one wave placement to foreground routing tables and fence globally across EP ranks."""
    if check_rebalanced:
        local_active = int(
            bool(model_state.rebalanced) and not getattr(model_state, "_zero_copy_drain_requested", False)
        )
        flag = torch.tensor([local_active], dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(flag, group=eplb_cpu_group)
        if int(flag.item()) != eplb_cpu_group.size():
            model_state.rebalanced = False
            return False, None

    flat_map = torch.tensor(
        [int(eid) for row in placement_2d for eid in row],
        dtype=map_dtype,
        device="cpu",
    )
    phys_t, log_t, cnt_t = _prepare_commit_maps(model_state, flat_map.unsqueeze(0))
    consumed_event = _async_worker.CpuGpuEvent()
    pending_res = _AscendAsyncLayerResult(
        layer_idx=layer_idx,
        new_physical_to_logical_map=phys_t[0],
        new_logical_to_physical_map=log_t[0],
        new_logical_replica_count=cnt_t[0],
        transfer_metadata=_ZeroCopyTransferMetadata(),
        consumed_event=consumed_event,
        is_last_result=is_last_result,
        is_zero_copy=True,
        is_wave_quiesce=is_wave_quiesce,
        is_wave_activate=is_wave_activate,
    )
    model_state.pending_result = pending_res
    consumed_event.wait(stream=stream)
    assert model_state.pending_result is None
    if is_wave_quiesce and not is_wave_activate:
        drain_state = torch.tensor(
            [
                int(bool(getattr(model_state, "_zero_copy_drain_requested", False))),
                int(bool(getattr(pending_res, "discarded_by_drain", False))),
            ],
            dtype=torch.int32,
            device="cpu",
        )
        torch.distributed.all_reduce(drain_state, group=eplb_cpu_group)
        drain_requested_any = int(drain_state[0].item()) > 0
        discarded_count = int(drain_state[1].item())
        if drain_requested_any or discarded_count > 0:
            if rollback_placement_2d is not None and discarded_count < eplb_cpu_group.size():
                _commit_zero_copy_wave_map(
                    model_state=model_state,
                    layer_idx=layer_idx,
                    placement_2d=rollback_placement_2d,
                    map_dtype=map_dtype,
                    is_wave_quiesce=False,
                    is_last_result=True,
                    stream=stream,
                    eplb_cpu_group=eplb_cpu_group,
                    check_rebalanced=False,
                    is_wave_activate=True,
                )
            elif model_state.rebalanced:
                _publish_noop_cycle_ack(model_state, eplb_cpu_group, stream)
            return False, None
    raw_event = getattr(consumed_event, "_event", None)
    if raw_event is not None:
        with gpu_sync_allowed():
            raw_event.synchronize()
    fence = torch.tensor([1], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(fence, group=eplb_cpu_group)
    if int(fence.item()) != eplb_cpu_group.size():
        raise RuntimeError(f"Zero-copy EPLB global wave fence failed on layer {layer_idx}")
    return True, raw_event


def _execute_direct_wave(
    *,
    wave: Any,
    layer_idx: int,
    expert_weights: Sequence[torch.Tensor],
    communicator: AscendHixlEplbCommunicator,
    ep_group: Any,
    eplb_cpu_group: Any,
    stream: Any,
    live_logical_map: Any,
    live_replica_counts: Any,
    quiesce_event: Any = None,
) -> None:
    """Execute Step 2 (direct-to-detached-slot HIXL READ + local D2D) for one quiesced wave."""
    rank = int(ep_group.rank())
    world = int(ep_group.size())
    local_slots = int(expert_weights[0].shape[0])

    with gpu_sync_allowed():
        with stream if stream is not None else nullcontext():
            tbl_list = (
                live_logical_map.detach().cpu().tolist() if hasattr(live_logical_map, "detach") else live_logical_map
            )
            cnt_list = (
                live_replica_counts.detach().cpu().tolist()
                if hasattr(live_replica_counts, "detach")
                else live_replica_counts
            )
    assert_wave_targets_detached(wave, tbl_list, cnt_list, world, local_slots)

    communicator.set_direct_wave_context(
        wave.quiesced_slots,
        wave=wave,
        live_routing_table=tbl_list,
        live_replica_counts=cnt_list,
    )
    communicator.set_consumed_event(quiesce_event)
    try:
        has_local_copy = False
        with stream if stream is not None else nullcontext():
            for tr in wave.transfers:
                if tr.dst_rank != rank:
                    continue
                if tr.src_rank == rank:
                    has_local_copy = True
                    for view in expert_weights:
                        src_tensors = communicator._storage_tensors(view)
                        if len(src_tensors) == 1 and hasattr(view, "data_ptr"):
                            src_tensors[0].narrow(0, tr.dst_slot, 1).copy_(
                                src_tensors[0].narrow(0, tr.src_slot, 1),
                                non_blocking=True,
                            )
                        else:
                            src_tensors[tr.dst_slot].copy_(src_tensors[tr.src_slot], non_blocking=True)
                else:
                    communicator.add_recv_direct(layer_idx, tr.dst_slot, tr.src_rank, tr.src_slot, expert_weights)
        communicator.execute()
        if has_local_copy and stream is not None:
            with gpu_sync_allowed():
                stream.record_event().synchronize()
        done_flag = torch.tensor([1], dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(done_flag, group=eplb_cpu_group)
        if int(done_flag.item()) != eplb_cpu_group.size():
            raise RuntimeError(f"Zero-copy EPLB wave {wave.wave_idx} post-transfer barrier failed")
    finally:
        communicator.set_consumed_event(None)


def _run_direct_layer_waves(
    *,
    model_state: Any,
    old_layer_indices: torch.Tensor,
    new_layer_indices: torch.Tensor,
    layer_idx: int,
    is_last_layer: bool,
    ep_group: Any,
    eplb_cpu_group: Any,
    stream: Any,
    is_profile: bool,
) -> tuple[bool, Any]:
    """Run strict 3-phase per-wave zero-copy migration (Quiesce -> Transfer -> Activate)."""
    communicator = model_state.communicator
    expert_weights = model_state.model.expert_weights[layer_idx]
    world = int(ep_group.size())
    local_slots = int(expert_weights[0].shape[0])

    cached_plans = getattr(communicator, "_zero_copy_layer_plans", None) or {}
    plan = cached_plans.get(int(layer_idx))
    if plan is None:
        old_2d = old_layer_indices.detach().cpu().reshape(world, local_slots).tolist()
        new_2d = new_layer_indices.detach().cpu().reshape(world, local_slots).tolist()
        num_logical = int(
            getattr(communicator, "_zero_copy_num_logical", None) or int(model_state.model.num_logical_experts)
        )
        plan = plan_zero_copy_migration(
            old_2d,
            new_2d,
            num_logical,
            layer_idx=int(layer_idx),
            allow_rank_slot_relabel=False,
        )

    if is_profile or not plan.waves:
        target_2d = new_layer_indices.detach().cpu().reshape(world, local_slots).tolist()
        return _commit_zero_copy_wave_map(
            model_state=model_state,
            layer_idx=layer_idx,
            placement_2d=target_2d,
            map_dtype=new_layer_indices.dtype,
            is_wave_quiesce=False,
            is_last_result=is_last_layer,
            stream=stream,
            eplb_cpu_group=eplb_cpu_group,
        )

    last_event = None
    pre_wave_placement = old_layer_indices.detach().cpu().reshape(world, local_slots).tolist()
    for wave_idx, wave in enumerate(plan.waves):
        ok, q_event = _commit_zero_copy_wave_map(
            model_state=model_state,
            layer_idx=layer_idx,
            placement_2d=wave.quiesced_placement,
            map_dtype=new_layer_indices.dtype,
            is_wave_quiesce=True,
            is_last_result=False,
            stream=stream,
            eplb_cpu_group=eplb_cpu_group,
            is_wave_activate=False,
            rollback_placement_2d=pre_wave_placement,
        )
        if not ok:
            return False, q_event

        _execute_direct_wave(
            wave=wave,
            layer_idx=layer_idx,
            expert_weights=expert_weights,
            communicator=communicator,
            ep_group=ep_group,
            eplb_cpu_group=eplb_cpu_group,
            stream=stream,
            live_logical_map=model_state.logical_to_physical_map[layer_idx],
            live_replica_counts=model_state.logical_replica_count[layer_idx],
            quiesce_event=q_event,
        )

        is_final_wave = wave_idx == len(plan.waves) - 1
        drain_flag = torch.tensor(
            [int(bool(getattr(model_state, "_zero_copy_drain_requested", False)))],
            dtype=torch.int32,
            device="cpu",
        )
        torch.distributed.all_reduce(drain_flag, group=eplb_cpu_group)
        drain_after_wave = int(drain_flag.item()) > 0
        ok, last_event = _commit_zero_copy_wave_map(
            model_state=model_state,
            layer_idx=layer_idx,
            placement_2d=wave.active_placement,
            map_dtype=new_layer_indices.dtype,
            is_wave_quiesce=not is_final_wave,
            is_last_result=(is_final_wave and is_last_layer) or drain_after_wave,
            stream=stream,
            eplb_cpu_group=eplb_cpu_group,
            check_rebalanced=False,
            is_wave_activate=True,
        )
        if not ok or drain_after_wave:
            return False, last_event
        pre_wave_placement = wave.active_placement
    return True, last_event
