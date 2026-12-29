# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Ascend-owned extensions for the upstream EPLB state."""

import inspect
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, fields
from datetime import timedelta
from enum import Enum, auto
from typing import Any

import numpy as np
import torch
from torch.distributed import ReduceOp, all_gather_object, all_reduce
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_ep_group, get_eplb_group
from vllm.distributed import parallel_state as _parallel_state
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.distributed.eplb.policy import AbstractEplbPolicy
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    in_the_same_node_as,
)
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.network_utils import get_ip
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from vllm_ascend import ascend_config
from vllm_ascend.ascend_forward_context import current_loop_pass
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.distributed.eplb.eplb_communicator import (
    AscendGlooEplbCommunicator,
    AscendHixlEplbCommunicator,
    _HixlSession,
)
from vllm_ascend.distributed.eplb.placement import PlacementExporter
from vllm_ascend.distributed.eplb.policy import AscendEplbStats, PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.factory import create_eplb_policy
from vllm_ascend.distributed.eplb.tensor_ops import (
    build_expert_replica_routing_table,
    count_allgather_tokens,
    make_allgather_mask,
)
from vllm_ascend.utils import vllm_version_is

ASYNC_EPLB_CYCLE_COMMITTED_LOG = "Ascend async EPLB cycle committed"
_EPLB_CLOSE_TIMEOUT_SECONDS = 300
EXPERT_MAPPING_EP_SIZE: ContextVar[int] = ContextVar("vllm_ascend_expert_mapping_ep_size", default=1)
# ForwardContext.additional_kwargs key holding one gathered AllGather source
# mask per micro-batch. Read directly rather than through _EXTRA_CTX: the
# proxy cannot create the list atomically, which DBO needs.
_ALLGATHER_SOURCE_MASK_SLOTS = "eplb_allgather_source_mask_slots"


class PublicationOutcome(Enum):
    """What the published load statistics ask the async worker to do."""

    PLAN = auto()
    """Every rank is ready; plan and transfer the published snapshot."""
    ACK_NOOP = auto()
    """The epoch is current but not every rank is ready; ACK active models only."""
    CANCEL = auto()
    """The published epoch was superseded; stop without acknowledging."""


def _upstream_from_mapping_accepts_valid_expert_count() -> bool:
    """Return whether the selected vLLM uses the release mapping contract."""
    return "num_valid_physical_experts" in inspect.signature(_eplb_state.EplbState.from_mapping).parameters


def _get_pp_topology() -> tuple[int, int, Any | None]:
    if getattr(_parallel_state, "_PP", None) is None and get_pp_group is _parallel_state.get_pp_group:
        return 0, 1, None
    try:
        pp_group = get_pp_group()
    except AssertionError:
        return 0, 1, None
    return pp_group.rank_in_group, pp_group.world_size, getattr(pp_group, "cpu_group", None)


class AscendEplbLayerState(_eplb_state.EplbLayerState):
    """EPLB layer state with a graph-stable replica routing table."""

    def __init__(self) -> None:
        super().__init__()
        self.expert_replica_routing_table: torch.Tensor | None = None
        self.allgather_expert_replica_routing_table: torch.Tensor | None = None
        self.allgather_record_tensor: torch.Tensor | None = None
        self.allgather_source_is_padding: torch.Tensor | None = None
        self.local_expert_start = 0
        self.local_expert_count = 0
        self.load_recording_enabled = True

    @classmethod
    def from_upstream(
        cls,
        state: _eplb_state.EplbLayerState,
    ) -> "AscendEplbLayerState":
        ascend_state = cls()
        for field in fields(_eplb_state.EplbLayerState):
            setattr(ascend_state, field.name, getattr(state, field.name))
        if ascend_state.expert_load_view is not None:
            ascend_state._set_local_expert_range(ascend_state.expert_load_view)
        return ascend_state

    def _set_local_expert_range(self, expert_load_view: torch.Tensor) -> None:
        ep_group = get_ep_group()
        num_physical_experts = expert_load_view.shape[-1]
        if num_physical_experts % ep_group.world_size:
            raise ValueError("The number of physical experts must be divisible by EP size")
        self.local_expert_count = num_physical_experts // ep_group.world_size
        self.local_expert_start = ep_group.rank_in_group * self.local_expert_count

    def set_layer_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        super().set_layer_state(
            moe_layer_idx,
            expert_load_view,
            logical_to_physical_map,
            logical_replica_count,
        )
        self._set_local_expert_range(expert_load_view)
        self.refresh_expert_replica_routing_table()

    def record_load(
        self,
        expert_tokens: torch.Tensor | None,
        group_list_type: int,
        *,
        topk_ids: torch.Tensor,
        num_source_tokens: int,
        is_sequence_parallel: bool = False,
        all_gather_mask: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Record MRV2 load, constructing and gathering source eligibility when needed."""
        if not self.load_recording_enabled:
            return
        if current_loop_pass() == 0:
            # Keep a loop model's first replay out of the load window.
            # Return before the source-mask gather and accumulation so the skip
            # removes the work, not just the recorded counts.
            return
        local_load = None
        if all_gather_mask is not None:
            assert self.num_unpadded_tokens_tensors is not None and self.should_record_tensor is not None
            num_unpadded_tokens = self.num_unpadded_tokens_tensors[dbo_current_ubatch_id()]
            # Every MoE layer of this model derives the same mask from the same
            # per-forward inputs, so gathering it in each one repeats a
            # collective as many times as the model has MoE layers. Hold it on
            # the forward context, which lives exactly as long as the mask is
            # valid: warmup, graph capture and draft forwards each enter their
            # own, and none of them passes through the EPLB controller.
            # ``setdefault`` because DBO runs its micro-batches on two threads
            # that share one context, and a lost list would leave the ranks
            # gathering a different number of times.
            ubatch = dbo_current_ubatch_id()
            forward_context = get_forward_context()
            slots = forward_context.additional_kwargs.setdefault(
                _ALLGATHER_SOURCE_MASK_SLOTS,
                [None] * len(self.num_unpadded_tokens_tensors),
            )
            token_mask = slots[ubatch]
            if token_mask is None:
                is_padding = self.allgather_source_is_padding
                if is_padding is None:
                    is_padding = getattr(forward_context, "is_padding", None)
                token_mask = make_allgather_mask(
                    num_source_tokens,
                    num_unpadded_tokens,
                    self.should_record_tensor,
                    is_padding=is_padding,
                    tp_size=get_tensor_model_parallel_world_size() if is_sequence_parallel else 1,
                    tp_rank=get_tensor_model_parallel_rank() if is_sequence_parallel else 0,
                )
                token_mask = all_gather_mask(token_mask)
                slots[ubatch] = token_mask
            local_load = count_allgather_tokens(topk_ids, token_mask, self.local_expert_start, self.local_expert_count)
            assert self.allgather_record_tensor is not None
            torch.maximum(
                self.allgather_record_tensor,
                token_mask.any().to(torch.int32),
                out=self.allgather_record_tensor,
            )
        if expert_tokens is None:
            raise RuntimeError("MRV2 EPLB requires operator-provided expert counts")
        expert_load_view = self.expert_load_view
        record_enabled = self.should_record_tensor
        if local_load is not None:
            expert_tokens = local_load
            assert self.allgather_record_tensor is not None
            record_enabled = self.allgather_record_tensor > 0
            group_list_type = 1
        if expert_load_view is None or record_enabled is None:
            raise RuntimeError("MRV2 EPLB load-recording state is not initialized")
        if expert_tokens.numel() != self.local_expert_count:
            raise RuntimeError(
                "MoE expert count does not match local EPLB experts: "
                f"{expert_tokens.numel()} != {self.local_expert_count}"
            )
        torch.ops.vllm.ascend_eplb_record_expert_tokens(
            expert_tokens,
            expert_load_view,
            record_enabled,
            group_list_type,
            self.local_expert_start,
        )

    def refresh_expert_replica_routing_table(self) -> None:
        logical_to_physical_map = self.logical_to_physical_map
        logical_replica_count = self.logical_replica_count
        if logical_to_physical_map is None or logical_replica_count is None:
            raise RuntimeError("Cannot build the replica routing table before EPLB layer state is initialized.")

        new_routing_table = build_expert_replica_routing_table(
            logical_to_physical_map,
            logical_replica_count,
            get_ep_group().rank_in_group,
        )
        if (
            self.expert_replica_routing_table is not None
            and self.expert_replica_routing_table.shape == new_routing_table.shape
        ):
            self.expert_replica_routing_table.copy_(
                new_routing_table,
                non_blocking=True,
            )
        else:
            self.expert_replica_routing_table = new_routing_table
        if get_current_hardware_profile().moe_comm_policy is MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
            common_table = build_expert_replica_routing_table(logical_to_physical_map, logical_replica_count, ep_rank=0)
            if self.allgather_expert_replica_routing_table is None:
                self.allgather_expert_replica_routing_table = common_table
            else:
                self.allgather_expert_replica_routing_table.copy_(common_table, non_blocking=True)


def refresh_model_routing_tables(
    model_state: Any,
    layer_idx: int | None = None,
) -> None:
    """Refresh every routing table, or one table after an async commit."""
    layers = list(model_state.model.moe_layers)
    selected_layers = enumerate(layers) if layer_idx is None else ((layer_idx, layers[layer_idx]),)
    for _, layer in selected_layers:
        layer_state = layer.eplb_state
        if isinstance(layer_state, AscendEplbLayerState):
            layer_state.refresh_expert_replica_routing_table()
    # xlite: re-pack migrated deq scales (per-layer for async commits).
    if callable(
        _xlite_eplb_refresh := getattr(model_state, "_xlite_eplb_refresh", None)
        or getattr(model_state.model, "_xlite_eplb_refresh", None)
    ):
        _xlite_eplb_refresh(layer_idx)
    if hasattr(model_state, "_allgather_physical_map"):
        current_map = model_state.physical_to_logical_map
        # Async layer refreshes follow changed-layer commits. Comparing the
        # device maps here would synchronize the foreground inference stream.
        if layer_idx is not None or not torch.equal(current_map, model_state._allgather_physical_map):
            if model_state._allgather_physical_map.shape == current_map.shape:
                model_state._allgather_physical_map.copy_(current_map)
            else:
                model_state._allgather_physical_map = current_map.clone()
            model_state.expert_load_pass.zero_()
            model_state.expert_load_window.zero_()
            if hasattr(model_state, "_load_mapping_generation"):
                model_state._load_mapping_generation += 1


def _raise_if_async_worker_stopped(state: Any) -> None:
    worker = getattr(state, "async_worker", None)
    if worker is not None and not worker.is_alive():
        error = RuntimeError("EPLB background worker terminated unexpectedly")
        if getattr(state, "_hixl_session", None) is not None:
            # Device/stream setup can fail before the migration loop is entered.
            _mark_hixl_session_failed(state, error)
            state.raise_if_close_failed()
        raise error


def _mark_hixl_session_failed(state: Any, error: Exception) -> None:
    """Keep HIXL fail-closed after a failed device wait or transfer."""
    session = getattr(state, "_hixl_session", None)
    if session is None:
        return
    if session._error is None:
        session._error = error
    session._usable = False


def _current_async_worker_error(state: Any) -> Exception | None:
    error = getattr(state, "async_worker_fatal_error", None)
    if error is None:
        error = getattr(state, "async_worker_error", None)
    if error is None:
        recoverable = getattr(state, "async_worker_recoverable_error", None)
        if recoverable is not None:
            recoverable_error, reset_epoch = recoverable
            if reset_epoch == state.ft_reset_epoch:
                error = recoverable_error
    return error


class _FailClosedRearrangeEvent:
    """Mark the shared HIXL session failed when a device wait raises."""

    def __init__(self, event, state) -> None:
        self._event = event
        self._state = state

    def __getattr__(self, name):
        return getattr(self._event, name)

    def wait(self, *args, **kwargs):
        try:
            return self._event.wait(*args, **kwargs)
        except Exception as error:
            _mark_hixl_session_failed(self._state, error)
            raise

    def wait_on_device(self, *args, **kwargs):
        try:
            return self._event.wait_on_device(*args, **kwargs)
        except Exception as error:
            _mark_hixl_session_failed(self._state, error)
            raise


class _ReleaseRearrangeEvent:
    """Release-lane event adapter that keeps the publication snapshot with the signal."""

    def __init__(self, event, state) -> None:
        self._event = event
        self._state = state
        self._active_publication: tuple[int, Any] | None = None
        self._waited_publication: tuple[int, Any] | None = None

    def __getattr__(self, name):
        return getattr(self._event, name)

    def _current_publication(self) -> tuple[int, Any]:
        return (
            getattr(self._state, "rearrange_epoch", self._state.ft_reset_epoch),
            getattr(self._state, "rearrange_cpu_group", None),
        )

    def ensure_unrecorded(self) -> None:
        recorded = getattr(self._event, "_recorded", None)
        if recorded is not None and recorded.is_set():
            raise RuntimeError("CpuGpuEvent.record() called before the previous event was consumed by wait()")
        self._active_publication = None

    def record(self, *args, **kwargs):
        self.ensure_unrecorded()
        # Snapshot before record so a worker woken immediately sees this signal's epoch.
        self._active_publication = self._current_publication()
        return self._event.record(*args, **kwargs)

    def wait(self, stream=None, timeout=None):
        wait_for_record = getattr(self._event, "wait_for_record", None)
        if wait_for_record is not None:
            recorded = wait_for_record(timeout)
        else:
            recorded = self._event._recorded.wait(timeout)
        if not recorded:
            return False
        publication = self._active_publication or self._current_publication()
        # Clear the snapshot before the device wait so a reset race cannot
        # hand this publication to a later cycle or keep it alive on failure.
        self._active_publication = None
        try:
            if wait_for_record is not None:
                self._event.wait_on_device(stream)
            elif not self._event.wait(stream=stream, timeout=0):
                return False
        except Exception as error:
            _mark_hixl_session_failed(self._state, error)
            self._state._record_release_cycle_error(error, publication[0])
            raise
        self._waited_publication = publication
        return True

    def take_waited_publication(self) -> tuple[int, Any] | None:
        publication = self._waited_publication
        self._waited_publication = None
        return publication


@dataclass
class _AscendAsyncLayerResult:
    layer_idx: int | None
    new_physical_to_logical_map: torch.Tensor | None
    new_logical_to_physical_map: torch.Tensor | None
    new_logical_replica_count: torch.Tensor | None
    transfer_metadata: Any
    consumed_event: Any
    is_last_result: bool
    predicted_ratio: float | None = None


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


def _finish_cycle(model_state, ep_rank: int | None = None):
    communicator = getattr(model_state, "communicator", None)
    hixl_timings = getattr(communicator, "_eplb_hixl_phase_timings", [])
    if hixl_timings and ep_rank == 0:
        logger.info(
            "HIXL EPLB transfer: model=%s rank=%d launch_ms=%.3f background_transfer_ms=%.3f "
            "confirmation_ms=%.3f foreground_wait_ms=%.3f requests=%d bytes=%d layers=%d "
            "migration_span_steps=%d migration_deferred_steps=%d",
            model_state.model_name,
            ep_rank,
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
    if communicator is not None:
        communicator.__dict__.pop("_eplb_hixl_phase_timings", None)
    model_state.__dict__.pop("_eplb_migration_span_steps", None)
    model_state.__dict__.pop("_eplb_migration_deferred_steps", None)
    model_state.__dict__.pop("_eplb_foreground_wait_ms", None)


class AscendEplbModelState(_eplb_state.EplbModelState):
    """Keep routing, placement export and buffer ownership local to Ascend."""

    pending_result: Any

    def _commit_eplb_maps_for_layer(self, new_physical_to_logical_map, layer):
        result = self.pending_result
        if isinstance(result, _AscendAsyncLayerResult):
            # Logical maps were prepared on the worker. Keep this commit asynchronous.
            assert result.new_logical_to_physical_map is not None and result.new_logical_replica_count is not None
            physical = self.physical_to_logical_map[layer]
            logical = self.logical_to_physical_map[layer]
            if (
                new_physical_to_logical_map.shape != physical.shape
                or result.new_logical_to_physical_map.shape != logical.shape
            ):
                raise ValueError("Prepared EPLB maps do not match the configured capacity")
            physical.copy_(new_physical_to_logical_map, non_blocking=True)
            logical.copy_(result.new_logical_to_physical_map, non_blocking=True)
            self.logical_replica_count[layer].copy_(result.new_logical_replica_count, non_blocking=True)
            if result.predicted_ratio is not None and np.isfinite(result.predicted_ratio):
                self._last_committed_mean_ratios[layer] = result.predicted_ratio
        else:
            super()._commit_eplb_maps_for_layer(new_physical_to_logical_map, layer)
        refresh_model_routing_tables(self, layer)
        export = getattr(self, "_placement_export_map", None)
        if export is not None:
            export[layer].copy_(new_physical_to_logical_map)
            callback = getattr(self, "_on_placement_layer_committed", None)
            if callback is not None:
                callback()

    def _move_to_workspace(self, ep_rank):
        result = self.pending_result
        if not isinstance(result, _AscendAsyncLayerResult):
            return super()._move_to_workspace(ep_rank)
        # TODO: use the upstream ACK once it accepts a sparse final layer or
        # an empty cycle, and lets us select the receive buffer per layer.
        layer = result.layer_idx
        if layer is not None:
            mapping = result.new_physical_to_logical_map
            assert mapping is not None
            _eplb_state.move_from_buffer(
                expert_weights=self.model.expert_weights[layer],
                expert_weights_buffers=_receive_buffer_for_layer(self, layer),
                transfer_metadata=result.transfer_metadata,
                new_indices=mapping.numpy(),
                ep_rank=ep_rank,
            )
            self._commit_eplb_maps_for_layer(mapping, layer)
            self.num_committed_layers = layer + 1
        if result.is_last_result:
            _finish_cycle(self, ep_rank)
            self.rebalanced = False
        self.pending_result = None
        result.consumed_event.record()


class AscendEplbState(_eplb_state.EplbState):
    """Keep Ascend routing and load-recording state around upstream EPLB."""

    model_state_cls = AscendEplbModelState
    model_states: dict[str, AscendEplbModelState]
    cuda_device_index: int | None
    device_index: int | None
    async_worker: threading.Thread | None
    rearrange_event: Any

    def __init__(
        self,
        parallel_config,
        device: torch.device,
        policy: AbstractEplbPolicy | None = None,
    ) -> None:
        eplb_config = getattr(parallel_config, "eplb_config", None)
        if (
            getattr(eplb_config, "migration_batching_enabled", False) is True
            or getattr(eplb_config, "enable_migration_batching", False) is True
        ):
            # TODO: remove this rejection once the sparse worker cycle schedules
            # per-layer migration batches for explicit source slots.
            raise NotImplementedError("migration_batching_enabled is not supported for Ascend EPLB")
        self._configured_policy = policy
        super().__init__(parallel_config, device)
        if policy is not None:
            self.policy = policy
        self.static_mode = False
        self._has_fresh_recorded_load = False
        self._is_load_sampling_step = False
        self._should_collect_local_load = False
        self.allgather_record_tensor: torch.Tensor | None = None
        self._uses_phase_filter = False
        # Main creates and resets this event in the upstream worker lifecycle.
        self._stop_async = self.async_worker_stop
        self._suspended = False
        self._close_error: Exception | None = None
        self._hixl_session: _HixlSession | None = None
        self._exporter: PlacementExporter | None = None
        self._placement_model_roles: dict[str, str] = {}
        self._load_stats_epoch = self.ft_reset_epoch
        self._last_included_load_steps: torch.Tensor | None = None
        # vLLM 0.36.0 release does not keep the publication epoch/group or the
        # recoverable async-worker error on the base state; keep the shim
        # fields together so the release-lane adapter drops with one gate.
        if vllm_version_is("0.36.0"):
            self.rearrange_epoch = self.ft_reset_epoch
            self.rearrange_cpu_group = None
            self.async_worker_recoverable_error: tuple[Exception, int] | None = None
            self.rearrange_event = _ReleaseRearrangeEvent(self.rearrange_event, self)
        else:
            self.rearrange_event = _FailClosedRearrangeEvent(self.rearrange_event, self)
        # vLLM main renamed ``EplbState.cuda_device_index`` to ``device_index``
        # (and passes it to EplbModelState on add_model), so keep both lanes
        # pointing at the attribute upstream actually reads.
        if self.device_index is None:
            with suppress(RuntimeError):
                self.device_index = torch.accelerator.current_device_index()

    def register_static_log_model(
        self,
        model: Any,
        model_config: Any,
        load_buf: torch.Tensor,
        p2l: torch.Tensor,
        l2p: torch.Tensor,
        rep: torch.Tensor,
        model_name: str | None = None,
    ) -> None:
        self.static_mode, self.is_async = True, False
        # Main initializes the dynamic window in __init__. Static logging
        # samples only on log steps and always reuses its single buffer slot.
        self.expert_load_window_size = 0
        self.expert_rearrangement_step_interval = sys.maxsize
        ubatches = max(1, int(getattr(self.parallel_config, "num_ubatches", 1) or 1))
        unpadded = [torch.zeros((), dtype=torch.int32, device=self.device) for _ in range(ubatches)]
        self._propagate_shared_tensors(model, unpadded)
        if self.should_record_tensor is not None:
            self.should_record_tensor.fill_(False)
        self._should_record_value = False
        self.model_states[hash_config_cached(model_config)] = self.model_state_cls(
            physical_to_logical_map=p2l,
            physical_to_logical_map_buffer=p2l,
            logical_to_physical_map=l2p,
            logical_replica_count=rep,
            expert_load_pass=load_buf,
            expert_load_pass_buffer=load_buf,
            expert_load_window=load_buf.unsqueeze(0).clone(),
            last_expert_load=torch.empty((0, 0), dtype=torch.int64, device=self.device),
            model_name=model_name or model_config.model,
            model=model,
            expert_buffer=None,
            rebalanced=False,
            eplb_stats=None,
            device_index=self.device_index,
            communicator=None,  # type: ignore[arg-type]
            num_unpadded_tokens_tensors=unpadded,
        )

    def create_model_communicator(self, model, expert_buffer, group_coordinator, prev_communicator=None):
        backend = self.parallel_config.eplb_config.communicator
        if backend == "hixl":
            if prev_communicator is not None:
                raise RuntimeError("HIXL EPLB communicator does not support Elastic EP reconfiguration")
            return AscendHixlEplbCommunicator(
                cpu_group=group_coordinator.cpu_group,
                all_expert_weights=model.expert_weights,
                expert_buffer=expert_buffer,
            )
        if backend == "torch_gloo":
            return AscendGlooEplbCommunicator(
                cpu_group=group_coordinator.cpu_group,
                all_expert_weights=model.expert_weights,
                expert_buffer=expert_buffer,
            )
        if prev_communicator is None:
            return super().create_model_communicator(model, expert_buffer, group_coordinator)
        return super().create_model_communicator(
            model, expert_buffer, group_coordinator, prev_communicator=prev_communicator
        )

    def update_communicator(self, model_config: Any, communicator: Any) -> None:
        # Elastic EP reconfigures groups while reusing this state; node-ordinal
        # discovery depends on the group and must not outlive it.
        self._rank_node_ids = None
        self._rank_node_ids_group = None
        self._rank_node_ids_group_size = -1
        super().update_communicator(model_config, communicator)

    def create_policy(self) -> AbstractEplbPolicy:
        if self._configured_policy is not None:
            return self._configured_policy
        policy_name = self.parallel_config.eplb_config.policy or "stair"
        config = ascend_config._ASCEND_CONFIG
        stair_config = config.eplb_config.stair_config if config is not None else ascend_config.StairConfig()
        return create_eplb_policy(policy_name, stair_config)

    @property
    def uses_custom_load_stats(self) -> bool:
        """Whether the selected policy transforms temporal load samples."""
        return callable(getattr(getattr(self, "policy", None), "prepare_local_load_stats", None))

    @property
    def _tracks_load_sample_axis(self) -> bool:
        return self.uses_custom_load_stats or getattr(self, "_exporter", None) is not None

    def add_model(self, model, model_config, model_name: str | None = None, is_draft: bool = False) -> None:
        """Build the EP-aware layout and initialize custom load statistics."""
        if self._hixl_session is not None:
            raise RuntimeError("Cannot add EPLB models after HIXL initialization")
        token = EXPERT_MAPPING_EP_SIZE.set(get_ep_group().world_size)
        try:
            if vllm_version_is("0.36.0"):
                super().add_model(model, model_config, model_name=model_name)
            else:
                super().add_model(model, model_config, model_name=model_name, is_draft=is_draft)
        finally:
            EXPERT_MAPPING_EP_SIZE.reset(token)
        # Snapshot the placement for every profile, not just AllGather. The load
        # history is keyed by physical slot, so a committed rearrangement that
        # moves a different logical expert into a slot invalidates it, and
        # refresh_model_routing_tables needs the previous placement to notice.
        # Seeding here rather than on first use also covers the first commit,
        # which already carries the new mapping by the time the tables refresh.
        key = hash_config_cached(model_config)
        # Foreground ACKs, HIXL setup and worker collectives must use the same order.
        self.model_states = dict(sorted(self.model_states.items()))
        model_state = self.model_states[key]
        model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
        if self._tracks_load_sample_axis:
            self._initialize_load_stats_state(model_state)
        role = "draft" if model_name is not None else "target"
        roles = getattr(self, "_placement_model_roles", None)
        if roles is None:
            roles = {}
            self._placement_model_roles = roles
        roles[key] = role
        exporter = getattr(self, "_exporter", None)
        if exporter is not None and exporter.is_stage_leader:
            with gpu_sync_allowed():
                model_state._placement_export_map = model_state.physical_to_logical_map.to("cpu", copy=True)
            model_state._on_placement_layer_committed = lambda r=role: exporter.mark_committed(r)

    def enable_placement_export(self, path: str) -> None:
        if getattr(self, "model_states", None):
            raise RuntimeError("EPLB placement export must be configured before registering models.")
        if not torch.distributed.is_initialized():
            raise RuntimeError("EPLB placement export requires initialized distributed worker groups.")
        ep_group = get_ep_group()
        pp_rank, pp_size, _ = _get_pp_topology()
        if ep_group.world_size * pp_size != torch.distributed.get_world_size():
            raise ValueError("EPLB placement export requires one EP group per PP stage covering all worker ranks.")
        self._placement_model_roles = {}
        self._exporter = PlacementExporter(
            ep_size=ep_group.world_size,
            pp_rank=pp_rank,
            pp_size=pp_size,
            is_stage_leader=ep_group.rank_in_group == 0,
            path=path,
        )

    def _get_role_model_state(self, role: str) -> Any | None:
        roles = getattr(self, "_placement_model_roles", {})
        return next((ms for key, ms in self.model_states.items() if roles.get(key) == role), None)

    def _build_local_role_entry(self, role: str) -> dict[str, Any] | None:
        ms = self._get_role_model_state(role)
        export_map = None if ms is None else getattr(ms, "_placement_export_map", None)
        if ms is None or export_map is None:
            return None
        num_logical = int(ms.model.num_logical_experts)
        return {
            "num_logical_experts": num_logical,
            "num_redundant_experts": int(ms.model.num_physical_experts) - num_logical,
            "physical_to_logical_map": export_map.tolist(),
        }

    def setup_pp_placement_export(self) -> None:
        exporter = getattr(self, "_exporter", None)
        if exporter is None or not exporter.is_stage_leader:
            return
        pp_rank, pp_size, pp_cpu_group = _get_pp_topology()
        if pp_size <= 1 or exporter._listener is not None or exporter._endpoint is not None:
            return
        if pp_cpu_group is None:
            raise RuntimeError("PP CPU group is required for multi-stage EPLB placement export.")
        endpoint = exporter.start_pp_listener(get_ip()) if pp_rank == 0 else None
        local_stage = {
            "pp_rank": pp_rank,
            "target": self._build_local_role_entry("target"),
            "draft": self._build_local_role_entry("draft"),
            "endpoint": endpoint,
        }
        gathered: list[Any] = [None] * pp_size
        all_gather_object(gathered, local_stage, group=pp_cpu_group)
        exporter.configure_pp_stages(gathered)

    def _compute_model_window_ratio_stats(
        self,
        model_state: Any | None,
        included_steps: torch.Tensor | None = None,
    ) -> tuple[float, int] | None:
        window = None if model_state is None else getattr(model_state, "expert_load_window", None)
        if window is None:
            return None
        ep_group = get_ep_group()
        ep_size = ep_group.world_size
        if ep_size < 1 or window.shape[-1] % ep_size != 0:
            return None
        slots = window.shape[-1] // ep_size
        local_slice = slice(ep_group.rank_in_group * slots, (ep_group.rank_in_group + 1) * slots)
        if included_steps is not None:
            if included_steps.numel() == 0:
                return None
            phys_slots = self._physical_load_sample_slots[included_steps]
            local_load = torch.zeros(
                (included_steps.numel(), window.shape[1]), dtype=torch.float32, device=window.device
            )
            mask = phys_slots >= 0
            if mask.any():
                selected = window.index_select(0, phys_slots[mask].to(window.device))[:, :, local_slice]
                local_load[mask.to(window.device)] = selected.sum(dim=-1, dtype=torch.float32)
        else:
            local_load = window[:, :, local_slice].sum(dim=-1, dtype=torch.float32)
        if ep_size == 1:
            with gpu_sync_allowed():
                count = int((local_load > 0).sum().item())
            return (float(count), count) if count > 0 else None
        eplb_group = get_eplb_group()
        group = (
            eplb_group.cpu_group
            if local_load.is_cpu and getattr(eplb_group, "cpu_group", None) is not None
            else eplb_group.device_group
        )
        max_load, sum_load = local_load.clone(), local_load.clone()
        all_reduce(max_load, op=ReduceOp.MAX, group=group)
        all_reduce(sum_load, op=ReduceOp.SUM, group=group)
        mean_load = sum_load / float(ep_size)
        valid = mean_load > 0
        ratios = torch.where(valid, max_load.double() / mean_load.double().clamp_min(1e-12), 0.0)
        with gpu_sync_allowed():
            ratio_sum, valid_count = torch.stack((ratios.sum(), valid.sum().double())).tolist()
        count = int(valid_count)
        return (float(ratio_sum), count) if count > 0 else None

    def _maybe_evaluate_and_export_placement(self, included_steps: torch.Tensor | None = None) -> None:
        exporter = getattr(self, "_exporter", None)
        if exporter is None:
            return
        target_stats = self._compute_model_window_ratio_stats(self._get_role_model_state("target"), included_steps)
        draft_stats = self._compute_model_window_ratio_stats(self._get_role_model_state("draft"), included_steps)
        if target_stats is None and draft_stats is None:
            return
        if not exporter.is_stage_leader:
            if exporter.pp_size == 1 and target_stats is not None:
                ratio = target_stats[0] / target_stats[1]
                if exporter.min_peak_to_mean_ratio is None or ratio < exporter.min_peak_to_mean_ratio:
                    exporter.min_peak_to_mean_ratio = ratio
            return
        try:
            exporter.publish_evaluation(
                target_stats=target_stats,
                target_entry=self._build_local_role_entry("target"),
                draft_stats=draft_stats,
                draft_entry=self._build_local_role_entry("draft"),
            )
        except (OSError, EOFError, ValueError):
            logger.exception("Could not export committed EPLB placement")

    def _propagate_shared_tensors(self, model, num_unpadded_tokens_tensors) -> None:
        super()._propagate_shared_tensors(model, num_unpadded_tokens_tensors)
        if get_current_hardware_profile().moe_comm_policy is not MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
            return
        if self.should_record_tensor is None:
            return
        if self.allgather_record_tensor is None:
            self.allgather_record_tensor = torch.full((), -1, dtype=torch.int32, device=self.device)
        for layer in model.moe_layers:
            if isinstance(layer.eplb_state, AscendEplbLayerState):
                layer.eplb_state.allgather_record_tensor = self.allgather_record_tensor

    def cancel_publication(self, epoch: int) -> None:
        # As in core, the peer that has not reset yet must also stop waiting.
        # The resetting rank may already have published the next cycle.
        if self.ft_reset_epoch == epoch:
            for model in self.model_states.values():
                model.rebalanced = False

    def _async_worker_stopping(self) -> bool:
        stop = getattr(self, "async_worker_stop", None)
        return stop is not None and stop.is_set()

    def _record_release_cycle_error(self, error: Exception, epoch: int) -> None:
        if not getattr(getattr(self, "parallel_config", None), "enable_fault_tolerance", False):
            return
        if self._async_worker_stopping():
            return
        if isinstance(error, EplbPolicyProcessError):
            return
        self.async_worker_recoverable_error = (error, epoch)
        if self.ft_reset_epoch != epoch:
            self.async_worker_recoverable_error = None

    def owner_stats_ready(self, epoch: int, cpu_group) -> PublicationOutcome:
        """Vote once for readiness, active consumers and cancellation on the publication group.

        CANCEL stops the old epoch without an ACK. ACK_NOOP retires stale loads
        through the foreground ACK. PLAN lets the caller run planning.
        """
        if epoch != self.ft_reset_epoch and cpu_group is not get_eplb_group().cpu_group:
            return PublicationOutcome.CANCEL
        stopping = self._async_worker_stopping()
        active = [int(model.rebalanced) for model in self.model_states.values()]
        ready = all(active) and not stopping
        for model in self.model_states.values():
            stats = model.eplb_stats
            if stats is None or (
                isinstance(stats, AscendEplbStats) and stats.generation != model._load_mapping_generation
            ):
                ready = False
                break
        size = cpu_group.size()
        votes = torch.tensor(
            [int(epoch == self.ft_reset_epoch and not stopping), int(ready), *active],
            dtype=torch.int32,
            device="cpu",
        )
        if size > 1:
            torch.distributed.all_reduce(votes, group=cpu_group)
        current, ready_count, *active_counts = votes.tolist()
        if current != size:
            return PublicationOutcome.CANCEL
        if any(count not in (0, size) for count in active_counts):
            # A reset can clear rebalanced before bumping ft_reset_epoch; cancel
            # the cycle instead of failing the group during this window.
            return PublicationOutcome.CANCEL
        return PublicationOutcome.PLAN if ready_count == size else PublicationOutcome.ACK_NOOP

    def stop_async_loop(self, timeout: float = 5) -> None:
        worker = self.async_worker
        stops = (getattr(self, "_stop_async", None), getattr(self, "async_worker_stop", None))
        was_stopping = any(stop is not None and stop.is_set() for stop in stops)
        for stop in stops:
            if stop is not None:
                stop.set()
        if worker is not None and not was_stopping and not getattr(worker, "is_alive", lambda: True)():
            # A dead worker is fail-closed unless its stop path already joined it.
            _raise_if_async_worker_stopped(self)
        policy_process = getattr(self, "policy_process", None)
        if policy_process is not None:
            policy_process.close()
            self.policy_process = None
        policy = getattr(self, "policy", None)
        close_policy = getattr(policy, "close", None)
        if callable(close_policy):
            close_policy()
        if worker is None:
            return
        worker.join(timeout=timeout)
        if worker.is_alive():
            raise TimeoutError("EPLB background worker could not be stopped; worker must terminate")
        for model_state in self.model_states.values():
            model_state.rebalanced = False
            model_state.pending_result = None
        self.async_worker = None

    def close(self) -> None:
        """Close EPLB while its CPU groups and NPU mappings are still alive."""
        self.raise_if_close_failed()
        try:
            self._suspended = True
            self.stop_async_loop(timeout=_EPLB_CLOSE_TIMEOUT_SECONDS)
            exporter = getattr(self, "_exporter", None)
            if exporter is not None:
                exporter.close()
            if self._hixl_session is not None:
                self._hixl_session.close()
        except Exception as error:
            self._close_error = error
            self.raise_if_close_failed()

    def raise_if_close_failed(self) -> None:
        if self._hixl_session is not None and self._hixl_session._error is not None:
            self._close_error = self._hixl_session._error
        if self._close_error is not None:
            logger.error("EPLB cleanup failed; terminating the worker: %s", self._close_error)
            # Ordinary RPC exceptions are caught by the upstream worker loop.
            # SystemExit reaches its process-death monitor and engine shutdown.
            raise SystemExit(
                "EPLB cleanup failed; worker must terminate before releasing registered memory"
            ) from self._close_error

    def start_async_loop(self, *args, **kwargs) -> None:
        if not self._suspended:
            communicators = {
                key: model_state.communicator
                for key, model_state in self.model_states.items()
                if isinstance(model_state.communicator, AscendHixlEplbCommunicator)
            }
            if communicators and self._hixl_session is None:
                self._hixl_session = _HixlSession(next(iter(communicators.values()))._cpu_group)
                self._hixl_session.initialize(communicators)
            if self._hixl_session is not None:
                self._hixl_session.check_usable()
            super().start_async_loop(*args, **kwargs)

    def _initialize_load_stats_state(self, model_state: Any) -> None:
        model_state._last_committed_mean_ratios = np.full(
            model_state.model.num_moe_layers,
            np.nan,
        )
        model_state._load_mapping_generation = 0
        model_state._observed_load_mapping_generation = 0
        if hasattr(self, "_local_load_collection_mask"):
            return
        self._local_load_collection_mask = torch.zeros(
            self.expert_load_window_size,
            dtype=torch.int32,
            device="cpu",
        )
        self._physical_load_sample_slots = torch.full(
            (self.expert_load_window_size,),
            -1,
            dtype=torch.long,
            device="cpu",
        )
        self._num_recorded_load_steps = 0
        self._load_stats_window_start_index = 0
        self._load_stats_window_write_index = 0

    def _invalidate_committed_mean_ratios(self) -> None:
        for model_state in getattr(self, "model_states", {}).values():
            ratios = getattr(model_state, "_last_committed_mean_ratios", None)
            if ratios is not None:
                ratios.fill(np.nan)

    def get_rank_node_ids(self) -> np.ndarray:
        """Return cached node ordinals in stage-local EPLB rank order."""
        cpu_group = get_eplb_group().cpu_group
        num_ranks = cpu_group.size()
        rank_node_ids = getattr(self, "_rank_node_ids", None)
        if rank_node_ids is not None:
            cached_group = getattr(self, "_rank_node_ids_group", cpu_group)
            cached_size = getattr(self, "_rank_node_ids_group_size", num_ranks)
            if cached_group is cpu_group and cached_size == num_ranks:
                return rank_node_ids

        rank_node_ids = np.full(num_ranks, -1, dtype=np.int64)
        next_node_id = 0
        for source_rank in range(num_ranks):
            if rank_node_ids[source_rank] >= 0:
                continue
            same_node = np.asarray(
                in_the_same_node_as(cpu_group, source_rank),
                dtype=bool,
            )
            if same_node.shape != (num_ranks,) or not same_node[source_rank]:
                raise RuntimeError("EPLB node discovery returned an invalid rank mask")
            rank_node_ids[same_node] = next_node_id
            next_node_id += 1
        self._rank_node_ids = rank_node_ids
        self._rank_node_ids_group = cpu_group
        self._rank_node_ids_group_size = num_ranks
        return rank_node_ids

    def _clear_load_sample_slots(self) -> None:
        self._local_load_collection_mask.zero_()
        self._physical_load_sample_slots.fill_(-1)
        self._num_recorded_load_steps = 0
        self._load_stats_window_start_index = 0
        self._load_stats_window_write_index = 0

    def reset_load_sampling_window(self) -> None:
        """Reset host sampling metadata after recovery clears the device window."""
        if hasattr(self, "_local_load_collection_mask"):
            self._clear_load_sample_slots()
        self._has_fresh_recorded_load = False
        self._load_stats_epoch = self.ft_reset_epoch
        self._invalidate_committed_mean_ratios()

    def _sync_load_sampling_epoch(self) -> None:
        epoch = getattr(self, "ft_reset_epoch", None)
        if epoch is None:
            return
        if getattr(self, "_load_stats_epoch", epoch) != epoch:
            self.reset_load_sampling_window()

    def _discard_samples_from_old_mapping(self) -> None:
        # Core clears the device window on retry. Invalidate the corresponding
        # host slots and cached buffers before collecting the next sample.
        if self._load_stats_epoch != self.ft_reset_epoch:
            self.reset_load_sampling_window()
        mapping_changed = any(
            state._load_mapping_generation != state._observed_load_mapping_generation
            for state in self.model_states.values()
        )
        if not mapping_changed:
            return
        self._clear_load_sample_slots()
        for state in self.model_states.values():
            state._observed_load_mapping_generation = state._load_mapping_generation

    def _ordered_load_step_indices(self) -> torch.Tensor:
        indices = torch.arange(self.expert_load_window_size, dtype=torch.long)
        return (indices + self._load_stats_window_start_index) % self.expert_load_window_size

    @staticmethod
    def _map_physical_stats_to_logical(
        model_state: Any,
        physical_stats: PreparedLoadStats,
    ) -> PreparedLoadStats:
        values = physical_stats.values
        num_logical_experts = model_state.model.num_logical_experts
        invalid_expert = torch.full_like(model_state.physical_to_logical_map, num_logical_experts)
        logical_indices = torch.where(
            model_state.physical_to_logical_map >= 0,
            model_state.physical_to_logical_map,
            invalid_expert,
        ).to(device=values.device, dtype=torch.long)
        logical_values = values.new_zeros((*values.shape[:-1], num_logical_experts + 1))
        if values.ndim > logical_indices.ndim:
            logical_indices = logical_indices.unsqueeze(0).expand(values.shape[0], -1, -1)
        logical_values.scatter_add_(
            -1,
            logical_indices,
            values,
        )
        return PreparedLoadStats(logical_values[..., :-1], physical_stats.sample_counts)

    def step(
        self,
        is_dummy: bool = False,
        is_profile: bool = False,
        log_stats: bool = False,
    ) -> None:
        """Advance the custom time axis alongside the upstream load window."""
        self.raise_if_close_failed()
        if self._hixl_session is not None:
            _raise_if_async_worker_stopped(self)
        self._sync_load_sampling_epoch()
        is_sampling = getattr(self, "_is_load_sampling_step", False) and not is_profile
        should_collect = getattr(self, "_should_collect_local_load", False)
        allgather_record = getattr(self, "allgather_record_tensor", None)
        if is_sampling and allgather_record is not None:
            if is_dummy or getattr(self, "_uses_phase_filter", False):
                # A source-idle owner can still execute remote tokens. The
                # device decision also preserves phase filtering under replay.
                gathered = int(allgather_record.item())
                if gathered >= 0:
                    should_collect = gathered != 0
                    if should_collect:
                        is_dummy = False
            if not is_dummy and should_collect:
                self._has_fresh_recorded_load = True
        elif is_dummy and allgather_record is None and self._should_record_value:
            # Operator-counted paths (MC2, FusedMC2 and All2All) have no
            # gathered decision, and a dummy forward never passes through the
            # controller, so ``should_collect`` holds the cleared value here.
            # An idle DP rank still dispatches the tokens the other ranks
            # sent, and its experts execute them: the execute_dummy_batch
            # forward keeps the record gate alive, so the counts sit in
            # ``expert_load_pass`` while the host mirror holds the very gate
            # they were recorded under. Passing the dummy step upstream would
            # zero the pass and drop that load; keep it and mark the slot
            # complete instead. The fresh-load flag stays off, so a group
            # where no rank executed real tokens never rearranges on this
            # data.
            is_dummy = False
            is_sampling = True
            should_collect = True
        is_sampling = is_sampling and not is_dummy
        self._is_load_sampling_step = False
        self._should_collect_local_load = False
        if self._tracks_load_sample_axis:
            self._discard_samples_from_old_mapping()
            if not is_profile:
                index = self._load_stats_window_write_index
                has_sample = is_sampling and should_collect
                self._local_load_collection_mask[index] = has_sample
                self._physical_load_sample_slots[index] = self.expert_load_window_step if has_sample else -1
                if self._num_recorded_load_steps < self.expert_load_window_size:
                    self._num_recorded_load_steps += 1
                else:
                    self._load_stats_window_start_index = (
                        self._load_stats_window_start_index + 1
                    ) % self.expert_load_window_size
                self._load_stats_window_write_index = (index + 1) % self.expert_load_window_size
        super().step(
            is_dummy=is_dummy,
            is_profile=is_profile,
            log_stats=log_stats,
        )

    def _sync_load_pass(self, *args: Any, **kwargs: Any) -> list[torch.Tensor]:
        """Observability hook point; upstream owns the behaviour.

        Upstream ``EplbState.step`` calls this only on balancedness logging
        steps and uses the returned, already reduced load pass. The metric
        provider can only hook ``vllm_ascend`` symbols, so this pass-through
        override exists solely to expose that call point to it.
        """
        widths = {ms.expert_load_pass.shape[1] for ms in self.model_states.values()}
        if len(widths) > 1:
            return [self._allreduce_list([ms.expert_load_pass.clone()])[0] for ms in self.model_states.values()]
        return super()._sync_load_pass(*args, **kwargs)

    def _resolve_included_load_steps(self) -> torch.Tensor | None:
        if not hasattr(self, "_local_load_collection_mask"):
            return None
        self._discard_samples_from_old_mapping()
        if self._num_recorded_load_steps == 0:
            return torch.empty(0, dtype=torch.long)
        group = get_eplb_group()
        step_indices = self._ordered_load_step_indices()
        rank_counts = self._local_load_collection_mask[step_indices].clone()
        cpu_group = getattr(group, "cpu_group", None)
        if cpu_group is not None:
            all_reduce(rank_counts, group=cpu_group)
        else:
            dev_counts = rank_counts.to(self.device)
            all_reduce(dev_counts, group=group.device_group)
            with gpu_sync_allowed():
                rank_counts = dev_counts.cpu()
        return step_indices[rank_counts > 0]

    def collect_global_load_stats(
        self,
    ) -> dict[str, PreparedLoadStats] | None:
        """Prepare and reduce policy statistics on a shared time axis."""
        prepare_load_stats = getattr(self.policy, "prepare_local_load_stats", None)
        if prepare_load_stats is None:
            raise TypeError("The selected EPLB policy does not prepare load statistics")
        self._last_included_load_steps = None
        included_steps = self._resolve_included_load_steps()
        if included_steps is None or included_steps.numel() == 0:
            return None
        self._last_included_load_steps = included_steps
        group = get_eplb_group()

        local_stats: dict[str, PreparedLoadStats] = {}
        for model_key, model_state in self.model_states.items():
            physical_slots = self._physical_load_sample_slots[included_steps]
            physical_samples = model_state.expert_load_window.new_zeros(
                (
                    included_steps.numel(),
                    *model_state.expert_load_window.shape[1:],
                )
            )
            local_mask = physical_slots >= 0
            if local_mask.any():
                device_mask = local_mask.to(physical_samples.device)
                device_slots = physical_slots[local_mask].to(physical_samples.device)
                physical_samples[device_mask] = model_state.expert_load_window.index_select(0, device_slots)
            physical_stats = prepare_load_stats(physical_samples)
            local_stats[model_key] = self._map_physical_stats_to_logical(model_state, physical_stats)

        flat_values = [stats.values.reshape(-1, stats.values.shape[-1]) for stats in local_stats.values()]
        row_counts = [values.shape[0] for values in flat_values]
        reduced = torch.cat(flat_values)
        all_reduce(reduced, group=group.device_group)
        split_values = reduced.split(row_counts)
        return {
            model_key: PreparedLoadStats(
                split_values[index].reshape(stats.values.shape),
                stats.sample_counts,
            )
            for index, (model_key, stats) in enumerate(local_stats.items())
        }

    def publish_async_load_stats(self, global_load_stats: Mapping[str, PreparedLoadStats]) -> None:
        """Publish one complete statistics snapshot to the async worker."""
        if global_load_stats.keys() != self.model_states.keys():
            raise ValueError("Load statistics must contain exactly one entry per EPLB model")
        epoch = self._load_stats_epoch
        if epoch != self.ft_reset_epoch:
            return
        fatal_error = getattr(self, "async_worker_fatal_error", None)
        if fatal_error is None:
            fatal_error = getattr(self, "async_worker_error", None)
        if fatal_error is None:
            # Preserve the outstanding signal, including its statistics and
            # epoch. A fatal worker error already owns readiness, so do not let
            # its unconsumed event mask that error in a local ensure check.
            ensure = getattr(self.rearrange_event, "ensure_unrecorded", None)
            if ensure is not None:
                ensure()
            elif self.rearrange_event._recorded.is_set():  # vLLM 0.36.0 release
                raise RuntimeError("Previous EPLB statistics have not been consumed")
        eplb_group = get_eplb_group()
        num_gpus = eplb_group.device_group.size()
        rank_node_ids = self.get_rank_node_ids()
        num_nodes = len(np.unique(rank_node_ids))
        self.rearrange_epoch = epoch
        self.rearrange_cpu_group = getattr(eplb_group, "cpu_group", None)
        for model_key, model_state in self.model_states.items():
            load_stats = global_load_stats[model_key]
            model = model_state.model
            ratios = getattr(model_state, "_last_committed_mean_ratios", None)
            model_state.eplb_stats = AscendEplbStats(
                global_expert_load_window=load_stats.values,
                sample_counts=load_stats.sample_counts,
                generation=model_state._load_mapping_generation,
                last_committed_mean_ratios=None if ratios is None else ratios.copy(),
                rank_node_ids=rank_node_ids,
                num_replicas=model.num_physical_experts,
                num_groups=model.num_expert_groups,
                num_nodes=num_nodes,
                num_gpus=num_gpus,
            )
        if epoch != self.ft_reset_epoch:
            return
        for model_state in self.model_states.values():
            model_state.num_committed_layers = 0
            model_state.worker_progress = -1
            model_state.rebalanced = True
        if fatal_error is None:
            self.rearrange_event.record()

    def _has_global_fresh_recorded_load(self) -> bool:
        """Synchronize whether any EP rank recorded load since rearranging."""
        ep_group = get_ep_group()
        cpu_group = getattr(ep_group, "cpu_group", None)
        if cpu_group is not None:
            if cpu_group.size() <= 1:
                return self._has_fresh_recorded_load
            flag = torch.tensor(
                (self._has_fresh_recorded_load,),
                dtype=torch.int32,
                device="cpu",
            )
            all_reduce(flag, group=cpu_group)
            return bool(flag.item())

        device_group = ep_group.device_group
        if device_group.size() <= 1:
            return self._has_fresh_recorded_load
        flag = torch.tensor(
            (self._has_fresh_recorded_load,),
            dtype=torch.int32,
            device=self.device,
        )
        all_reduce(flag, group=device_group)
        return bool(flag.item())

    def rearrange(
        self,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
        use_last_expert_load: bool = False,
    ) -> torch.Tensor | None:
        if self._suspended or getattr(self, "static_mode", False):
            return None
        self._sync_load_sampling_epoch()
        use_custom_async_stats = (
            self.is_async
            and not is_profile
            and rank_mapping is None
            and not use_last_expert_load
            and self.uses_custom_load_stats
        )
        should_gate = (
            hasattr(self, "_has_fresh_recorded_load")
            and not is_profile
            and rank_mapping is None
            and not self.parallel_config.enable_elastic_ep
            and not use_last_expert_load
        )
        if should_gate and not self._has_global_fresh_recorded_load():
            return None

        if use_custom_async_stats:
            self._last_included_load_steps = None
            global_load_stats = self.collect_global_load_stats()
            if global_load_stats is not None:
                if getattr(self, "_exporter", None) is not None:
                    self._maybe_evaluate_and_export_placement(included_steps=self._last_included_load_steps)
                self.publish_async_load_stats(global_load_stats)
            result = None
        else:
            if getattr(self, "_exporter", None) is not None and not is_profile and rank_mapping is None:
                self._maybe_evaluate_and_export_placement(included_steps=self._resolve_included_load_steps())
            if vllm_version_is("0.36.0") and self.is_async and not is_profile:
                # The v0.36.0 release rearrange() does not snapshot the
                # publication epoch/group itself. Record them before it
                # signals the worker, as upstream main does.
                self.rearrange_epoch = getattr(self, "ft_reset_epoch", 0)
                self.rearrange_cpu_group = getattr(get_eplb_group(), "cpu_group", None)
            rearrange_kwargs: dict[str, Any] = {
                "is_profile": is_profile,
                "rank_mapping": rank_mapping,
            }
            if use_last_expert_load:
                rearrange_kwargs["use_last_expert_load"] = True
            result = super().rearrange(**rearrange_kwargs)
        if not is_profile and not self.is_async:
            for model_state in self.model_states.values():
                refresh_model_routing_tables(model_state)
        if not is_profile:
            self._has_fresh_recorded_load = False
        return result

    def drain_async(self) -> None:
        """Acknowledge changed-layer and no-op results through one lifecycle."""
        if not self.is_async:
            return
        ft = getattr(getattr(self, "parallel_config", None), "enable_fault_tolerance", False)
        local_checks = not ft or getattr(self, "_hixl_session", None) is not None
        deadline = time.monotonic() + _EPLB_CLOSE_TIMEOUT_SECONDS
        for model_state in self.model_states.values():
            work = getattr(model_state, "_eplb_ready_work", None)
            if work is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not work.wait(timeout=timedelta(seconds=remaining)):
                    raise TimeoutError("EPLB readiness vote could not be drained; worker must terminate")
                del model_state._eplb_ready_work
                del model_state._eplb_ready_flag
            while model_state.rebalanced:
                if local_checks:
                    error = _current_async_worker_error(self)
                    if error is not None:
                        raise RuntimeError(
                            "EPLB background worker failed; cannot drain pending rearrangement"
                        ) from error
                    _raise_if_async_worker_stopped(self)
                if time.monotonic() >= deadline:
                    raise TimeoutError("EPLB migration could not be drained; worker must terminate")
                if self._all_ranks_result_ready(model_state):
                    result = model_state.pending_result
                    if result is None:
                        time.sleep(0.001)
                        continue
                    is_last = getattr(result, "is_last_result", None)
                    if is_last is None:
                        is_last = result.layer_idx == model_state.model.num_moe_layers - 1
                    if is_last:
                        _finish_cycle(model_state)
                        model_state.rebalanced = False
                    model_state.pending_result = None
                    result.consumed_event.record()
                else:
                    time.sleep(0.001)

    def _all_ranks_result_ready(self, model_state: Any) -> bool:
        """Use the upstream error vote under FT and pipeline readiness otherwise."""
        self.raise_if_close_failed()
        ft = getattr(getattr(self, "parallel_config", None), "enable_fault_tolerance", False)
        # Core records fatal errors before worker exit. A local exception here
        # would skip the FT vote and strand peers. HIXL must still fail closed.
        if not ft or self._hixl_session is not None:
            _raise_if_async_worker_stopped(self)
        model_state._eplb_migration_span_steps = getattr(model_state, "_eplb_migration_span_steps", 0) + 1
        if ft:
            if vllm_version_is("0.36.0"):
                ready = self._ft_result_ready_release(model_state)
            else:
                ready = super()._all_ranks_result_ready(model_state)
        else:
            group = get_ep_group().cpu_group
            if group.size() <= 1:
                ready = model_state.pending_result is not None
            else:
                ready = self._poll_pipelined_readiness(model_state, group)
        if not ready:
            model_state._eplb_migration_deferred_steps = getattr(model_state, "_eplb_migration_deferred_steps", 0) + 1
        return ready

    def _ft_result_ready_release(self, model_state: Any) -> bool:
        """Upstream FT vote plus Ascend's epoch-tagged recoverable cycle error.

        v0.36.0's worker loop logs and continues after a recoverable transfer
        error without setting ``async_worker_error``, so without this flag the
        foreground vote would wait forever for a result that is never coming.
        """
        error = _current_async_worker_error(self)
        flags = torch.tensor(
            (
                int(error is not None),
                int(model_state.pending_result is None),
            ),
            dtype=torch.int32,
            device="cpu",
        )
        # cpu_all_reduce_ only sums, so count failed and pending ranks.
        get_ep_group().cpu_all_reduce_(flags)
        num_failed, num_pending = flags.tolist()
        if num_failed:
            raise RuntimeError("Async EPLB worker failed on at least one rank; see the worker logs.") from error
        return num_pending == 0

    @staticmethod
    def _poll_pipelined_readiness(model_state: Any, group: Any) -> bool:
        previous_work = getattr(model_state, "_eplb_ready_work", None)
        if previous_work is not None:
            wait_started_at = time.perf_counter()
            previous_work.wait()
            ready = int(model_state._eplb_ready_flag.item()) == group.size()
            model_state._eplb_foreground_wait_ms = (
                getattr(model_state, "_eplb_foreground_wait_ms", 0.0) + (time.perf_counter() - wait_started_at) * 1000
            )
            del model_state._eplb_ready_work
            del model_state._eplb_ready_flag
            if ready:
                return True

        flag = torch.tensor(
            (int(model_state.pending_result is not None),),
            dtype=torch.int32,
            device="cpu",
        )
        work = torch.distributed.all_reduce(flag, group=group, async_op=True)
        model_state._eplb_ready_flag = flag
        model_state._eplb_ready_work = work
        return False

    def update_mapping(self, model_config, expanded_physical_to_logical: torch.Tensor) -> None:
        super().update_mapping(model_config, expanded_physical_to_logical)
        # Verified main updates a live state during elastic EP. Refresh the
        # Ascend replica table in place so captured graphs use the new mapping.
        key = hash_config_cached(model_config)
        refresh_model_routing_tables(self.model_states[key])
        self._invalidate_committed_mean_ratios()

    @classmethod
    def from_mapping(
        cls,
        model,
        model_config,
        device: torch.device,
        parallel_config,
        expanded_physical_to_logical: torch.Tensor,
        num_valid_physical_experts: int | None = None,
        policy: AbstractEplbPolicy | None = None,
    ) -> "AscendEplbState":
        from_mapping_kwargs: dict[str, Any] = {
            "model": model,
            "model_config": model_config,
            "device": device,
            "parallel_config": parallel_config,
            "expanded_physical_to_logical": expanded_physical_to_logical,
        }
        if _upstream_from_mapping_accepts_valid_expert_count():
            if num_valid_physical_experts is None:
                raise TypeError("num_valid_physical_experts is required by the selected vLLM release mapping contract")
            from_mapping_kwargs["num_valid_physical_experts"] = num_valid_physical_experts
        state = super().from_mapping(**from_mapping_kwargs)
        state._configured_policy = policy
        if policy is not None:
            state.policy = policy
        if state.uses_custom_load_stats:
            for model_state in state.model_states.values():
                state._initialize_load_stats_state(model_state)
        for model_state in state.model_states.values():
            refresh_model_routing_tables(model_state)
            # Elastic EP can replace the initial mapping after add_model.
            model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
        return state
