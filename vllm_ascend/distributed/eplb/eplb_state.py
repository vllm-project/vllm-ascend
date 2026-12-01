# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Ascend-owned extensions for the upstream EPLB state."""

import inspect
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import fields
from datetime import timedelta
from typing import Any

import numpy as np
import torch
from torch.distributed import ReduceOp, all_gather_object, all_reduce
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_ep_group, get_eplb_group
from vllm.distributed import parallel_state as _parallel_state
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.distributed.eplb.policy import AbstractEplbPolicy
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

from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator, _HixlSession
from vllm_ascend.distributed.eplb.placement import PlacementExporter
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.factory import AscendDefaultEplbPolicy
from vllm_ascend.distributed.eplb.tensor_ops import (
    build_expert_replica_routing_table,
    count_allgather_tokens,
    make_allgather_mask,
)

ASYNC_EPLB_CYCLE_COMMITTED_LOG = "Ascend async EPLB cycle committed"
_EPLB_CLOSE_TIMEOUT_SECONDS = 300
_EPLB_EVENT_POLL_SECONDS = 0.1
EXPERT_MAPPING_EP_SIZE: ContextVar[int] = ContextVar("vllm_ascend_expert_mapping_ep_size", default=1)
# ForwardContext.additional_kwargs key holding one gathered AllGather source
# mask per micro-batch. Read directly rather than through _EXTRA_CTX: the
# proxy cannot create the list atomically, which DBO needs.
_ALLGATHER_SOURCE_MASK_SLOTS = "eplb_allgather_source_mask_slots"


@contextmanager
def _configured_upstream_policy(name: str, policy: AbstractEplbPolicy | None) -> Iterator[None]:
    """Expose an Ascend policy only while upstream initializes its state."""
    policies: dict[str, Any] = _eplb_state.EPLB_POLICIES
    if policy is None or name in policies:
        yield
        return
    policies[name] = (lambda: policy) if hasattr(_eplb_state.EplbState, "create_policy") else policy
    try:
        yield
    finally:
        policies.pop(name)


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
        self.allgather_source_record_tensor: torch.Tensor | None = None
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
        local_load = None
        if (
            all_gather_mask is None
            and self.allgather_record_tensor is not None
            and self.should_record_tensor is not None
        ):
            # Operator counts bypass the per-source phase filter. Poison the
            # gathered slot decision so this mixed AllGather/MC2 step cannot
            # commit the MC2 counts behind a gathered decision at rearrange
            # time; the host flags decide instead. Gating by the recording
            # flag keeps suppressed or bypass forwards from poisoning the
            # decision of the real step that shares this slot.
            decision = self.allgather_record_tensor
            poison = torch.where(self.should_record_tensor, torch.full_like(decision, -2), decision)
            decision.copy_(poison)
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
                source_record = self.allgather_source_record_tensor
                if source_record is None:
                    source_record = self.should_record_tensor
                token_mask = make_allgather_mask(
                    num_source_tokens,
                    num_unpadded_tokens,
                    # Each source keeps its own phase match in the gathered mask.
                    source_record,
                    is_padding=is_padding,
                    tp_size=get_tensor_model_parallel_world_size() if is_sequence_parallel else 1,
                    tp_rank=get_tensor_model_parallel_rank() if is_sequence_parallel else 0,
                )
                token_mask = all_gather_mask(token_mask)
                slots[ubatch] = token_mask
            local_load = count_allgather_tokens(topk_ids, token_mask, self.local_expert_start, self.local_expert_count)
            assert self.allgather_record_tensor is not None
            # Raise the gathered decision only while the step is still purely
            # AllGather (>= -1): an MC2 layer of the same step has already
            # dropped it to -2, and its unfiltered counts must not ride a
            # gathered 1. A forward with a matching source always updates the
            # decision; a step evaluated without one writes 0 only when the
            # controller actually selected it for recording (should_record),
            # so suppressed warmup/capture forwards never move the decision
            # away from its -1 unset value. Device side only; the value is
            # read once per rearrangement.
            decision = self.allgather_record_tensor
            has_source = token_mask.any()
            update = torch.maximum(decision, has_source.to(torch.int32))
            decision.copy_(
                torch.where(
                    (has_source | self.should_record_tensor) & (decision >= -1),
                    update,
                    decision,
                )
            )
        if expert_tokens is None:
            raise RuntimeError("MRV2 EPLB requires operator-provided expert counts")
        expert_load_view = self.expert_load_view
        record_enabled = self.should_record_tensor
        if local_load is not None:
            expert_tokens = local_load
            # Source-filtered counts are recorded whenever this forward has a
            # matching source, even if an MC2 layer of the same step has
            # poisoned the gathered decision to -2: the slot is decided from
            # the host flags at rearrangement time. has_source already covers
            # suppressed forwards, whose source mask is all False.
            record_enabled = has_source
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
        session = getattr(state, "_hixl_session", None)
        if session is not None:
            # Device/stream setup can fail before the migration loop is entered.
            session._error = session._error or error
            session._usable = False
            state.raise_if_close_failed()
        raise error


class AscendEplbState(_eplb_state.EplbState):
    """Keep Ascend routing and load-recording state around upstream EPLB."""

    cuda_device_index: int | None
    device_index: int | None
    async_worker: threading.Thread | None

    def __init__(
        self,
        parallel_config,
        device: torch.device,
        policy: AbstractEplbPolicy | None = None,
    ) -> None:
        if policy is None and parallel_config.eplb_config.policy == "default":
            policy = AscendDefaultEplbPolicy()
        self._configured_policy = policy
        super().__init__(parallel_config, device)
        if policy is not None:
            self.policy = policy
        self.static_mode = False
        self._is_load_sampling_step = False
        self.allgather_record_tensor: torch.Tensor | None = None
        self.allgather_source_record_tensor: torch.Tensor | None = None
        self._slot_gathered: torch.Tensor | None = None
        self._load_collection_phase_matched = True
        self._stop_async = threading.Event()
        self._suspended = False
        self._close_error: Exception | None = None
        self._hixl_session: _HixlSession | None = None
        self._exporter: PlacementExporter | None = None
        self._placement_model_roles: dict[str, str] = {}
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
        self.expert_rearrangement_step_interval = sys.maxsize
        ubatches = max(1, int(getattr(self.parallel_config, "num_ubatches", 1) or 1))
        unpadded = [torch.zeros((), dtype=torch.int32, device=self.device) for _ in range(ubatches)]
        self._propagate_shared_tensors(model, unpadded)
        if self.should_record_tensor is not None:
            self.should_record_tensor.fill_(False)
        if self.allgather_source_record_tensor is not None:
            self.allgather_source_record_tensor.fill_(False)
        self.model_states[hash_config_cached(model_config)] = _eplb_state.EplbModelState(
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

    def create_policy(self) -> AbstractEplbPolicy:
        if self._configured_policy is not None:
            return self._configured_policy
        return super().create_policy()

    @property
    def uses_custom_load_stats(self) -> bool:
        """Whether the selected policy transforms temporal load samples."""
        return callable(getattr(getattr(self, "policy", None), "prepare_local_load_stats", None))

    def add_model(self, model, model_config, model_name: str | None = None) -> None:
        """Build the EP-aware layout and initialize custom load statistics."""
        if self._hixl_session is not None:
            raise RuntimeError("Cannot add EPLB models after HIXL initialization")
        token = EXPERT_MAPPING_EP_SIZE.set(get_ep_group().world_size)
        try:
            with _configured_upstream_policy(
                self.parallel_config.eplb_config.policy,
                self._configured_policy,
            ):
                super().add_model(model, model_config, model_name=model_name)
        finally:
            EXPERT_MAPPING_EP_SIZE.reset(token)
        # Snapshot the placement for every profile, not just AllGather. The load
        # history is keyed by physical slot, so a committed rearrangement that
        # moves a different logical expert into a slot invalidates it, and
        # refresh_model_routing_tables needs the previous placement to notice.
        # Seeding here rather than on first use also covers the first commit,
        # which already carries the new mapping by the time the tables refresh.
        key = hash_config_cached(model_config)
        model_state = self.model_states[key]
        model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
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
        same_node = False
        with suppress(Exception):
            same_node_flags = in_the_same_node_as(pp_cpu_group, 0)
            same_node = pp_rank != 0 and bool(same_node_flags[pp_rank])
        exporter.configure_pp_stages(gathered, same_node)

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
        # Reuse the foreground EP communicator; the ``eplb`` HCCL group is
        # lazily allocated and would cost hundreds of MB on NPU.
        max_load, sum_load = local_load.clone(), local_load.clone()
        all_reduce(max_load, op=ReduceOp.MAX, group=ep_group.device_group)
        all_reduce(sum_load, op=ReduceOp.SUM, group=ep_group.device_group)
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
            self._slot_gathered = torch.full(
                (self.expert_load_window_size,),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
        if self.allgather_source_record_tensor is None:
            self.allgather_source_record_tensor = torch.ones((), dtype=torch.bool, device=self.device)
        for layer in model.moe_layers:
            if isinstance(layer.eplb_state, AscendEplbLayerState):
                layer.eplb_state.allgather_record_tensor = self.allgather_record_tensor
                layer.eplb_state.allgather_source_record_tensor = self.allgather_source_record_tensor

    def wait_for_rearrangement(self, stream) -> bool:
        """Allow an idle worker to stop without recording a fake device event."""
        while not self.rearrange_event._recorded.wait(_EPLB_EVENT_POLL_SECONDS):
            if self._stop_async.is_set():
                return False
        self.rearrange_event.wait(stream=stream)
        return True

    def close(self) -> None:
        """Close EPLB while its CPU groups and NPU mappings are still alive."""
        self.raise_if_close_failed()
        try:
            self._suspended = True
            worker = self.async_worker
            if worker is not None:
                _raise_if_async_worker_stopped(self)
                # Acknowledge real completed results before stopping the idle loop.
                # This also handles the worker waiting for consumed_event.
                self.drain_async()
                self._stop_async.set()
                worker.join(timeout=_EPLB_CLOSE_TIMEOUT_SECONDS)
                if worker.is_alive():
                    raise TimeoutError("EPLB background worker could not be stopped; worker must terminate")
                self.async_worker = None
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
        if self.uses_custom_load_stats:
            model_state._last_committed_mean_ratios = np.full(
                model_state.model.num_moe_layers,
                np.nan,
            )
        model_state._load_mapping_generation = 0
        model_state._observed_load_mapping_generation = 0
        if hasattr(self, "_slot_active"):
            return
        self._slot_active = torch.zeros(
            self.expert_load_window_size,
            dtype=torch.int32,
            device="cpu",
        )
        self._slot_out_of_phase = torch.zeros(
            self.expert_load_window_size,
            dtype=torch.int32,
            device="cpu",
        )
        # Slots booked since the last rearrange(); decides whether the window
        # still holds a sample this interval has not already rearranged on.
        self._slot_booked = torch.zeros(
            self.expert_load_window_size,
            dtype=torch.bool,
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

    def get_rank_node_ids(self) -> np.ndarray:
        """Return cached node ordinals in stage-local EPLB rank order."""
        rank_node_ids = getattr(self, "_rank_node_ids", None)
        if rank_node_ids is not None:
            return rank_node_ids

        cpu_group = get_eplb_group().cpu_group
        num_ranks = cpu_group.size()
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
        return rank_node_ids

    def _discard_samples_from_old_mapping(self) -> None:
        mapping_changed = any(
            state._load_mapping_generation != state._observed_load_mapping_generation
            for state in self.model_states.values()
        )
        if not mapping_changed:
            return
        self._slot_active.zero_()
        self._slot_out_of_phase.zero_()
        self._slot_booked.zero_()
        self._physical_load_sample_slots.fill_(-1)
        slot_gathered = getattr(self, "_slot_gathered", None)
        if slot_gathered is not None:
            slot_gathered.fill_(-1)
        self._num_recorded_load_steps = 0
        self._load_stats_window_start_index = 0
        self._load_stats_window_write_index = 0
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

    def _record_load_slot(self, is_dummy: bool) -> None:
        """Book the window slot that the upstream step writes next."""
        self._discard_samples_from_old_mapping()
        index = self._load_stats_window_write_index
        active = not is_dummy
        self._slot_active[index] = int(active)
        self._slot_out_of_phase[index] = int(active and not self._load_collection_phase_matched)
        self._slot_booked[index] = True
        self._physical_load_sample_slots[index] = self.expert_load_window_step
        slot_gathered = getattr(self, "_slot_gathered", None)
        if slot_gathered is not None:
            # Device to device only: the value is read once per rearrangement.
            slot_gathered[index].copy_(self.allgather_record_tensor)
        if self._num_recorded_load_steps < self.expert_load_window_size:
            self._num_recorded_load_steps += 1
        else:
            self._load_stats_window_start_index = (
                self._load_stats_window_start_index + 1
            ) % self.expert_load_window_size
        self._load_stats_window_write_index = (index + 1) % self.expert_load_window_size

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
        is_sampling = self._is_load_sampling_step and not is_profile
        self._is_load_sampling_step = False
        if is_sampling:
            # Expert counts come from the rank that executes the tokens, so an
            # idle DP rank holds load sent by the other ranks. Every rank writes
            # its window slot, which keeps the window position equal across
            # ranks. Which slots hold complete load is decided when rearranging.
            self._record_load_slot(is_dummy)
        super().step(
            is_dummy=False if is_sampling else is_dummy,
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

    def _all_reduce_sum(self, value: torch.Tensor) -> None:
        """Sum ``value`` over the EP group in place."""
        ep_group = get_ep_group()
        cpu_group = getattr(ep_group, "cpu_group", None)
        if cpu_group is not None:
            if cpu_group.size() > 1:
                all_reduce(value, group=cpu_group)
            return
        device_group = ep_group.device_group
        if device_group.size() <= 1:
            return
        reduced = value.to(self.device)
        all_reduce(reduced, group=device_group)
        with gpu_sync_allowed():
            value.copy_(reduced.cpu())

    def _reduce_load_slots(self) -> torch.Tensor:
        """Return per-slot ``[active ranks, active ranks outside the phase]``.

        Every rank calls this at the same rearrangement, so all of them read the
        same reduced flags and take the same branch without reading or reducing
        the device load window.
        """
        step_indices = self._ordered_load_step_indices()
        flags = torch.stack(
            (
                self._slot_active[step_indices],
                self._slot_out_of_phase[step_indices],
            )
        )
        self._all_reduce_sum(flags)
        return flags

    def _included_load_slots(self, flags: torch.Tensor) -> torch.Tensor:
        """Return the slots whose load is complete.

        A slot is complete when some rank scheduled tokens on it and no active
        rank was outside the collection phase. Owner counts cannot tell which DP
        rank sent a token, so a slot that mixes phases across ranks is dropped.
        On the AllGather path the gathered source eligibility of the slot
        decides instead: it is equal on every rank and filters by the phase of
        each source. A gathered value of -2 marks a step that mixed AllGather
        and MC2 layers; the MC2 counts bypass the source filter, so the host
        flags decide and the gathered value never overrides them. All-zero load
        windows are handled on the host by each policy.
        """
        active, out_of_phase = flags
        included = (active > 0) & (out_of_phase == 0)
        slot_gathered = getattr(self, "_slot_gathered", None)
        if slot_gathered is not None:
            # Read once per rearrangement; the gathered values are equal on
            # every rank, so this needs no reduction.
            with gpu_sync_allowed():
                gathered = slot_gathered[self._ordered_load_step_indices()].cpu()
            included = torch.where(gathered >= 0, gathered > 0, included)
        return included

    def _log_window_selection(self, flags: torch.Tensor, included: torch.Tensor) -> None:
        active = flags[0] > 0
        if get_ep_group().device_group.rank() != 0:
            return
        if included.any():
            logger.info(
                "EPLB load window: %d slots collected, %d slots with active ranks dropped",
                int(included.sum()),
                int((active & ~included).sum()),
            )
        else:
            logger.info(
                "EPLB skips rearrangement: the load window holds no complete sample (%d slots dropped)",
                int(active.sum()),
            )

    def _zero_excluded_slots(self, included: torch.Tensor) -> None:
        # Keep by physical row instead of filtering recorded slots: a committed
        # draft-only rearrangement resets the slot table without zeroing the
        # target window, and those stale rows must not survive into the full
        # window sum the default policy reads.
        keep = torch.zeros(self.expert_load_window_size, dtype=torch.bool)
        rows = self._physical_load_sample_slots[self._ordered_load_step_indices()][included]
        rows = rows[rows >= 0]
        keep[rows] = True
        excluded = torch.arange(self.expert_load_window_size)[~keep]
        if excluded.numel() == 0:
            return
        with gpu_sync_allowed():
            device_rows = excluded.to(self.device, non_blocking=True)
        for model_state in self.model_states.values():
            model_state.expert_load_window.index_fill_(0, device_rows, 0)

    def collect_global_load_stats(
        self,
        included_slots: torch.Tensor | None = None,
    ) -> dict[str, PreparedLoadStats] | None:
        """Prepare and reduce policy statistics on a shared time axis."""
        prepare_load_stats = getattr(self.policy, "prepare_local_load_stats", None)
        if prepare_load_stats is None:
            raise TypeError("The selected EPLB policy does not prepare load statistics")
        self._discard_samples_from_old_mapping()
        if self._num_recorded_load_steps == 0:
            return None
        if included_slots is None:
            included_slots = self._included_load_slots(self._reduce_load_slots())
        if not included_slots.any():
            return None

        accepts_slot_indices = "slot_indices" in inspect.signature(prepare_load_stats).parameters
        step_indices = self._ordered_load_step_indices()
        included_steps = step_indices[included_slots]
        physical_slots = self._physical_load_sample_slots[included_steps]
        all_slots_written = bool((physical_slots >= 0).all())
        # Reuse the foreground EP HCCL communicator (same group ranks as EPLB)
        # instead of lazily initializing a separate ``eplb`` HCCL communicator
        # at rearrangement time.
        ep_group = get_ep_group()

        local_stats: dict[str, PreparedLoadStats] = {}
        for model_key, model_state in self.model_states.items():
            window = model_state.expert_load_window
            if all_slots_written:
                device_slots = physical_slots.to(window.device, non_blocking=True)
                if accepts_slot_indices:
                    physical_stats = prepare_load_stats(window, slot_indices=device_slots)
                else:
                    physical_stats = prepare_load_stats(window.index_select(0, device_slots))
            else:
                physical_samples = window.new_zeros(
                    (
                        included_steps.numel(),
                        *window.shape[1:],
                    )
                )
                local_mask = physical_slots >= 0
                if local_mask.any():
                    device_mask = local_mask.to(window.device, non_blocking=True)
                    device_slots = physical_slots[local_mask].to(window.device, non_blocking=True)
                    physical_samples[device_mask] = window.index_select(0, device_slots)
                physical_stats = prepare_load_stats(physical_samples)
            local_stats[model_key] = self._map_physical_stats_to_logical(model_state, physical_stats)

        flat_values = [stats.values.reshape(-1, stats.values.shape[-1]) for stats in local_stats.values()]
        row_counts = [values.shape[0] for values in flat_values]
        reduced = torch.cat(flat_values)
        all_reduce(reduced, group=ep_group.device_group)
        split_values = reduced.split(row_counts)
        return {
            model_key: PreparedLoadStats(
                split_values[index].reshape(stats.values.shape),
                stats.sample_counts,
            )
            for index, (model_key, stats) in enumerate(local_stats.items())
        }

    def publish_async_load_stats(self, global_load_stats: dict[str, PreparedLoadStats]) -> None:
        """Publish one complete statistics snapshot to the async worker."""
        if global_load_stats.keys() != self.model_states.keys():
            raise ValueError("Load statistics must contain exactly one entry per EPLB model")
        num_gpus = get_eplb_group().device_group.size()
        num_nodes = len(np.unique(self.get_rank_node_ids()))
        for model_key, model_state in self.model_states.items():
            load_stats = global_load_stats[model_key]
            model_state._policy_load_stats = load_stats
            model = model_state.model
            model_state.eplb_stats = _eplb_state.EplbStats(
                global_expert_load_window=load_stats.values,
                num_replicas=model.num_physical_experts,
                num_groups=model.num_expert_groups,
                num_nodes=num_nodes,
                num_gpus=num_gpus,
            )
        for model_state in self.model_states.values():
            model_state.rebalanced = True
        self.rearrange_event.record()

    def rearrange(
        self,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
    ) -> torch.Tensor | None:
        if self._suspended or getattr(self, "static_mode", False):
            return None
        included = None
        if not is_profile and rank_mapping is None and not self.parallel_config.enable_elastic_ep:
            # Load recorded under a placement that has since been committed says
            # nothing about the current one.
            self._discard_samples_from_old_mapping()
            # One reduction per rearrangement decides the window on every rank
            # alike, so a mixed-phase or empty window never reaches a policy.
            flags = self._reduce_load_slots()
            included = self._included_load_slots(flags)
            booked = self._slot_booked[self._ordered_load_step_indices()]
            self._slot_booked.zero_()
            if not included.any():
                self._log_window_selection(flags, included)
                return None
            # Slots written by earlier intervals stay included while the window
            # is larger than the step interval; rearranging on those stale slots
            # would repeat the same placement with no fresh load.
            if not bool((booked & included).any()):
                if get_ep_group().device_group.rank() == 0:
                    logger.info("EPLB skips rearrangement: no new slots were booked since the last one")
                return None
            self._log_window_selection(flags, included)
        use_custom_async_stats = (
            self.is_async and not is_profile and rank_mapping is None and self.uses_custom_load_stats
        )
        if use_custom_async_stats:
            global_load_stats = self.collect_global_load_stats(included)
            if global_load_stats is not None:
                if getattr(self, "_exporter", None) is not None:
                    self._maybe_evaluate_and_export_placement(
                        included_steps=None if included is None else self._ordered_load_step_indices()[included]
                    )
                self.publish_async_load_stats(global_load_stats)
            result = None
        else:
            if getattr(self, "_exporter", None) is not None and not is_profile and rank_mapping is None:
                # Elastic EP bypasses the gate above and holds no slot flags,
                # so its export evaluates the full window; its commits clear
                # the windows through refresh_model_routing_tables anyway.
                self._maybe_evaluate_and_export_placement(
                    included_steps=None if included is None else self._ordered_load_step_indices()[included]
                )
            if included is not None:
                self._zero_excluded_slots(included)
            result = super().rearrange(
                is_profile=is_profile,
                rank_mapping=rank_mapping,
            )
        if not is_profile and not self.is_async:
            for model_state in self.model_states.values():
                refresh_model_routing_tables(model_state)
        return result

    def drain_async(self) -> None:
        """Acknowledge changed-layer and no-op results through one lifecycle."""
        if not self.is_async:
            return
        deadline = time.monotonic() + _EPLB_CLOSE_TIMEOUT_SECONDS
        for model_state in self.model_states.values():
            work = getattr(model_state, "_eplb_ready_work", None)
            if work is not None:
                work.wait(timeout=timedelta(seconds=_EPLB_CLOSE_TIMEOUT_SECONDS))
                del model_state._eplb_ready_work
                del model_state._eplb_ready_flag
            while model_state.rebalanced:
                _raise_if_async_worker_stopped(self)
                if time.monotonic() >= deadline:
                    raise TimeoutError("EPLB migration could not be drained; worker must terminate")
                result = model_state.pending_result
                if result is not None:
                    if getattr(
                        result,
                        "is_last_result",
                        result.layer_idx == model_state.model.num_moe_layers - 1,
                    ):
                        model_state.rebalanced = False
                    model_state.pending_result = None
                    result.consumed_event.record()
                else:
                    time.sleep(0.001)

    def _all_ranks_result_ready(self, model_state: Any) -> bool:
        """Pipeline readiness reduction behind one foreground iteration."""
        self.raise_if_close_failed()
        _raise_if_async_worker_stopped(self)
        model_state._eplb_migration_span_steps = getattr(model_state, "_eplb_migration_span_steps", 0) + 1
        group = get_ep_group().cpu_group
        if group.size() <= 1:
            ready = model_state.pending_result is not None
        else:
            ready = self._poll_pipelined_readiness(model_state, group)
        if not ready:
            model_state._eplb_migration_deferred_steps = getattr(model_state, "_eplb_migration_deferred_steps", 0) + 1
        return ready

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
        if policy is None and parallel_config.eplb_config.policy == "default":
            # Resolve like ``__init__`` does, or the upstream state would
            # configure its own default policy and get reset to None below.
            policy = AscendDefaultEplbPolicy()
        with _configured_upstream_policy(parallel_config.eplb_config.policy, policy):
            state = super().from_mapping(**from_mapping_kwargs)
        state._configured_policy = policy
        if policy is not None:
            state.policy = policy
        for model_state in state.model_states.values():
            state._initialize_load_stats_state(model_state)
        for model_state in state.model_states.values():
            refresh_model_routing_tables(model_state)
            # Elastic EP builds the state here instead of through add_model, so
            # seed the placement snapshot on the same terms.
            model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
        return state
