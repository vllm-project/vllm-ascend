# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Pack local EPLB statistics by planning rank and reduce each layer to its owner."""

from contextlib import nullcontext, suppress
from copy import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.distributed import ProcessGroup, ReduceOp, all_reduce, reduce_scatter_tensor
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_ascend.distributed.eplb.policy import AscendEplbStats, PreparedLoadStats, RoundRobinLayers


@dataclass(frozen=True)
class _OwnerShard:
    block: slice
    capacity: int
    indices: np.ndarray


@dataclass(frozen=True)
class OwnerLayout:
    """One packed chunk per rank, with model blocks in input order."""

    rank: int
    size: int
    shapes: tuple[torch.Size, ...]
    shards: tuple[_OwnerShard, ...]
    chunk_size: int
    assignment: type[RoundRobinLayers]

    @classmethod
    def build(
        cls, rank: int, size: int, shapes: tuple[torch.Size, ...], assignment: type[RoundRobinLayers]
    ) -> "OwnerLayout":
        shards = []
        offset = 0
        total_raw = 0
        for bins, layers, experts in shapes:
            capacity = assignment.capacity(layers, size)
            end = offset + capacity * bins * experts
            indices = assignment.indices(rank, size, layers)
            shards.append(_OwnerShard(slice(offset, end), capacity, indices))
            offset = end
            total_raw += bins * layers * experts

        # Prefer aligned chunks but keep the existing 2x padding limit.
        chunk = ((offset + 7) // 8) * 8
        if size * chunk >= 2 * total_raw:
            chunk = offset
        if size * chunk >= 2 * total_raw:
            chunk = 0  # Use AllReduce and slice locally.
        return cls(rank, size, shapes, tuple(shards), chunk, assignment)


@dataclass
class OwnerWorkspace:
    """Foreground buffers shared by all models in one asynchronous publication."""

    group: ProcessGroup
    layout: OwnerLayout
    send: torch.Tensor
    recv: torch.Tensor

    @classmethod
    def acquire(
        cls,
        values: torch.Tensor,
        layout: OwnerLayout,
        group: ProcessGroup,
        previous: "OwnerWorkspace | None",
    ) -> "OwnerWorkspace":
        """Reuse storage only when the caller has retired all views of the previous result."""
        send_size = layout.size * layout.chunk_size
        if (
            previous is None
            or previous.group is not group
            or previous.send.device != values.device
            or previous.send.dtype != values.dtype
            or previous.send.numel() < send_size
            or previous.recv.numel() < layout.chunk_size
        ):
            # The next cycle can write these buffers outside inference mode.
            with torch.inference_mode(False):
                return cls(group, layout, values.new_zeros((send_size,)), values.new_empty((layout.chunk_size,)))
        if previous.layout is not layout:
            # A changed bin count can turn previously valid rows into padding.
            previous.send[:send_size].zero_()
            previous.layout = layout
        return previous

    def reduce_scatter(
        self,
        items: list[tuple[str, PreparedLoadStats]],
        generations: dict[str, int] | None,
    ) -> dict[str, PreparedLoadStats]:
        """Pack each model in [rank, bins, layers, experts] order for a single collective."""
        layout = self.layout
        ep_size = layout.size
        send_buf = self.send[: ep_size * layout.chunk_size].view(ep_size, layout.chunk_size)
        recv_buf = self.recv[: layout.chunk_size]
        for (_, stats), shard in zip(items, layout.shards):
            bins, layers, experts = stats.values.shape
            dst = send_buf[:, shard.block].view(ep_size, bins, shard.capacity, experts)
            layout.assignment.pack(dst, stats.values)

        reduce_scatter_tensor(recv_buf, send_buf.view(-1), op=ReduceOp.SUM, group=self.group)

        reduced_owned: dict[str, PreparedLoadStats] = {}
        for (model_key, stats), shard in zip(items, layout.shards):
            bins, layers, experts = stats.values.shape
            # Full owners already have the contiguous [bins, layers, experts] D2H layout.
            block = recv_buf[shard.block].view(bins, shard.capacity, experts)
            reduced_owned[model_key] = PreparedLoadStats.shard(
                values=block[:, : shard.indices.size].contiguous(),
                layer_indices=shard.indices,
                num_layers=layers,
                sample_counts=stats.sample_counts,
                generation=None if generations is None else generations.get(model_key),
            )
        return reduced_owned


def gather_physical_samples(window: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Read chronological samples, filling missing local steps with zeros."""
    count = slots.numel()
    valid = slots >= 0
    if count and valid.all():
        start = int(slots[0])
        end = start + count
        if torch.equal(slots, torch.arange(start, end, dtype=slots.dtype) % window.shape[0]):
            if end <= window.shape[0]:
                return window[start:end].contiguous()
            return torch.cat((window[start:], window[: end - window.shape[0]]))
        return window.index_select(0, slots.to(window.device, non_blocking=True))

    samples = window.new_zeros((count, *window.shape[1:]))
    if valid.any():
        # Each asynchronous copy owns its source. A second model must not
        # overwrite a shared host index buffer while the first copy is in flight.
        indices = slots[valid].to(window.device, non_blocking=True)
        samples[valid.to(window.device, non_blocking=True)] = window.index_select(0, indices)
    return samples


def _get_group_rank_and_size(group: Any) -> tuple[int, int] | None:
    if group is None:
        return None
    rank_fn = getattr(group, "rank", None)
    size_fn = getattr(group, "size", None)
    if not callable(rank_fn) or not callable(size_fn):
        return None
    rank = rank_fn()
    size = size_fn()
    if not isinstance(rank, int) or isinstance(rank, bool) or not isinstance(size, int) or isinstance(size, bool):
        return None
    return int(rank), int(size)


@dataclass
class LoadStatsCollector:
    """Collect the selected samples and lend receive-buffer views to one publication."""

    layout: OwnerLayout | None = None
    workspace: OwnerWorkspace | None = None
    consumers: set[str] = field(default_factory=set)

    def reset(self) -> None:
        # Discard the allocation. A delayed ACK from the previous epoch
        # references its own set and cannot release a new publication.
        self.workspace = None
        self.layout = None
        self.consumers = set()

    def publish(self, models: dict[str, Any]) -> None:
        self.consumers = set(models)
        for key, model in models.items():
            model._load_consumers = self.consumers
            model._load_key = key

    @staticmethod
    def _map_physical_stats_to_logical(
        model_state: Any,
        physical_stats: PreparedLoadStats,
        *,
        physical_to_logical_map: torch.Tensor | None = None,
        local_slot_start: int = 0,
        local_slot_count: int | None = None,
    ) -> PreparedLoadStats:
        values = physical_stats.values
        num_logical_experts = model_state.model.num_logical_experts
        p2l = model_state.physical_to_logical_map if physical_to_logical_map is None else physical_to_logical_map
        # Only the live placement has a generation maintained by the commit path.
        generation = getattr(model_state, "_load_mapping_generation", None)
        cacheable = physical_to_logical_map is None and generation is not None
        key = (generation, local_slot_start, local_slot_count, num_logical_experts, values.device)
        cached = getattr(model_state, "_cached_logical_indices", None) if cacheable else None
        if cached is not None and cached[0] is p2l and cached[1] == key:
            logical_indices = cached[2]
        else:
            slots = p2l if local_slot_count is None else p2l[:, local_slot_start : local_slot_start + local_slot_count]
            invalid_expert = torch.full_like(slots, num_logical_experts)
            logical_indices = torch.where(slots >= 0, slots, invalid_expert).to(device=values.device, dtype=torch.long)
            if cacheable:
                model_state._cached_logical_indices = (p2l, key, logical_indices)
        logical_values = values.new_zeros((*values.shape[:-1], num_logical_experts + 1))
        if values.ndim > logical_indices.ndim:
            logical_indices = logical_indices.unsqueeze(0).expand(values.shape[0], -1, -1)
        logical_values.scatter_add_(
            -1,
            logical_indices,
            values,
        )
        return PreparedLoadStats(logical_values[..., :-1], physical_stats.sample_counts)

    def reduce(
        self,
        local_stats: dict[str, PreparedLoadStats],
        group: Any,
        *,
        assignment: type[RoundRobinLayers] | None,
        generations: dict[str, int] | None = None,
    ) -> dict[str, PreparedLoadStats]:
        """Reduce per-rank prepared load stats via ReduceScatter or 1D AllReduce."""
        if not local_stats:
            return {}
        device_group = getattr(group, "device_group", None)
        dev_info = _get_group_rank_and_size(device_group)
        if dev_info is not None and dev_info[1] <= 1:
            return {
                model_key: PreparedLoadStats(stats.values.contiguous(), stats.sample_counts)
                for model_key, stats in local_stats.items()
            }

        # Model registration order may differ between ranks even for identical shapes.
        items = sorted(local_stats.items())
        first_values = items[0][1].values
        can_reduce_scatter = assignment is not None and all(
            stats.values.ndim == 3
            and stats.values.dtype == first_values.dtype
            and stats.values.device == first_values.device
            for _, stats in items
        )

        layout = None
        if can_reduce_scatter and assignment is not None and dev_info is not None and dev_info[1] > 1:
            ep_rank, ep_size = dev_info
            shapes = tuple(stats.values.shape for _, stats in items)
            layout = self.layout
            if (
                layout is None
                or layout.assignment is not assignment
                or (layout.rank, layout.size, layout.shapes) != (ep_rank, ep_size, shapes)
            ):
                layout = OwnerLayout.build(ep_rank, ep_size, shapes, assignment)
                self.layout = layout
            if layout.chunk_size:
                previous = None if self.consumers else self.workspace
                workspace = OwnerWorkspace.acquire(first_values, layout, device_group, previous)
                if not self.consumers:
                    self.workspace = workspace
                return workspace.reduce_scatter(items, generations)

        # AllReduce writes in place. Copy a single model directly into contiguous
        # storage even when the logical counts exclude a sentinel column.
        if len(items) == 1:
            reduced = first_values.clone(memory_format=torch.contiguous_format).view(-1)
        else:
            reduced = torch.cat([stats.values.reshape(-1) for _, stats in items])
        all_reduce(reduced, group=device_group)
        blocks = reduced.split([stats.values.numel() for _, stats in items])
        result: dict[str, PreparedLoadStats] = {}
        for i, ((key, stats), block) in enumerate(zip(items, blocks)):
            values = block.view_as(stats.values)
            if assignment is None or dev_info is None or values.ndim != 3:
                result[key] = PreparedLoadStats(values, stats.sample_counts)
                continue
            rank, size = dev_info
            layers = values.shape[1]
            indices = layout.shards[i].indices if layout else assignment.indices(rank, size, layers)
            result[key] = PreparedLoadStats.shard(
                values=assignment.select(values, rank, size).contiguous(),
                layer_indices=indices,
                num_layers=layers,
                sample_counts=stats.sample_counts,
                generation=None if generations is None else generations.get(key),
            )
        return result

    def collect(self, models, slots, policy, group, assignment, resolve_slice) -> dict[str, PreparedLoadStats]:
        local_stats: dict[str, PreparedLoadStats] = {}
        generations: dict[str, int] = {}
        for model_key, model_state in models.items():
            window = model_state.expert_load_window
            slot_start, slot_count, is_local_slice = resolve_slice(model_state, window.shape[-1])
            physical_samples = gather_physical_samples(window[:, :, slot_start : slot_start + slot_count], slots)
            physical_stats = policy.prepare_local_load_stats(physical_samples)
            local_stats[model_key] = self._map_physical_stats_to_logical(
                model_state,
                physical_stats,
                local_slot_start=slot_start,
                local_slot_count=slot_count if is_local_slice else None,
            )
            generations[model_key] = int(getattr(model_state, "_load_mapping_generation", 0))

        return self.reduce(
            local_stats,
            group,
            assignment=assignment,
            generations=generations,
        )


@dataclass
class _HostBuffer:
    storage: torch.Tensor | None = None

    def copy(self, src: torch.Tensor, capacity: int = 0) -> torch.Tensor:
        shape = tuple(src.shape)
        buf = self.storage
        if buf is None or buf.dtype != src.dtype or buf.shape[1:] != shape[1:] or buf.shape[0] < shape[0]:
            with torch.inference_mode(False):
                buf = _allocate_cpu_buffer((max(shape[0], capacity), *shape[1:]), src.dtype)
            self.storage = buf
        return buf[: shape[0]].copy_(src, non_blocking=True)


def _allocate_cpu_buffer(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate mutable storage even when the first copy runs under inference mode."""
    if PIN_MEMORY:
        with suppress(RuntimeError):
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    return torch.empty(shape, dtype=dtype, device="cpu")


@dataclass
class ModelStaging:
    """Stage both inputs on the worker stream with a single completion event."""

    mapping: _HostBuffer = field(default_factory=_HostBuffer)
    counts: _HostBuffer = field(default_factory=_HostBuffer)
    completion: tuple[torch.device, torch.Event] | None = None

    def stage(self, mapping: torch.Tensor, stats: AscendEplbStats | None, stream, max_bins: int = 0):
        with stream if stream is not None else nullcontext():
            cpu_map = self.mapping.copy(mapping)
            cpu_stats = None
            device = mapping.device
            if stats is not None:
                values = stats.global_expert_load_window
                cpu_stats = copy(stats)
                cpu_stats.global_expert_load_window = self.counts.copy(values, max_bins)
                if mapping.is_cpu:
                    device = values.device
            if device.type != "cpu":
                if self.completion is None or self.completion[0] != device:
                    self.completion = (device, torch.Event())
                done = self.completion[1]
                done.record(stream)
                with gpu_sync_allowed():
                    done.synchronize()
            return cpu_map, cpu_stats
