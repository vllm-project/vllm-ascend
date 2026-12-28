# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.cpu_binding import register_pinned_host_memory

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor
from .expert_weight_transfer import ACL_MEMCPY_DEVICE_TO_HOST, TorchExpertTransfer, copy_physical
from .lrc_policy import LRCExpertCachePolicy

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
    from vllm_ascend.distributed.expert_transfer.static_policy import StaticLayerBinding
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


class MXFPExpertAdapter:
    """Reuse native MXFP post-processing for bounded expert chunks."""

    tensor_names: tuple[str, ...] = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    output_names: tuple[str, ...] = tensor_names

    def __init__(self, layer, quant_scheme):
        self.quant_scheme = quant_scheme
        self.activation = layer.activation

    def load_experts(self, host_store, expert_ids, device) -> dict[str, torch.Tensor]:
        expert_indices = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            # One bounded chunk, never all layers' experts on the NPU.
            checkpoint_tensor = host_store.tensors[name].index_select(0, expert_indices).to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}

    def allocate_weights(self, host_store, num_experts, device) -> dict[str, torch.Tensor]:
        """Allocate once through the native scheme using a bounded raw prototype."""
        if not host_store.prepared:
            return self.load_experts(host_store, range(num_experts), device)
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            prototype = host_store.prototypes[name]
            checkpoint_tensor = torch.empty((num_experts, *prototype.shape[1:]), dtype=prototype.dtype, device=device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}


class HostExpertStore:
    """Owned checkpoint tensors and prepared physical bytes."""

    def __init__(self, layer, names: tuple[str, ...]):
        self.names = names
        self.num_experts = layer.local_num_experts
        self.tensors: dict[str, torch.Tensor] = {}
        self.prepared: dict[str, PreparedExpertTensor] = {}
        self.prototypes: dict[str, torch.Tensor] = {}

    def copy_from_layer(self, layer, *, pin_memory: bool = True) -> None:
        for name in self.names:
            tensor = getattr(layer, name).detach()
            # Own the CPU bytes independently of the checkpoint mmap.
            self.tensors[name] = tensor.pin_memory() if pin_memory else tensor.clone()

    def convert_to_native_layout(self, adapter, device) -> None:
        """Convert each expert once, retaining its complete physical storage on CPU.

        Only one conversion bundle is live on the NPU. Physical copies bypass
        ND interpretation of NZ padding and preserve packed scale strides.
        Native tensors must start at their storage base and have a consistent
        physical size across experts; zero-offset layout views are supported.
        Raw checkpoint tensors are retired after the complete layer succeeds.
        """
        import acl  # type: ignore[import-not-found]
        import torch_npu

        prepared: dict[str, PreparedExpertTensor] = {}
        for expert_id in range(self.num_experts):
            expert_weights = adapter.load_experts(self, (expert_id,), device)
            # Loading only: complete format conversion before reading its storage.
            torch.npu.current_stream(device).synchronize()
            for name, tensor in expert_weights.items():
                # Include native padding in weights and packed scale storage.
                # A shifted pointer cannot copy the complete physical allocation.
                if tensor.storage_offset() != 0:
                    raise ValueError(
                        f"expert offload requires zero-offset native tensors; {name} for expert {expert_id} "
                        f"has storage offset {tensor.storage_offset()}"
                    )
                expert_bytes = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                if not 0 < expert_bytes <= tensor.untyped_storage().nbytes():
                    raise ValueError(f"invalid native storage size for {name} of expert {expert_id}: {expert_bytes}")
                if expert_id > 0 and expert_bytes != prepared[name].expert_bytes:
                    raise ValueError(f"inconsistent native expert storage size for {name} of expert {expert_id}")
                if expert_id == 0:
                    prepared[name] = PreparedExpertTensor.allocate_pinned(self.num_experts, expert_bytes)
                # ACL reads the storage as bytes, never interpreting NZ as ND.
                chunk, row = prepared[name].source_chunk(expert_id)
                error = acl.rt.memcpy(
                    chunk[row].data_ptr(),
                    expert_bytes,
                    tensor.data_ptr(),
                    expert_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
                if error:
                    raise RuntimeError(f"expert preparation device-to-host copy failed: ACL error {error}")
            del tensor, expert_weights
        # A single raw expert is sufficient to allocate a full pool through the
        # exact quantization scheme, including native semantic dtype metadata.
        self.prototypes = {name: torch.empty_like(tensor[:1], device="meta") for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()

    def prepare_suffix(self, layer, staging, first, *, reuse=None):
        """Store native [first, E) in host chunks, preserving EP ids for the shared planner."""
        from .vmm import native_layout

        resident = {}
        rows = self.num_experts - first
        for name in self.names:
            prefix = resident[name] = getattr(layer, name).detach()
            tensor = getattr(staging, name).detach()
            layout = native_layout(tensor)
            if prefix.shape[0] != first or tensor.shape[0] != rows or native_layout(prefix) != layout:
                raise ValueError(f"incompatible static and rotating native layout for {name}")
            stride = layout[-1]
            if reuse is None:
                try:
                    host = PreparedExpertTensor.allocate_pinned(rows, stride, first)
                except (RuntimeError, MemoryError) as exc:
                    raise RuntimeError(
                        f"Torch pinned memory allocation failed for {name} ({rows * stride} bytes). "
                        'For W4A8 MXFP, set prefill_host_allocator="memfabric" and reserve 2 MiB HugeTLB pages.'
                    ) from exc
            else:
                data = reuse.pop(name).view(rows, stride)
                host = PreparedExpertTensor(data, stride, first_local_expert=first)
            offset = 0
            for chunk in (host.data, *host.extra_data):
                copy_physical(chunk, tensor, chunk.numel(), ACL_MEMCPY_DEVICE_TO_HOST, src_offset=offset)
                offset += chunk.numel()
            self.prepared[name] = host
        return resident


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    def __init__(
        self,
        layer,
        quant_scheme,
        expert_offload_config,
        *,
        cache_recent_window: int = 32,
        cache_ema_beta: float = 0.9,
        cache_recent_weight: float = 1.0,
        cache_ema_weight: float = 0.5,
        cache_router_weight: float = 0.3,
        cache_age_weight: float = 0.01,
        cache_stats_log_interval: int = 0,
    ) -> None:
        if not isinstance(cache_recent_window, int) or cache_recent_window < 1:
            raise ValueError("cache_recent_window must be a positive integer")
        if not math.isfinite(cache_ema_beta) or not 0.0 <= cache_ema_beta < 1.0:
            raise ValueError("cache_ema_beta must be finite and in [0, 1)")
        for name, value in (
            ("cache_recent_weight", cache_recent_weight),
            ("cache_ema_weight", cache_ema_weight),
            ("cache_router_weight", cache_router_weight),
            ("cache_age_weight", cache_age_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not isinstance(cache_stats_log_interval, int) or cache_stats_log_interval < 0:
            raise ValueError("cache_stats_log_interval must be a non-negative integer")

        validate_expert_offload_layer(expert_offload_config, layer.local_num_experts, layer.top_k)
        if layer.moe_config.is_sequence_parallel or layer.moe_config.has_bias:
            raise ValueError(
                "expert offload has no slot transfer/dispatch support for sequence-parallel or biased experts"
            )
        self.layer_name = layer.layer_name
        self.num_experts = layer.local_num_experts
        self.num_slots = expert_offload_config.num_device_experts
        self.top_k = layer.top_k
        self.device = torch.device(layer.moe_config.device)
        self.adapter = MXFPExpertAdapter(layer, quant_scheme)
        self.host_store = HostExpertStore(layer, self.adapter.tensor_names)
        self.slot_to_expert: tuple[int, ...]
        self.manager: ExpertOffloadManager | None = None
        self._uses_dspark_expert_pool = False
        self.resident: dict[str, torch.Tensor] = {}
        self.mapping: ExpertMapBuffer | None = None
        self.topk_ids_cpu: torch.Tensor
        self.lrc = LRCExpertCachePolicy(
            num_layers=1,
            num_experts=self.num_experts,
            cache_size=self.num_slots,
            topk=self.top_k,
            recent_window=cache_recent_window,
            ema_beta=cache_ema_beta,
            recent_weight=cache_recent_weight,
            ema_weight=cache_ema_weight,
            router_weight=cache_router_weight,
            age_weight=cache_age_weight,
        )
        self.topk_weights_cpu: torch.Tensor | None = None
        self.observation_tokens_cpu: torch.Tensor | None = None
        self.cache_stats_log_interval = cache_stats_log_interval
        self.cache_calls = self.cache_hits = self.cache_misses = self.cache_fallbacks = 0
        self.cache_loads = self.cache_h2d_bytes = 0

    @property
    def dspark_expert_pool(self) -> DSparkExpertPool | None:
        if self._uses_dspark_expert_pool and self.manager is not None:
            return self.manager.dspark_expert_pool
        return None

    def initialize_storage(self, layer) -> None:
        self.host_store.copy_from_layer(layer, pin_memory=self.device.type == "npu")
        self.resident = self.adapter.load_experts(self.host_store, range(self.num_slots), self.device)
        if self.device.type == "npu":
            torch.npu.current_stream(self.device).synchronize()
            self.host_store.convert_to_native_layout(self.adapter, self.device)
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)
        # Capturable descriptors bound route entries by the resident capacity.
        self.topk_ids_cpu = torch.empty(
            self.num_slots, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        self.observation_tokens_cpu = torch.empty(
            1, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        if self.lrc.router_weight:
            self.topk_weights_cpu = torch.empty(
                self.num_slots, dtype=torch.float32, device="cpu", pin_memory=self.device.type == "npu"
            )
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            getattr(layer, name).data = tensor
        self.slot_to_expert = tuple(range(self.num_slots))

    def prepare(self, layer, topk_ids, topk_weights=None):
        # Loading attaches the manager and creates the map before any forward.
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            padding = get_forward_context().is_padding
            if padding is not None:
                padding = padding[: topk_ids.shape[0], None]
                # Real rows form the prefix. Reuse the first row's IDs so padding
                # needs no extra expert loads and still maps to valid slots.
                topk_ids = torch.where(padding, topk_ids[:1], topk_ids)
                topk_weights = topk_weights.masked_fill(padding, 0)
            return (
                ExpertWeightView(layer, self.resident),
                self.prepare_graph(topk_ids, topk_weights),
                topk_weights,
                manager.get_comm(self, layer.moe_config, self.num_slots),
            )
        if not manager.has_prefill:
            # Only resident selection needs routes on the CPU; prefill loads all experts.
            ids_cpu = topk_ids.detach().to(device="cpu", dtype=torch.long)
            selected_expert_ids = set(ids_cpu.reshape(-1).tolist())
            observed = None
            num_tokens = manager.num_observed_tokens
            if num_tokens:
                scores_cpu = None
                if self.lrc.router_weight:
                    if topk_weights is None:
                        raise ValueError("LRC router hotness requires topk_weights")
                    scores_cpu = topk_weights.detach().to(device="cpu", dtype=torch.float32)
                observed = self.lrc.observe(
                    0,
                    ids_cpu[:num_tokens].tolist(),
                    None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
                )
            if len(selected_expert_ids) <= self.num_slots:
                # The blocking route D2H above also fences the previous use of this host map.
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                previous_residents = self.slot_to_expert
                self.load_resident(slot_to_expert, expert_loads)
                self.record_cache_stats(observed, previous_residents, len(expert_loads))
                return (
                    ExpertWeightView(layer, self.resident),
                    mapping.remap(topk_ids),
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_slots),
                )
        # Prefill and decode batches exceeding resident capacity use all experts.
        full_weights, host_loads = manager.full_pool.load_layer(self)
        if not manager.has_prefill:
            self.record_cache_stats(observed, self.slot_to_expert, host_loads, full_pool=True)
        return (
            ExpertWeightView(layer, full_weights),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(self, selected_expert_ids: set[int]) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        slot_to_expert = list(self.slot_to_expert)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        # Keep hits and evict the coldest unneeded resident experts.
        victims = self.lrc.choose_victims(
            0, dict(enumerate(slot_to_expert)), selected_expert_ids, len(missing_expert_ids)
        )
        expert_to_slot = {expert_id: slot for slot, expert_id in enumerate(slot_to_expert)}
        replaceable_slots = [expert_to_slot[expert_id] for expert_id in victims]
        if len(missing_expert_ids) > len(replaceable_slots):
            raise ValueError("selected experts exceed resident slot capacity")
        expert_loads = tuple(zip(missing_expert_ids, replaceable_slots))
        for expert_id, slot in expert_loads:
            slot_to_expert[slot] = expert_id
        return tuple(slot_to_expert), expert_loads

    def record_cache_stats(self, observed, previous_residents, loads: int, *, full_pool: bool = False) -> None:
        """Count unique actual experts; full-pool calls have separate accounting."""
        if observed is None or self.cache_stats_log_interval == 0:
            return
        self.cache_calls += 1
        if full_pool:
            self.cache_fallbacks += 1
        else:
            hits = len(observed.intersection(previous_residents))
            self.cache_hits += hits
            self.cache_misses += len(observed) - hits
        self.cache_loads += loads
        self.cache_h2d_bytes += loads * sum(item.expert_bytes for item in self.host_store.prepared.values())
        if self.cache_calls % self.cache_stats_log_interval == 0:
            logger.info(
                "[EXPERT-OFFLOAD-CACHE] layer=%s policy=lrc calls=%d policy_step=%d "
                "hits=%d misses=%d fallback_calls=%d loads=%d h2d_bytes=%d",
                self.layer_name,
                self.cache_calls,
                self.lrc.layer_step(0),
                self.cache_hits,
                self.cache_misses,
                self.cache_fallbacks,
                self.cache_loads,
                self.cache_h2d_bytes,
            )

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        """Update slots and their map after every weight/scale copy completes."""
        TorchExpertTransfer.copy_experts(self.adapter, self.host_store, self.resident, expert_loads, self.device)
        self.slot_to_expert = slot_to_expert
        cast(ExpertMapBuffer, self.mapping).update(slot_to_expert)

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            # Each graph supplies its own fixed length; unused tail entries are stale.
            ids_cpu = self.topk_ids_cpu[:num_topk_ids]
            selected_expert_ids = set(ids_cpu.tolist())
            observed = None
            assert self.observation_tokens_cpu is not None
            # This is a stream-ordered D2H snapshot, never a mutable next-batch scalar.
            num_tokens = int(self.observation_tokens_cpu[0])
            if num_tokens:
                scores_cpu = (
                    self.topk_weights_cpu[:num_topk_ids].reshape(-1, self.top_k)
                    if self.topk_weights_cpu is not None
                    else None
                )
                observed = self.lrc.observe(
                    0,
                    ids_cpu.reshape(-1, self.top_k)[:num_tokens].tolist(),
                    None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
                )
            slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
            previous_residents = self.slot_to_expert
            # Report threads have their own current device/stream state.
            torch.npu.set_device(self.device)
            with torch.npu.stream(manager.graph_load_stream):
                self.load_resident(slot_to_expert, expert_loads)
            self.record_cache_stats(observed, previous_residents, len(expert_loads))
        except Exception:
            # torch_npu reports and clears callback exceptions. Do not let the
            # graph continue with partially overwritten weights and an old map.
            logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
            os._exit(1)

    def prepare_graph(self, topk_ids, topk_weights=None):
        num_topk_ids = topk_ids.numel()
        # Convert on the device so D2H writes directly into pinned storage.
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        assert self.observation_tokens_cpu is not None
        assert self.manager is not None
        assert self.manager.observation_tokens is not None
        if self.topk_weights_cpu is not None:
            if topk_weights is None:
                raise ValueError("LRC router hotness requires topk_weights")
            self.topk_weights_cpu[:num_topk_ids].copy_(topk_weights.reshape(-1).to(torch.float32), non_blocking=True)
        # Replay copies the metadata written for this batch on the execution stream.
        self.observation_tokens_cpu.copy_(self.manager.observation_tokens, non_blocking=True)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, num_topk_ids)
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)


class FullExpertPool:
    """Reuse two full-layer buffers, prefetching on a separate stream."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | StaticLayerBinding | None] = []
        self.bindings: list[LayerOffloadBinding | StaticLayerBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False
        self.static_policy = None
        self.prefetch_enabled = True
        self.wrap_prefetch = True
        self._first_ready = None

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
        self.static_policy = getattr(first_binding, "static_policy", None)
        self.owners = [None, None]
        if self.prefetch_enabled and first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        if self.static_policy is not None:
            self.static_policy.initialize_pool(self)
            return
        first_binding = cast(LayerOffloadBinding, first_binding)
        expert_layout = self._expert_layout(first_binding)
        for binding in remaining_bindings:
            if self._expert_layout(binding) != expert_layout:
                raise ValueError(
                    "expert offload requires identical expert layouts for the shared full pool; "
                    f"{binding.layer_name} differs from {first_binding.layer_name}"
                )
        # Allocate in the scheme's native format, including scale strides.
        self.buffers = [
            first_binding.adapter.allocate_weights(
                first_binding.host_store, first_binding.num_experts, first_binding.device
            )
            for _ in range(2)
        ]
        self.tensors = self.buffers[0]

    @staticmethod
    def _expert_layout(binding):
        if binding.device.type == "npu":
            import torch_npu

        return (
            binding.num_experts,
            binding.adapter.quant_scheme.quant_type,
            {
                name: (
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    torch_npu.get_npu_format(tensor) if binding.device.type == "npu" else None,
                    binding.host_store.prepared[name].expert_bytes if binding.host_store.prepared else None,
                )
                for name, tensor in binding.resident.items()
            },
        )

    def set_batch_phase(self, has_prefill):
        if not has_prefill and self.static_policy is None:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            assert self.load_stream is not None
            self.load_stream.synchronize()
            self.inflight = False
            self._first_ready = None

    def _prefetch(self, index, slot):
        n = len(self.bindings)
        if self.load_stream is None or (index >= n and not (self.wrap_prefetch and n > 2)):
            return
        binding = self.bindings[index % n]
        if self.owners[slot] is not binding:
            if self.static_policy is None:
                self.load_stream.wait_stream(self.compute_stream)
            self.inflight = True
            self._load(binding, slot, stream=self.load_stream)

    def load_layer(self, binding) -> tuple[dict[str, torch.Tensor], int]:
        """Return full weights and the host expert loads submitted for this layer."""
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if self.graph_residency_pending and binding.manager.graph_streams:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight and self.static_policy is None:
                if self._first_ready is not None and binding is self.bindings[0]:
                    compute.wait_event(self._first_ready)
                else:
                    compute.wait_stream(self.load_stream)
                self._first_ready = None
            self.compute_stream = compute

        fixed = self.static_policy is not None
        index = binding.moe_instance_id if fixed else self.bindings.index(binding)
        # An odd number of layers swaps the head slot at each batch boundary.
        slot = self.owners.index(binding) if binding in self.owners else index % 2
        count = self._load(binding, slot, stream=self.load_stream if fixed else None)
        if fixed or self.has_prefill:
            self._prefetch(index + 1, 1 - slot)
        return (binding.weights if fixed else self.buffers)[slot], count

    def finish_layer(self, binding, *, completed=True):
        if self.static_policy is not None:
            slot = self.owners.index(binding)
            self.static_policy.slot_states[slot].slot_free.record()
            if completed and len(self.bindings) > 2:
                self._prefetch(binding.moe_instance_id + 2, slot)
        elif completed and self.wrap_prefetch and self.has_prefill and self.load_stream is not None:
            if len(self.bindings) > 2 and binding is self.bindings[-1] and not torch.npu.is_current_stream_capturing():
                # The next L0 must not wait for the last reader of L1's slot.
                self._first_ready = self.load_stream.record_event()
                self._prefetch(1, self.owners.index(binding))

    def _load(self, binding, slot, *, stream=None) -> int:
        if self.owners[slot] is binding:
            return 0
        if self.static_policy is not None:
            self.owners[slot] = None
            self.inflight = stream is not None
            self.static_policy.submit(binding, slot, stream)
            self.owners[slot] = binding
            return binding.num_rotating
        resident_ids = set(binding.slot_to_expert)
        host_loads = tuple(
            (expert_id, expert_id) for expert_id in range(binding.num_experts) if expert_id not in resident_ids
        )
        # Invalidate before submission: even a partial transfer destroys the old layer.
        self.owners[slot] = None
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.buffers[slot],
            host_loads,
            binding.device,
            resident_weights=binding.resident,
            resident_loads=tuple(enumerate(binding.slot_to_expert)),
            stream=stream,
        )
        self.owners[slot] = binding
        return len(host_loads)


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.dspark_expert_pool: DSparkExpertPool | None = None
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.verify_graph_eligible = True
        self.has_prefill = True
        self.observation_suppressed = False
        self.num_observed_tokens: int = 0
        self.observation_tokens: torch.Tensor | None = None
        self.graph_load_stream: torch.npu.Stream | None = None
        self.graph_streams = set()

    @property
    def has_prefill(self):
        return self.full_pool.has_prefill

    @has_prefill.setter
    def has_prefill(self, value):
        self.full_pool.set_batch_phase(value)

    @staticmethod
    def _verify_graph_eligible(batch_state, *, num_speculative_tokens: int) -> bool:
        rows = batch_state.num_scheduled_tokens
        drafts = batch_state.num_draft_tokens_np
        verify_width = num_speculative_tokens + 1
        return (
            drafts is not None
            and len(rows) == len(drafts) > 0
            and not any(batch_state.is_prefilling_np)
            and all(count == num_speculative_tokens for count in drafts)
            and all(count == verify_width for count in rows)
        )

    def prepare_batch(self, batch_state) -> None:
        # Dummy batches have no request state and use the full expert pool.
        self.has_prefill = batch_state is None or batch_state.has_prefill
        full = self.full_pool
        if full.static_policy and full.load_stream is not None and not torch.npu.is_current_stream_capturing():
            full.load_layer(full.bindings[0])
        pool = self.dspark_expert_pool
        if pool is not None:
            # Both real and dummy forwards pass this hook before input staging.
            # Capture preparation may explicitly enable the pool again.
            pool.active = False
        self.verify_graph_eligible = (
            pool is None
            or batch_state is None
            or self._verify_graph_eligible(batch_state, num_speculative_tokens=pool.num_speculative_tokens)
        )

    def can_dispatch_graph(self, uniform_token_count: int | None) -> bool:
        return self.dspark_expert_pool is None or uniform_token_count in (None, 1) or self.verify_graph_eligible

    def dispatch_graph(
        self,
        dispatch_fn,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        # Pool graphs capture pure verification routing. Recheck the current
        # batch before selecting one, including prefill promoted to decode.
        if not self.can_dispatch_graph(uniform_token_count):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        return dispatch_fn(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    def prepare_inputs(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare(input_batch)

    def prepare_capture(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare_capture(input_batch)

    def shutdown(self) -> None:
        pool = self.full_pool
        pool.drain()
        self.unsubscribe_graph_streams()
        if pool.static_policy is not None:
            if pool.compute_stream is not None:
                pool.compute_stream.synchronize()
            pool.static_policy.close_host_offload()
            self.bindings.clear()
            self.full_pool = FullExpertPool()
        self.dspark_expert_pool = None

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)
        return stream

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        return (
            self.full_pool.static_policy is None
            and bool(self.bindings)
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(0 < desc.num_tokens * binding.top_k <= binding.num_slots for binding in self.bindings.values())
        )

    def prepare_graph_capture(self, graph_manager, needs_capture) -> None:
        if self.dspark_expert_pool is not None:
            dispatch_fn = graph_manager.dispatch
            # Keep the policy local to this target graph manager. Repeated
            # initialization must not add another check to every dispatch.
            if not isinstance(dispatch_fn, partial) or dispatch_fn.func != self.dispatch_graph:
                graph_manager.dispatch = partial(self.dispatch_graph, dispatch_fn)
        # Capture and dispatch must use the same padded descriptor capacity.
        graph_manager._capture_descs = {
            mode: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for mode, descs in graph_manager._capture_descs.items()
        }
        graph_manager._candidates = {
            key: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for key, descs in graph_manager._candidates.items()
        }
        # Main also dispatches uniform decode through a request-indexed table.
        # Capacity excludes a suffix; keep the surviving indices unchanged.
        if hasattr(graph_manager, "_decode_descs"):
            graph_manager._decode_descs = {
                key: list(takewhile(self._supports_graph_descriptor, descs))
                for key, descs in graph_manager._decode_descs.items()
            }
        if needs_capture():
            self.device = graph_manager.device
            self.graph_load_stream = torch.npu.Stream(device=graph_manager.device)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, *args, **kwargs):
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        return replay_fn(*args, **kwargs)

    def capture(self, capture_fn, *args, **kwargs):
        self.prepare_cache_observation(0, has_prefill=False)
        self.full_pool.graph_residency_pending = True
        return capture_fn(*args, **kwargs)

    @contextmanager
    def suppress_cache_observation(self) -> Iterator[None]:
        """Exclude synthetic warmup forwards from LRC routing history."""
        was_suppressed = self.observation_suppressed
        self.observation_suppressed = True
        try:
            yield
        finally:
            self.observation_suppressed = was_suppressed

    def prepare_cache_observation(self, num_observed_tokens: int, *, has_prefill: bool) -> None:
        self.has_prefill = has_prefill
        if self.observation_suppressed:
            num_observed_tokens = 0
        self.num_observed_tokens = num_observed_tokens
        if self.observation_tokens is not None:
            # Device fill is stream ordered and does not reuse asynchronous host inputs.
            self.observation_tokens.fill_(num_observed_tokens)

    def initialize(self, model) -> None:
        self.bindings = {
            binding.layer_name: binding
            for layer in model.modules()
            if (binding := getattr(layer, "_expert_offload_binding", None)) is not None
        }
        if not self.bindings:
            raise ValueError("expert offload is enabled but found no layers with expert offload bindings")
        for binding in self.bindings.values():
            binding.manager = self
        self.full_pool.allocate(self.bindings.values())
        if self.full_pool.static_policy is not None:
            register_pinned_host_memory()
            return
        device = next(iter(self.bindings.values())).device
        self.observation_tokens = torch.zeros(1, dtype=torch.int32, device=device)

    def initialize_dspark_expert_pool(self, runner: NPUModelRunner) -> None:
        """Allocate one optional pool inside the offload loading-memory window."""
        self.dspark_expert_pool = None
        for binding in self.bindings.values():
            binding._uses_dspark_expert_pool = False
        offload_config = runner.ascend_config.expert_offload_config
        protected_positions = offload_config.protected_positions
        suffix_experts = offload_config.suffix_experts
        if protected_positions is None and suffix_experts is None:
            return

        # Import only for enabled pools; router compatibility imports MoE code.
        from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool, supports_router

        layers = [
            layer
            for layer in runner.model.modules()
            if getattr(layer, "_expert_offload_binding", None) is not None and supports_router(layer)
        ]
        if not layers:
            raise ValueError("dspark_expert_pool found no supported target routed expert layer")
        assert protected_positions is not None and suffix_experts is not None
        assert runner.speculative_config is not None and runner.speculative_config.num_speculative_tokens is not None
        assert offload_config.num_device_experts is not None
        self.dspark_expert_pool = DSparkExpertPool(
            runner.device,
            runner.max_num_tokens,
            protected_positions,
            suffix_experts,
            num_speculative_tokens=runner.speculative_config.num_speculative_tokens,
            num_device_experts=offload_config.num_device_experts,
        )
        for layer in layers:
            binding = layer._expert_offload_binding
            binding._uses_dspark_expert_pool = True
            layer.router._expert_pool_binding = binding

    def get_comm(self, binding, moe_config, num_physical_experts):
        # Lazy import avoids an initialization cycle with quantization and routed experts.
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl

        comm_key = (binding.layer_name, num_physical_experts)
        if comm_key not in self.comm_methods:
            execution_moe_config = replace(
                moe_config, num_experts=num_physical_experts, num_local_experts=num_physical_experts
            )
            self.comm_methods[comm_key] = AllGatherCommImpl(execution_moe_config)
        return self.comm_methods[comm_key]


def initialize_expert_offload(runner: NPUModelRunner) -> None:
    """Attach the manager and account for the shared pool after native loading."""
    expert_offload_manager = ExpertOffloadManager()
    memory_allocated_before = torch.npu.memory_allocated(runner.device)
    options = runner.ascend_config.expert_offload_config
    expert_offload_manager.full_pool.prefetch_enabled = options.prefetch_enabled
    expert_offload_manager.full_pool.wrap_prefetch = options.wrap_prefetch
    try:
        expert_offload_manager.initialize(runner.model)
        expert_offload_manager.initialize_dspark_expert_pool(runner)
    except BaseException:
        expert_offload_manager.shutdown()
        raise
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
