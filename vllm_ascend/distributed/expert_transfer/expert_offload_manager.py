# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from .decode_groups import DecodeSplitPlan, ResidentTransfer, group_ends, plan_transfers
from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor
from .expert_weight_transfer import TorchExpertTransfer
from .lrc_policy import LRCExpertCachePolicy

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    from .conditional_expert_graph import ConditionalExpertGraph

ACL_MEMCPY_DEVICE_TO_HOST = 2
EXPERTS_PER_HOST_CHUNK = 32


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
            checkpoint_tensor = prototype.expand(num_experts, *prototype.shape[1:]).contiguous().to(device)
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
                    # The host allocator rounds large pinned allocations up to a
                    # power of two. Splitting 288 experts into 32-expert chunks
                    # avoids reserving space for 512 experts in every GLM layer.
                    host_chunks = tuple(
                        torch.empty(
                            (min(EXPERTS_PER_HOST_CHUNK, self.num_experts - start), expert_bytes),
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
                        for start in range(0, self.num_experts, EXPERTS_PER_HOST_CHUNK)
                    )
                    prepared[name] = PreparedExpertTensor(
                        data=host_chunks[0],
                        expert_bytes=expert_bytes,
                        extra_data=host_chunks[1:],
                    )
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
        self.prototypes = {name: tensor[:1].clone() for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    def __init__(self, layer, quant_scheme, expert_offload_config):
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
        self.mapping: ExpertMapBuffer
        self.topk_ids_cpu: torch.Tensor
        self._pending_graph_transfer: ResidentTransfer | None = None
        self.cache_policy = (
            LRCExpertCachePolicy(
                num_layers=1,
                num_experts=self.num_experts,
                cache_size=self.num_slots,
                topk=self.top_k,
                recent_window=expert_offload_config.cache_recent_window,
                ema_beta=expert_offload_config.cache_ema_beta,
                recent_weight=expert_offload_config.cache_recent_weight,
                ema_weight=expert_offload_config.cache_ema_weight,
                router_weight=expert_offload_config.cache_router_weight,
                age_weight=expert_offload_config.cache_age_weight,
            )
            if expert_offload_config.cache_policy == "lrc"
            else None
        )
        self.topk_weights_cpu: torch.Tensor | None = None
        self.observation_tokens_cpu: torch.Tensor | None = None
        self.cache_stats_log_interval = expert_offload_config.cache_stats_log_interval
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
        # Both groups share a single D2H snapshot of the entire layer's routes.
        self.topk_ids_cpu = torch.empty(
            2 * self.num_slots, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        if self.cache_policy is not None:
            self.observation_tokens_cpu = torch.empty(
                1, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
            )
            if self.cache_policy.router_weight:
                self.topk_weights_cpu = torch.empty(
                    2 * self.num_slots, dtype=torch.float32, device="cpu", pin_memory=self.device.type == "npu"
                )
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            getattr(layer, name).data = tensor
        self.slot_to_expert = tuple(range(self.num_slots))

    @staticmethod
    def mask_graph_padding(topk_ids, topk_weights):
        padding = get_forward_context().is_padding
        if padding is not None:
            padding = padding[: topk_ids.shape[0], None]
            # Real rows form the prefix. Reuse the first row's IDs so padding
            # needs no extra expert loads and still maps to valid slots.
            topk_ids = torch.where(padding, topk_ids[:1], topk_ids)
            topk_weights = topk_weights.masked_fill(padding, 0)
        return topk_ids, topk_weights

    def prepare(self, layer, topk_ids, topk_weights=None, *, allow_split=False):
        # Loading attaches the manager and creates the map before any forward.
        manager = self.manager
        assert manager is not None
        mapping = self.mapping
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            topk_ids, topk_weights = self.mask_graph_padding(topk_ids, topk_weights)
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
            if self.cache_policy is not None and manager.num_observed_tokens:
                scores_cpu = None
                if self.cache_policy.router_weight:
                    if topk_weights is None:
                        raise ValueError("LRC router hotness requires topk_weights")
                    scores_cpu = topk_weights.detach().to(device="cpu", dtype=torch.float32)
                observed = self.observe_routes(ids_cpu, scores_cpu, manager.num_observed_tokens)
            pool_hit = self in manager.full_pool.owners
            if allow_split and pool_hit:
                self.record_cache_stats(observed, self.slot_to_expert, 0, full_pool=True)
                return (
                    ExpertWeightView(layer, manager.full_pool.load_layer(self)),
                    topk_ids,
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_experts),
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
            if allow_split:
                rows = ids_cpu.reshape(-1, self.top_k).tolist()
                ends = group_ends(rows, self.num_slots)
                groups = [
                    set(expert for row in rows[start:end] for expert in row)
                    for start, end in zip([0, *ends[:-1]], ends)
                ]
                transfers = plan_transfers(self.slot_to_expert, groups, self.cache_policy)
                loads = sum(len(plan.loads) for plan in transfers)
                if loads < self.num_experts - self.num_slots:
                    self.record_cache_stats(observed, self.slot_to_expert, loads)
                    return DecodeSplitPlan(ends, transfers)
        # Prefill and decode batches exceeding resident capacity use all experts.
        pool_loads = 0 if self in manager.full_pool.owners else self.num_experts - self.num_slots
        full_weights = manager.full_pool.load_layer(self)
        if not manager.has_prefill:
            self.record_cache_stats(observed, self.slot_to_expert, pool_loads, full_pool=True)
        return (
            ExpertWeightView(layer, full_weights),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(self, selected_expert_ids: set[int]) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        slot_to_expert = list(self.slot_to_expert)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        # Keep hits and replace unneeded experts in slot/lrc order.
        if self.cache_policy is None:
            replaceable_slots = [
                slot for slot, expert_id in enumerate(slot_to_expert) if expert_id not in selected_expert_ids
            ]
        else:
            victims = self.cache_policy.choose_victims(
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

    def observe_routes(self, ids_cpu, scores_cpu, num_tokens: int) -> set[int] | None:
        """Observe real token rows once; planning itself never advances history."""
        if self.cache_policy is None or num_tokens == 0:
            return None
        if not 0 < num_tokens <= ids_cpu.shape[0]:
            raise ValueError("LRC observation token count exceeds the route buffer")
        return self.cache_policy.observe(
            0,
            ids_cpu[:num_tokens].tolist(),
            None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
        )

    def record_cache_stats(self, observed, previous_residents, loads: int, *, full_pool: bool = False) -> None:
        """Count unique actual experts; full-pool calls have separate accounting."""
        if observed is None or self.cache_stats_log_interval == 0:
            return
        assert self.cache_policy is not None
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
                self.cache_policy.layer_step(0),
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
        self.mapping.update(slot_to_expert)

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            # Each graph supplies its own fixed length; unused tail entries are stale.
            ids, observed = self._read_graph_routes(num_topk_ids)
            self._load_graph_experts(set(ids.tolist()), observed)
        except Exception:
            self.fail_graph_callback()

    def _read_graph_routes(self, num_topk_ids):
        ids = self.topk_ids_cpu[:num_topk_ids]
        if self.cache_policy is None:
            return ids, None
        assert self.observation_tokens_cpu is not None
        scores = (
            self.topk_weights_cpu[:num_topk_ids].reshape(-1, self.top_k) if self.topk_weights_cpu is not None else None
        )
        return ids, self.observe_routes(ids.reshape(-1, self.top_k), scores, int(self.observation_tokens_cpu[0]))

    def _load_graph_experts(self, selected, observed):
        previous = self.slot_to_expert
        slots, loads = self.plan_expert_loads(selected)
        self._apply_graph_transfer(ResidentTransfer(slots, loads))
        self.record_cache_stats(observed, previous, len(loads))

    def _apply_graph_transfer(self, transfer):
        torch.npu.set_device(self.device)
        with torch.npu.stream(self.manager.graph_load_stream):
            self.load_resident(transfer.slots, transfer.loads)

    def fail_graph_callback(self) -> None:
        # torch_npu reports and clears callback exceptions. A graph must not
        # keep running with an invalid expert map or partially loaded weights.
        logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
        os._exit(1)

    def load_first_graph_group(self, num_topk_ids: int, cut_ids: int) -> bool:
        ids, observed = self._read_graph_routes(num_topk_ids)
        routes = ids.tolist()
        selected = set(routes)
        if len(selected) <= self.num_slots:
            self._pending_graph_transfer = None
            self._load_graph_experts(selected, observed)
            return False
        previous = self.slot_to_expert
        first, second = plan_transfers(previous, [set(routes[:cut_ids]), set(routes[cut_ids:])], self.cache_policy)
        self._apply_graph_transfer(first)
        self._pending_graph_transfer = second
        self.record_cache_stats(observed, previous, len(first.loads) + len(second.loads))
        return True

    @torch.inference_mode()
    def update_first_graph_group(self, route_counts: tuple[int, int]) -> None:
        try:
            self.load_first_graph_group(*route_counts)
        except Exception:
            self.fail_graph_callback()

    @torch.inference_mode()
    def update_second_graph_group(self, _unused: object) -> None:
        try:
            transfer = self._pending_graph_transfer
            self._pending_graph_transfer = None
            if transfer is not None:
                self._apply_graph_transfer(transfer)
        except Exception:
            self.fail_graph_callback()

    def stage_graph_routes(self, topk_ids, topk_weights=None):
        num_topk_ids = topk_ids.numel()
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        if self.cache_policy is not None:
            assert self.observation_tokens_cpu is not None
            assert self.manager is not None
            assert self.manager.observation_tokens is not None
            if self.topk_weights_cpu is not None:
                if topk_weights is None:
                    raise ValueError("LRC router hotness requires topk_weights")
                self.topk_weights_cpu[:num_topk_ids].copy_(
                    topk_weights.reshape(-1).to(torch.float32), non_blocking=True
                )
            # Replay copies the metadata written for this batch on the execution stream.
            self.observation_tokens_cpu.copy_(self.manager.observation_tokens, non_blocking=True)
        return num_topk_ids

    def prepare_graph(self, topk_ids, topk_weights=None):
        num_topk_ids = self.stage_graph_routes(topk_ids, topk_weights)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, num_topk_ids)
        return self.mapping.remap(topk_ids)


class FullExpertPool:
    """Reuse two full-layer buffers, prefetching on a separate stream."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | None] = []
        self.bindings: list[LayerOffloadBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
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
        if first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        self.owners = [None] * len(self.buffers)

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
        if not has_prefill:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            assert self.load_stream is not None
            self.load_stream.synchronize()
            self.inflight = False

    def load_layer(self, binding):
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if binding.manager.graph_streams and self.graph_residency_pending:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight:
                compute.wait_stream(self.load_stream)
            self.compute_stream = compute

        index = self.bindings.index(binding)
        slot = index % len(self.buffers)
        self._load(binding, slot)
        following = index + 1
        if self.load_stream is not None and self.has_prefill and following < len(self.bindings):
            # Snapshot past computation before the caller submits this layer's
            # MoE. Load the next layer into the other buffer concurrently.
            if self.owners[1 - slot] is not self.bindings[following]:
                self.load_stream.wait_stream(self.compute_stream)
                self.inflight = True
                self._load(self.bindings[following], 1 - slot, stream=self.load_stream)
        return self.buffers[slot]

    def _load(self, binding, slot, *, stream=None):
        if self.owners[slot] is binding:
            return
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


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.dspark_expert_pool: DSparkExpertPool | None = None
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.verify_graph_eligible = True
        self.has_prefill = True
        self.num_observed_tokens = 0
        self.observation_tokens: torch.Tensor | None = None
        self.graph_load_stream = None
        self.graph_streams = set()
        self.conditional_graph: ConditionalExpertGraph | None = None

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

    def prepare_batch(self, batch_state, *, is_dummy: bool = False) -> None:
        # Dummy batches have no request state and use the full expert pool.
        has_prefill = batch_state is None or batch_state.has_prefill
        real_tokens = getattr(batch_state, "num_tokens", 0) if not has_prefill and not is_dummy else 0
        self.set_observation_batch(real_tokens, has_prefill=has_prefill)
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
        self.unsubscribe_graph_streams()
        self.dspark_expert_pool = None

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        self.subscribe_graph_stream(stream)
        return stream

    def subscribe_graph_stream(self, stream) -> None:
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        return (
            bool(self.bindings)
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(
                0 < (desc.num_tokens + 1) // 2 * binding.top_k <= binding.num_slots
                for binding in self.bindings.values()
            )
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
            if self.conditional_graph is None and any(
                desc.num_tokens * binding.top_k > binding.num_slots
                for binding in self.bindings.values()
                for descs in graph_manager._capture_descs.values()
                for desc in descs
            ):
                from .conditional_expert_graph import ConditionalExpertGraph

                self.conditional_graph = ConditionalExpertGraph.create_if_supported(self.device)
                if self.conditional_graph is not None:
                    self.subscribe_graph_stream(self.conditional_graph.capture_stream)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, *args, **kwargs):
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        return replay_fn(*args, **kwargs)

    def capture(self, capture_fn, *args, **kwargs):
        self.set_observation_batch(0, has_prefill=False)
        self.full_pool.graph_residency_pending = True
        return capture_fn(*args, **kwargs)

    def set_observation_batch(self, num_observed_tokens: int, *, has_prefill: bool) -> None:
        self.has_prefill = has_prefill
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
        if any(binding.cache_policy is not None for binding in self.bindings.values()):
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
    expert_offload_manager.initialize(runner.model)
    expert_offload_manager.initialize_dspark_expert_pool(runner)
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
