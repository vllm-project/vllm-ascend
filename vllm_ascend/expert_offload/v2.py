# SPDX-License-Identifier: Apache-2.0
"""CPU execution over the resident slots and host bytes owned by MRV2."""

from functools import lru_cache

import torch

from .cpu_affinity import plan_cpu_moe_affinity
from .cpu_backend.kt_kernel_backend import KtKernelBackendConfig, KtKernelCPUExpertBackend
from .cpu_moe_calibration import calibrated_layer_costs
from .host_transfer_policy import planner_cost_units


@lru_cache
def affinity_for_device(config, device):
    from vllm.platforms import current_platform

    index = device.index if device.index is not None else torch.npu.current_device()
    return plan_cpu_moe_affinity(
        config, resolve_physical_npu=lambda: current_platform.visible_device_id_to_physical_device_id(index)
    )


class NativeWeightPlan:
    """One set of owners and physical addresses for both CPU execution and DMA."""

    def __init__(self, binding):
        # Native DMA retains raw destination addresses until its queue is drained.
        self.resident = binding.resident
        self.num_experts = binding.num_experts
        self.num_slots = binding.num_slots
        self.fields = []
        nz = []
        for name, label in (
            ("w13_weight", "w13"),
            ("w2_weight", "w2"),
            ("w13_weight_scale", "w13_weight_scale"),
            ("w2_weight_scale", "w2_weight_scale"),
        ):
            raw = binding.host_store.prepared[name]
            dst = binding.resident[name]
            size = raw.expert_bytes
            storage = dst.untyped_storage()
            if dst.storage_offset() or storage.nbytes() < size * self.num_slots:
                raise ValueError(f"Invalid resident storage for {name}")
            sources = []
            views = []
            for expert in range(self.num_experts):
                chunk, row = raw.source_chunk(expert)
                source = chunk[row]
                sources.append(source)
                if name.endswith("_scale"):
                    sample = dst[0]
                    if size != sample.numel() or sample.element_size() != 1:
                        raise ValueError(f"Invalid native scale size for {name}")
                    # The NPU's final strided view indexes the same physical bytes.
                    source = source.as_strided(sample.shape, sample.stride())
                views.append(source)
            destinations = [storage.data_ptr() + i * size for i in range(self.num_slots)]
            self.fields.append((sources, destinations, (size,) * self.num_experts, label))
            nz.append(tuple(views))
        self.nz_fields = tuple(nz)

    def native_dma_table(self):
        return (
            [[s.data_ptr() for s in sources] for sources, _, _, _ in self.fields],
            [dst for _, dst, _, _ in self.fields],
            [sizes[0] for _, _, sizes, _ in self.fields],
            self.num_experts,
            self.num_slots,
        )


class GraphTransferContext:
    def __init__(self, transfer):
        from .cpu_backend.ready_event import NativeReadyEvent

        self.transfer = transfer
        self.mapping = torch.empty_like(transfer.log2phy, device="cpu", pin_memory=True)
        self.ready = NativeReadyEvent()

    def stage(self, stream):
        self.ready.reset(stream)
        self.mapping.copy_(self.transfer.log2phy, non_blocking=True)


class CpuExpertExecution:
    def __init__(self, layer_idx, binding, layer, config, stream, costs):
        from _vllm_ascend_lrc import NativeHostPlanner
        from kt_kernel.utils.nz_mxfp4 import NZWeights

        affinity = affinity_for_device(config, binding.device)
        self.native_dma_cpu = affinity.dma_cpu
        self.layer_idx = layer_idx
        self.stream = stream
        self.plan = NativeWeightPlan(binding)
        self.log2phy = binding.mapping.device_map
        self.log2phy.copy_(binding.mapping.host_map)
        params = KtKernelBackendConfig(
            layer_idx=layer_idx,
            num_experts=binding.num_experts,
            top_k=binding.top_k,
            hidden_size=layer.moe_config.hidden_dim,
            intermediate_size=layer.moe_config.intermediate_size_per_partition,
            cpuinfer_threads=sum(map(len, affinity.compute_cpus)),
            threadpool_count=1,
            max_num_tokens=config.max_num_tokens,
            numa_nodes=affinity.numa_nodes,
            compute_cpus=affinity.compute_cpus,
            poll_cpu=affinity.poll_cpu,
            completion_cpu=affinity.completion_cpu,
        )
        self.backend = KtKernelCPUExpertBackend(params, native_weights=NZWeights(*self.plan.nz_fields))
        self.backend._host_transfer = self
        measured = calibrated_layer_costs(costs, self.backend, self.plan, stream, binding.device)
        first, extra, copy, fixed = planner_cost_units(config, measured)
        self.native_planner = NativeHostPlanner(
            binding.num_experts,
            binding.num_slots,
            layer_idx,
            first,
            first + copy,
            config.balance_max_transfers,
            None,
            [0.0] * binding.num_experts,
            fixed,
            extra,
        )

    def context(self):
        return GraphTransferContext(self)

    def prepare(self, x, ids, weights):
        valid = (ids >= 0) & (ids < self.log2phy.numel()) & (weights != 0)
        task = self.backend.submit(
            layer_idx=self.layer_idx, hidden_states=x, topk_ids=torch.where(valid, ids, -1), topk_weights=weights
        )
        task.wait_for_weights()
        slots = self.log2phy[ids.long().clamp(0, self.log2phy.numel() - 1)]
        on_device = valid & (slots >= 0)
        return slots.clamp_min(0).to(ids.dtype), torch.where(on_device, weights, 0), task


def initialize_cpu_experts(runner, manager, config):
    from .cpu_backend import poll_submission

    stream = torch.npu.SyncLaunchStream(device=runner.device)
    costs = {}
    try:
        for layer in runner.model.modules():
            binding = getattr(layer, "_expert_offload_binding", None)
            if binding is not None:
                binding.cpu_execution = CpuExpertExecution(
                    len(manager.cpu_layers), binding, layer, config, stream, costs
                )
                manager.cpu_layers.append(binding.cpu_execution)
    except BaseException:
        if poll_submission._WORKER is not None:
            poll_submission.close(poll_submission._WORKER)
        raise


def validate_graph_capacity(layers, count):
    from _vllm_ascend_lrc import NATIVE_CPU_MAX_CHANNELS

    from .cpu_backend.poll_submission import _GRAPH_SLOTS, _WORKER

    if any(layer.backend._poll_sequence_used + count > _GRAPH_SLOTS for layer in layers):
        raise ValueError("CPU MoE capture exceeds the per-layer graph registration capacity")
    used = len(_WORKER.channels)
    required = used + count * len(layers) + sum(layer.backend._eager_submission is None for layer in layers)
    if required > NATIVE_CPU_MAX_CHANNELS:
        raise ValueError(f"CPU MoE capture needs {required} channels, limit is {NATIVE_CPU_MAX_CHANNELS}")


def close_cpu_experts():
    from .cpu_backend import poll_submission

    if poll_submission._WORKER is not None:
        poll_submission.close(poll_submission._WORKER)
