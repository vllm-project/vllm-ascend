"""Host planning/DMA with a weight event independent of CPU output readiness."""

from __future__ import annotations

import torch
import torch_npu

from .cpu_moe_calibration import calibrated_layer_costs
from .host_transfer_policy import planner_cost_units


class HostTransferContext:
    """Pinned mapping and DMA completion event owned by one graph site."""

    def __init__(self, transfer):
        self.transfer = transfer
        self.mapping = torch.empty_like(transfer.layer.log2phy, device="cpu", pin_memory=True)
        self.ready = torch_npu.npu.ExternalEvent()
        if not self.ready.npu_event:
            raise RuntimeError("Host DMA requires value-based ExternalEvent support")

    def stage(self, stream):
        self.ready.reset(stream)
        self.mapping.copy_(self.transfer.layer.log2phy, non_blocking=True)


class HostExpertTransfer:
    def __init__(self, manager, layer, backend):
        self.layer = layer
        self.manager = manager
        self.layer_idx = manager.moe_layers.index(layer)
        # Also covers draft layers attached after the manager's finalization.
        manager._prepare_expert_h2d_layer(layer, self.layer_idx)
        plan = manager._prepared_expert_h2d.get(self.layer_idx)
        if plan is None or not plan.fields:
            raise RuntimeError("CPU MoE calibration requires prepared expert weight and scale sources")
        costs = calibrated_layer_costs(
            manager._cpu_moe_costs, backend, plan, manager._get_h2d_transport(),
            manager._expert_dma_stream, layer.log2phy.device,
        )
        from _vllm_ascend_lrc import NativeHostPlanner

        cpu = manager.offload_config.cpu_moe
        self.native_dma_cpu = cpu.startup_affinity.dma_cpu
        first, extra, copy, fixed = planner_cost_units(cpu, costs)
        lrc = manager.cache_policy
        if lrc is not None and not hasattr(lrc, "_native"):
            raise ValueError("Native CPU dispatch requires C++ LRC when cache policy is enabled")
        self.native_planner = NativeHostPlanner(
            manager.num_total_experts, manager.num_device_experts_for_layer(self.layer_idx),
            self.layer_idx, first, first + copy, cpu.balance_max_transfers,
            getattr(lrc, "_native", None), [0.0] * manager.num_total_experts, fixed, extra,
        )

        if manager.offload_config.expert_prefetch_enabled:
            from .native_prefetch import NativeRouteState

            self.native_prefetch = NativeRouteState(self)

    def context(self):
        return HostTransferContext(self)


def attach_host_transfers(manager):
    """Called after weights/hot preload are final, before warmup/capture."""
    cpu = manager.offload_config.cpu_moe
    if not cpu.enabled:
        return
    if manager.ep_size != 1 or manager.enable_multi_card:
        raise ValueError("Host hybrid DMA currently requires single-card execution")
    from .h2d_transfer import TorchCopyH2DTransport

    transport = manager._get_h2d_transport()
    if not isinstance(transport, TorchCopyH2DTransport):
        raise ValueError("Host hybrid DMA requires h2d_backend=torch")
    manager._expert_dma_stream = torch_npu.npu.SyncLaunchStream(device=torch.npu.current_device())
    for layer in manager.moe_layers:
        executor = getattr(layer, "_hybrid_expert_executor", None)
        if executor is not None:
            executor.backend._host_transfer = HostExpertTransfer(manager, layer, executor.backend)
