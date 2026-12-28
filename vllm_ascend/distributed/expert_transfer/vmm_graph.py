# SPDX-License-Identifier: Apache-2.0
"""Shared VMM weights for eager decode and single-worker DSpark graph replay."""

from __future__ import annotations

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.quantization.quant_type import QuantType

from .expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer
from .vmm_storage import VMMExpertStorage

# The verified single-worker DSpark shapes have one anchor and five draft tokens.
VERIFY_WIDTH = 6
CAPTURE_REQUESTS = (1, 2, 3, 4)
CAPTURE_ROWS = tuple(n * VERIFY_WIDTH for n in CAPTURE_REQUESTS)


def supports_vmm_runner(runner) -> bool:
    spec = getattr(runner, "speculative_config", None)
    if getattr(spec, "method", None) != "dspark" or spec.num_speculative_tokens != VERIFY_WIDTH - 1:
        return False
    from vllm_ascend.utils import is_deepseek_v41

    cfg = runner.vllm_config
    offload = runner.ascend_config.expert_offload_config
    return (
        is_deepseek_v41(cfg.model_config.hf_text_config)
        and cfg.model_config.dtype == torch.bfloat16
        and not cfg.model_config.enforce_eager
        and cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and not cfg.scheduler_config.async_scheduling
        and offload.protected_positions is None
    )


def _supports_weights(binding) -> bool:
    scheme = binding.adapter.quant_scheme
    activation = binding.adapter.activation
    return (
        binding.device.type == "npu"
        and bool(binding.host_store.prepared)
        and scheme.quant_type == QuantType.W4A8MXFP
        and getattr(scheme, "group_size", None) == 32
        and getattr(activation, "value", activation) == "silu"
        and getattr(scheme, "use_expert_weight_list", True) is False
    )


def supports_vmm_layers(bindings, *, graph: bool) -> bool:
    first = bindings[0]
    if graph and (
        len(bindings) != 40
        or first.num_slots not in (48, 52, 56)
        or first.num_experts != 384
        or any(b.top_k != 6 for b in bindings)
    ):
        return False
    # The split between private and shared pages must match for every layer.
    if not all(
        b.num_slots == first.num_slots and b.num_experts == first.num_experts and _supports_weights(b) for b in bindings
    ):
        return False
    import acl  # type: ignore[import-not-found]
    import torch_npu

    return all(
        callable(getattr(acl.rt, name, None))
        for name in (
            "mem_get_allocation_granularity",
            "malloc_physical",
            "reserve_mem_address",
            "map_mem",
            "unmap_mem",
            "free_physical",
            "release_mem_address",
        )
    ) and all(
        callable(getattr(getattr(torch_npu, "_C", None), name, None))
        for name in ("_construct_storage_from_data_pointer", "_construct_NPU_Tensor_From_Storage_And_Metadata")
    )


class VMMWeights:
    """Share the first prefill buffer with private resident prefixes."""

    def __init__(self, manager, model):
        bindings = list(manager.bindings.values())
        layers = {
            layer._expert_offload_binding: layer
            for layer in model.modules()
            if hasattr(layer, "_expert_offload_binding")
        }
        self.manager = manager
        # Only DSpark replay pins the final layer in prefill buffer 1.
        self.last = bindings[-1] if manager.vmm_candidate else None
        first = bindings[0]
        torch.npu.synchronize(first.device)
        torch.npu.empty_cache()
        # The model config can carry an unindexed "npu". ACL physical
        # allocations and native tensors must use the actual indexed device.
        device = next(iter(first.resident.values())).device
        self.storage = VMMExpertStorage(device)
        self.views: dict = {}
        self.copy_plans: dict = {}
        self.prefill: dict[str, torch.Tensor] = {}
        try:
            self.prefill = self.storage.bind(first)
            for i, b in enumerate(bindings):
                if b is self.last:
                    break
                self.views[b] = self.storage.bind(b, layers[b])
                self.copy_plans[b] = LocalExpertCopyPlan(b.host_store, self.views[b])
                if i % 4 == 3:
                    torch.npu.empty_cache()
            torch.npu.empty_cache()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.copy_plans.clear()
        for binding in self.views:
            binding.resident.clear()
        self.views.clear()
        self.prefill.clear()
        self.storage.close()

    @staticmethod
    def _observe(b, routes, n):
        scores = None
        if b.topk_weights_cpu is not None:
            scores = b.topk_weights_cpu[: n * b.top_k].view(n, b.top_k).tolist()
        return b.lrc.observe(0, routes[:n], scores)

    def update(self, b, rows):
        # The parent stream has already retired the previous MoE before its
        # successor can reuse these physical pages. Publish only after H2D.
        pool = self.manager.full_pool
        n = int(b.observation_tokens_cpu[0])
        routes = b.topk_ids_cpu[: rows * b.top_k].view(rows, b.top_k).tolist()
        selected = set().union(*routes)
        # Borrow admission uses the history through the preceding replay. Fit
        # still observes first because its victim selection uses this batch.
        defer_observe = n and b is not self.last and len(selected) > b.num_slots
        observed = self._observe(b, routes, n) if n and not defer_observe else None
        torch.npu.set_device(b.device)
        stream = self.manager.graph_load_stream
        with torch.npu.stream(stream):
            if b is self.last:
                # The fixed final layer always reads the second full buffer.
                # Keep the Prefill hit, including during repeated Decode steps.
                host_loads = 0
                if pool.owners[1] is not b:
                    host_loads = pool._load(b, 1, stream=stream)
                    stream.synchronize()
                if b.cache_stats_log_interval:
                    b.record_cache_stats(observed, b.slot_to_expert, host_loads, full_pool=True)
                return
            self.load(
                b, selected, stream, replay=True, observed=observed, deferred=(routes, n) if defer_observe else None
            )

    def load(self, b, selected, stream, *, replay=False, observed=None, deferred=None):
        """Eager copies, remap and GMM share one stream. Only callbacks need a fence."""
        slots, fill, borrowed = self.plan(b, selected)
        if borrowed:
            self.manager.full_pool.owners[0] = None
        # Start the borrowed copies while the host prepares the resident descriptors.
        for loads in (borrowed, fill):
            if not loads:
                continue
            TorchExpertTransfer.copy_experts(
                b.adapter,
                b.host_store,
                self.views[b],
                loads,
                b.device,
                stream=stream,
                copy_plan=self.copy_plans.get(b),
            )
        if deferred is not None:
            # Both batches are enqueued. Observe while DMA is running.
            observed = self._observe(b, *deferred)
        if replay and (borrowed or fill):
            stream.synchronize()
        if b.cache_stats_log_interval:
            b.record_cache_stats(observed if replay else selected, b.slot_to_expert, len(borrowed) + len(fill))
        b.slot_to_expert = slots
        b.mapping.update(slots + tuple(e for e, _ in borrowed))

    @staticmethod
    def plan(b, selected):
        if len(selected) <= b.num_slots:
            slots, fill = b.plan_expert_loads(selected)
            return slots, fill, ()

        # Keep hits and admit the hottest misses into unused resident slots.
        slots = list(b.slot_to_expert)
        missing = sorted(selected.difference(slots))
        free = [i for i, expert in enumerate(slots) if expert not in selected]
        if free:
            # Stable ties prefer lower IDs. Restore address order within each batch.
            missing.sort(key=lambda expert: b.lrc.hotness(0, expert), reverse=True)
            missing = sorted(missing[: len(free)]) + sorted(missing[len(free) :])
        fill = tuple(zip(missing[: len(free)], free, strict=True))
        for expert, slot in fill:
            slots[slot] = expert
        borrowed = tuple((expert, i) for i, expert in enumerate(missing[len(free) :], start=b.num_slots))
        return tuple(slots), fill, borrowed
