# SPDX-License-Identifier: Apache-2.0
"""Single-worker DSpark verification. One static graph per batch size."""

from __future__ import annotations

from collections import Counter

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger

from .decode_groups import plan_borrow
from .expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer
from .prefill_borrow import _supports_lists
from .vmm_storage import VMMExpertStorage

# The verified single-worker DSpark shapes have one anchor and five draft tokens.
VERIFY_WIDTH = 6
CAPTURE_REQUESTS = (1, 2, 3, 4)
CAPTURE_ROWS = tuple(n * VERIFY_WIDTH for n in CAPTURE_REQUESTS)


def supports_vmm_runner(runner) -> bool:
    spec = getattr(runner, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != "dspark" or spec.num_speculative_tokens != VERIFY_WIDTH - 1:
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
        and offload.suffix_experts is None
    )


def supports_vmm_layers(bindings) -> bool:
    if len(bindings) != 40:
        return False
    first = bindings[0]
    if first.num_slots not in (48, 52, 56):
        return False
    if not all(
        b.num_slots == first.num_slots
        and b.num_experts == 384
        and b.top_k == 6
        and _supports_lists(b)
        and b.host_store.prepared
        for b in bindings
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


class VMMGraph:
    """Own graph views, pinned copy plans and scratch residency for one model."""

    def __init__(self, manager, model):
        bindings = list(manager.bindings.values())
        layers = {
            id(layer._expert_offload_binding): layer
            for layer in model.modules()
            if getattr(layer, "_expert_offload_binding", None) is not None
        }
        self.manager = manager
        self.last = bindings[-1]
        self.stats: dict[int, Counter] = {rows: Counter() for rows in CAPTURE_ROWS}
        first = bindings[0]
        torch.npu.synchronize(first.device)
        torch.npu.empty_cache()
        # The model config can carry an unindexed "npu". ACL physical
        # allocations and native tensors must use the actual indexed device.
        device = next(iter(first.resident.values())).device
        logger.info("[VMM] configured=%s resident=%s", first.device, device)
        self.storage = VMMExpertStorage(device)
        self.views: dict = {}
        self.copy_plans: dict = {}
        self.prefill: dict[str, torch.Tensor] = {}
        try:
            self.prefill = self.storage.bind(first.resident, first.num_experts)
            for i, b in enumerate(bindings[:-1]):
                self.views[b] = self.storage.bind(b.resident, b.num_experts, layers[id(b)])
                self.copy_plans[b] = LocalExpertCopyPlan(b.host_store, self.views[b])
                if i % 4 == 3:
                    torch.npu.empty_cache()
            torch.npu.empty_cache()
        except BaseException:
            self.close()
            raise
        logger.info("[VMM] prepared local H2D address tables for %d layers", len(self.copy_plans))
        logger.info(
            "[VMM] layers=%d slots=%d/384 prefill0_alias=True last=buffer1 grain=%d physical=%d",
            len(self.views),
            first.num_slots,
            self.storage.grain,
            self.storage.physical_bytes,
        )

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
        stats = self.stats[rows]
        with torch.npu.stream(stream):
            if b is self.last:
                # The fixed final layer always reads the second full buffer.
                # Keep the Prefill hit, including during repeated Decode steps.
                host_loads = 0
                if pool.owners[1] is not b:
                    host_loads = pool._load(b, 1, stream=stream)
                    stream.synchronize()
                b.record_cache_stats(observed, b.slot_to_expert, host_loads, full_pool=True)
                if n:
                    stats["steps"] += 1
                    if stats["steps"] == 1 or stats["steps"] % 128 == 0:
                        logger.debug("[VMM] replay rows=%d total=%s", rows, dict(stats))
                return
            slots, fill, extra = self.plan(b, selected)
            if extra:
                pool.owners[0] = None
            # Start the borrowed copies while the host prepares the resident descriptors.
            borrowed = tuple((e, b.num_slots + offset) for e, offset in extra)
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
            if defer_observe:
                # Both batches are enqueued. Observe while DMA is running.
                observed = self._observe(b, routes, n)
            if borrowed or fill:
                stream.synchronize()
            b.record_cache_stats(observed, b.slot_to_expert, len(borrowed) + len(fill))
            b.slot_to_expert = slots
            b.mapping.update(slots + tuple(e for e, _ in extra))
            if n:
                stats["fit" if not extra else "wide" if len(selected) > 128 else "borrow"] += 1
                stats["h2d"] += len(borrowed) + len(fill)

    @staticmethod
    def plan(b, selected):
        if len(selected) <= b.num_slots:
            slots, fill = b.plan_expert_loads(selected)
            return slots, fill, ()
        resident, extra = plan_borrow(b.slot_to_expert, selected, lrc=b.lrc)
        return resident.slots, resident.loads, extra
