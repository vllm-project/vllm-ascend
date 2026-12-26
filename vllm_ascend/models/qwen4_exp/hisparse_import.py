# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Seed native QSA device pages once when a decode worker admits a remote prompt."""

from itertools import chain

import torch

from vllm_ascend.models.qwen4_exp.cache_config import QSA_COLD_PAGES_PER_BLOCK as LANES
from vllm_ascend.models.qwen4_exp.hisparse_offload import get_offload_views, mapped_qsa_pages
from vllm_ascend.models.qwen4_exp.hisparse_resident import resident_qsa_pages
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, REFILL_STATS_SIZE
from vllm_ascend.ops.triton.qwen4_exp.qsa_residency import qsa_refill_pages

from .hisparse_scheduler import QSADeviceManager


def _resident_transfers(
    imports, policy: QSADeviceManager.Params, host_capacity: int, device_capacity: int, num_groups: int
) -> tuple[list[int], list[list[int]]]:
    """Translate complete logical prefixes to the permanent pages used by GBSA."""
    start, end, packing = policy.cold_start, policy.cold_end, policy.resident_packing
    stride = LANES if end else packing
    sources: list[int] = []
    bases: list[list[int]] = [[] for _ in range(num_groups)]
    for req_id, (host, groups) in imports.items():
        required = policy.physical_pages(len(host) * GBSA_PAGE_SIZE)
        if len(groups) != num_groups or any(len(blocks) != required for blocks in groups):
            raise ValueError(f"QSA import has inconsistent Host and device coverage for {req_id}")
        if any(not 0 < block < host_capacity for block in host) or any(
            not 0 < block < device_capacity for blocks in groups for block in blocks
        ):
            raise ValueError(f"QSA import has an invalid page ID for {req_id}")
        # Even the last partial page contains computed KV. A cold partial page
        # is restored by prepare_offload immediately before the next write.
        for page in chain(range(min(start, len(host))), range(end, len(host))):
            cold = 0 if page < start else end - start
            block, bank = divmod(page - cold, packing)
            sources.append(host[page])
            for base, blocks in zip(bases, groups, strict=True):
                base.append(blocks[block + cold // LANES] * stride + bank * (stride // packing))
    return sources, bases


def restore_qsa_imports(
    worker,
    imports: dict[str, tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]],
    request_ids: list[str],
) -> None:
    """Run on the forward stream before graph replay. The Host pool already owns the four native planes."""
    rows = [i for i, req_id in enumerate(request_ids) if req_id in imports]
    if len(rows) != len(imports):
        raise RuntimeError("HiSparse QSA imports must belong to the current batch")
    context = worker.vllm_config.compilation_config.static_forward_context
    first = context[worker.cache_layer_names[0]]
    start, end = getattr(first, "_qsa_cold_range", (0, 0))
    packing = first.qsa_kv_format.resident_packing
    policy = QSADeviceManager.Params(cold_start=start, cold_end=end, resident_packing=packing)
    cache = worker.cache_handles[0]
    sources, bases = _resident_transfers(
        imports, policy, worker.host_num_blocks, cache.view.cache.size(0), worker.residency.size(0)
    )
    device = cache.view.cache.device

    # A reused scheduler slot can retain LRU hits for another request, even
    # when the first decode starts past the cold range and skips prefill.
    states = None
    if getattr(first, "_qsa_lru_groups", 0):
        indices = torch.tensor(rows, dtype=torch.long, device="cpu", pin_memory=device.type == "npu")
        states = worker.request_state_indices.index_select(0, indices.to(device, non_blocking=True)).long()

    if sources:
        plan = torch.tensor([sources, *bases], dtype=torch.int32, device="cpu", pin_memory=device.type == "npu")
        plan = plan.to(device, non_blocking=True)
        src, dst = plan[:1], plan[1:, None, :]
        if end:
            dst = dst + torch.arange(LANES // packing, device=device, dtype=torch.int32)[None, :, None]
        # Keep one-time admission traffic separate from steady-state cold misses.
        pool = cache.runtime.host_pool
        stats = getattr(pool, "_qsa_import_stats", None)
        if stats is None:
            stats = pool._qsa_import_stats = torch.zeros(REFILL_STATS_SIZE, device=device, dtype=torch.int64)

    for name, cache in zip(worker.cache_layer_names, worker.cache_handles, strict=True):
        layer = context[name]
        if end:
            views = get_offload_views(layer, cache)
            if states is not None:
                views.queue.index_fill_(0, states, 0)
            host, pages, lane = views.host, views.device, views.lane
        else:
            pages = resident_qsa_pages(layer, cache.view.cache)
            host, lane = mapped_qsa_pages(cache, pages.size(-1)), 0
        if sources:
            target = dst[cache.runtime.device_group_index, lane : lane + 1]
            qsa_refill_pages(host, pages, src, target, 0, len(sources), stats)
