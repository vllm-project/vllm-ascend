# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace as NS

import torch

from vllm_ascend.models.qwen4_exp import hisparse_import
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat


def test_pull_skips_cold_pages_and_invalidates_only_the_reused_slot(monkeypatch):
    # C4 keeps two pages per block. The six middle pages stay on Host.
    layer = NS(qsa_kv_format=QSAKVCacheFormat.MXFP4_C4, _qsa_cold_range=(2, 8), _qsa_lru_groups=32)
    config = NS(compilation_config=NS(static_forward_context={"a": layer, "b": layer}))
    caches = [
        NS(
            view=NS(cache=torch.empty(8)),
            runtime=NS(device_group_index=i, host_pool=NS()),
            lane=i,
            queue=torch.full((3, 32), 42),
            host=torch.arange(12),
            device=torch.zeros(48, dtype=torch.long),
        )
        for i in range(2)
    ]
    worker = NS(
        vllm_config=config,
        cache_layer_names=("a", "b"),
        cache_handles=caches,
        host_num_blocks=12,
        residency=torch.empty(2, 3, 16),
        request_state_indices=torch.tensor([2, 0]),
    )

    def refill(host, pages, src, dst, start, end, stats):
        pages[dst] = host[src]

    monkeypatch.setattr(hisparse_import, "get_offload_views", lambda layer, cache: cache)
    monkeypatch.setattr(hisparse_import, "qsa_refill_pages", refill)
    host_ids = (4, 7, 3, 2, 5, 8, 6, 10, 1, 9)
    imports = {"new": (host_ids, ((2, 5, 1), (3, 6, 2)))}
    hisparse_import.restore_qsa_imports(worker, imports, ["other", "new"])

    for i, cache in enumerate(caches):
        assert cache.queue[0].eq(0).all() and cache.queue[1:].eq(42).all()
        assert cache.device.count_nonzero() == 4
        assert cache.device[torch.tensor([12, 15, 6, 9]) + i * 7].tolist() == [4, 7, 1, 9]
