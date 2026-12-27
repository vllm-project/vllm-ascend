# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRv2 runner hooks for aligned allocation and block-copy views."""

from contextlib import contextmanager
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig


@contextmanager
def ascend_kv_cache_init(vllm_model_runner: Any, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, device: Any):
    """Inject aligned allocation into upstream init_kv_cache without altering bindings or connector signatures."""
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import is_hisparse_ascendstore_enabled
    from vllm_ascend.distributed.kv_transfer.utils.utils import allocate_transfer_buffer

    needs_aligned_transfer = vllm_config.kv_transfer_config is not None and not is_hisparse_ascendstore_enabled(
        vllm_config, kv_cache_config
    )
    if not needs_aligned_transfer:
        yield
        return
    original_init = vllm_model_runner.init_kv_cache

    def _init_with_aligned_alloc(*args, allocate=None, **kwargs):
        if allocate is None:
            allocate = lambda size: allocate_transfer_buffer(size, KV_CACHE_BUFFER_ALIGNMENT, device)
        return original_init(*args, allocate=allocate, **kwargs)

    vllm_model_runner.init_kv_cache = _init_with_aligned_alloc
    try:
        yield
    finally:
        vllm_model_runner.init_kv_cache = original_init


def sync_contiguous_plane_copy_views(runner: Any) -> None:
    """Replace flat pages in runner.kv_caches with explicitly recorded block-copy views."""
    by_layer = getattr(getattr(runner, "model_state", None), "_block_copy_views", None)
    if not by_layer or not hasattr(runner, "kv_caches"):
        return
    kv_caches_by_layer = getattr(runner, "kv_caches_by_layer", None)
    if not kv_caches_by_layer:
        names = sorted(by_layer)
        by_layer.clear()
        raise RuntimeError(f"Missing runner.kv_caches_by_layer while resolving block-copy views for {names}.")
    missing = sorted(name for name in by_layer if name not in kv_caches_by_layer)
    if missing:
        by_layer.clear()
        raise RuntimeError(f"Missing manager pages for block-copy view layers: {missing}.")
    by_id: dict[int, tuple[torch.Tensor, ...]] = {}
    for name, views in by_layer.items():
        by_id.setdefault(id(kv_caches_by_layer[name]), views)
    runner.kv_caches = [t for page in runner.kv_caches for t in by_id.get(id(page), (page,))]
    # The runner now owns the views. Do not retain them after cache teardown.
    by_layer.clear()
