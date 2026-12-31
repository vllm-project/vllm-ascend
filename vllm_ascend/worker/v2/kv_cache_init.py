# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRv2 runner hooks for aligned allocation and block-copy views."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.core.kv_cache_region import CacheRegion

_init_lock = Lock()


class _ScopedCacheInit:
    """Bridge Core runners without an allocator argument on initialize_kv_cache.

    Only installation and removal touch shared state. Concurrent runners can
    initialize independently and unrelated calls retain Core's allocator.
    """

    def __init__(self, original):
        self.original = original
        self.users = 0
        self.allocator = ContextVar("ascend_cache_allocator", default=None)
        self.skip_hisparse_indexers = ContextVar("ascend_skip_hisparse_indexers", default=False)

    def __call__(self, *args, **kwargs):
        allocate = self.allocator.get()
        if allocate is not None and kwargs.get("allocate") is None:
            kwargs["allocate"] = allocate
        if self.skip_hisparse_indexers.get() and kwargs.get("attn_groups") is not None:
            from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec

            kwargs["attn_groups"] = tuple(
                group
                for group in kwargs["attn_groups"]
                if not isinstance(getattr(group, "kv_cache_spec", None), AscendSFAIndexerCacheSpec)
            )
        return self.original(*args, **kwargs)


# TODO: Drop the scoped override when the runner forwards an allocator for aligned transfers.
@contextmanager
def ascend_kv_cache_init(vllm_model_runner: Any, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, device: Any):
    """Inject aligned allocation into upstream init_kv_cache without altering bindings or connector signatures."""
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import is_hisparse_ascendstore_enabled
    from vllm_ascend.distributed.kv_transfer.utils.utils import allocate_transfer_buffer

    is_hisparse = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
    needs_aligned_transfer = vllm_config.kv_transfer_config is not None and not is_hisparse_ascendstore_enabled(
        vllm_config, kv_cache_config
    )
    if not needs_aligned_transfer and not is_hisparse:
        yield
        return

    allocate = None
    if needs_aligned_transfer:

        def allocate(size):
            return allocate_transfer_buffer(size, KV_CACHE_BUFFER_ALIGNMENT, device)

    with _init_lock:
        init = vllm_model_runner.init_kv_cache
        if not isinstance(init, _ScopedCacheInit):
            init = _ScopedCacheInit(init)
            vllm_model_runner.init_kv_cache = init
        init.users += 1
    alloc_token = init.allocator.set(allocate)
    indexer_token = init.skip_hisparse_indexers.set(is_hisparse)
    try:
        yield
    finally:
        init.skip_hisparse_indexers.reset(indexer_token)
        init.allocator.reset(alloc_token)
        with _init_lock:
            init.users -= 1
            if init.users == 0 and vllm_model_runner.init_kv_cache is init:
                vllm_model_runner.init_kv_cache = init.original


def _page_slot_region(page: torch.Tensor) -> CacheRegion:
    start = page.data_ptr()
    if page.ndim and page.numel():
        return CacheRegion(page.device, start, start + page.shape[0] * page.stride(0) * page.element_size())
    return CacheRegion.of(page)


def resolve_copy_pages_by_allocation(
    pages: list[torch.Tensor],
    manager_pages: dict[str, torch.Tensor],
    by_layer: dict[str, tuple[torch.Tensor, ...]],
    num_blocks: int | None,
) -> list[torch.Tensor]:
    """Match dense aliases by their device byte range, not Python tensor identity.

    Core may expose different kernel and manager block counts. Equal plane
    boundaries on the same byte range permit one copy per physical plane.
    """
    from vllm_ascend.attention.kv_cache_binding import planes_match_page

    by_span: dict[CacheRegion, tuple[str, tuple[torch.Tensor, ...]]] = {}
    for name, planes in by_layer.items():
        manager = manager_pages.get(name)
        if not isinstance(manager, torch.Tensor) or not planes_match_page(planes, manager):
            raise RuntimeError(f"Missing or stale manager page for block-copy views of {name}.")
        if num_blocks and any(not t.ndim or t.shape[0] % num_blocks for t in planes):
            raise RuntimeError(f"Incompatible block-copy geometry for {name} and {num_blocks} manager blocks.")
        key = _page_slot_region(manager)
        owner, previous = by_span.setdefault(key, (name, planes))
        if tuple(t.nbytes for t in previous) != tuple(t.nbytes for t in planes):
            raise RuntimeError(f"Conflicting block-copy planes for {owner} and {name}.")

    result = []
    matched = set()
    for page in pages:
        key = _page_slot_region(page)
        if key not in by_span:
            result.append(page)
            continue
        name, planes = by_span[key]
        if not planes_match_page(planes, page):
            raise RuntimeError(f"Incompatible runner page for block-copy views of {name}.")
        if key not in matched:
            result.extend(planes)
            matched.add(key)
    missing = sorted(name for name in by_layer if _page_slot_region(manager_pages[name]) not in matched)
    if missing:
        raise RuntimeError(f"Missing runner pages for block-copy views of {missing}.")
    return result


def sync_contiguous_plane_copy_views(runner: Any) -> None:
    """Publish copy views atomically and release temporary bindings even on failure."""
    by_layer = getattr(getattr(runner, "model_state", None), "_block_copy_views", None)
    if not by_layer:
        return
    try:
        manager_pages = getattr(runner, "kv_caches_by_layer", None)
        if not manager_pages:
            raise RuntimeError(f"Missing runner.kv_caches_by_layer for block-copy views of {sorted(by_layer)}.")
        blocks = getattr(getattr(runner, "kv_cache_config", None), "num_blocks", None)
        runner.kv_caches = resolve_copy_pages_by_allocation(
            getattr(runner, "kv_caches", []), manager_pages, by_layer, blocks
        )
    finally:
        by_layer.clear()
