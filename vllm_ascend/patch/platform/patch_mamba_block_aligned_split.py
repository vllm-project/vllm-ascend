# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep Mamba prefill checkpoints aligned with a sharded KPool page.

The scheduler's generic split helper reads ``Scheduler.cache_config.block_size``
for the checkpoint grid.  GLM KPool uses a smaller logical hash block while a
layerwise MemCache restore requires one complete DCP page.  Scope the override
to that helper call and expose the effective size through a read-only proxy so
the original ``CacheConfig`` and its worker metadata remain unchanged.
"""

from __future__ import annotations

from functools import wraps

from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_layerwise_offload_config,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)


class _SchedulerCacheConfigView:
    """Read-through cache config with a call-local checkpoint block size."""

    def __init__(self, config, block_size: int) -> None:
        self._config = config
        self.block_size = block_size

    def __getattr__(self, name):
        return getattr(self._config, name)


def _requires_full_dcp_page_checkpoints(scheduler: Scheduler) -> bool:
    cache = scheduler.kv_cache_config
    return (
        scheduler.dcp_world_size > 1
        and getattr(cache, "requires_full_dcp_page_checkpoints", False)
        and get_layerwise_reuse_backing_bytes(cache) is not None
        and (
            (store := get_layerwise_offload_config(getattr(cache, "kv_transfer_config", None))) is not None
            and store.get("backend") == "memcache"
        )
    )


_native_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split


@wraps(_native_mamba_block_aligned_split)
def _mamba_block_aligned_split(self: Scheduler, *args, **kwargs):
    if not _requires_full_dcp_page_checkpoints(self):
        return _native_mamba_block_aligned_split(self, *args, **kwargs)

    # The native helper only reads cache_config. Keep the real object and its
    # block_size untouched while selecting the effective full-page grid.
    original = self.cache_config
    self.cache_config = _SchedulerCacheConfigView(original, self.block_size)
    try:
        return _native_mamba_block_aligned_split(self, *args, **kwargs)
    finally:
        self.cache_config = original


Scheduler._mamba_block_aligned_split = _mamba_block_aligned_split
