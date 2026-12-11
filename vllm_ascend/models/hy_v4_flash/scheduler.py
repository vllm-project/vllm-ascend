# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Local full-attention hits for a verified HY4 sliding-window handoff."""

from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager


class _MooncakePrefixLookup(Scheduler):
    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        manager = self.kv_cache_manager
        coordinator = manager.coordinator
        restore = getattr(self.connector, "can_restore_sliding_window", None)
        if not (isinstance(coordinator, HybridKVCacheCoordinator) and restore and restore(request)):
            return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        if not manager.prefix_cache_lookup_enabled(request):
            return manager.empty_kv_cache_blocks, 0, 0, False

        groups = manager.kv_cache_config.kv_cache_groups
        blocks, hits = coordinator.find_longest_cache_hit_per_group(
            request.block_hashes, request.get_max_cache_hit_length(max_cache_hit_length), request.num_tokens
        )
        boundary = min(
            hit for group, hit in zip(groups, hits, strict=True) if group.manager_cls is FullAttentionManager
        )
        boundary -= boundary % coordinator.scheduler_block_size
        # Mooncake restores the final sliding window from P. Drop partial
        # local windows so the allocator cannot retain interior null pages.
        local = tuple(
            pages[: boundary // group.block_size] if group.manager_cls is FullAttentionManager else []
            for group, pages in zip(groups, blocks, strict=True)
        )
        return manager.create_kv_cache_blocks(local), boundary, 0, boundary > 0


class FlashPDScheduler(_MooncakePrefixLookup, Scheduler):
    pass


class FlashPDAsyncScheduler(_MooncakePrefixLookup, AsyncScheduler):
    pass
