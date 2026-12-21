# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request


class LayerwiseOffloadScheduler(Scheduler):
    supports_layerwise_offload_prefix = True

    def _get_local_prefix_cache_hit(self, request: Request, max_cache_hit_length: int | None = None):
        prepare = getattr(self.connector, "get_local_cache_hit_limit", None)
        limit = prepare(request, max_cache_hit_length) if prepare else None
        if limit is None:
            return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        # Re-query SWA groups at the recoverable endpoint, never slice a later window.
        return (*self.kv_cache_manager.get_computed_blocks(request, limit), False)


class LayerwiseOffloadAsyncScheduler(AsyncScheduler, LayerwiseOffloadScheduler):
    pass
