# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default scheduling strategies with offload-aware local prefix adoption."""

from typing import TYPE_CHECKING

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

if TYPE_CHECKING:
    from vllm.v1.request import Request


class LayerwiseOffloadSchedulerMixin:
    supports_layerwise_offload_prefix = True

    def _get_local_prefix_cache_hit(self, request: "Request", max_cache_hit_length: int | None = None):
        params = getattr(request, "kv_transfer_params", None)
        start = (
            params.get("retained_window_start") if isinstance(params, dict) and params.get("do_remote_decode") else None
        )
        if type(start) is int and start >= 0:
            # A hit at the advertised boundary supplies the history needed
            # there. Prefill produces the remaining requested Window pages.
            max_cache_hit_length = start if max_cache_hit_length is None else min(max_cache_hit_length, start)
        prepare = getattr(type(self.connector), "get_local_cache_hit_limit", None)
        limit = prepare(self.connector, request, max_cache_hit_length) if prepare is not None else None
        if limit is None:
            return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        # Re-query all groups at the safe endpoint: slicing an older SWA block
        # table cannot recreate the pages required by its earlier window.
        blocks, num_local, shared_boundary = self.kv_cache_manager.get_computed_blocks(request, limit)
        return blocks, num_local, shared_boundary, False


class LayerwiseOffloadScheduler(LayerwiseOffloadSchedulerMixin, Scheduler):
    pass


class LayerwiseOffloadAsyncScheduler(LayerwiseOffloadSchedulerMixin, AsyncScheduler):
    pass
