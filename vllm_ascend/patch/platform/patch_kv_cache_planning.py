# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Forward scheduler annotations and share the layerwise reuse decision across stages."""

from collections.abc import Sequence
from typing import Any

import vllm.v1.engine.core as _engine_core


def _share_layerwise_reuse_state(workers: Sequence[Any], scheduler: Any = None) -> None:
    """All stages must use the same snapshot protocol, even those with resident KV."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
        get_layerwise_reuse_backing_bytes,
    )

    enabled = any(get_layerwise_reuse_backing_bytes(worker) is not None for worker in workers)
    for worker in workers:
        worker.layerwise_reuse_enabled = enabled
    if scheduler is not None:
        scheduler.layerwise_reuse_enabled = enabled


def _plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    from vllm.v1.core.kv_cache_planning import plan_kv_cache

    scheduler, workers = plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
    # Core builds a separate, tensor-free scheduler config.
    worker = workers[0]
    for field in worker.scheduler_metadata_fields:
        setattr(scheduler, field, getattr(worker, field))
    _share_layerwise_reuse_state(workers, scheduler)
    return scheduler, workers


# TODO: Remove when Core propagates scheduler annotations and coordinates
# layerwise reuse across pipeline stages without a planning wrapper.
_engine_core.plan_kv_cache = _plan_kv_cache
