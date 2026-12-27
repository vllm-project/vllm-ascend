# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Carry Ascend annotations onto the scheduler KV cache config.

v0.36.0 and vLLM main expose ``plan_kv_cache``, which returns
``(scheduler_config, worker_configs)`` and builds the scheduler config from
scratch. The scheduler config therefore loses the annotations the Ascend
builder stamps on the worker configs (dspark group ids and the transfer
config); re-apply them here so the scheduler side keeps the builder's
contract. The builder records the fields it wants forwarded in its own
``scheduler_metadata_fields`` attribute (an empty tuple disables forwarding,
as on the QSA HiSparse path); the explicit list below is the fallback for
configs built without it.
"""

import functools
from collections.abc import Sequence
from typing import Any

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core

# Both supported lanes build the scheduler config from scratch inside
# plan_kv_cache, so the Ascend annotations stamped on the worker configs are
# not carried over; re-apply them here. Ascend's builder sets
# ``scheduler_metadata_fields`` on the config it returns; use it when present
# and fall back to this list for configs that bypass the builder.
_SCHEDULER_ANNOTATIONS = (
    "kv_transfer_config",
    "dspark_context_group_ids",
    "dspark_draft_only_group_ids",
)


def _carry_scheduler_annotations(
    scheduler_config: Any,
    worker_configs: Sequence[Any],
) -> None:
    """Copy Ascend-stamped annotations from the first worker to the scheduler.

    Without this the Ascend scheduler loses the draft-only group ids, the
    context group ids and the transfer config.
    """
    if not worker_configs:
        return
    source = worker_configs[0]
    names = getattr(source, "scheduler_metadata_fields", _SCHEDULER_ANNOTATIONS)
    missing = object()
    for name in names:
        value = getattr(source, name, missing)
        if value is not missing:
            setattr(scheduler_config, name, value)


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


if vllm_version_is("0.35.0"):
    _OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs

    @functools.wraps(_OriginalGetKVCacheConfigs)
    def _get_kv_cache_configs(vllm_config: Any, *args: Any, **kwargs: Any):
        configs = _OriginalGetKVCacheConfigs(vllm_config, *args, **kwargs)
        attach_group_owner_stages(configs, vllm_config.parallel_config)
        _share_layerwise_reuse_state(configs)
        return configs

@functools.wraps(_OriginalPlanKVCache)
def _plan_kv_cache(vllm_config: Any, *args: Any, **kwargs: Any):
    scheduler_config, worker_configs = _OriginalPlanKVCache(vllm_config, *args, **kwargs)
    _carry_scheduler_annotations(scheduler_config, worker_configs)
    return scheduler_config, worker_configs

    def _plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
        from vllm.v1.core.kv_cache_planning import plan_kv_cache

        scheduler, workers = plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
        # Core builds a separate, tensor-free scheduler config.
        worker = workers[0]
        for field in worker.scheduler_metadata_fields:
            setattr(scheduler, field, getattr(worker, field))
        _share_layerwise_reuse_state(workers, scheduler)
        return scheduler, workers

def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    _kv_cache_planning.plan_kv_cache = _plan_kv_cache
    _engine_core.plan_kv_cache = _plan_kv_cache


_apply_patch()
