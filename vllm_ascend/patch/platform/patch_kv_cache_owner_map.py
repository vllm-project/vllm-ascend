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
import vllm.v1.core.kv_cache_utils as _kv_cache_utils
import vllm.v1.engine.core as _engine_core
from vllm.utils.math_utils import cdiv

from vllm_ascend.core.dspark_block_pool import DSparkWindowManager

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


_OriginalPlanKVCache = _kv_cache_planning.plan_kv_cache
_original_memory = _kv_cache_planning._max_memory_usage_bytes_from_groups
_original_concurrency = _kv_cache_utils.get_max_concurrency_for_kv_cache_config
_PATCHED = False


def _pool_demands(config, groups):
    # TODO: Retire both aggregation hooks once core knows about independent
    # device pools. A group's own maximum must stay in its local block units.
    draft = next((g for g in groups if getattr(g, "manager_cls", None) is DSparkWindowManager), None)
    if draft is None:
        return None
    target = sum(g.max_allocated_blocks_per_request(config) for g in groups if g is not draft)
    return draft, target, draft.max_allocated_blocks_per_request(config)


@functools.wraps(_original_memory)
def _max_memory_usage_bytes_from_groups(builder, vllm_config, kv_cache_groups):
    demands = _pool_demands(vllm_config, kv_cache_groups)
    if demands is None:
        return _original_memory(builder, vllm_config, kv_cache_groups)
    draft, primary, window = demands
    slots = max(primary, cdiv(window * 100, draft.draft_pool_percent))
    return slots * _kv_cache_planning._pool_bytes_per_block_from_builder(builder, vllm_config, kv_cache_groups)


@functools.wraps(_original_concurrency)
def _get_max_concurrency(vllm_config, kv_cache_config):
    demands = _pool_demands(vllm_config, kv_cache_config.kv_cache_groups)
    if demands is None:
        return _original_concurrency(vllm_config, kv_cache_config)
    draft, primary, window = demands
    blocks = kv_cache_config.num_blocks
    return min(blocks / primary, draft.draft_blocks(blocks) / window)


@functools.wraps(_OriginalPlanKVCache)
def _plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    # The builder sees the groups but not the profiled memory. Set the split
    # here so the scheduler and every projected worker inherit the same ratio.
    # TODO: Move this into the builder when vLLM exposes a pre-projection memory hook.
    from vllm_ascend.core.kv_cache_config_builder import plan_dspark_decode_pools

    global_kv_cache_groups = plan_dspark_decode_pools(vllm_config, available_memory, global_kv_cache_groups)
    scheduler_config, worker_configs = _OriginalPlanKVCache(
        vllm_config, layer_configs, available_memory, global_kv_cache_groups
    )
    _carry_scheduler_annotations(scheduler_config, worker_configs)
    return scheduler_config, worker_configs


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    _kv_cache_planning.plan_kv_cache = _plan_kv_cache
    _kv_cache_planning._max_memory_usage_bytes_from_groups = _max_memory_usage_bytes_from_groups
    _kv_cache_utils.get_max_concurrency_for_kv_cache_config = _get_max_concurrency
    _engine_core.plan_kv_cache = _plan_kv_cache


_apply_patch()
