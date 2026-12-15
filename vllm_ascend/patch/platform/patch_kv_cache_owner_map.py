# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Attach PP cache-group ownership to resolved KV cache configs.

The scheduler receives only the scheduler's config, and worker configs are
projected per PP stage, so it cannot tell which PP stage owns a group that is
empty on a worker. Upstream exposes the complete worker config list while
planning (``get_kv_cache_configs`` on v0.34.0, ``plan_kv_cache`` on main);
capture the ownership there and keep it on the config object for the layerwise
key builder.
"""

import functools
from collections.abc import Sequence
from typing import Any

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core

from vllm_ascend.utils import vllm_version_is


def collect_group_owner_stages(
    kv_cache_configs: Sequence[Any],
    parallel_config: Any,
) -> dict[int, tuple[int, ...]]:
    """Return the PP stages that own each projected KV cache group.

    ``kv_cache_configs`` follows worker rank order. A cache group can be absent
    on a stage because the model has a global-only layer (for example, a PLE
    state or a draft-only cache), not only because the partition is invalid.
    The scheduler only receives the first worker config, so this ownership must
    be captured while every worker config is still available. A list may contain
    repeated complete model worlds (for example, external DP), but a partial
    PP cycle is rejected rather than wrapped onto the wrong stage.
    """
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1))
    if pp_size <= 1 or not kv_cache_configs:
        return {}
    stage_size = int(getattr(parallel_config, "tensor_parallel_size", 1)) * int(
        getattr(parallel_config, "prefill_context_parallel_size", 1)
    )
    cycle_size = pp_size * stage_size
    if stage_size <= 0 or len(kv_cache_configs) % cycle_size:
        return {}
    num_groups = len(kv_cache_configs[0].kv_cache_groups)
    if any(len(config.kv_cache_groups) != num_groups for config in kv_cache_configs):
        return {}
    owners: dict[int, list[int]] = {}
    for index, config in enumerate(kv_cache_configs):
        stage = (index // stage_size) % pp_size
        for group_id, group in enumerate(config.kv_cache_groups):
            if group.layer_names and stage not in owners.setdefault(group_id, []):
                owners[group_id].append(stage)
    return {group_id: tuple(stages) for group_id, stages in owners.items()}


def attach_group_owner_stages(
    kv_cache_configs: Sequence[Any],
    parallel_config: Any,
) -> None:
    """Attach the PP owner map to every resolved worker cache config."""
    owner_stages = collect_group_owner_stages(kv_cache_configs, parallel_config)
    for config in kv_cache_configs:
        config.pp_group_owner_stages = owner_stages


_PATCHED = False

if vllm_version_is("0.34.0"):
    _OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs

    @functools.wraps(_OriginalGetKVCacheConfigs)
    def _get_kv_cache_configs(vllm_config: Any, *args: Any, **kwargs: Any):
        # v0.34.0 returns one config per worker.
        configs = _OriginalGetKVCacheConfigs(vllm_config, *args, **kwargs)
        attach_group_owner_stages(configs, vllm_config.parallel_config)
        return configs

else:
    _OriginalPlanKVCache = _kv_cache_planning.plan_kv_cache

    @functools.wraps(_OriginalPlanKVCache)
    def _plan_kv_cache(vllm_config: Any, *args: Any, **kwargs: Any):
        # main returns (scheduler_config, worker_configs); ownership is only
        # meaningful for the worker list, then the scheduler shares it.
        scheduler_config, worker_configs = _OriginalPlanKVCache(vllm_config, *args, **kwargs)
        attach_group_owner_stages(worker_configs, vllm_config.parallel_config)
        if worker_configs:
            scheduler_config.pp_group_owner_stages = worker_configs[0].pp_group_owner_stages
        return scheduler_config, worker_configs


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    if vllm_version_is("0.34.0"):
        _kv_cache_planning.get_kv_cache_configs = _get_kv_cache_configs
        _engine_core.get_kv_cache_configs = _get_kv_cache_configs
    else:
        _kv_cache_planning.plan_kv_cache = _plan_kv_cache
        _engine_core.plan_kv_cache = _plan_kv_cache


_apply_patch()
