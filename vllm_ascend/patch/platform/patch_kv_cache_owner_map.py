# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Attach PP cache-group ownership to resolved KV cache configs.

The scheduler receives only one worker's projected config, so it cannot tell
which PP stage owns a group that is empty on that worker. Upstream exposes the
complete worker config list to ``get_kv_cache_configs``; capture the ownership
there and keep it on the config object for the layerwise key builder.
"""

import functools
from collections.abc import Sequence
from typing import Any

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core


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


_OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs
_PATCHED = False


@functools.wraps(_OriginalGetKVCacheConfigs)
def _get_kv_cache_configs(
    vllm_config: Any,
    kv_cache_specs: Any,
    available_memory: Any,
    global_kv_cache_groups: Any,
):
    configs = _OriginalGetKVCacheConfigs(
        vllm_config,
        kv_cache_specs,
        available_memory,
        global_kv_cache_groups,
    )
    attach_group_owner_stages(configs, vllm_config.parallel_config)
    return configs


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    _kv_cache_planning.get_kv_cache_configs = _get_kv_cache_configs
    _engine_core.get_kv_cache_configs = _get_kv_cache_configs


_apply_patch()
