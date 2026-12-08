# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Attach PP cache-group ownership to resolved KV cache configs.

The scheduler receives only one worker's projected config, so it cannot tell
which PP stage owns a group that is empty on that worker. Upstream exposes the
complete worker config list to ``get_kv_cache_configs``; capture the ownership
there and keep it on the config object for the layerwise key builder.
"""

import functools

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core

from vllm_ascend.core.kv_cache_owner_map import attach_group_owner_stages

_OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs
_PATCHED = False


@functools.wraps(_OriginalGetKVCacheConfigs)
def _get_kv_cache_configs(*args, **kwargs):
    configs = _OriginalGetKVCacheConfigs(*args, **kwargs)
    vllm_config = kwargs.get("vllm_config", args[0] if args else None)
    if vllm_config is not None:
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
