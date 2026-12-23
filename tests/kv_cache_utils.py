# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU cache fixtures for callers without a ModelRunner or metadata builders."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu import attn_utils as core_attn
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.core.kv_cache_placement import prepare_kv_cache_placement
from vllm_ascend.patch.worker.patch_model_runner import _init_kv_cache
from vllm_ascend.worker.v2 import attn_utils


def cache_groups(config, layers, shared=()):
    return [
        AttentionGroup(layers[name].get_attn_backend(), [name], spec, i)
        for i, group in enumerate(config.kv_cache_groups)
        for name, spec in group.kv_cache_specs.items()
        if name not in shared
    ]


def _selected_groups(groups, sizes):
    # Stand in for create_metadata_builders on versions returning plain dictionaries.
    for original in groups:
        group = copy(original)
        if group.kernel_block_size is None and group.kv_cache_group_id < len(sizes):
            size = sizes[group.kv_cache_group_id]
            if size != group.kv_cache_spec.block_size:
                group.kernel_block_size = size
        yield group


def allocate_cache(config, device, layout, kernel_block_sizes, *, attn_groups=None, shared_layers=None, context=None):
    runtime = copy(attn_utils.get_current_vllm_config())
    if shared_layers is None:
        shared_layers = (
            core_attn.get_shared_kv_cache_layers(runtime)
            if getattr(getattr(runtime, "compilation_config", None), "static_forward_context", None) is not None
            else {}
        )
    if attn_groups is None:
        layers = attn_utils.get_layers_from_vllm_config(runtime, attn_utils.AttentionLayerBase)
        attn_groups = cache_groups(config, layers, shared_layers)
    runtime.cache_config = copy(getattr(runtime, "cache_config", None)) or SimpleNamespace()
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    runtime.attention_config = SimpleNamespace(hisparse_config=None)
    runner = SimpleNamespace(
        vllm_config=runtime,
        cache_config=runtime.cache_config,
        compilation_config=SimpleNamespace(static_forward_context=context or {}),
        kv_cache_config=config,
        device=device,
        kernel_block_sizes=kernel_block_sizes,
        attn_groups=[list(_selected_groups(attn_groups, kernel_block_sizes))],
        block_tables=None,
    )
    with patch.object(core_attn, "get_shared_kv_cache_layers", return_value=shared_layers):
        return _init_kv_cache(runner, None)


def create_kv_cache_runtime_views(config, backing, groups, kernel_block_sizes, shared, layout=KVCacheLayout.LBNHC):
    """Exercise the Core allocator and the installed binding hook with guard-filled storage."""
    runtime = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout),
    )
    with patch.object(core_attn, "get_shared_kv_cache_layers", return_value=shared):
        return core_attn.init_kv_cache(
            {},
            prepare_kv_cache_placement(config),
            backing.device,
            kernel_block_sizes,
            runtime,
            attn_groups=_selected_groups(groups, kernel_block_sizes),
            allocate=lambda size: backing[:size],
        )
