# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU cache fixtures for callers without a ModelRunner or metadata builders."""

from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.utils import AttentionGroup, allocate_kv_cache

from vllm_ascend.core.kv_cache_placement import prepare_kv_cache_placement
from vllm_ascend.worker.v2 import attn_utils


def cache_groups(config, layers, shared=()):
    return [
        AttentionGroup(layers[name].get_attn_backend(), [name], spec, i)
        for i, group in enumerate(config.kv_cache_groups)
        for name, spec in group.kv_cache_specs.items()
        if name not in shared
    ]


def allocate_cache(config, device, layout, kernel_block_sizes):
    runtime = attn_utils.get_current_vllm_config()
    layers = attn_utils.get_layers_from_vllm_config(runtime, attn_utils.AttentionLayerBase)
    shared = (
        get_shared_kv_cache_layers(runtime)
        if getattr(getattr(runtime, "compilation_config", None), "static_forward_context", None) is not None
        else {}
    )
    return attn_utils.allocate_ascend_kv_cache(
        config,
        device,
        layout,
        kernel_block_sizes,
        attn_groups=cache_groups(config, layers, shared),
        shared_layers=shared,
    )


def create_kv_cache_runtime_views(config, backing, groups, kernel_block_sizes, shared, layout=KVCacheLayout.LBNHC):
    """Exercise Core allocation against a fixture's guard-filled byte tensor."""
    pages = allocate_kv_cache(
        prepare_kv_cache_placement(config),
        backing.device,
        layout,
        kernel_block_sizes,
        allocate=lambda size: backing[:size],
    )
    return attn_utils.create_kv_cache_runtime_views(config, pages, groups, kernel_block_sizes, shared, layout)
