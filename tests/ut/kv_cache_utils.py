# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.patch.worker.patch_attn_utils import init_kv_cache_ascend
from vllm_ascend.worker.utils import resolve_bound_kv_caches


def ensure_test_layer_bind(layer: Any, spec: Any) -> Any:
    """Attach an upstream-equivalent bind_kv_cache hook to minimal test stubs."""
    if not hasattr(layer, "bind_kv_cache"):
        if isinstance(spec, MambaSpec):
            layer.bind_kv_cache = lambda kv_cache, s=spec, obj=layer: setattr(obj, "kv_cache", s.split_states(kv_cache))
        else:
            layer.bind_kv_cache = lambda kv_cache, obj=layer: setattr(obj, "kv_cache", kv_cache)
    return layer


def allocate_and_bind_kv_caches(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int] | None,
    forward_context: dict[str, Any],
    vllm_config: Any | None = None,
    attn_groups: list[AttentionGroup] = (),
    *,
    allocate: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Run Ascend's production init_kv_cache_ascend path (allocate + bind).

    Returns ``(raw_kv_caches, bound_kv_caches)`` where ``raw_kv_caches`` is the
    upstream ``KVCacheViews`` (or dict on v0.36.0) and ``bound_kv_caches`` maps
    each layer name to its bound runtime view in ``forward_context``.
    """
    specs = {
        name: spec
        for group in kv_cache_config.kv_cache_groups
        for name, spec in get_group_layer_layouts(group).items()
    }
    for name, layer in forward_context.items():
        if name in specs:
            ensure_test_layer_bind(layer, specs[name])
        elif (target := getattr(layer, "kv_sharing_target_layer_name", None)) and target in specs:
            ensure_test_layer_bind(layer, specs[target])

    if vllm_config is None:
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout),
            attention_config=SimpleNamespace(hisparse_config=None),
            compilation_config=SimpleNamespace(static_forward_context=forward_context),
        )
        layout_ctx: Any = nullcontext()
        ctx_patch: Any = nullcontext()
        attn_ctx: Any = nullcontext()
    else:
        cache_config = getattr(vllm_config, "cache_config", None)
        if cache_config is None:
            vllm_config.cache_config = SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout)
            layout_ctx = nullcontext()
        elif hasattr(cache_config, "get_resolved_kv_cache_layout"):
            layout_ctx = patch.object(cache_config, "get_resolved_kv_cache_layout", return_value=layout)
        else:
            cache_config.get_resolved_kv_cache_layout = lambda: layout
            layout_ctx = nullcontext()
        comp_config = getattr(vllm_config, "compilation_config", None)
        if comp_config is None:
            vllm_config.compilation_config = SimpleNamespace(static_forward_context=forward_context)
            ctx_patch = nullcontext()
        else:
            ctx_patch = patch.object(comp_config, "static_forward_context", forward_context, create=True)
        attn_config = getattr(vllm_config, "attention_config", None)
        if attn_config is None:
            attn_ctx = patch.object(
                vllm_config, "attention_config", SimpleNamespace(hisparse_config=None), create=True
            )
        elif not hasattr(attn_config, "hisparse_config"):
            attn_ctx = patch.object(attn_config, "hisparse_config", None, create=True)
        else:
            attn_ctx = nullcontext()

    with layout_ctx, ctx_patch, attn_ctx:
        raw_caches = init_kv_cache_ascend(
            forward_context,
            kv_cache_config,
            device,
            kernel_block_sizes,
            vllm_config,
            attn_groups=attn_groups,
            allocate=allocate,
        )
        bound_caches = resolve_bound_kv_caches(raw_caches, vllm_config, kv_cache_config)
    return raw_caches, bound_caches
