# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU cache fixtures for callers without a ModelRunner or metadata builders."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import get_current_vllm_config, get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu import attn_utils as core_attn
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.kv_cache_binding import bind_ascend_kv_caches, resolve_connector_kv_caches
from vllm_ascend.distributed.kv_transfer.utils import utils as transfer_utils
from vllm_ascend.worker.v2 import attn_metadata as metadata_ops


def bind_cache(backend, spec, page, *, layout=None):
    """Exercise the production binding on a layer using Core's default storage."""
    layer = SimpleNamespace(kv_cache=page)
    layer.bind_kv_cache = AttentionLayerBase.bind_kv_cache.__get__(layer)
    config = SimpleNamespace(kv_cache_layout=layout) if layout is not None else None
    backend.bind_kv_cache(layer, page, spec, config)
    return layer.kv_cache


def get_kv_cache_layer_configs(config):
    """Run Core collection against the lightweight layer doubles used by CPU fixtures."""
    layers = get_layers_from_vllm_config(config, AttentionLayerBase)
    for layer in layers.values():
        if not hasattr(layer, "kv_sharing_target_layer_name"):
            layer.kv_sharing_target_layer_name = None
    if not hasattr(getattr(config, "attention_config", None), "hisparse_config"):
        config = copy(config)
        config.attention_config = copy(getattr(config, "attention_config", None)) or SimpleNamespace()
        config.attention_config.hisparse_config = None
    compilation = copy(getattr(config, "compilation_config", None)) or SimpleNamespace()
    compilation.static_forward_context = layers
    with (
        patch.object(config, "compilation_config", compilation, create=True),
        patch.object(core_attn, "get_layers_from_vllm_config", return_value=layers),
    ):
        return metadata_ops.adapt_kv_cache_layer_configs(config, core_attn.get_kv_cache_layer_configs(config))


def get_kv_cache_spec(config):
    return {name: layer.spec for name, layer in get_kv_cache_layer_configs(config).items()}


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


def patch_cache_allocator(monkeypatch, allocate, *, transfer=False):
    """Observe either Core's ordinary buffer or Ascend's transfer-aligned allocation."""
    if transfer:
        monkeypatch.setattr(transfer_utils, "allocate_transfer_buffer", allocate)
        return
    monkeypatch.setattr(
        "vllm.v1.worker.utils._allocate_kv_cache_buffer", lambda size, device: allocate(size, 1, device)
    )


def allocate_cache(
    config,
    device,
    layout,
    kernel_block_sizes,
    *,
    attn_groups=None,
    shared_layers=None,
    context=None,
    allocate=None,
    layer_overrides=None,
):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
        get_layerwise_reuse_layout,
    )
    from vllm_ascend.worker.kv_cache_placement import expand_layerwise_aliases

    runtime = copy(get_current_vllm_config()) if allocate is None else SimpleNamespace(kv_transfer_config=None)
    if shared_layers is None:
        shared_layers = (
            core_attn.get_shared_kv_cache_layers(runtime)
            if getattr(getattr(runtime, "compilation_config", None), "static_forward_context", None) is not None
            else {}
        )
    if attn_groups is None:
        layers = get_layers_from_vllm_config(runtime, AttentionLayerBase)
        attn_groups = cache_groups(config, layers, shared_layers)
    runtime.cache_config = copy(getattr(runtime, "cache_config", None)) or SimpleNamespace()
    # Mirror the final layout assignment in Core planning for hand-built plans.
    config = copy(config)
    config.kv_cache_layout = layout
    if get_layerwise_reuse_layout(config) is not None:
        config.kv_cache_tensors = expand_layerwise_aliases(config)
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    runtime.attention_config = SimpleNamespace(hisparse_config=None)
    if context is None:
        context = {}
        # Shared readers have no cache descriptor of their own.
        names = dict.fromkeys(name for group in config.kv_cache_groups for name in group.layer_names)
        names.update(dict.fromkeys(shared_layers))
        for name in names:
            layer = SimpleNamespace(layer_name=name, get_attn_backend=lambda: None)
            layer.bind_kv_cache = AttentionLayerBase.bind_kv_cache.__get__(layer)
            layer.kv_sharing_target_layer_name = shared_layers.get(name)
            context[name] = layer
    if layer_overrides:
        context.update(layer_overrides)
    groups = list(_selected_groups(attn_groups, kernel_block_sizes))
    # Supply the real backend hooks on the lightweight layer doubles.
    for group in groups:
        backend, spec = group.backend, group.kv_cache_spec
        for name in group.layer_names:
            layer = context.get(name)
            if getattr(getattr(layer, "bind_kv_cache", None), "__func__", None) is not AttentionLayerBase.bind_kv_cache:
                continue
            if isinstance(spec, MambaSpec) and len(spec.shapes) > 1:
                from vllm.model_executor.layers.mamba.abstract import MambaBase

                layer.state_alignment = getattr(spec, "state_alignment", 1)
                layer.get_state_shape = lambda spec=spec: spec.shapes
                layer.get_state_dtype = lambda spec=spec: spec.dtypes
                layer.bind_kv_cache = MambaBase.bind_kv_cache.__get__(layer)
            else:
                layer.get_attn_backend = lambda backend=backend: backend
    if allocate is None and getattr(runtime, "kv_transfer_config", None) is not None:
        allocate = lambda size: transfer_utils.allocate_transfer_buffer(size, 2 * 1024 * 1024, device)
    with patch.object(core_attn, "get_shared_kv_cache_layers", return_value=shared_layers):
        caches = core_attn.init_kv_cache(
            context, config, device, kernel_block_sizes, runtime, attn_groups=groups, allocate=allocate
        )
    # Keep the upstream allocation metadata alongside the views bound to layers.
    bind_ascend_kv_caches(context, config, kv_cache_layout=layout)
    caches.update(resolve_connector_kv_caches(caches, context))
    # MambaBase binds its states during Core initialization, before the
    # Ascend pass that splits attention pages. Expose the same state views.
    for group in groups:
        if isinstance(group.kv_cache_spec, MambaSpec):
            for name in group.layer_names:
                if name in caches and name in context and isinstance(context[name].kv_cache, tuple):
                    caches[name] = context[name].kv_cache
    return caches


def create_kv_cache_runtime_views(config, backing, groups, kernel_block_sizes, shared, layout=KVCacheLayout.LBNHC):
    """Exercise the runner with guard-filled storage."""
    return allocate_cache(
        config,
        backing.device,
        layout,
        kernel_block_sizes,
        attn_groups=groups,
        shared_layers=shared,
        allocate=lambda size: backing[:size],
    )


def split_mamba_states(spec, page):
    """Use the state unpacker provided by the installed Core version."""
    if hasattr(spec, "split_states"):
        return spec.split_states(page)
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    layer = SimpleNamespace(
        get_state_shape=lambda: spec.shapes, get_state_dtype=lambda: spec.dtypes, state_alignment=spec.state_alignment
    )
    MambaBase.bind_kv_cache(layer, page)
    return layer.kv_cache


def cache_backing(caches, first_view):
    """Return the single backing tensor, including on v0.35's plain dict path."""
    if hasattr(caches, "memory"):
        return caches.memory.base_tensors[0]
    storage = first_view.untyped_storage()
    return torch.empty(0, device=first_view.device, dtype=torch.int8).set_(storage)
