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

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.kv_cache_interface import KVCacheViewMixin, is_dense_kv_spec
from vllm_ascend.distributed.kv_transfer.utils import utils as transfer_utils
from vllm_ascend.models.qwen4_exp.cache_config import (
    Qwen4KVCacheConfig,
    qsa_cache_views,
)
from vllm_ascend.worker.v2 import attn_metadata as metadata_ops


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
    config, device, layout, kernel_block_sizes, *, attn_groups=None, shared_layers=None, context=None, allocate=None
):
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
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    runtime.attention_config = SimpleNamespace(hisparse_config=None)
    if context is None:
        context = {}
        for group in config.kv_cache_groups:
            for name in group.layer_names:
                layer = SimpleNamespace()
                layer.bind_kv_cache = AttentionLayerBase.bind_kv_cache.__get__(layer)
                context[name] = layer
    groups = list(_selected_groups(attn_groups, kernel_block_sizes))
    # Supply the real backend hooks on the lightweight layer doubles.
    for group in groups:
        backend, spec = group.backend, group.kv_cache_spec
        for name in group.layer_names:
            layer = context.get(name)
            if getattr(getattr(layer, "bind_kv_cache", None), "__func__", None) is not AttentionLayerBase.bind_kv_cache:
                continue
            if isinstance(config, Qwen4KVCacheConfig):
                if isinstance(spec, MambaSpec) and len(spec.shapes) > 1:
                    from vllm.model_executor.layers.mamba.abstract import MambaBase

                    layer.get_state_shape = lambda spec=spec: spec.shapes
                    layer.get_state_dtype = lambda spec=spec: spec.dtypes
                    layer.bind_kv_cache = MambaBase.bind_kv_cache.__get__(layer)
                elif name.endswith(".compressed_key_cache"):
                    from vllm_ascend.models.qwen4_exp.qsa import AscendQSACompressedKeyCache

                    if name + ".scale" in context:
                        layer.scale_cache = context[name + ".scale"]
                    layer.bind_kv_cache = AscendQSACompressedKeyCache.bind_kv_cache.__get__(layer)
                elif name.endswith(".attn"):

                    def bind(page, layer=layer, name=name, spec=spec):
                        scales = tuple(
                            context[name + s].kv_cache for s in (".k_scale", ".v_scale") if name + s in context
                        )
                        layer.kv_cache = qsa_cache_views(page, spec.num_kv_heads, spec.head_size, scales, layout)

                    layer.bind_kv_cache = bind
            elif isinstance(backend, type) and issubclass(backend, KVCacheViewMixin):
                if backend is AscendAttentionBackend and is_dense_kv_spec(spec):
                    continue
                layer.cache_spec = spec
                layer.get_attn_backend = lambda backend=backend: backend
                layer.bind_kv_cache = backend.bind_kv_cache.__get__(layer)
    with patch.object(core_attn, "get_shared_kv_cache_layers", return_value=shared_layers):
        caches = core_attn.init_kv_cache(
            context, config, device, kernel_block_sizes, runtime, attn_groups=groups, allocate=allocate
        )
    bound = {name: layer.kv_cache for name, layer in context.items() if name in caches and hasattr(layer, "kv_cache")}
    # Layout tests inspect the kernel inputs, while Core binds the original page.
    for group in groups:
        if group.backend is AscendAttentionBackend and is_dense_kv_spec(group.kv_cache_spec):
            for name in group.layer_names:
                page = bound.get(name)
                if isinstance(page, torch.Tensor) and page.ndim == 4:
                    bound[name] = group.backend.split_kv_cache(
                        page, group.kv_cache_spec.head_size, layout in (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)
                    )
    for name, target in shared_layers.items():
        if target in bound:
            bound[name] = bound[target]
    views = copy(caches)
    views.update(bound)
    return views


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
