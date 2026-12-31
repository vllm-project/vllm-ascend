# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared cache types, configuration values, byte views and allocation."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from math import lcm
from typing import Any

import regex as re
import torch
from vllm.config import KVTransferConfig
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
)

from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec

SpecReuseRules = Mapping[type[KVCacheSpec], bool | Callable[[KVCacheSpec], bool]]


@dataclass(frozen=True)
class CacheReusePolicy:
    spec_reuse_rules: SpecReuseRules
    supported_backends: tuple[str, ...] = ()
    preserve_native_cache_entry_bindings: bool = False


@dataclass(frozen=True)
class LayerwiseReuseLayout:
    layers: tuple[int, ...]
    cache_layer_indices: dict[str, int]
    kv_cache_tensors: tuple[KVCacheTensor, ...]
    # Preserve each native physical window, including padding and components.
    cache_view_sizes: dict[str, int]
    # Target layer -> source layers whose saves must finish before buffer reuse.
    # A target may reuse several buffers, e.g. {4: (0, 2)} waits for both saves.
    # Empty saves signal completion independently, so waiting only for the
    # largest source index does not guarantee that earlier saves have finished.
    prefetch_layer_map: dict[int, tuple[int, ...]]
    independent_layers: list[int]
    num_prefetch_layers: int
    reused_cache_names: frozenset[str]
    draft_entry_names: frozenset[str]
    # Only readers whose source will have been overwritten need a transfer.
    restore_entries: dict[int, tuple[str, ...]] = field(default_factory=dict)

    @property
    def has_layer_reuse(self) -> bool:
        return bool(self.prefetch_layer_map)


LAYERWISE_REUSE_BACKING_BYTES = "_layerwise_reuse_backing_bytes"
_LAYERWISE_REUSE_LAYOUT = "_layerwise_reuse_layout"


def get_layerwise_reuse_backing_bytes(config: KVCacheConfig | None) -> int | None:
    transfer_config = getattr(config, "kv_transfer_config", None)
    if transfer_config is None:
        return None
    return getattr(transfer_config, "kv_connector_extra_config", {}).get(LAYERWISE_REUSE_BACKING_BYTES)


def layerwise_reuse_enabled(config: KVCacheConfig | None) -> bool:
    """The transfer protocol is global, but the allocation budget is rank-local."""
    return (
        getattr(config, "layerwise_reuse_enabled", False) is True
        or get_layerwise_reuse_backing_bytes(config) is not None
    )


def get_layerwise_reuse_layout(config: KVCacheConfig | None) -> LayerwiseReuseLayout | None:
    transfer_config = getattr(config, "kv_transfer_config", None)
    if transfer_config is None:
        return None
    return transfer_config.kv_connector_extra_config.get(_LAYERWISE_REUSE_LAYOUT)


def apply_layerwise_kv_cache_plan(
    config: KVCacheConfig, transfer_config: KVTransferConfig, reuse_layout: LayerwiseReuseLayout
) -> KVCacheConfig:
    worker_config = copy(config)
    worker_config.kv_cache_tensors = list(reuse_layout.kv_cache_tensors)
    worker_config.kv_transfer_config = replace(
        transfer_config,
        kv_connector_extra_config={**transfer_config.kv_connector_extra_config, _LAYERWISE_REUSE_LAYOUT: reuse_layout},
    )
    return worker_config


_NUM_SHARED_BUFFERS = "layerwise_num_shared_buffers"
_PREFETCH_LAYERS = "layerwise_prefetch_layers"
_INDEPENDENT_LAYERS = "layerwise_independent_layers"
_DEFAULT_MAX_PREFETCH_LAYERS = 8


def cache_view_alignment(spec: KVCacheSpec) -> int:
    dtypes = getattr(spec, "dtypes", (getattr(spec, "dtype", torch.uint8),))
    alignment = lcm(*(get_dtype_size(dtype) for dtype in dtypes))
    if getattr(spec, "scale_dim", 0):
        alignment = lcm(alignment, get_dtype_size(spec.scale_dtype))
    return alignment


def get_cache_views(
    config: KVCacheConfig, specs: dict[str, KVCacheSpec], view_sizes: dict[str, int] | None = None
) -> dict[str, tuple[int, int, int]]:
    """Validate physical byte windows without collecting packs or planning reuse."""
    if config.num_blocks <= 0:
        raise ValueError("Cache views require at least one block")
    # Cache name -> (descriptor index, byte start, byte end).
    views = {}
    for index, tensor in enumerate(config.kv_cache_tensors):
        if tensor.host_resident:
            continue
        if not tensor.layers or tensor.size <= 0:
            raise ValueError("Cache descriptors require layers and positive backing capacity")
        if tensor.layer_stride < 0 or tensor.block_stride <= 0 or tensor.offset < 0:
            raise ValueError("Cache descriptors require nonnegative offsets and positive block strides")
        for ordinal, name in enumerate(tensor.layers):
            start = tensor.offset + ordinal * tensor.layer_stride
            spec = specs[name]
            alignment = cache_view_alignment(spec)
            if start % alignment or tensor.block_stride % alignment:
                raise ValueError(f"Cache view for {name} is not aligned to its element sizes")
            end = (
                start + view_sizes[name]
                if view_sizes is not None
                else min(start + config.num_blocks * tensor.block_stride, tensor.size)
            )
            required = (
                start + (config.num_blocks - 1) * tensor.block_stride + min(spec.page_size_bytes, tensor.block_stride)
            )
            if end <= start or end > tensor.size or required > end:
                raise ValueError(f"Cache view for {name} exceeds its backing")
            if name in views:
                raise ValueError("Each cache view must occur in exactly one descriptor")
            views[name] = (index, start, end)
    return views


def allocate_cache_backing(
    config: KVCacheConfig,
    specs: dict[str, KVCacheSpec],
    allocate: Callable[[int], torch.Tensor],
    view_sizes: dict[str, int],
) -> dict[str, torch.Tensor]:
    """Allocate one backing and preserve identical byte views for aliased layers."""
    if any(tensor.host_resident for tensor in config.kv_cache_tensors):
        raise NotImplementedError("Explicit cache backing allocation requires device-resident tensors")
    views = get_cache_views(config, specs, view_sizes)
    sizes = {tensor.size for tensor in config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Layerwise cache descriptors must share one backing capacity")
    backing = allocate(sizes.pop())
    regions = {}
    result = {}
    for name, (_, start, end) in views.items():
        region = (start, end)
        if region not in regions:
            regions[region] = backing[start:end]
        result[name] = regions[region]
    return result


def get_physical_layer_index(layer_name: str, base_layers: int, *, checkpoint_layers: int | None = None) -> int:
    match = re.search(
        r"(?:^|\.)mtp(?:\.layers)?\.(\d+)(?:\.|$)",
        layer_name,
    )
    if match:
        return base_layers + int(match.group(1))
    match = re.search(r"layers\.(\d+)", layer_name)
    if match:
        layer = int(match.group(1))
        if checkpoint_layers is not None and layer >= checkpoint_layers:
            return base_layers + layer - checkpoint_layers
        return layer
    match = re.search(r"(\d+)", layer_name)
    return int(match.group(1)) if match else 0


@dataclass(frozen=True)
class LayerwiseCacheConfig:
    num_shared_buffers: int | None
    num_prefetch_layers: int
    independent_layers: list[int]

    @classmethod
    def parse(
        cls,
        num_layers: int,
        extra_config: dict[str, Any] | None = None,
        *,
        stage_layers: Collection[int] | None = None,
    ) -> LayerwiseCacheConfig:
        """Parse model-global layer indices and project them onto the stage, if supplied."""
        stage_num_layers = num_layers if stage_layers is None else len(stage_layers)
        shared_buffers_value = extra_config.get(_NUM_SHARED_BUFFERS) if extra_config else None
        num_shared_buffers = None
        if shared_buffers_value is None:
            if num_layers < 1:
                raise ValueError("num_layers must be at least 1")
        else:
            num_shared_buffers = _parse_int_config(shared_buffers_value, _NUM_SHARED_BUFFERS)
            if num_shared_buffers < 1:
                raise ValueError(f"{_NUM_SHARED_BUFFERS} must be at least 1")

        prefetch_value = extra_config.get(_PREFETCH_LAYERS) if extra_config else None
        if prefetch_value is None:
            num_prefetch_layers = min(num_shared_buffers or max(1, stage_num_layers), _DEFAULT_MAX_PREFETCH_LAYERS)
        else:
            num_prefetch_layers = _parse_int_config(prefetch_value, _PREFETCH_LAYERS)
            if num_prefetch_layers < 1:
                raise ValueError(f"{_PREFETCH_LAYERS} must be at least 1")

        independent_value = extra_config.get(_INDEPENDENT_LAYERS) if extra_config else None
        if independent_value is None:
            layer_indices = [0]
        elif isinstance(independent_value, str) and independent_value.strip().lower() == "all":
            layer_indices = list(range(num_layers))
        elif isinstance(independent_value, list):
            layer_indices = [_parse_int_config(index, _INDEPENDENT_LAYERS) for index in independent_value]
        else:
            raise TypeError(f"{_INDEPENDENT_LAYERS} must be a list of integers or 'all'")

        normalized_indices = set()
        for layer_index in layer_indices:
            if layer_index < 0:
                layer_index += num_layers
            if layer_index < 0 or layer_index >= num_layers:
                raise ValueError(
                    f"{_INDEPENDENT_LAYERS} contains out-of-range layer index "
                    f"{layer_index}; valid range is [0, {num_layers - 1}]"
                )
            normalized_indices.add(layer_index)
        if stage_layers is not None:
            normalized_indices.intersection_update(stage_layers)
        independent_layers = sorted(normalized_indices)

        return cls(
            num_shared_buffers=num_shared_buffers,
            num_prefetch_layers=num_prefetch_layers,
            independent_layers=independent_layers,
        )


def has_shared_kv_sources(vllm_config: Any) -> bool:
    """Identify source sharing from the text-model structure, not its name."""
    model = vllm_config.model_config
    config = getattr(model, "hf_text_config", None) or model.hf_config
    sources = getattr(config, "kv_source_layer_ids", None)
    if not isinstance(sources, (list, tuple)) or not sources:
        return False
    return len(sources) < config.num_hidden_layers


def _parse_int_config(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        return int(value)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must be an integer, got {value!r}") from err


def get_cache_layer_indices(
    specs: Mapping[str, KVCacheSpec],
    base_layers: int,
    hf_config: Any,
) -> dict[str, int]:
    """Map every cache entry to its execution layer."""
    indices = get_loop_layer_indices(specs, base_layers, hf_config)
    if indices:
        return indices
    return {name: get_physical_layer_index(name, base_layers) for name in specs}


def get_loop_layer_indices(
    specs: Mapping[str, KVCacheSpec],
    base_layers: int,
    hf_config: Any,
) -> dict[str, int]:
    """Map all cache entries for an expanded loop. An empty map keeps the default lookup."""
    checkpoint_layers = getattr(hf_config, "loop_physical_num_hidden_layers", None)
    if checkpoint_layers is None or checkpoint_layers == base_layers:
        return {}

    indices = {}
    for name, spec in specs.items():
        is_draft = getattr(spec, "is_draft", False)
        # MRV2 can build the indexer spec before marking the MLA layer as draft.
        # Use the MLA's draft flag so both entries map to the same execution layer after loop expansion.
        if not is_draft and isinstance(spec, AscendSFAIndexerCacheSpec) and name.endswith(".indexer.k_cache"):
            main_name = name.removesuffix(".indexer.k_cache") + ".attn"
            is_draft = getattr(specs.get(main_name), "is_draft", False)
        indices[name] = get_physical_layer_index(
            name, base_layers, checkpoint_layers=checkpoint_layers if is_draft else None
        )
    return indices


def get_layerwise_kv_cache_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, KVCacheSpec]:
    """Expand group specs into a cache spec for every logical layer."""
    return {
        layer_name: spec
        for group in kv_cache_config.kv_cache_groups
        for layer_name, spec in group.kv_cache_specs.items()
    }
