# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache
from operator import itemgetter
from types import MappingProxyType
from typing import Any, NamedTuple

from torch import Tensor, UntypedStorage
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheSpec

from .partitions import KeyParts, LocalSlice, iter_group_partitions

GeometryRun = tuple[int, int, int, int, tuple[tuple[int, int], ...]]
SegmentTemplate = tuple[tuple[int, int, int, int], ...]


class WorkerLayout(NamedTuple):
    entries: dict[int, tuple[Mapping[str, Any], ...]]
    caches: list[Tensor | Sequence[Tensor]]
    layer_index: Callable[[str], int]
    draft_layers: tuple[int, ...]
    load_entries: dict[int, tuple[Mapping[str, Any], ...]] | None = None


def build_transfer_layout(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    kv_caches: Mapping[str, Tensor | Sequence[Tensor]],
    config: dict[str, Any],
    *,
    head_axis_for: Callable[[str, int], int | None] | None = None,
) -> tuple[dict[int, tuple[KeyParts, ...]], WorkerLayout]:
    draft_names = frozenset(getattr(kv_cache_config, "dflash_draft_layer_names", ())) | frozenset(
        getattr(kv_cache_config, "dspark_draft_layer_names", ())
    )
    layer_index = _layer_indices(kv_caches, draft_names)
    draft_layers = tuple(sorted({layer_index(name) for name in draft_names}))
    template_for = cache(_segment_template)

    def bind(settings: dict[str, Any]):
        partitions = iter_group_partitions(vllm_config, kv_cache_config, settings, layer_index)
        split_views = not settings.get("discard_partial_chunks", True) and not settings.get("use_layerwise")
        return _bind_groups(
            partitions, kv_cache_config, kv_caches, head_axis_for, template_for, layer_index, split_views
        )

    lookup, entries, caches = bind(config)
    load_entries = None
    if config.get("prefill_pp_ends") and config["enable_lookup"]:
        # Decode writes complete Prefill shards but still looks up and reads its own native objects.
        lookup, load_entries, _ = bind(config | {"prefill_pp_ends": ()})
    return lookup, WorkerLayout(entries, caches, layer_index, draft_layers, load_entries)


def _bind_groups(
    partitions: Iterable[tuple[int, dict[str, KVCacheSpec], tuple[KeyParts, ...], list[LocalSlice]]],
    kv_cache_config: KVCacheConfig,
    kv_caches: Mapping[str, Tensor | Sequence[Tensor]],
    head_axis_for: Callable[[str, int], int | None] | None,
    template_for: Callable[[tuple[GeometryRun, ...]], SegmentTemplate],
    layer_index: Callable[[str], int],
    split_views: bool,
):
    head_major = kv_cache_config.kv_cache_layout in ("HND", "LBHNC")
    lookup = {}
    groups: dict[int, tuple[Mapping[str, Any], ...]] = dict.fromkeys(kv_cache_config.transfer_group_ids, ())
    caches: list[Tensor | Sequence[Tensor]] = []
    for gid, specs, keys, local in partitions:
        lookup[gid] = keys
        if not local:
            continue
        group = kv_cache_config.kv_cache_groups[gid]
        num_blocks = kv_cache_config.hisparse_host_num_blocks if group.host_resident else kv_cache_config.num_blocks
        segments, layers, size, components = _bind_segments(
            specs, kv_caches, num_blocks, len(local), head_major, head_axis_for, template_for, layer_index, split_views
        )
        entries = []
        for key, index, can_store in local:
            addresses = tuple(
                (base + index * hstep, step, length, offset) for base, step, hstep, length, offset in segments
            )
            entry = dict(key_parts=key, segments=addresses, layers=layers, size_bytes=size, can_store=can_store)
            if split_views:
                entry["components"] = tuple(
                    (n, tuple((base + index * hstep, step, length) for base, step, hstep, length in spans))
                    for n, spans in components
                )
            entries.append(MappingProxyType(entry))
        groups[gid] += tuple(entries)
        caches.extend(kv_caches[name] for name in specs)
    return lookup, groups, caches


def object_key(entry: Mapping[str, Any], block_hash: bytes | str):
    prefix, suffix = entry["key_parts"]
    hash_text = block_hash.hex() if isinstance(block_hash, bytes) else block_hash
    return prefix + hash_text + suffix


def local_segments(entry: Mapping[str, Any], block_id: int, layer_id: int | None = None):
    segments = entry["segments"]
    if layer_id is not None:
        segments = segments[entry["layers"][layer_id]]
    return tuple((base + block_id * step, length, offset) for base, step, length, offset in segments)


def partial_store_entry(entry: Mapping[str, Any], tokens: int, page_size: int):
    segments = []
    offset = 0
    for size, spans in entry["components"]:
        remaining = size * tokens // page_size
        for base, step, length in spans:
            if not remaining:
                break
            length = min(remaining, length)
            segments.append((base, step, length, offset))
            offset += length
            remaining -= length
    return dict(entry, segments=tuple(segments), size_bytes=offset)


def _bind_segments(
    specs: Mapping[str, KVCacheSpec],
    kv_caches: Mapping[str, Tensor | Sequence[Tensor]],
    num_blocks: int,
    partition_count: int,
    head_major: bool,
    head_axis_for: Callable[[str, int], int | None] | None,
    template_for: Callable[[tuple[GeometryRun, ...]], SegmentTemplate],
    layer_index: Callable[[str], int],
    split_views: bool,
):
    components = []
    layer_ranges = {}
    segments: list[tuple[int, int, int, int, int]] = []
    object_size = 0
    axis_for = head_axis_for if partition_count > 1 else None
    layers: dict[int, list[tuple[str, KVCacheSpec]]] = {}
    for name, spec in sorted(specs.items()):
        layers.setdefault(layer_index(name), []).append((name, spec))
    for layer_id in sorted(layers):
        storages: dict[UntypedStorage, tuple[int, list[GeometryRun]]] = {}
        for name, spec in layers[layer_id]:
            layer_cache = kv_caches[name]
            single_view = isinstance(layer_cache, Tensor)
            views = (layer_cache,) if single_view else layer_cache
            num_heads = spec.num_kv_heads if partition_count > 1 and isinstance(spec, AttentionSpec) else None
            head_axes = (1, 2) if single_view or head_major else (2, 1)
            for index, view in enumerate(views):
                if not view.numel():
                    continue
                axis = None
                if axis_for is not None:
                    axis = axis_for(name, index)
                elif num_heads is not None:
                    axis = next(
                        (dim for dim in head_axes if dim < view.ndim and view.shape[dim] == num_heads),
                        head_axes[0],
                    )
                base = view.data_ptr()
                origin, runs = storages.setdefault(view.untyped_storage(), (base, []))
                run = _view_geometry(view, base - origin, num_blocks, axis, partition_count)
                runs.append(run)
                if split_views:
                    spans = tuple((origin + offset, step, hstep, n) for offset, n, step, hstep in template_for((run,)))
                    components.append((sum(n for _, _, _, n in spans), spans))

        first = len(segments)
        for origin, runs in storages.values():
            for offset, length, block_step, head_step in template_for(tuple(runs)):
                segments.append((origin + offset, block_step, head_step, length, object_size))
                object_size += length
        layer_ranges[layer_id] = slice(first, len(segments))

    return segments, MappingProxyType(layer_ranges), object_size, tuple(components)


def _view_geometry(view: Tensor, offset: int, num_blocks: int, head_axis: int | None, partition_count: int):
    width = view.element_size()
    strides = tuple(s * width for s in view.stride())
    counts = list(view.shape)
    counts[0] //= num_blocks
    block_step = counts[0] * strides[0]
    head_step = 0
    if head_axis is not None:
        counts[head_axis] //= partition_count
        head_step = counts[head_axis] * strides[head_axis]
    axes = tuple(sorted((stride, count) for stride, count in zip(strides, counts) if count > 1))
    return offset, width, block_step, head_step, axes


def _segment_template(geometry: tuple[GeometryRun, ...]) -> SegmentTemplate:
    runs = sorted(geometry, key=itemgetter(0))
    while True:
        joined: list[GeometryRun] = []
        step = None
        for run in runs:
            if joined:
                start, size = joined[-1][:2]
                if start + size == run[0] and joined[-1][2:] == run[2:]:
                    joined[-1] = (start, size + run[1], *run[2:])
                    continue
            joined.append(run)
            axes = run[4]
            if axes and (step is None or axes[0][0] < step):
                step = axes[0][0]

        if step is None:
            return tuple((offset, length, block_step, head_step) for offset, length, block_step, head_step, _ in joined)
        runs = []
        expanded = False
        for offset, length, block_step, head_step, axes in joined:
            if not axes or axes[0][0] != step:
                runs.append((offset, length, block_step, head_step, axes))
                continue
            _, count = axes[0]
            rest = axes[1:]
            if step == length:
                runs.append((offset, length * count, block_step, head_step, rest))
            else:
                runs.extend((offset + i * step, length, block_step, head_step, rest) for i in range(count))
                expanded = True
        if expanded:
            runs.sort(key=itemgetter(0))


def _layer_indices(kv_caches: Mapping[str, Tensor | Sequence[Tensor]], draft_names: frozenset[str]):
    @cache
    def coordinates(name: str):
        parts = name.split(".")
        draft = name in draft_names or "mtp" in parts
        if "mtp" in parts:
            pos = parts.index("mtp") + 1
            if parts[pos] == "layers":
                pos += 1
            if parts[pos].isdigit():
                return draft, int(parts[pos])
        if "layers" in parts:
            return draft, int(parts[parts.index("layers") + 1])
        return draft, extract_layer_index(name)

    draft_start = 1 + max((index for draft, index in map(coordinates, kv_caches) if not draft), default=-1)

    @cache
    def layer_index(name: str):
        draft, index = coordinates(name)
        return draft_start + index if draft else index

    return layer_index
