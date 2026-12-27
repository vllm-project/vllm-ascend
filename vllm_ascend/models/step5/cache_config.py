# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream-style KV cache planning for Step5 on the Ascend LBNHC layout.

Upstream vLLM runs Step5 with a block-outermost layout where
``_get_packed_kv_cache_groups`` packs the per-request CSA tail ring
(``CircularBufferSpec``, one state bucket per request) and the 8-token
sparse summary (4 KiB pages) next to the main KV pages, all as views into
one aliased backing whose per-id cost is the widest group. The Ascend
layout is layer-outer (LBNHC), so that packed path never runs, and the
layer-outer fallback relies on ``unify_kv_cache_spec_page_size``: every
group must share one page size, which would grow the summary block to
3,072 tokens and charge every auxiliary cache a full 96 KiB main page per
layer.

This module mirrors the upstream layout on Ascend instead:

* FP8 uses one backing sized to the widest group. Each group's layers
  start at byte zero and follow the group's layer order. For A3 INT8,
  each page-size class has a separate plane sized for the maximum layer
  count across groups, including uneven pipeline-parallel splits;
* the sparse summary keeps its real page (4 KiB FP8 or 4.5 KiB INT8 with
  scales) but shares the DSA
  layer's group and block ids, like upstream ``Step5SparseSummaryCache``
  ("shares the DSA layer's KV cache group and block IDs, and is prefix
  cached and transferred like any other page"): one id per 128 tokens
  carries both the main KV page and the summary page, so a request costs
  one id set instead of two and the two hash chains cannot diverge;
* the CSA tail ring keeps its own ``CircularBufferSpec`` group (one
  scratch bucket per request, not prefix cacheable), sized with the main
  page bytes so it shares the attention groups' stride class and
  free-rides inside the same envelope: per-id byte spans align to one
  grid, so spans of different groups can only intersect at identical
  block ids, which the exclusive pool already forbids.

The planner-side cost model matches the physical allocation through
``get_step5_pool_bytes_per_block``, the same hook the GLM/DSV4 multi-tensor
layouts use.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
)

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.device.hardware_profile import get_current_hardware_profile

_STEP5_RING_SUFFIX = ".csa_tail_ring"
_STEP5_SUMMARY_SUFFIX = ".sparse_summary_cache"
_STEP5_AUX_SUFFIXES = (_STEP5_RING_SUFFIX, _STEP5_SUMMARY_SUFFIX)


def _layer_specs(group: KVCacheGroupSpec) -> list[tuple[str, KVCacheSpec]]:
    if not isinstance(group, KVCacheGroupSpec):
        return list(group.kv_cache_specs.items())
    group_spec = group.kv_cache_spec
    if isinstance(group_spec, UniformTypeKVCacheSpecs):
        return list(group_spec.kv_cache_specs.items())
    return [(name, group_spec) for name in group.layer_names]


def _page_alignment(spec: KVCacheSpec) -> int:
    alignment = getattr(spec, "get_block_stride_alignment", None)
    if alignment is None:
        return 1
    return alignment()


def _padded_page(spec: KVCacheSpec) -> int:
    page = spec.page_size_bytes
    alignment = _page_alignment(spec)
    return page + (-page % alignment)


def is_step5_kv_cache_spec(kv_cache_spec: dict[str, KVCacheSpec]) -> bool:
    """Whether the model carries the Step5 CSA auxiliary cache layers."""
    return any(name.endswith(_STEP5_AUX_SUFFIXES) for name in kv_cache_spec)


def is_step5_groups(kv_cache_groups: list[KVCacheGroupSpec]) -> bool:
    return any(name.endswith(_STEP5_AUX_SUFFIXES) for group in kv_cache_groups for name in group.layer_names)


def get_step5_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
    orig_get_kv_cache_groups: Callable[[VllmConfig, dict[str, KVCacheSpec]], list[KVCacheGroupSpec]],
) -> list[KVCacheGroupSpec] | None:
    """Group the main layers upstream, then fold in the auxiliary layers.

    Removing the tail-ring and summary specs before upstream grouping keeps
    ``unify_kv_cache_spec_page_size`` from ever seeing the small pages (it
    would grow their block sizes to keep one aliased backing). The
    remaining main layers all share the 96 KiB page, so upstream groups
    them exactly as a model without CSA layers would.

    Each summary layer then rejoins the group holding its DSA parent layer
    (``<parent>.sparse_summary_cache`` -> ``<parent>``): the merged group
    keeps one spec per layer -- the DSA layers keep their 96 KiB page and
    the summary layers keep their compact page -- while sharing one group id
    and therefore one block-id chain, which is the upstream
    ``Step5SparseSummaryCache`` contract. The tail ring stays a separate
    ``CircularBufferSpec`` group: its one scratch bucket per request must
    not share ids with the full-sequence caches. Sliding-window grouping
    remains upstream's choice; A3 INT8 page-class planes accommodate different
    local group widths after pipeline-parallel projection.
    """
    if not is_step5_kv_cache_spec(kv_cache_spec):
        return None

    main_specs = {name: spec for name, spec in kv_cache_spec.items() if not name.endswith(_STEP5_AUX_SUFFIXES)}
    groups = orig_get_kv_cache_groups(vllm_config, main_specs)

    # Summary layers -> the group owning their DSA parent layer. Keep the
    # parent layers first in the merged group so the scheduler-side
    # flattening (generate_scheduler_kv_cache_config keeps only the first
    # spec of a UniformTypeKVCacheSpecs) lands on the DSA FullAttentionSpec.
    summary_specs = {name: spec for name, spec in kv_cache_spec.items() if name.endswith(_STEP5_SUMMARY_SUFFIX)}
    unmerged: dict[str, KVCacheSpec] = {}
    if summary_specs:
        per_group_extras: dict[int, dict[str, KVCacheSpec]] = {}
        for name, spec in summary_specs.items():
            parent = name[: -len(_STEP5_SUMMARY_SUFFIX)]
            for idx, group in enumerate(groups):
                if parent in group.layer_names:
                    per_group_extras.setdefault(idx, {})[name] = spec
                    break
            else:
                unmerged[name] = spec
        for idx, extras in per_group_extras.items():
            member = dict(_layer_specs(groups[idx]))
            member.update(extras)
            uniform = UniformTypeKVCacheSpecs.from_specs(member)
            if uniform is None:
                # Mixed draft/target geometry upstream refused to merge:
                # keep the old isolated-group behaviour for these layers.
                unmerged.update(extras)
            else:
                groups[idx] = replace(groups[idx], layer_names=list(member), kv_cache_spec=uniform)

    ring_specs = {name: spec for name, spec in kv_cache_spec.items() if name.endswith(_STEP5_RING_SUFFIX)}
    for aux_specs in (unmerged, ring_specs):
        if not aux_specs:
            continue
        uniform = UniformTypeKVCacheSpecs.from_specs(aux_specs)
        if uniform is None:
            # Mixed draft/target auxiliary geometry: fall back to one group
            # per layer so each keeps its own page.
            groups.extend(KVCacheGroupSpec([name], spec) for name, spec in aux_specs.items())
        else:
            groups.append(KVCacheGroupSpec(list(aux_specs.keys()), uniform))
    return groups


def _step5_group_width(group: KVCacheGroupSpec) -> int:
    """Bytes one block id spans across this group's layers.

    Layers inside one group share the block id simultaneously, so their
    (padded) pages stack: this is the group's per-id width.
    """
    return sum(_padded_page(spec) for _, spec in _layer_specs(group))


def _step5_backing_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> tuple[int, dict[int, tuple[int, int]] | None]:
    """Return bytes per block and the optional A3 INT8 page-class layout.

    FP8 uses the widest group and stacks each group's layers in order.
    For INT8, each page class has a (base, layer pitch) pair.
    Bases and pitches are per pool block; multiply them by ``num_blocks``
    for the layer-outer allocation. One group's main layer count can exceed
    another's after PP projection (e.g. 12 SWA vs 11 DSA layers). Starting
    summaries immediately after only those 11 DSA layers aliases the 12th
    SWA layer at a different block stride, so distinct live block IDs may
    overlap. A shared class boundary prevents this, not just duplicate
    start addresses. Descending page sizes preserve the original layout
    when all main groups have the same layer count.
    """
    if get_current_hardware_profile().step5_indexer_dtype != "int8":
        return max(_step5_group_width(group) for group in kv_cache_groups), None

    max_counts: dict[int, int] = {}
    pitches: dict[int, int] = {}
    for group in kv_cache_groups:
        counts: dict[int, int] = {}
        for _, spec in _layer_specs(group):
            page = spec.page_size_bytes
            counts[page] = counts.get(page, 0) + 1
            pitches[page] = max(pitches.get(page, 0), _padded_page(spec))
        for page, count in counts.items():
            max_counts[page] = max(max_counts.get(page, 0), count)
    layout: dict[int, tuple[int, int]] = {}
    envelope = 0
    for page in sorted(max_counts, reverse=True):
        layout[page] = (envelope, pitches[page])
        envelope += max_counts[page] * pitches[page]
    return envelope, layout


def get_step5_pool_bytes_per_block(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> int:
    """Physical bytes one scheduler block occupies in the aliased backing."""
    envelope, _ = _step5_backing_layout(kv_cache_groups)
    widths = {_step5_group_width(group) for group in kv_cache_groups}
    logger.debug(
        "Step5 KV pool bytes/block (envelope): %d (group widths %s)",
        envelope,
        sorted(widths, reverse=True),
    )
    return envelope


def get_step5_max_memory_usage(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
) -> int:
    """Per-request worst-case KV memory under the shared backing.

    Every id a request holds -- in any group -- pins one envelope slot in
    the backing, so the worst case is the sum of the per-group id claims
    (the sliding-window groups saturate at their admission cap, the ring
    holds one bucket, full attention grows to max_model_len) times the
    envelope width.
    """
    from vllm.utils.math_utils import cdiv

    envelope, _ = _step5_backing_layout(kv_cache_groups)
    total_pages = 0
    for group in kv_cache_groups:
        if getattr(group, "host_resident", False):
            continue
        if not isinstance(group, KVCacheGroupSpec):
            total_pages += group.max_allocated_blocks_per_request(vllm_config)
            continue
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            total_pages += spec.max_memory_usage_pages(vllm_config)
        else:
            total_pages += cdiv(
                spec.max_memory_usage_bytes(vllm_config),
                spec.page_size_bytes,
            )
    return total_pages * envelope


def get_step5_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe Core's block count in one envelope-sized aliased backing.

    Core uses the same hardware-specific layout to select ``num_blocks``
    and apply any configured override.
    """
    envelope, page_layout = _step5_backing_layout(kv_cache_groups)

    page_sizes = {spec.page_size_bytes for group in kv_cache_groups for _, spec in _layer_specs(group)}
    group_widths = [_step5_group_width(group) for group in kv_cache_groups]
    logger.debug(
        "Step5 KV cache plan: %d groups, page sizes %s, group widths %s (envelope bytes/block %d), num_blocks %d",
        len(kv_cache_groups),
        sorted(page_sizes),
        sorted(group_widths, reverse=True),
        envelope,
        num_blocks,
    )

    kv_cache_tensors: list[KVCacheTensor] = []
    backing_size = envelope * num_blocks
    for group in kv_cache_groups:
        group_offset = 0
        class_counts: dict[int, int] = {}
        for layer_name, spec in _layer_specs(group):
            page = spec.page_size_bytes
            layer_stride = page * num_blocks
            if page_layout is None:
                byte_offset = group_offset
                group_offset += layer_stride
            else:
                plane_base, layer_pitch = page_layout[page]
                layer_index = class_counts.get(page, 0)
                class_counts[page] = layer_index + 1
                byte_offset = (plane_base + layer_index * layer_pitch) * num_blocks
            if byte_offset + layer_stride > backing_size:
                raise ValueError(
                    f"Step5 group ({group.layer_names[0]} ..) does not fit the {envelope}-byte envelope backing."
                )
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=[layer_name],
                    layer_stride=layer_stride,
                    block_stride=spec.page_size_bytes,
                    offset=byte_offset,
                )
            )

    # Upstream's recycled-block zeroer maps one stride per start address;
    # same-page views may share a start (equal strides dedup), but two page
    # classes sharing one start would be inexpressible.
    start_pages: dict[int, int] = {}
    for tensor in kv_cache_tensors:
        page = tensor.block_stride
        if start_pages.setdefault(tensor.offset, page) != page:
            raise ValueError(
                f"Step5 envelope aliasing puts a {page}-byte page at a "
                f"start address already held by a "
                f"{start_pages[tensor.offset]}-byte page; per-class stack "
                f"bases must keep start addresses disjoint."
            )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(vllm_config.cache_config.prefix_cache_retention_interval),
    )
