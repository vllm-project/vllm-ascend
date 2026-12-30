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

* one envelope-sized backing: every group's layers start at byte 0, and
  since all groups draw block ids from one exclusive pool the aliased
  per-id spans never collide -- the pool cost per block id is the widest
  group (the envelope), not the sum of per-page-size backings;
* the sparse summary keeps its real 4 KiB page but shares the DSA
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
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
)

_STEP5_RING_SUFFIX = ".csa_tail_ring"
_STEP5_SUMMARY_SUFFIX = ".sparse_summary_cache"
_STEP5_AUX_SUFFIXES = (_STEP5_RING_SUFFIX, _STEP5_SUMMARY_SUFFIX)


def _padded_page(spec: KVCacheSpec) -> int:
    page = spec.page_size_bytes
    alignment = spec.get_block_stride_alignment()
    return page + (-page % alignment)


def is_step5_kv_cache_spec(kv_cache_spec: dict[str, KVCacheLayerConfig]) -> bool:
    """Whether the model carries the Step5 CSA auxiliary cache layers."""
    return any(name.endswith(_STEP5_AUX_SUFFIXES) for name in kv_cache_spec)


def is_step5_groups(kv_cache_groups: list[KVCacheGroup]) -> bool:
    return any(name.endswith(_STEP5_AUX_SUFFIXES) for group in kv_cache_groups for name in group.layer_names)


def get_step5_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheLayerConfig],
    orig_get_kv_cache_groups: Callable[[VllmConfig, dict[str, KVCacheLayerConfig]], list[KVCacheGroup]],
) -> list[KVCacheGroup] | None:
    """Group the main layers upstream, then fold in the auxiliary layers.

    Removing the tail-ring and summary configs before upstream grouping keeps
    ``unify_kv_cache_spec_page_size`` from ever seeing the small pages (it
    would grow their block sizes to keep one aliased backing). The
    remaining main layers all share the 96 KiB page, so upstream groups
    them exactly as a model without CSA layers would.

    Each summary layer then rejoins the group holding its DSA parent layer
    (``<parent>.sparse_summary_cache`` -> ``<parent>``): the merged group
    keeps one spec per layer -- the DSA layers keep their 96 KiB page and
    the summary layers keep their 4 KiB page -- while sharing one group id
    and therefore one block-id chain, which is the upstream
    ``Step5SparseSummaryCache`` contract. The tail ring stays a separate
    circular-buffer group: its one scratch bucket per request must not
    share ids with the full-sequence caches.
    """
    if not is_step5_kv_cache_spec(kv_cache_spec):
        return None

    main_configs = {name: cfg for name, cfg in kv_cache_spec.items() if not name.endswith(_STEP5_AUX_SUFFIXES)}
    groups = orig_get_kv_cache_groups(vllm_config, main_configs)

    # Summary layers -> the group owning their DSA parent layer. Keep the
    # parent layers first in the merged group so representative-spec lookups
    # land on the DSA layer.
    summary_configs = {name: cfg for name, cfg in kv_cache_spec.items() if name.endswith(_STEP5_SUMMARY_SUFFIX)}
    unmerged: dict[str, KVCacheLayerConfig] = {}
    if summary_configs:
        per_group_extras: dict[int, dict[str, KVCacheLayerConfig]] = {}
        for name, cfg in summary_configs.items():
            parent = name[: -len(_STEP5_SUMMARY_SUFFIX)]
            for idx, group in enumerate(groups):
                if parent in group.layer_names:
                    per_group_extras.setdefault(idx, {})[name] = cfg
                    break
            else:
                unmerged[name] = cfg
        for idx, extras in per_group_extras.items():
            group = groups[idx]
            member = {
                name: replace(kv_cache_spec[name], manager_config=group.manager_config, spec=spec)
                for name, spec in group.kv_cache_specs.items()
            } | extras
            if can_share_block_table(member):
                groups[idx] = KVCacheGroup.from_layers(
                    member,
                    host_resident=group.host_resident,
                    enable_kv_transfer=group.enable_kv_transfer,
                    role=group.role,
                )
            else:
                # Mixed draft/target geometry upstream refused to merge:
                # keep the isolated-group behaviour for these layers.
                unmerged.update(extras)

    ring_configs = {name: cfg for name, cfg in kv_cache_spec.items() if name.endswith(_STEP5_RING_SUFFIX)}
    for aux_configs in (unmerged, ring_configs):
        if not aux_configs:
            continue
        if can_share_block_table(aux_configs):
            groups.append(KVCacheGroup.from_layers(aux_configs))
        else:
            # Mixed draft/target auxiliary geometry: fall back to one group
            # per layer so each keeps its own page.
            groups.extend(KVCacheGroup.from_layers({name: cfg}) for name, cfg in aux_configs.items())
    return groups


def _step5_group_width(group: KVCacheGroup) -> int:
    """Bytes one block id spans across this group's layers.

    Layers inside one group share the block id simultaneously, so their
    (padded) pages stack: this is the group's per-id width.
    """
    return sum(_padded_page(spec) for spec in group.kv_cache_specs.values())


def _step5_envelope(kv_cache_groups: list[KVCacheGroup]) -> int:
    """Per-id width of the single aliased backing: the widest group.

    Every group draws ids from the one exclusive pool, so each group's
    per-id span may start at byte 0 of the same backing; an id is owned by
    at most one group at a time, so the aliased spans never collide. The
    backing therefore only has to be as wide as the widest group.
    """
    return max(_step5_group_width(group) for group in kv_cache_groups)


def get_step5_pool_bytes_per_block(
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Physical bytes one scheduler block occupies in the aliased backing."""
    envelope = _step5_envelope(kv_cache_groups)
    widths = {_step5_group_width(group) for group in kv_cache_groups}
    logger.debug(
        "Step5 KV pool bytes/block (envelope): %d (group widths %s)",
        envelope,
        sorted(widths, reverse=True),
    )
    return envelope


def get_step5_max_memory_usage(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Per-request worst-case KV memory under the single aliased backing.

    Every id a request holds -- in any group -- pins one envelope slot in
    the backing, so the worst case is the sum of the per-group id claims
    (the sliding-window groups saturate at their admission cap, the ring
    holds one bucket, full attention grows to max_model_len) times the
    envelope width.
    """
    envelope = _step5_envelope(kv_cache_groups)
    total_pages = sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in kv_cache_groups if not group.host_resident
    )
    return total_pages * envelope


def get_step5_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe Core's block count in one envelope-sized aliased backing.

    The envelope is the widest group; Core already used its cost to select
    ``num_blocks`` and apply any configured override.
    """
    envelope = _step5_envelope(kv_cache_groups)

    page_sizes = {spec.page_size_bytes for group in kv_cache_groups for spec in group.kv_cache_specs.values()}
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
        byte_offset = 0
        for layer_name, spec in group.kv_cache_specs.items():
            layer_stride = spec.page_size_bytes * num_blocks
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
            byte_offset += layer_stride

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
