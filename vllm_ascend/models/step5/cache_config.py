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

Core derives the pool cost from a one-block placement.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import _bucket_layers, _get_kv_cache_bytes_per_block, can_share_block_table
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheSpec, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

_STEP5_RING_SUFFIX = ".csa_tail_ring"
_STEP5_SUMMARY_SUFFIX = ".sparse_summary_cache"
_STEP5_AUX_SUFFIXES = (_STEP5_RING_SUFFIX, _STEP5_SUMMARY_SUFFIX)


def is_step5_kv_cache_spec(kv_cache_spec: dict[str, KVCacheSpec]) -> bool:
    """Whether the model carries the Step5 CSA auxiliary cache layers."""
    return any(name.endswith(_STEP5_AUX_SUFFIXES) for name in kv_cache_spec)


def is_step5_groups(kv_cache_groups: list[KVCacheGroup]) -> bool:
    return any(name.endswith(_STEP5_AUX_SUFFIXES) for group in kv_cache_groups for name in group.layer_names)


def get_step5_kv_cache_groups(
    vllm_config: VllmConfig,
    layers: dict[str, KVCacheLayerConfig],
    default_groups: Callable,
) -> list[KVCacheGroup]:
    """Let Core group main layers without expanding small summary or ring pages."""
    main = {name: layer for name, layer in layers.items() if not name.endswith(_STEP5_AUX_SUFFIXES)}
    groups = default_groups(vllm_config, main) if main else []
    summaries = {name: layer for name, layer in layers.items() if name.endswith(_STEP5_SUMMARY_SUFFIX)}
    rings = {name: layer for name, layer in layers.items() if name.endswith(_STEP5_RING_SUFFIX)}
    # Summaries follow their parent's block IDs. Rings have a separate lifetime.
    for i, group in enumerate(groups):
        extra = {
            n: layer for n, layer in summaries.items() if n.removesuffix(_STEP5_SUMMARY_SUFFIX) in group.kv_cache_specs
        }
        if not extra:
            continue
        members = {n: replace(main[n], spec=spec) for n, spec in group.kv_cache_specs.items()}
        members.update(extra)
        if can_share_block_table(members):
            groups[i] = replace(group, kv_cache_specs={n: layer.spec for n, layer in members.items()})
            for name in extra:
                del summaries[name]
    for aux in (summaries, rings):
        groups.extend(KVCacheGroup.from_layers(bucket) for bucket in _bucket_layers(aux))
    return groups


def get_step5_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe Core's block count in one envelope-sized aliased backing.

    The envelope is the widest group; Core already used its cost to select
    ``num_blocks`` and apply any configured override.
    """
    envelope = _get_kv_cache_bytes_per_block(kv_cache_groups, KVCacheLayout.LBNHC)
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


class Step5CacheMixin:
    @classmethod
    def get_kv_cache_groups(cls, vllm_config, layer_configs):
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        if is_step5_kv_cache_spec({name: layer.spec for name, layer in layer_configs.items()}):
            return get_step5_kv_cache_groups(vllm_config, layer_configs, get_kv_cache_groups)
        return get_kv_cache_groups(vllm_config, layer_configs)

    @staticmethod
    def get_ascend_kv_cache_config(config, groups, num_blocks):
        if not is_step5_groups(groups):
            return None
        return get_step5_kv_cache_config_from_groups(config, groups, num_blocks)
