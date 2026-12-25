# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

import math
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from typing import Any, NamedTuple

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.hisparse.layout import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_HOT_SUFFIX,
    _fill_hisparse_groups,
    _partition_hisparse_specs,
    get_hisparse_kv_cache_groups,
    get_hisparse_layers,
)
from vllm.v1.kv_cache_interface import (
    HiSparsePageSpec,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.hisparse.layout import HISPARSE_RESIDENT_SUFFIX as HISPARSE_DEVICE_SUFFIX
    from vllm.v1.hisparse.layout import get_hisparse_source_layers as get_hisparse_layers
else:
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX, get_hisparse_layers

HISPARSE_PAGE_TYPES = (HiSparsePageSpec,)

_HISPARSE_PAGE_SUFFIXES = (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX)


def _split_recurrent_bucket(names: Sequence[str], page_bytes: int, target_bytes: int) -> Iterator[list[str]]:
    max_layers = max(1, target_bytes // page_bytes)
    num_groups = cdiv(len(names), max_layers)
    # Balance layer counts across groups to keep the largest group small.
    for idx in range(num_groups):
        yield list(names[idx::num_groups])


class HiSparseLayout:
    """Default HiSparse layout delegates grouping to Core with Ascend C8/DSpark post-processing."""

    _align_c8_to_qsfa_tile = False
    _strip_mamba_padding = False

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec]) -> bool:
        return True

    def make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        """Build KV cache groups for this layout."""
        core_groups = kv_cache_planning.DefaultKVCacheConfigBuilder().get_kv_cache_groups(vllm_config, layers)
        groups = restore_c8_indexer_pages(core_groups, layers)
        speculative = getattr(vllm_config, "speculative_config", None)
        if speculative is not None and speculative.method == "dspark":
            groups = select_hisparse_groups_for_dspark(vllm_config, layers, groups, builder=builder)
        return groups

    def finalize_specs(self, vllm_config: VllmConfig, aligned_specs: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
        """Return the aligned specs to publish in the layer configs."""
        if not self._strip_mamba_padding:
            return aligned_specs
        state_padding = getattr(getattr(vllm_config, "cache_config", None), "mamba_page_size_padded", None)
        if state_padding is None:
            return aligned_specs

        # Core may rebuild state specs when fitting checkpoint blocks. Drop the
        # paired-layout padding from those final specs after shared alignment.
        final_specs = aligned_specs.copy()
        for name, spec in aligned_specs.items():
            if isinstance(spec, MambaSpec) and spec.page_size_padded == state_padding:
                final_specs[name] = replace(spec, page_size_padded=None)
        return final_specs

    @staticmethod
    def _prepare_c8_sources(
        specs: dict[str, KVCacheSpec], c8_sources: dict[str, KVCacheSpec], attn_layers: Mapping[str, Any]
    ) -> dict[str, KVCacheSpec]:
        from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE

        specs = specs.copy()
        for name, spec in c8_sources.items():
            impl = getattr(attn_layers[name], "impl", None)
            if impl is None or not getattr(impl, "enable_sparse_sfa_c8", False):
                continue
            if impl.sfa_qsfa_packed_kv_head_dim != spec.head_size:
                raise ValueError(f"Ascend HiSparse C8 layer {name} requires {spec.head_size} bytes per row.")
            # Core derives the hot layout from this source. Shared C8 slabs
            # must advance by whole QSFA pages even when the kernel accepts fewer rows.
            specs[name] = replace(
                spec,
                state_content_bytes=spec.head_size,
                block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), SFA_QSFA_TILE_SIZE * spec.head_size),
                page_size_padded=None,
            )
        return specs


class HybridSFAHiSparseLayout(HiSparseLayout):
    """Share the device pool across Indexer, Resident, Hot and recurrent groups.

    Source pages belong to a separate Host pool.
    """

    _align_c8_to_qsfa_tile = True
    _strip_mamba_padding = True

    @staticmethod
    def _is_native_indexer(spec: KVCacheSpec) -> bool:
        return isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_role is SparseCacheRole.INDEXER

    @staticmethod
    def _is_sparse_mla(spec: KVCacheSpec) -> bool:
        return isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec]) -> bool:
        return (
            any(cls._is_native_indexer(spec) for spec in specs)
            and any(isinstance(spec, MambaSpec) for spec in specs)
            and any(cls._is_sparse_mla(spec) for spec in specs)
        )

    def partition_layers(self, vllm_config: VllmConfig, layers: dict[str, KVCacheLayerConfig]):
        # TODO: Support DSpark speculative decoding with HiSparse.
        if any(layer.is_draft for layer in layers.values()):
            raise ValueError(
                "Ascend HiSparse with native SFA indexer and recurrent states does not support draft caches."
            )
        if (speculative_config := vllm_config.speculative_config) is not None and speculative_config.method not in (
            "ngram",
            "ngram_gpu",
        ):
            raise ValueError(
                "Ascend HiSparse with native SFA indexer and recurrent states only supports "
                f"ngram and ngram_gpu speculative decoding, got {speculative_config.method!r}."
            )

        sparse_layer_entries = {}
        # A recurrent bucket has one page size and one layer config. The
        # config also includes the manager policy required to share a block table.
        recurrent_buckets = defaultdict(list)
        for name, layer in layers.items():
            spec = layer.spec
            if isinstance(spec, MambaSpec):
                recurrent_buckets[spec.page_size_bytes, layer].append(name)
            elif self._is_native_indexer(spec) or self._is_sparse_mla(spec):
                sparse_layer_entries[name] = layer
            elif not isinstance(spec, HISPARSE_PAGE_TYPES):
                raise ValueError(
                    f"Unsupported cache spec in Ascend hybrid SFA HiSparse: {name} ({type(spec).__name__})."
                )
        return sparse_layer_entries, recurrent_buckets

    def finalize_specs(self, vllm_config: VllmConfig, aligned_specs: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
        state_padding = getattr(vllm_config.cache_config, "mamba_page_size_padded", None)
        if state_padding is None:
            return aligned_specs

        def make_recurrent_groups(block_stride: int):
            grouped_names = [
                chunk
                for (page_bytes, _), names in recurrent_buckets.items()
                for chunk in _split_recurrent_bucket(names, page_bytes, block_stride)
            ]
            return [KVCacheGroup.from_layers({name: layers[name] for name in names}) for names in grouped_names]

    @staticmethod
    def prepare_c8_sources(
        specs: dict[str, KVCacheSpec], c8_sources: dict[str, KVCacheSpec], attn_layers: Mapping[str, Any]
    ) -> dict[str, KVCacheSpec]:
        from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
        from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

        specs = specs.copy()
        for name, spec in c8_sources.items():
            impl = getattr(attn_layers[name], "impl", None)
            if impl is None or not getattr(impl, "enable_sparse_sfa_c8", False):
                continue
            if impl.sfa_qsfa_packed_kv_head_dim != C8_ROW_BYTES:
                raise ValueError(f"Ascend HiSparse C8 layer {name} requires {C8_ROW_BYTES} bytes per row.")
            # Core derives the hot layout from this source. Shared C8 slabs
            # must advance by whole QSFA pages even when the kernel accepts fewer rows.
            specs[name] = replace(
                spec,
                state_content_bytes=C8_ROW_BYTES,
                block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), SFA_QSFA_TILE_SIZE * C8_ROW_BYTES),
                page_size_padded=None,
            )
            # Core has already derived these pages from the logical source.
            for suffix in _HISPARSE_PAGE_SUFFIXES:
                page = specs.get(name + suffix)
                if page is not None:
                    specs[name + suffix] = replace(
                        page,
                        page_size=specs[name].page_size_bytes,
                        block_stride_alignment=specs[name].block_stride_alignment
                        if suffix == HISPARSE_HOT_SUFFIX
                        else page.block_stride_alignment,
                    )
        return specs


def get_hisparse_layout(specs: Collection[KVCacheSpec]) -> HiSparseLayout:
    for layout_cls in (PooledSFAHiSparseLayout, HybridSFAHiSparseLayout):
        if layout_cls.matches(specs):
            return layout_cls()
    return HiSparseLayout()


class _PageUnit(NamedTuple):
    layer_names: list[str]
    size_bytes: int


def _get_hisparse_page_runs(source_group, page_entries) -> list[list[_PageUnit]]:
    """Keep each Indexer leader and its followers in one indivisible unit.

    A run contains adjacent units whose leader entries match for both
    Resident and Hot. Unit sizes come from the corresponding Source pages.
    """
    source_specs = source_group.kv_cache_specs
    index_groups: list[list[str]] = []
    for name, spec in source_specs.items():
        if not index_groups or spec.is_index_group_leader:
            index_groups.append([])
        index_groups[-1].append(name)

    def page_compatibility_key(layer_names: list[str]):
        return tuple(page_entries[layer_names[0] + suffix] for suffix in _HISPARSE_PAGE_SUFFIXES)

    return [
        [_PageUnit(names, sum(source_specs[name].page_size_bytes for name in names)) for names in run]
        for _, run in groupby(index_groups, key=page_compatibility_key)
    ]


def _iter_contiguous_group_sizes(unit_sizes: Sequence[int]) -> Iterator[int]:
    """Yield the byte thresholds for packing consecutive units in one group."""
    first_size = unit_sizes[0]
    if all(size == first_size for size in unit_sizes):
        yield from range(first_size, first_size * (len(unit_sizes) + 1), first_size)
        return

    for start in range(len(unit_sizes)):
        group_bytes = 0
        for end in range(start, len(unit_sizes)):
            group_bytes += unit_sizes[end]
            yield group_bytes


def _get_candidate_block_strides(
    indexer_bytes: int,
    page_runs: list[list[_PageUnit]],
    recurrent_page_counts: list[tuple[int, int]],
    alignment: int,
) -> set[int]:
    """Find aligned strides where a new group size becomes possible."""
    run_sizes = [[unit.size_bytes for unit in run] for run in page_runs]
    min_stride = round_up(
        max(
            indexer_bytes,
            max(max(sizes) for sizes in run_sizes),
            max(page_bytes for page_bytes, _ in recurrent_page_counts),
        ),
        alignment,
    )
    candidates = {min_stride}
    for page_bytes, num_layers in recurrent_page_counts:
        for count in range(min_stride // page_bytes + 1, num_layers + 1):
            candidates.add(round_up(page_bytes * count, alignment))
    for sizes in run_sizes:
        candidates.update(
            round_up(group_bytes, alignment)
            for group_bytes in _iter_contiguous_group_sizes(sizes)
            if group_bytes > min_stride
        )
    return candidates


def _repack_hisparse_page_groups(page_runs: list[list[_PageUnit]], page_entries, block_stride: int):
    """Build Resident and Hot groups from the same partitions."""
    partitions: list[list[str]] = []
    for run in page_runs:
        partition: list[str] = []
        used_bytes = 0
        for unit in run:
            if used_bytes + unit.size_bytes > block_stride:
                partitions.append(partition)
                partition = []
                used_bytes = 0
            partition.extend(unit.layer_names)
            used_bytes += unit.size_bytes
        partitions.append(partition)

    groups = []
    for suffix in _HISPARSE_PAGE_SUFFIXES:
        for partition in partitions:
            group_entries = {name + suffix: page_entries[name + suffix] for name in partition}
            groups.append(KVCacheGroup.from_layers(group_entries, enable_kv_transfer=False))
    return groups
