# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

import math
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, replace
from itertools import count, groupby
from typing import Any, NamedTuple

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX, get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    HiSparsePageSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.hisparse.layout import HISPARSE_RESIDENT_SUFFIX as HISPARSE_DEVICE_SUFFIX
else:
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX

HISPARSE_PAGE_TYPES = (HiSparsePageSpec,)

C8_INDEXER_PAGE_SIZE = 128
_HISPARSE_PAGE_SUFFIXES = (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX)


class HiSparseLayout:
    """Ordinary HiSparse delegates grouping and page geometry to Core."""

    def partition_layers(self, vllm_config: VllmConfig, layers, specs):
        """Return sparse layers and recurrent buckets for a custom grouping, if needed."""
        return None

    def resolve_specs(
        self,
        vllm_config: VllmConfig,
        specs: dict[str, KVCacheSpec],
        attn_layers: Mapping[str, Any],
        configs: dict[str, Any],
        c8_sources: dict[str, KVCacheSpec],
    ) -> tuple[dict[str, KVCacheSpec], dict[str, Any]]:
        from vllm.v1.hisparse.binding import resolve_hisparse_specs

        resolved_configs = resolve_hisparse_specs(
            vllm_config,
            {name: replace(configs[name], spec=spec) for name, spec in specs.items()},
            attn_layers,
        )
        resolved_specs = {name: config.spec for name, config in resolved_configs.items()}
        return resolved_specs, resolved_configs

    def finalize_specs(self, vllm_config: VllmConfig, aligned_specs: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
        """Return the aligned specs to publish in the layer configs."""
        return aligned_specs


class HybridSFAHiSparseLayout(HiSparseLayout):
    """Share the device pool across Indexer, Resident, Hot and recurrent groups.

    Source pages belong to a separate Host pool.
    """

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

    def partition_layers(self, vllm_config: VllmConfig, layers, specs):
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
        for name, spec in specs.items():
            if isinstance(spec, MambaSpec):
                recurrent_buckets[spec.page_size_bytes, layers[name]].append(name)
            elif self._is_native_indexer(spec) or self._is_sparse_mla(spec):
                sparse_layer_entries[name] = layers[name]
            elif not isinstance(spec, HISPARSE_PAGE_TYPES):
                raise ValueError(
                    f"Unsupported cache spec in Ascend hybrid SFA HiSparse: {name} ({type(spec).__name__})."
                )
        return sparse_layer_entries, recurrent_buckets

    def resolve_specs(
        self,
        vllm_config: VllmConfig,
        specs: dict[str, KVCacheSpec],
        attn_layers: Mapping[str, Any],
        configs: dict[str, Any],
        c8_sources: dict[str, KVCacheSpec],
    ) -> tuple[dict[str, KVCacheSpec], dict[str, Any]]:
        if c8_sources:
            specs = self._prepare_c8_sources(specs, c8_sources, attn_layers)
        return super().resolve_specs(vllm_config, specs, attn_layers, configs, c8_sources)

    def finalize_specs(self, vllm_config: VllmConfig, aligned_specs: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
        state_padding = getattr(vllm_config.cache_config, "mamba_page_size_padded", None)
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
        return specs


def get_hisparse_layout(specs: Collection[KVCacheSpec]) -> HiSparseLayout:
    if HybridSFAHiSparseLayout.matches(specs):
        return HybridSFAHiSparseLayout()
    return HiSparseLayout()


has_hybrid_sfa_hisparse_specs = HybridSFAHiSparseLayout.matches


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
        for layers_per_group in range(min_stride // page_bytes + 1, num_layers + 1):
            candidates.add(round_up(page_bytes * layers_per_group, alignment))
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


@dataclass(kw_only=True)
class _HiSparseMambaGroup(KVCacheGroup):
    """Size the decode checkpoint against the packed Indexer block."""

    indexer_block_size: int

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        # TODO: Drop this override when Core sizes the decode hold from the
        # scheduler block (vllm#70838). The global block size can still be the
        # smaller Host page. Only the memory estimate needs the Indexer size.
        config = copy(vllm_config)
        config.cache_config = copy(vllm_config.cache_config)
        config.cache_config.block_size = self.indexer_block_size
        return super().max_allocated_blocks_per_request(config)


def _can_pack_indexer(
    vllm_config: VllmConfig, group: KVCacheGroup, recurrent_buckets: Collection[tuple[int, KVCacheLayerConfig]]
) -> bool:
    # Only the local HiSparse connector uses the shared slab without
    # transferring individual Indexer layers or sharding their block tables.
    transfer = vllm_config.kv_transfer_config
    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    if (
        transfer is None
        or transfer.kv_connector != "HiSparseConnector"
        or transfer.kv_connector_module_path
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or cache.get_resolved_kv_cache_layout() != KVCacheLayout.BLHNC
        or group.block_size != C8_INDEXER_PAGE_SIZE
        or group.manager_cls is not FullAttentionManager
    ):
        return False
    # The packed Indexer determines the common block size only when the
    # Host and recurrent groups are all on the native page size.
    if cache.enable_prefix_caching and any(
        entry.manager_cls is not MambaManager or entry.spec.block_size != group.block_size
        for _, entry in recurrent_buckets
    ):
        return False
    # One homogeneous Core tensor can be viewed as [block, page, layer, ...].
    specs = group.kv_cache_specs.values()
    spec = next(iter(specs))
    return (
        isinstance(spec, AscendSFAIndexerCacheSpec)
        and spec.cache_sparse_li_c8
        and spec.indexer_cp_size == 1
        and spec.sfa_dcp_replicated_indexer_size == 1
        and spec.tokens_per_state == 1
        and spec.block_table_block_size in (None, group.block_size)
        and all(other == spec for other in specs)
    )


def _pack_indexer_group(group: KVCacheGroup, pages: int) -> KVCacheGroup:
    spec = next(iter(group.kv_cache_specs.values()))
    assert isinstance(spec, AscendSFAIndexerCacheSpec)
    block_size = group.block_size * pages
    # As in Core's _fill_hisparse_groups, scale the manager block. On Ascend
    # each kernel page spans all layers, so stride / pages must stay aligned.
    # mypy --follow-imports skip cannot see the inherited stride field.
    packed = replace(  # type: ignore[call-arg]
        spec.copy_with_new_block_size(block_size),
        block_table_block_size=block_size,
        block_stride_alignment=spec.get_block_stride_alignment() * pages,
    )
    return replace(group, block_size=block_size, kv_cache_specs=dict.fromkeys(group.layer_names, packed))


def get_hybrid_sfa_hisparse_groups(vllm_config: VllmConfig, layers):
    """Choose the Indexer page count and grouping that minimize device memory.

    The layers mapping contains KVCacheLayerConfig values.
    """
    attention_config = getattr(vllm_config, "attention_config", None)
    if getattr(attention_config, "hisparse_config", None) is None:
        return None
    layer_specs = {name: layer.spec for name, layer in layers.items()}
    partition = get_hisparse_layout(layer_specs.values()).partition_layers(vllm_config, layers, layer_specs)
    if partition is None:
        return None
    sparse_layer_entries, recurrent_buckets = partition

    # With no regular groups Core starts with one native Indexer page.
    # Include the recurrent states when scoring the complete layout below.
    sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layer_entries)
    assert sparse_groups is not None

    def make_recurrent_groups(block_stride: int, indexer_block_size: int | None = None):
        grouped_names: list[list[str]] = []
        for (page_bytes, _), names in recurrent_buckets.items():
            max_layers_per_group = max(1, block_stride // page_bytes)
            num_groups = cdiv(len(names), max_layers_per_group)
            # Balance layer counts across groups to keep the largest group small.
            grouped_names.extend(names[index::num_groups] for index in range(num_groups))
        entries = ({name: layers[name] for name in names} for names in grouped_names)
        if indexer_block_size is not None:
            return [_HiSparseMambaGroup.from_layers(group, indexer_block_size=indexer_block_size) for group in entries]
        return [KVCacheGroup.from_layers(group) for group in entries]

    if vllm_config.cache_config.kv_cache_layout is None:
        # Before the physical layout is resolved, keep Core's sparse groups
        # and size the provisional recurrent groups from the largest sparse device group.
        largest_sparse_group_bytes = max(group.page_size_bytes for group in sparse_groups if not group.host_resident)
        return sparse_groups + make_recurrent_groups(largest_sparse_group_bytes)

    # With a resolved layout, score the full device grouping. Core returns
    # Host Source and Indexer before the Resident and Hot page groups.
    source_group, indexer_group, *page_groups = sparse_groups
    page_entries = {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in page_groups
        for name, spec in group.kv_cache_specs.items()
    }
    page_runs = _get_hisparse_page_runs(source_group, page_entries)
    recurrent_page_counts = [(size, len(names)) for (size, _), names in recurrent_buckets.items()]
    other_specs = [entry.spec for entry in page_entries.values()]
    other_specs.extend(entry.spec for _, entry in recurrent_buckets)
    other_alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in other_specs))
    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()

    native_page_bytes = indexer_group.page_size_bytes
    native_pages = indexer_group.max_allocated_blocks_per_request(vllm_config)
    can_pack = source_group.block_size == indexer_group.block_size and _can_pack_indexer(
        vllm_config, indexer_group, recurrent_buckets
    )
    min_blocks = 0
    if can_pack:
        # Even with an unlimited stride each run needs its page groups and
        # each recurrent bucket needs at least one device block.
        full_stride = sum(unit.size_bytes for run in page_runs for unit in run)
        merged_pages = _repack_hisparse_page_groups(page_runs, page_entries, full_stride)
        min_blocks = len(recurrent_buckets) + sum(g.max_allocated_blocks_per_request(vllm_config) for g in merged_pages)

    page_counts = count(1) if can_pack else (1,)
    best_cost = math.inf
    best_groups = None
    for pages in page_counts:
        # A stride must fit 'pages' native pages. Across all blocks the
        # Indexer payload is fixed, so this bound grows monotonically.
        if native_page_bytes * (max(native_pages, pages) + pages * min_blocks) >= best_cost:
            break
        indexer = indexer_group if pages == 1 else _pack_indexer_group(indexer_group, pages)
        packed_apc = pages > 1 and vllm_config.cache_config.enable_prefix_caching
        alignment = math.lcm(
            other_alignment, *(s.get_block_stride_alignment() for s in indexer.kv_cache_specs.values())
        )
        strides = _get_candidate_block_strides(indexer.page_size_bytes, page_runs, recurrent_page_counts, alignment)
        min_request_blocks = cdiv(native_pages, pages) + min_blocks
        # Preserve the single-page layout on ties, then prefer smaller strides.
        for stride in sorted(strides):
            # A grouping that Core fits in a smaller stride was already
            # considered at that stride (or with fewer groups).
            if stride * min_request_blocks >= best_cost:
                break
            groups = [source_group, indexer]
            groups.extend(_repack_hisparse_page_groups(page_runs, page_entries, stride))
            groups.extend(make_recurrent_groups(stride, indexer.block_size if packed_apc else None))
            cost = kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups)
            if cost < best_cost:
                best_cost, best_groups = cost, groups
    assert best_groups is not None
    return best_groups
