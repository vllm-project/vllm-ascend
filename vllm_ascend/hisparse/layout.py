# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

import math
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from typing import Any, NamedTuple

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX, get_hisparse_kv_cache_groups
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

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec, is_glm54_model
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.hisparse.layout import HISPARSE_RESIDENT_SUFFIX as HISPARSE_DEVICE_SUFFIX
else:
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX

HISPARSE_PAGE_TYPES = (HiSparsePageSpec,)

_HISPARSE_PAGE_SUFFIXES = (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX)


def use_expanded_hisparse_indexer(vllm_config: Any) -> bool:
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if not getattr(transfer, "is_kv_consumer", False):
        return False
    extra = transfer.kv_connector_extra_config or {}
    for child in extra.get("connectors", ()):
        options = child.get("kv_connector_extra_config") or {}
        if (
            child.get("kv_connector") == "MooncakeConnectorV2"
            and options.get("transfer_backend") == "memfabric"
            and options.get("use_layerwise", False)
        ):
            return True
    return False


class HiSparseLayout:
    """Ordinary HiSparse delegates grouping and page geometry to Core."""

    def adapt_groups(self, vllm_config, groups, configs):
        from vllm_ascend.hisparse.c8 import restore_c8_indexer_pages

        # Keep native C8 pages until a connector supports transferring all
        # kernel pages of an expanded block, including their scales.
        if use_expanded_hisparse_indexer(vllm_config):
            return groups
        return restore_c8_indexer_pages(groups, configs)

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


class Glm54HiSparseLayout(HiSparseLayout):
    """Plan GLM-5.4 window groups and retain the history needed by Push."""

    def finalize_specs(self, vllm_config, aligned_specs):
        if not use_expanded_hisparse_indexer(vllm_config):
            return aligned_specs

        # Core excludes the Indexer when sizing its spread-pages candidate.
        # Keep the whole C8 page constraint on the packed window in that pool,
        # without inflating Resident/Hot strides for models without windows.
        page_alignment = math.lcm(
            *(
                spec.page_size_bytes
                for spec in aligned_specs.values()
                if isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_sparse_li_c8
            )
        )
        if page_alignment == 1:
            return aligned_specs
        result = aligned_specs.copy()
        for name, spec in aligned_specs.items():
            if isinstance(spec, Glm54WindowCacheSpec) and spec.uses_packed_sfa_main_cache:
                alignment = math.lcm(spec.get_block_stride_alignment(), page_alignment)
                result[name] = replace(spec, block_stride_alignment=alignment)
        return result

    def adapt_groups(self, vllm_config, groups, configs):
        groups = super().adapt_groups(vllm_config, groups, configs)
        if not is_glm54_model(vllm_config):
            return groups

        def is_window(group):
            return all(isinstance(spec, Glm54WindowCacheSpec) for spec in group.kv_cache_specs.values())

        device_bytes = max(
            group.page_size_bytes for group in groups if not group.host_resident and not is_window(group)
        )
        result = []
        window_group_ids = []
        for group in groups:
            if not is_window(group):
                result.append(group)
                continue
            page_bytes = next(iter(group.kv_cache_specs.values())).page_size_bytes
            size = max(device_bytes // page_bytes, 1)
            for start in range(0, len(group.layer_names), size):
                names = group.layer_names[start : start + size]
                window_group_ids.append(len(result))
                result.append(replace(group, kv_cache_specs={name: group.kv_cache_specs[name] for name in names}))
        return self.adapt_window_retention(vllm_config, result, window_group_ids)

    @staticmethod
    def get_push_window_alignment(vllm_config, groups) -> int:
        """Return the prefix alignment of a HiSparse Push consumer."""
        cache = getattr(vllm_config, "cache_config", None)
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        # Push sees a child transfer config. The resolved cache groups, rather
        # than that config's connector list, carry the Indexer page geometry.
        if not (
            getattr(cache, "enable_prefix_caching", False)
            and getattr(transfer, "is_kv_consumer", False)
            and any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in groups)
        ):
            return 0
        dcp = vllm_config.parallel_config.decode_context_parallel_size
        sizes = (g.block_size * (dcp if g.dcp_sharded else 1) for g in groups if g.prefix_cacheable)
        return math.lcm(*sizes)

    def adapt_window_retention(self, vllm_config: Any, groups: list[Any], window_group_ids: list[int]) -> list[Any]:
        """Extend retention for builder-selected windows across HiSparse's coarse prefix alignment."""
        from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
        from vllm_ascend.core.single_type_kv_cache_manager import HiSparsePushWindowManager

        if not window_group_ids or not use_expanded_hisparse_indexer(vllm_config):
            return groups
        alignment = self.get_push_window_alignment(vllm_config, groups)
        if not alignment:
            return groups
        lookahead = max(0, getattr(vllm_config, "num_hash_lookahead_tokens", 0) - 1)
        result = groups.copy()
        for group_id in window_group_ids:
            group = groups[group_id]
            if alignment <= group.block_size:
                continue
            # Keep the last reusable Window across the possible distance to the
            # coarse boundary, including Core's existing lookahead allowance.
            updated_layouts = {
                name: replace(spec, extra_retained_tokens=alignment + max(spec.extra_retained_tokens, lookahead))
                for name, spec in group.kv_cache_specs.items()
            }
            if not isinstance(group, KVCacheGroupSpec):
                params = group.manager_config.params
                manager_config = replace(
                    group.manager_config,
                    manager_cls=HiSparsePushWindowManager,
                    params=replace(
                        params, extra_retained_tokens=alignment + max(params.extra_retained_tokens, lookahead)
                    ),
                )
                result[group_id] = replace(group, kv_cache_specs=updated_layouts, manager_config=manager_config)
            else:
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = UniformTypeKVCacheSpecs.from_specs(updated_layouts)
                    assert spec is not None
                else:
                    spec = next(iter(updated_layouts.values()))
                result[group_id] = replace(group, kv_cache_spec=spec)
        return result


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
    if any(isinstance(spec, Glm54WindowCacheSpec) for spec in specs):
        return Glm54HiSparseLayout()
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


def get_hybrid_sfa_hisparse_groups(vllm_config: VllmConfig, layers):
    """Keep native Indexer pages and group the layers that share the device pool.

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

    # The upstream layout uses regular groups to size the indexer manager block.
    # Keep them out of this call: Ascend's component-major indexer binds one
    # native kernel page per manager block and uses its own slot mapping.
    sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layer_entries)
    assert sparse_groups is not None

    def make_recurrent_groups(block_stride: int):
        grouped_names: list[list[str]] = []
        for (page_bytes, _), names in recurrent_buckets.items():
            max_layers_per_group = max(1, block_stride // page_bytes)
            num_groups = cdiv(len(names), max_layers_per_group)
            # Balance layer counts across groups to keep the largest group small.
            grouped_names.extend(names[index::num_groups] for index in range(num_groups))
        return [KVCacheGroup.from_layers({name: layers[name] for name in names}) for names in grouped_names]

    if vllm_config.cache_config.kv_cache_layout is None:
        # Before the physical layout is resolved, keep Core's sparse groups
        # and size the provisional recurrent groups from the largest sparse device group.
        largest_sparse_group_bytes = max(group.page_size_bytes for group in sparse_groups if not group.host_resident)
        return sparse_groups + make_recurrent_groups(largest_sparse_group_bytes)

    # With a resolved layout, score the full device grouping. Core returns
    # Host Source and Indexer before the Resident and Hot page groups.
    source_group, indexer_group, *page_groups = sparse_groups
    page_specs = {name: spec for group in page_groups for name, spec in group.kv_cache_specs.items()}
    page_entries = {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in page_groups
        for name, spec in group.kv_cache_specs.items()
    }
    page_runs = _get_hisparse_page_runs(source_group, page_entries)
    indexer_specs = indexer_group.kv_cache_specs.values()
    recurrent_specs = [layer_specs[name] for names in recurrent_buckets.values() for name in names]
    device_specs = [*indexer_specs, *page_specs.values(), *recurrent_specs]
    # HiSparse uses a block-outermost layout. Its alignment is common to all groups.
    alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in device_specs))
    candidate_strides = _get_candidate_block_strides(
        indexer_group.page_size_bytes,
        page_runs,
        [(page_bytes, len(names)) for (page_bytes, _), names in recurrent_buckets.items()],
        alignment,
    )

    def make_candidate_groups(block_stride: int):
        packed_pages = _repack_hisparse_page_groups(page_runs, page_entries, block_stride)
        return [source_group, indexer_group, *packed_pages, *make_recurrent_groups(block_stride)]

    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    # Core scores actual device memory use. Sorting prefers the smaller
    # candidate stride when two layouts have the same score.
    return min(
        (make_candidate_groups(stride) for stride in sorted(candidate_strides)),
        key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups),
    )
