# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

import math
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import fields, replace
from itertools import groupby
from typing import Any, NamedTuple, cast

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.hisparse.layout import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_HOT_SUFFIX,
    _fill_hisparse_groups,
    _partition_hisparse_specs,
    get_hisparse_kv_cache_groups,
    get_hisparse_layers,
)
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES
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
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.dspark import select_hisparse_groups_for_dspark
from vllm_ascend.hisparse.indexer_pool import IndexerManager
from vllm_ascend.hisparse.utils import CANN_KPOOL_MAX_POOLED_ROWS, is_pooled_hisparse_indexer
from vllm_ascend.models.common.kv_cache import resolve_cache_model_cls
from vllm_ascend.models.glm54.cache_config import Glm54WindowLayerConfig

HISPARSE_PAGE_TYPES = (HiSparsePageSpec,)

_HISPARSE_PAGE_SUFFIXES = (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX)


def get_hisparse_prefix_alignment(groups: Sequence[KVCacheGroup], dcp_size: int) -> int:
    sizes = (g.block_size * (dcp_size if g.dcp_sharded else 1) for g in groups if g.prefix_cacheable)
    return math.lcm(*sizes)


def _split_recurrent_bucket(names: Sequence[str], page_bytes: int, target_bytes: int) -> Iterator[list[str]]:
    max_layers = max(1, target_bytes // page_bytes)
    num_groups = cdiv(len(names), max_layers)
    # Balance layer counts across groups to keep the largest group small.
    for idx in range(num_groups):
        yield list(names[idx::num_groups])


def check_hisparse_grouping(vllm_config: VllmConfig, layers) -> None:
    """Only opted-in models may hand their own grouping over to HiSparse."""
    model_cls = resolve_cache_model_cls(vllm_config)
    if model_cls is None:
        return
    if getattr(model_cls, "supports_ascend_hisparse_grouping", False) is not True:
        # Preserve Core's model grouping / HiSparse conflict check.
        kv_cache_planning.DefaultKVCacheConfigBuilder().get_kv_cache_groups(vllm_config, layers)


class HiSparseLayout:
    """Default HiSparse layout delegates grouping to Core with Ascend C8/DSpark post-processing."""

    _align_c8_to_qsfa_tile = False
    _strip_mamba_padding = False

    def __init__(self, configs: Mapping[str, KVCacheLayerConfig] | None = None):
        self.configs = configs or {}

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec], configs: Mapping[str, KVCacheLayerConfig] | None = None) -> bool:
        return True

    def adapt_groups(self, vllm_config, groups):
        return groups

    def make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        check_hisparse_grouping(vllm_config, layers)
        return self._make_groups(vllm_config, layers, builder=builder)

    def _make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        """Build KV cache groups for this layout."""
        core_groups = kv_cache_planning.get_kv_cache_groups(vllm_config, layers)
        groups = self.adapt_groups(vllm_config, core_groups)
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


class Glm54HiSparseLayout(HiSparseLayout):
    """Plan GLM-5.4 window groups and retain the history needed by PD consumers."""

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec], configs: Mapping[str, KVCacheLayerConfig] | None = None) -> bool:
        return any(isinstance(config, Glm54WindowLayerConfig) for config in (configs or {}).values())

    def _is_window_layer(self, name: str) -> bool:
        return isinstance(self.configs.get(name), Glm54WindowLayerConfig)

    def finalize_specs(self, vllm_config, aligned_specs):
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
            if (
                self._is_window_layer(name)
                and isinstance(spec, AscendMLAAttentionSpec)
                and spec.uses_packed_sfa_main_cache
            ):
                alignment = math.lcm(spec.get_block_stride_alignment(), page_alignment)
                result[name] = replace(cast(KVCacheSpec, spec), block_stride_alignment=alignment)
        return result

    def adapt_groups(self, vllm_config, groups):
        def is_window(group):
            return issubclass(group.manager_cls, SlidingWindowManager) and all(
                self._is_window_layer(name) for name in group.layer_names
            )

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
    def get_pd_window_alignment(vllm_config: VllmConfig, groups: list[KVCacheGroup]) -> int:
        """Return the prefix alignment for MemFabric Push and Pull consumers."""
        from vllm_ascend.hisparse.host_pool import uses_memfabric_pd

        # A colocated HiSparseConnector also reports is_kv_consumer for kv_both.
        transfer = vllm_config.kv_transfer_config
        if not (
            transfer is not None
            and transfer.is_kv_consumer
            and uses_memfabric_pd(transfer)
            and vllm_config.cache_config.enable_prefix_caching
            and any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in groups)
        ):
            return 0
        dcp = vllm_config.parallel_config.decode_context_parallel_size
        return get_hisparse_prefix_alignment(groups, dcp)

    def adapt_window_retention(
        self, vllm_config: VllmConfig, groups: list[KVCacheGroup], window_group_ids: list[int]
    ) -> list[KVCacheGroup]:
        """Extend retention for builder-selected windows across HiSparse's coarse prefix alignment."""
        from vllm_ascend.core.single_type_kv_cache_manager import HiSparsePushWindowManager

        alignment = self.get_pd_window_alignment(vllm_config, groups) if window_group_ids else 0
        if not alignment:
            return groups
        lookahead = max(0, vllm_config.num_hash_lookahead_tokens - 1)
        result = groups.copy()
        for group_id in window_group_ids:
            group = groups[group_id]
            if alignment <= group.block_size:
                continue
            # Keep the last reusable Window across the possible distance to the
            # coarse boundary, including Core's existing lookahead allowance.
            params = group.manager_config.params
            manager_config = replace(
                group.manager_config,
                manager_cls=HiSparsePushWindowManager,
                params=replace(params, extra_retained_tokens=alignment + max(params.extra_retained_tokens, lookahead)),
            )
            result[group_id] = replace(group, manager_config=manager_config)
        return result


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
    def matches(cls, specs: Collection[KVCacheSpec], configs: Mapping[str, KVCacheLayerConfig] | None = None) -> bool:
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

    def _make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        sparse_layer_entries, recurrent_buckets = self.partition_layers(vllm_config, layers)

        # The upstream layout uses regular groups to size the indexer manager block.
        # Keep them out of this call: Ascend's component-major indexer binds one
        # native kernel page per manager block and uses its own slot mapping.
        sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layer_entries)
        assert sparse_groups is not None

        def make_recurrent_groups(block_stride: int, group_cls: type[KVCacheGroup] = KVCacheGroup):
            grouped_names = [
                chunk
                for (page_bytes, _), names in recurrent_buckets.items()
                for chunk in _split_recurrent_bucket(names, page_bytes, block_stride)
            ]
            return [group_cls.from_layers({name: layers[name] for name in names}) for names in grouped_names]

        if vllm_config.cache_config.kv_cache_layout is None:
            # Before the physical layout is resolved, keep Core's sparse groups
            # and size the provisional recurrent groups from the largest sparse device group.
            largest_sparse_group_bytes = max(
                group.page_size_bytes for group in sparse_groups if not group.host_resident
            )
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
        indexer_spec = next(iter(indexer_specs))
        assert isinstance(indexer_spec, AscendSFAIndexerCacheSpec)
        recurrent_specs = [layers[name].spec for names in recurrent_buckets.values() for name in names]
        device_specs = [*indexer_specs, *page_specs.values(), *recurrent_specs]
        # HiSparse uses a block-outermost layout. Its alignment is common to all groups.
        alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in device_specs))
        candidate_strides = _get_candidate_block_strides(
            indexer_group.page_size_bytes,
            page_runs,
            [(page_bytes, len(names)) for (page_bytes, _), names in recurrent_buckets.items()],
            alignment,
        )

        cache = vllm_config.cache_config
        local_kv_only = _uses_only_local_kv(vllm_config)
        native_alignment = source_group.block_size == indexer_group.block_size and (
            not cache.enable_prefix_caching
            or _uses_native_checkpoint_alignment(indexer_group.block_size, recurrent_buckets)
        )
        # Resident keeps its active tail even when the Indexer falls back to single pages.
        resident_group_cls = _LocalResidentGroup if local_kv_only else KVCacheGroup
        recurrent_group_cls: type[KVCacheGroup] = KVCacheGroup
        scoring_config = vllm_config
        if local_kv_only and cache.enable_prefix_caching and native_alignment:
            recurrent_group_cls = _HiSparseMambaGroup
            scoring_config = _with_native_block_size(vllm_config, indexer_group.block_size)

        def make_candidate_groups(block_stride: int):
            page_groups = _repack_hisparse_page_groups(page_runs, page_entries, block_stride, resident_group_cls)
            recurrent_groups = make_recurrent_groups(block_stride, recurrent_group_cls)
            return [source_group, indexer_group, *page_groups, *recurrent_groups]

        scoring_builder = builder or kv_cache_planning.DefaultKVCacheConfigBuilder()
        # Core scores actual device memory use. Sorting prefers the smaller
        # candidate stride when two layouts have the same score.
        groups = min(
            (make_candidate_groups(stride) for stride in sorted(candidate_strides)),
            key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(
                scoring_builder, scoring_config, groups
            ),
        )
        layout = cache.get_resolved_kv_cache_layout()
        if local_kv_only and native_alignment and _can_pack_indexer(layout, indexer_group, indexer_spec):
            # Packing must not widen the selected stride and increase recurrent padding.
            stride = kv_cache_planning._pool_bytes_per_block_from_builder(scoring_builder, scoring_config, groups)
            groups[1] = _pack_indexer_group(indexer_group, indexer_spec, stride, groups[2:], scoring_config)
        return groups


class PooledSFAHiSparseLayout(HiSparseLayout):
    """Pack compact recurrent groups, fill pooled Indexer pages like Core, and
    align recurrent blocks to the Indexer page for fine-grained prefix hits."""

    _align_c8_to_qsfa_tile = True
    _strip_mamba_padding = True

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec], configs: Mapping[str, KVCacheLayerConfig] | None = None) -> bool:
        return any(is_pooled_hisparse_indexer(spec) for spec in specs)

    def _make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        del builder
        sparse_layers = get_hisparse_layers(layers)
        host_specs, indexer_specs = _partition_hisparse_specs({name: lc.spec for name, lc in sparse_layers.items()})
        if not all(
            is_pooled_hisparse_indexer(spec)
            and spec.tokens_per_state == 4
            and spec.scale_dim == 1
            and (spec.dtype, spec.scale_dtype) in ((torch.float8_e4m3fn, torch.float32), (torch.int8, torch.float16))
            for spec in indexer_specs.values()
        ):
            raise ValueError("Pooled HiSparse requires FP8/FP32 or INT8/FP16 pooled indexer scales.")

        # Pack recurrent (KDA) layers to fill the device block floor already set
        # by sparse Host pages and other non-Mamba groups without inflating the
        # shared pool stride. Small per-layer states (e.g. A3 TP16 BF16 SSM) pack
        # multiple layers per group, while larger states (A5 TP8 or TP1 pure DP)
        # stay at 1 layer/group to avoid bloating Resident/Hot and KPool blocks.
        other_layers = {
            name: lc
            for name, lc in layers.items()
            if name not in sparse_layers and not isinstance(lc.spec, HiSparsePageSpec)
        }
        mamba_layers = {name: lc for name, lc in other_layers.items() if isinstance(lc.spec, MambaSpec)}
        non_mamba_other = {name: lc for name, lc in other_layers.items() if name not in mamba_layers}

        regular_groups: list[KVCacheGroup] = (
            kv_cache_planning.get_kv_cache_groups(vllm_config, non_mamba_other) if non_mamba_other else []
        )
        host_page_bytes = sum(spec.page_size_bytes for spec in host_specs.values())
        target_bytes = max(host_page_bytes, max((g.page_size_bytes for g in regular_groups), default=0))
        for bucket in kv_cache_planning._bucket_layers(mamba_layers):
            names = list(bucket)
            layer_bytes = next(iter(bucket.values())).spec.page_size_bytes
            for chunk in _split_recurrent_bucket(names, layer_bytes, target_bytes):
                regular_groups.append(KVCacheGroup.from_layers({name: bucket[name] for name in chunk}))

        block_bytes = max(target_bytes, max((g.page_size_bytes for g in regular_groups), default=0))
        groups = _fill_hisparse_groups(
            vllm_config,
            sparse_layers,
            regular_groups,
            block_bytes,
            spread_indexer_pages=False,
        )

        # Bound pooled Indexer pages to CANN PoolKeyIndexer's 2048-row ceiling.
        (indexer_group,) = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER]
        sample_base = next(iter(indexer_specs.values()))
        max_tokens = (
            CANN_KPOOL_MAX_POOLED_ROWS * sample_base.tokens_per_state // sample_base.block_size
        ) * sample_base.block_size
        indexer_block_size = min(indexer_group.block_size, max_tokens)

        result: list[KVCacheGroup] = []
        for group in groups:
            if group.role is KVCacheGroupRole.HISPARSE_INDEXER and group.block_size > indexer_block_size:
                pages = {
                    name: indexer_specs[name].copy_with_new_block_size(indexer_block_size) for name in group.layer_names
                }
                group = replace(group, kv_cache_specs=pages, block_size=indexer_block_size)
            elif (
                vllm_config.cache_config.enable_prefix_caching
                and group.layer_names[0] in mamba_layers
                and group.block_size < indexer_block_size
                and indexer_block_size % group.block_size == 0
            ):
                pages = {
                    name: spec.copy_with_new_block_size(indexer_block_size)
                    for name, spec in group.kv_cache_specs.items()
                }
                group = replace(group, kv_cache_specs=pages, block_size=indexer_block_size)
            result.append(group)
        return result


def get_hisparse_layout(
    specs: Collection[KVCacheSpec], configs: Mapping[str, KVCacheLayerConfig] | None = None
) -> HiSparseLayout:
    for layout_cls in (PooledSFAHiSparseLayout, HybridSFAHiSparseLayout, Glm54HiSparseLayout):
        if layout_cls.matches(specs, configs):
            return layout_cls(configs)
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


class _LocalResidentGroup(KVCacheGroup):
    """Include pinned pages that overlap the next chunk in the device budget."""

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        # TODO: Drop this override when Core sizes the in-flight window
        # with the tail kept by HiSparseCoordinator._iter_releasable_pages.
        window = super().max_allocated_blocks_per_request(vllm_config)
        return min(window + ACTIVE_TAIL_PAGES, cdiv(vllm_config.model_config.max_model_len, self.block_size))


def _repack_hisparse_page_groups(
    page_runs: list[list[_PageUnit]],
    page_entries,
    block_stride: int,
    resident_group_cls: type[KVCacheGroup] = KVCacheGroup,
):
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
        group_cls = resident_group_cls if suffix == HISPARSE_DEVICE_SUFFIX else KVCacheGroup
        for partition in partitions:
            group_entries = {name + suffix: page_entries[name + suffix] for name in partition}
            groups.append(group_cls.from_layers(group_entries, enable_kv_transfer=False))
    return groups


def apply_hisparse_ascendstore_admission(vllm_config, groups):
    if vllm_config.attention_config.hisparse_config is None:
        return groups
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import uses_hisparse_store_views

    if not uses_hisparse_store_views(vllm_config.kv_transfer_config):
        return groups

    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
        AscendStoreHiSparseResidentSpec,
    )

    for i, group in enumerate(groups):
        if group.manager_cls is HiSparseDeviceManager:
            resident_specs = {
                name: AscendStoreHiSparseResidentSpec(
                    **{field.name: getattr(spec, field.name) for field in fields(spec) if field.init}
                )
                for name, spec in group.kv_cache_specs.items()
            }
            groups[i] = replace(
                group,
                kv_cache_specs=resident_specs,
                manager_config=AscendStoreHiSparseResidentManager.config(),
            )
    return groups


def _with_native_block_size(vllm_config: VllmConfig, block_size: int) -> VllmConfig:
    # TODO: Drop this workaround when Core sizes the decode hold from the
    # scheduler block (vllm#70838). The global size may still be the
    # pre-HiSparse hybrid block even after all groups use native pages.
    if vllm_config.cache_config.block_size == block_size:
        return vllm_config
    config = copy(vllm_config)
    config.cache_config = copy(vllm_config.cache_config)
    config.cache_config.block_size = block_size
    return config


class _HiSparseMambaGroup(KVCacheGroup):
    """All local groups use the native page for checkpoint alignment."""

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        # Core can also score the selected groups with the original config.
        return super().max_allocated_blocks_per_request(_with_native_block_size(vllm_config, self.block_size))


def _uses_only_local_kv(vllm_config: VllmConfig) -> bool:
    """External KV imports have separate Resident admission and require physical block IDs."""
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return True
    if transfer.connector_names() != ["HiSparseConnector"]:
        return False

    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector

    # Resolve the actual implementation, including a single wrapped HiSparse child.
    if transfer.kv_connector == "MultiConnector" and not transfer.kv_connector_module_path:
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

        (child,) = transfer.kv_connector_extra_config["connectors"]
        transfer = MultiConnector._build_child_config(transfer, child)
    connector = KVConnectorFactory.get_connector_class(transfer)
    # TODO: Allow external hits once Core can zero imported pages without treating
    # logical page IDs as physical block IDs (vllm-project/vllm#71224).
    return connector.get_num_new_matched_tokens is HiSparseConnector.get_num_new_matched_tokens


def _uses_native_checkpoint_alignment(
    block_size: int,
    recurrent_buckets: Collection[tuple[int, KVCacheLayerConfig]],
) -> bool:
    return all(
        entry.manager_cls is MambaManager and entry.spec.block_size == block_size for _, entry in recurrent_buckets
    )


def _can_pack_indexer(layout: KVCacheLayout, group: KVCacheGroup, spec: AscendSFAIndexerCacheSpec) -> bool:
    # Each block holds contiguous layer pages. C8 has one head, so both
    # BLHNC and BLNHC store the same rows within a page.
    if not (layout.is_block_outermost and layout.is_block_compact):
        return False
    # Packing replaces the manager and uses one native C8 spec for all layers.
    return (
        group.manager_cls is FullAttentionManager
        and spec.cache_sparse_li_c8
        and spec.indexer_cp_size == spec.tokens_per_state == 1
        and all(other == spec for other in group.kv_cache_specs.values())
    )


def _blocks_per_slab(stride: int, page_bytes: int, alignment: int) -> int:
    """Each native page must start at an aligned offset within the existing slab."""
    return next(n for n in range(stride // page_bytes, 0, -1) if stride % (n * alignment) == 0)


def _pack_indexer_group(
    group: KVCacheGroup,
    spec: AscendSFAIndexerCacheSpec,
    stride: int,
    other_groups: list[KVCacheGroup],
    vllm_config: VllmConfig,
) -> KVCacheGroup:
    """Keep native table entries even if hybrid alignment previously enlarged the block."""
    blocks_per_slab = _blocks_per_slab(stride, group.page_size_bytes, spec.get_block_stride_alignment())
    if blocks_per_slab == 1:
        if spec.block_table_block_size in (None, group.block_size):
            return group
        native_spec = replace(spec, block_table_block_size=group.block_size)
        return replace(group, kv_cache_specs=dict.fromkeys(group.layer_names, native_spec))

    # An APC hit must leave room for every other device group.
    other_group_blocks = sum(g.max_allocated_blocks_per_request(vllm_config) for g in other_groups)
    # mypy --follow-imports skip cannot see the inherited stride field.
    packed_spec = replace(  # type: ignore[call-arg]
        spec,
        block_table_block_size=group.block_size,
        block_stride_alignment=spec.get_block_stride_alignment() * blocks_per_slab,
    )
    return replace(
        group,
        kv_cache_specs=dict.fromkeys(group.layer_names, packed_spec),
        manager_config=IndexerManager.config(blocks_per_slab=blocks_per_slab, other_blocks=other_group_blocks),
    )
