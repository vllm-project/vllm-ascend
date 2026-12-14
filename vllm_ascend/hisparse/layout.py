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
from vllm.logger import logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX, HISPARSE_RESIDENT_SUFFIX, get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.dspark import plan_hisparse_draft_groups

_HISPARSE_PAGE_SUFFIXES = (HISPARSE_RESIDENT_SUFFIX, HISPARSE_HOT_SUFFIX)

HISPARSE_PAGE_TYPES = (HiSparseResidentSpec, HiSparseHotSpec)


def get_group_layer_layouts(group: KVCacheGroupSpec) -> dict[str, KVCacheSpec]:
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return {name: spec.kv_cache_specs[name] for name in group.layer_names}
    return dict.fromkeys(group.layer_names, spec)


class HiSparseLayout:
    """Ordinary HiSparse delegates grouping and page geometry to Core."""

    def resolve_specs(
        self,
        vllm_config: VllmConfig,
        specs: dict[str, KVCacheSpec],
        attn_layers: Mapping[str, Any],
        c8_sources: dict[str, KVCacheSpec],
    ) -> dict[str, KVCacheSpec]:
        from vllm.v1.hisparse.binding import resolve_hisparse_specs

        return resolve_hisparse_specs(vllm_config, specs, attn_layers)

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

    def partition_layers(self, vllm_config: VllmConfig, specs: dict[str, KVCacheSpec]):
        speculative = vllm_config.speculative_config
        method = speculative.method if speculative is not None else None
        if method not in (None, "ngram", "ngram_gpu", "dspark"):
            raise ValueError(f"Ascend hybrid SFA HiSparse does not support speculative method {method!r}.")
        sparse_specs: dict[str, KVCacheSpec] = {}
        recurrent_buckets = defaultdict(list)
        draft_specs: dict[str, KVCacheSpec] = {}
        for name, spec in specs.items():
            if getattr(spec, "is_draft", False):
                if method != "dspark":
                    raise ValueError("Ascend hybrid SFA HiSparse draft caches require DSpark.")
                draft_specs[name] = spec
            elif isinstance(spec, MambaSpec):
                recurrent_buckets[spec.page_size_bytes, spec].append(name)
            elif self._is_native_indexer(spec) or self._is_sparse_mla(spec):
                sparse_specs[name] = spec
            elif not isinstance(spec, HISPARSE_PAGE_TYPES):
                raise ValueError(f"Unsupported Ascend hybrid SFA HiSparse cache: {name} ({type(spec).__name__}).")
        return sparse_specs, recurrent_buckets, draft_specs

    def resolve_specs(
        self,
        vllm_config: VllmConfig,
        specs: dict[str, KVCacheSpec],
        attn_layers: Mapping[str, Any],
        c8_sources: dict[str, KVCacheSpec],
    ) -> dict[str, KVCacheSpec]:
        if c8_sources:
            specs = self._prepare_c8_sources(specs, c8_sources, attn_layers)
        sparse_specs, _, _ = self.partition_layers(vllm_config, specs)
        return specs | super().resolve_specs(vllm_config, sparse_specs, attn_layers, c8_sources)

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


def _get_hisparse_page_runs(source_group, page_specs) -> list[list[_PageUnit]]:
    """Keep each Indexer leader and its followers in one indivisible unit.

    A run contains adjacent units whose leader entries match for both
    Resident and Hot. Unit sizes come from the corresponding Source pages.
    """
    source_specs = get_group_layer_layouts(source_group)
    index_groups: list[list[str]] = []
    for name, spec in source_specs.items():
        if not index_groups or spec.is_index_group_leader:
            index_groups.append([])
        index_groups[-1].append(name)

    def page_compatibility_key(layer_names: list[str]):
        return tuple(page_specs[layer_names[0] + suffix] for suffix in _HISPARSE_PAGE_SUFFIXES)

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
            max((page_bytes for page_bytes, _ in recurrent_page_counts), default=0),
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
            names = [name + suffix for name in partition]
            groups.append(KVCacheGroupSpec(names, page_entries[names[0]], enable_kv_transfer=False))
    return groups


def _supports_indexer_packing(config: VllmConfig) -> bool:
    """Limit the changed manager block contract to local Kimi decode."""
    hf = getattr(config.model_config, "hf_config", None)
    if getattr(hf, "model_type", None) != "kimi_k31" and not getattr(type(hf), "is_kimi_k31", False):
        return False
    parallel = config.parallel_config
    if any(
        getattr(parallel, name, 1) != 1
        for name in (
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
            "pipeline_parallel_size",
            "tensor_parallel_size",
        )
    ):
        return False
    cache = config.cache_config
    if getattr(cache, "enable_prefix_caching", True) or cache.get_resolved_kv_cache_layout() != KVCacheLayout.BLHNC:
        return False
    # The benchmark imports complete manager IDs and derives their number
    # of kernel rows from the bound views. Wire protocols with a remote peer
    # or external store need their own page negotiation.
    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is None:
        return True
    if transfer.kv_connector == "HiSparseConnector":
        return not getattr(transfer, "kv_connector_module_path", None)
    if transfer.kv_connector != "MultiConnector" or getattr(transfer, "kv_connector_module_path", None):
        return False
    children = (transfer.kv_connector_extra_config or {}).get("connectors", ())
    if not isinstance(children, (list, tuple)) or not all(isinstance(child, Mapping) for child in children):
        return False
    for child in children:
        connector = child.get("kv_connector")
        if connector == "DecodeBenchConnector":
            if child.get("kv_connector_module_path") != "pure_d_synthetic_connector":
                return False
        elif connector not in ("HiSparseConnector", "PreemptOffloadConnector") or child.get("kv_connector_module_path"):
            return False
    return any(child.get("kv_connector") == "HiSparseConnector" for child in children)


def _pack_indexer_pages(
    config: VllmConfig, groups: list[KVCacheGroupSpec], indexer: KVCacheGroupSpec
) -> list[KVCacheGroupSpec]:
    """Pack adjacent logical pages inside the stride already required by KDA.

    Physical order inside an Indexer block is [native page, layer, K then
    scale]. Only this group consumes fewer IDs. Source, resident and hot
    page numbers, recurrent state IDs and the device pool budget stay intact.
    """
    if not _supports_indexer_packing(config):
        return groups
    entries = get_group_layer_layouts(indexer)
    # Interleaving requires one homogeneous, unpadded component layout.
    if not entries or len(set(entries.values())) != 1:
        return groups
    spec = next(iter(entries.values()))
    if not (
        isinstance(spec, AscendSFAIndexerCacheSpec)
        and spec.cache_sparse_li_c8
        and spec.dtype == torch.int8
        and spec.scale_dtype == torch.float16
        and spec.scale_dim == 1
        and spec.head_size == 128
        and spec.num_kv_heads == 1
        and spec.sfa_dcp_replicated_indexer_size == 1
        and spec.block_size == 128
        and spec.hisparse_pages_per_block == 1
        and spec.page_size_padded in (None, spec.page_size_bytes)
    ):
        return groups
    stride = kv_cache_planning._pool_bytes_per_block(config, groups)
    native_bytes = len(entries) * spec.page_size_bytes
    # Use a power of two so the manager page is compatible with the
    # scheduler's native page granularity. Each kernel stride must remain
    # aligned for both QLI and the component-major C8 store.
    factor = 1
    alignment = math.lcm(spec.get_block_stride_alignment(), spec.head_size)
    while 2 * factor * native_bytes <= stride and stride % (2 * factor * alignment) == 0:
        factor *= 2
    if factor == 1:
        return groups
    packed = replace(
        spec,
        block_size=spec.block_size * factor,
        block_table_block_size=spec.block_size * factor,
        hisparse_pages_per_block=factor,
        page_size_padded=None,
        block_stride_alignment=alignment * factor,
    )
    packed_group = replace(
        indexer,
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=packed.block_size, kv_cache_specs=dict.fromkeys(entries, packed)
        ),
    )
    result = [packed_group if group is indexer else group for group in groups]
    if kv_cache_planning._pool_bytes_per_block(config, result) != stride:
        return groups
    logger.info_once(
        "HiSparse C8 Indexer packing: %d pages of %d tokens per manager block, %d payload bytes in %d device bytes.",
        factor,
        spec.block_size,
        native_bytes * factor,
        stride,
    )
    return result


def get_hybrid_sfa_hisparse_groups(
    vllm_config: VllmConfig, layer_specs: dict[str, KVCacheSpec]
) -> list[KVCacheGroupSpec] | None:
    """Keep native Indexer pages and group layers that share the device pool."""
    if vllm_config.attention_config.hisparse_config is None:
        return None
    layout = get_hisparse_layout(layer_specs.values())
    if not isinstance(layout, HybridSFAHiSparseLayout):
        return None
    sparse_layer_entries, recurrent_buckets, draft_specs = layout.partition_layers(vllm_config, layer_specs)

    # The upstream layout uses regular groups to size the indexer manager block.
    # Resolve the native page first. Pack only the final device layout,
    # once KDA and the draft groups have fixed the physical stride.
    sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layer_entries)
    assert sparse_groups is not None

    def make_recurrent_groups(block_stride: int):
        grouped_names: list[list[str]] = []
        for (page_bytes, _), names in recurrent_buckets.items():
            max_layers_per_group = max(1, block_stride // page_bytes)
            num_groups = cdiv(len(names), max_layers_per_group)
            # Balance layer counts across groups to keep the largest group small.
            grouped_names.extend(names[index::num_groups] for index in range(num_groups))
        return kv_cache_planning.create_kv_cache_group_specs(layer_specs, grouped_names)

    if vllm_config.cache_config.kv_cache_layout is None:
        # Before the physical layout is resolved, keep Core's sparse groups
        # and size the provisional recurrent groups from the largest sparse device group.
        largest_sparse_group_bytes = max(
            sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values())
            for group in sparse_groups
            if not group.host_resident
        )
        groups = sparse_groups + make_recurrent_groups(largest_sparse_group_bytes)
        return plan_hisparse_draft_groups(vllm_config, groups, draft_specs, optimize=False)

    # With a resolved layout, score the full device grouping. Core returns
    # Host Source and Indexer before the Resident and Hot page groups.
    source_group, indexer_group, *page_groups = sparse_groups
    page_specs = {name: spec for group in page_groups for name, spec in get_group_layer_layouts(group).items()}
    page_runs = _get_hisparse_page_runs(source_group, page_specs)
    indexer_specs = get_group_layer_layouts(indexer_group).values()
    recurrent_specs = [layer_specs[name] for names in recurrent_buckets.values() for name in names]
    device_specs = [*indexer_specs, *page_specs.values(), *recurrent_specs]
    # HiSparse uses a block-outermost layout. Its alignment is common to all groups.
    alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in device_specs))
    candidate_strides = _get_candidate_block_strides(
        sum(spec.page_size_bytes for spec in indexer_specs),
        page_runs,
        [(page_bytes, len(names)) for (page_bytes, _), names in recurrent_buckets.items()],
        alignment,
    )

    def make_candidate_groups(block_stride: int):
        packed_pages = _repack_hisparse_page_groups(page_runs, page_specs, block_stride)
        return [source_group, indexer_group, *packed_pages, *make_recurrent_groups(block_stride)]

    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    # Core scores actual device memory use. Sorting prefers the smaller
    # candidate stride when two layouts have the same score.
    target_groups = min(
        (make_candidate_groups(stride) for stride in sorted(candidate_strides)),
        key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups),
    )
    groups = plan_hisparse_draft_groups(vllm_config, target_groups, draft_specs)
    return _pack_indexer_pages(vllm_config, groups, indexer_group)
