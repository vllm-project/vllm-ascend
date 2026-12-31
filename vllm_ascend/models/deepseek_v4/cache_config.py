# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared-tuple cache planning geometry for DeepSeek V4.

RFC #21053 (standardize KV cache allocation process) asks the Planning stage
to expose one explicit layout that every downstream consumer reads from,
instead of each caller re-deriving the same geometry. This module is that
single source of truth for DeepSeek V4's shared-tuple page layout: the
full-MLA group, the C128 group, and every SWA sub-group place their layers
into physical tuple slots that are shared across page-size buckets, with
MTP/draft layers occupying trailing slots of their own.

``AscendKVCacheConfigBuilder`` uses this layout for pool sizing and tensor
descriptors on both supported vLLM pins.

This module intentionally does not touch Kimi-K3's cache planning: Kimi-K3
uses its own mixed-group layout (``vllm_ascend.models.kimi_k3``) and never
constructs or consumes a ``DeepseekV4CacheLayout``.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import _approximate_gcd
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    ManagerConfig,
    MLAAttentionSpec,
)

from vllm_ascend.models.deepseek_v41.cache_config import is_deepseek_v41_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant import TURBOQUANT_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache


@dataclass(frozen=True)
class DeepseekV4CacheLayout:
    """Shared-tuple geometry for a DeepSeek V4 set of KV cache groups.

    Every group's layers are bucketed by physical ``page_size_bytes`` (the
    page-size classes shared across groups, padded upstream so non-full-MLA
    groups line up with a full-MLA bucket); within a bucket, a layer's index
    is its tuple slot. MTP/draft layers are not bucketed by page size - they
    occupy the trailing tuple slots, after every ordinary bucket, at a
    single page size of their own.
    """

    #: Distinct physical page sizes, sorted ascending. These are the
    #: page-size buckets every group's layers are partitioned into.
    page_sizes: tuple[int, ...]
    #: Per-group bucketing: ``bucketed[g][page_size]`` is the ordered tuple
    #: of layer names that group places in that page-size bucket.
    bucketed: tuple[Mapping[int, tuple[str, ...]], ...]
    #: MTP/draft layer names, in registration order, placed at the
    #: trailing tuple slots.
    mtp_layer_names: tuple[str, ...]
    #: The (single) physical page size MTP/draft layers use.
    mtp_page_size: int
    #: Total tuple slot count: the longest per-page-size bucket across every
    #: group, plus one trailing slot per MTP/draft layer.
    num_layer_tuples: int

    @property
    def bytes_per_tuple(self) -> int:
        """Bytes one physical tuple slot occupies across every page bucket."""
        return sum(self.page_sizes)

    @property
    def pool_bytes_per_block(self) -> int:
        """Bytes one global block ID consumes across the shared tuple slots.

        vLLM re-plans the ranks with more KV memory against this value. The
        standardized per-group layout has a different divisor from Ascend's
        shared-tuple layout, so deriving it from the tuple geometry keeps
        every rank's ``num_blocks`` consistent.
        """
        return self.bytes_per_tuple * self.num_layer_tuples


def _is_swa_mla(layer_config: KVCacheLayerConfig) -> bool:
    return issubclass(layer_config.manager_cls, SlidingWindowManager) and isinstance(
        layer_config.spec, MLAAttentionSpec
    )


def group_and_unify_kv_cache_specs(
    layer_configs: Mapping[str, KVCacheLayerConfig],
) -> list[dict[str, KVCacheLayerConfig]] | None:
    """Group DeepSeek-V4 layer configs by block size and allocation policy."""
    if not any(_is_swa_mla(lc) for lc in layer_configs.values()):
        return None
    if not any(
        isinstance(lc.spec, MLAAttentionSpec) and lc.spec.model_version == "deepseek_v4"
        for lc in layer_configs.values()
    ):
        return None

    logical_block_configs: dict[int, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    grouped_swa_mla_configs: dict[tuple[int, ManagerConfig, bool], dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, lc in layer_configs.items():
        if _is_swa_mla(lc):
            grouped_swa_mla_configs[(lc.spec.block_size, lc.manager_config, lc.spec.dcp_sharded)][name] = lc
        elif isinstance(lc.spec, MLAAttentionSpec):
            logical_block_configs[lc.spec.block_size][name] = lc

    mla_groups = [logical_block_configs[block_size] for block_size in sorted(logical_block_configs)]
    swa_groups = list(grouped_swa_mla_configs.values())
    return [*mla_groups, *swa_groups]


def _get_kv_cache_groups_uniform_groups(
    grouped_configs: list[dict[str, KVCacheLayerConfig]],
) -> list[KVCacheGroup]:
    """Generate the KV cache groups from the grouped layer configs."""
    assert len(grouped_configs) > 0
    if any(
        getattr(lc.spec, "cache_dtype_str", None) == TURBOQUANT_CACHE_DTYPE
        for group in grouped_configs
        for lc in group.values()
    ):
        return tq_cache.group_specs(grouped_configs)
    # For now, we restrict the first group to contain only full MLAAttentionSpec.
    full_mla_configs = grouped_configs[0]
    full_mla_c128_configs = grouped_configs[1]

    assert all(isinstance(lc.spec, MLAAttentionSpec) for lc in full_mla_configs.values())
    full_mla_group = KVCacheGroup.from_layers(full_mla_configs)
    full_mla_c128_group = KVCacheGroup.from_layers(full_mla_c128_configs)

    # We define a layer tuple as a group of layers with different page sizes, and
    # each group contains a list of layer tuples.
    # For example, if we have 11 C4 layers and 10 C128 layers, we can define a layer
    # tuple as [C4I, C4A, C128], and the full_mla_group will contain "11" layer tuples.
    # The other KV cache groups will be similarly partitioned into layer tuples.
    # Say we have 21 SWA layers, all with the same page size, then we will have "21"
    # layer tuples.
    num_layer_tuples_per_group: list[int] = [
        Counter(lc.spec.page_size_bytes for lc in group.values()).most_common(1)[0][1] for group in grouped_configs
    ]
    # Choose `num_layer_tuples` to minimize total padding across groups.
    num_layer_tuples = _approximate_gcd(num_layer_tuples_per_group, lower_bound=num_layer_tuples_per_group[0])

    # TODO(cmq): this is not general enough
    swa_mla_configs = grouped_configs[2:]

    assert all(_is_swa_mla(lc) for group in swa_mla_configs for lc in group.values())

    # Split each SWA group into smaller groups to align their #(layer tuples)
    # Possibly padding layer tuples for this.
    # Additionally, we also pad KV blocks in each SWA layer, to align the page size
    # with the corresponding layer in the full-MLA group.
    all_page_sizes = {lc.spec.page_size_bytes for lc in full_mla_configs.values()}
    swa_mla_groups: list[KVCacheGroup] = []
    for sm_configs in swa_mla_configs:
        sm_page_sizes = {lc.spec.page_size_bytes for lc in sm_configs.values()}
        layers_per_size: dict[int, list[str]] = defaultdict(list)
        assert max(sm_page_sizes) <= max(all_page_sizes)

        # Unify page size by padding layers' page_size to the nearest larger page_size.
        # Compute candidate (nearest larger page_size) for each unique page size.
        size_to_candidate: dict[int, int] = {ps: min(x for x in all_page_sizes if x >= ps) for ps in sm_page_sizes}
        # Pad and collect layer names per page size.
        padded_configs: dict[str, KVCacheLayerConfig] = {}
        for layer_name, lc in sm_configs.items():
            current_size = lc.spec.page_size_bytes
            candidate = size_to_candidate[current_size]
            if current_size < candidate:
                lc = replace(lc, spec=replace(lc.spec, page_size_padded=candidate))
            padded_configs[layer_name] = lc
            layers_per_size[candidate].append(layer_name)
        # NOTE(yifan): for now, inside a group, each page_size should
        # have the same number of layers. This also means we don't need to pad layers
        # inside a partial-full layer tuple.
        assert len(set(len(layers) for layers in layers_per_size.values())) == 1
        num_layers_per_size = len(next(iter(layers_per_size.values())))

        # Split layers inside each SWA group for aligned #(layers).
        num_tuple_groups = cdiv(num_layers_per_size, num_layer_tuples)
        layer_tuples = list(zip(*layers_per_size.values()))
        for i in range(num_tuple_groups):
            group_layer_tuples = layer_tuples[i::num_tuple_groups]
            group_layer_names = [name for layer_tuple in group_layer_tuples for name in layer_tuple]
            swa_mla_groups.append(KVCacheGroup.from_layers({name: padded_configs[name] for name in group_layer_names}))

    return [full_mla_group, full_mla_c128_group, *swa_mla_groups]


def get_deepseek_v4_cache_layout(
    kv_cache_groups: Sequence[KVCacheGroup],
) -> DeepseekV4CacheLayout:
    """Return the geometry shared by DSV4 planning and memory accounting.

    Precondition: kv_cache_groups[0] is the full-MLA group; its page sizes
    define the canonical bucket set when materialized on this rank. When PP
    projection leaves kv_cache_groups[0] empty (for example an SWA-only stage),
    the active groups' already-padded page sizes define the local buckets.
    Non-full-MLA groups must have been page_size-padded upstream (see
    ``_get_kv_cache_groups_uniform_groups``) so every active layer's page size
    matches one of the full-MLA bucket sizes. A worker may have only MTP
    layers, in which case it has no ordinary tuple slots.

    For each group, bucket its layers by page_size_bytes and place each layer
    at tuple_idx = position-within-bucket.
    """
    canonical_specs = kv_cache_groups[0].kv_cache_specs.values()
    if canonical_specs:
        sorted_page_sizes = sorted({spec.page_size_bytes for spec in canonical_specs})
    else:
        sorted_page_sizes = sorted(
            {spec.page_size_bytes for group in kv_cache_groups for spec in group.kv_cache_specs.values()}
        )

    # Pre-bucket each group's layers by page_size (registration order within
    # bucket). bucketed[g_idx][page_size] = [layer_name, ...].
    mtp_layer_names: list[str] = []
    mtp_page_sizes: set[int] = set()
    bucketed: list[Mapping[int, tuple[str, ...]]] = []
    for group in kv_cache_groups:
        b: dict[int, list[str]] = defaultdict(list)
        for name, spec in group.kv_cache_specs.items():
            page_size = spec.page_size_bytes
            if page_size not in sorted_page_sizes:
                raise ValueError(f"DeepSeek V4 layer {name!r} has page size {page_size} outside the full-MLA buckets")
            if "mtp" not in name:
                b[page_size].append(name)
            else:
                mtp_layer_names.append(name)
                mtp_page_sizes.add(page_size)
        bucketed.append(MappingProxyType({page_size: tuple(names) for page_size, names in b.items()}))

    # num_layer_tuples = longest bucket list across all groups. For the
    # full-MLA group this equals the count of layers in the largest
    # per-page-size bucket; for SWA sub-groups this equals the sub-group size
    # (each has a single page_size).
    ordinary_slots = max((len(layers) for b in bucketed for layers in b.values()), default=0)
    num_layer_tuples = ordinary_slots + len(mtp_layer_names)

    assert len(mtp_page_sizes) <= 1, "DeepSeek V4 MTP layers must have a uniform page size"
    return DeepseekV4CacheLayout(
        page_sizes=tuple(sorted_page_sizes),
        bucketed=tuple(bucketed),
        mtp_layer_names=tuple(mtp_layer_names),
        mtp_page_size=next(iter(mtp_page_sizes), 0),
        num_layer_tuples=num_layer_tuples,
    )


def materialize_deepseek_v4_tensors(layout: DeepseekV4CacheLayout, num_blocks: int) -> list[KVCacheTensor]:
    """Build shared-backing descriptors from a resolved layout and block count."""
    tuple_stride = layout.bytes_per_tuple * num_blocks
    backing_size = tuple_stride * layout.num_layer_tuples

    # Within every tuple slot, page-size buckets are placed consecutively.
    page_offsets: dict[int, int] = {}
    page_prefix = 0
    for page_size in layout.page_sizes:
        page_offsets[page_size] = page_prefix * num_blocks
        page_prefix += page_size

    tensors: list[KVCacheTensor] = []

    # Keep each descriptor inside one cache group. Descriptors from different
    # groups alias corresponding tuple slots by using identical geometry.
    for group_buckets in layout.bucketed:
        for page_size in layout.page_sizes:
            layer_names = group_buckets.get(page_size)
            if not layer_names:
                continue

            tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=list(layer_names),
                    offset=page_offsets[page_size],
                    layer_stride=tuple_stride,
                    block_stride=page_size,
                )
            )

    # MTP layers receive trailing tuple slots. Unused page buckets remain
    # padding so num_blocks and memory accounting retain the existing contract.
    normal_tuple_slots = layout.num_layer_tuples - len(layout.mtp_layer_names)
    for index, layer_name in enumerate(layout.mtp_layer_names):
        slot = normal_tuple_slots + index
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=[layer_name],
                offset=slot * tuple_stride + page_offsets[layout.mtp_page_size],
                layer_stride=tuple_stride,
                block_stride=layout.mtp_page_size,
            )
        )

    return tensors


def is_deepseek_v4_groups(kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
    if is_deepseek_v41_cache(kv_cache_groups) or not kv_cache_groups:
        return False
    return any(
        isinstance(spec, MLAAttentionSpec) and spec.model_version == "deepseek_v4"
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
    )


def deepseek_v4_pool_bytes_per_block(kv_cache_groups: Sequence[KVCacheGroup]) -> int:
    """Bytes one global block ID consumes across the shared tuple slots.

    vLLM re-plans the ranks with more KV memory against this value. The
    standardized per-group layout has a different divisor from Ascend's
    shared-tuple layout, so deriving it from the tuple geometry keeps every
    rank's ``num_blocks`` consistent.
    """
    return get_deepseek_v4_cache_layout(kv_cache_groups).pool_bytes_per_block


def place_deepseek_v4_cache(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Materialize shared-tuple or TurboQuant descriptors for DeepSeek V4."""
    if tq_cache.uses_turboquant_groups(kv_cache_groups):
        _, tensors = tq_cache.cache_config(kv_cache_groups, num_blocks)
    else:
        layout = get_deepseek_v4_cache_layout(kv_cache_groups)
        tensors = materialize_deepseek_v4_tensors(layout, num_blocks)
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
