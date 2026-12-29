# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired MLA/indexer ownership with native, independently sized A5 pages.

Each full-history block owns both components. Recurrent groups use disjoint
IDs from the same pool and may alias main-page physical slots. Token ownership
never depends on the relative byte sizes of the two attention components.
Full-attention DSpark shares block IDs when its sharding matches the target.
Sliding-window drafts retain separate ownership and unpadded dense pages.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.cache_config import make_kimi_cache_groups


def _validate_paired_sfa_pages(layer_configs: Mapping[str, KVCacheLayerConfig]) -> None:
    """Check the page geometry settled by NPUPlatform before spec creation."""
    main = [lc.spec for lc in layer_configs.values() if isinstance(lc.spec, AscendMLAAttentionSpec) and not lc.is_draft]
    recurrent = [lc.spec for lc in layer_configs.values() if isinstance(lc.spec, MambaSpec)]
    if not main:
        raise ValueError("A paired SFA cache requires main MLA specs.")
    page = max(s.real_page_size_bytes for s in main)
    if any(s.real_page_size_bytes != page for s in main):
        raise ValueError("Paired SFA main pages must have identical geometry.")
    if any(replace(s, page_size_padded=None).page_size_bytes > page for s in recurrent):
        raise ValueError("The MLA token block must cover one recurrent checkpoint.")
    if any(s.page_size_bytes != page for s in recurrent):
        raise ValueError("Paired SFA recurrent pages must match the main MLA page size.")


def _paired_sfa_sliding_draft_groups(draft: Mapping[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    """Group native GQA window drafts by manager policy without target padding.

    Draft layers retain their own dense backing and backend-selected block size
    without padding their K/V planes to the target's packed MLA geometry.
    """
    buckets: list[dict[str, KVCacheLayerConfig]] = []
    for name, lc in draft.items():
        native = replace(lc, spec=replace(lc.spec, page_size_padded=None))
        for bucket in buckets:
            if can_share_block_table({**bucket, name: native}):
                bucket[name] = native
                break
        else:
            buckets.append({name: native})
    return [KVCacheGroup.from_layers(bucket) for bucket in buckets]


def paired_sfa_cache_groups(
    config: VllmConfig,
    layer_configs: Mapping[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    draft = {name: lc for name, lc in layer_configs.items() if lc.is_draft}
    if not draft:
        return _paired_sfa_target_cache_groups(config, layer_configs)
    target = {name: lc for name, lc in layer_configs.items() if name not in draft}
    groups = _paired_sfa_target_cache_groups(config, target)
    if any(isinstance(lc.spec, AscendMLAAttentionSpec) and lc.spec.uses_packed_sfa_main_cache for lc in draft.values()):
        raise ValueError("Kimi DSpark draft groups require ordinary attention cache specs.")
    full = groups[0]
    windowed: dict[str, KVCacheLayerConfig] = {}
    separate: dict[str, KVCacheLayerConfig] = {}
    shared_draft: dict[str, KVCacheLayerConfig] = {}
    for name, lc in sorted(draft.items(), key=lambda item: extract_layer_index(item[0])):
        if (
            issubclass(lc.manager_cls, SlidingWindowManager)
            and not isinstance(lc.spec, MLAAttentionSpec)
            and lc.spec.tokens_per_state == 1
        ):
            windowed[name] = lc
        elif issubclass(lc.manager_cls, SlidingWindowManager) or lc.spec.dcp_sharded != full.dcp_sharded:
            # Windows and different sharding need independent block tables.
            separate[name] = lc
        else:
            shared_draft[name] = lc
    if windowed:
        groups.extend(_paired_sfa_sliding_draft_groups(windowed))
    if separate:
        if not can_share_block_table(separate):
            raise ValueError("Separate draft layers must share attention semantics and logical block size.")
        groups.append(KVCacheGroup.from_layers(separate))
    if not shared_draft:
        return groups
    # Target and full-history drafts share one logical block table while each
    # layer retains its own physical KVCacheSpec in kv_cache_specs.
    shared = {
        **{name: replace(layer_configs[name], spec=spec) for name, spec in full.kv_cache_specs.items()},
        **shared_draft,
    }
    if any(lc.spec.tokens_per_state != 1 for lc in shared.values()):
        raise ValueError("Shared DSpark ownership requires uncompressed full-history token slots.")
    if not can_share_block_table(shared):
        raise ValueError("Target and DSpark must share full-attention semantics and logical block size.")
    # Keep target first and preserve recurrent group IDs so one request owns
    # a single full-history block sequence instead of two.
    groups[0] = KVCacheGroup.from_layers(shared)
    return groups


def _paired_sfa_target_cache_groups(
    config: VllmConfig,
    layer_configs: Mapping[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("Paired SFA cache requires the hybrid KV cache manager.")
    _validate_paired_sfa_pages(layer_configs)
    main = sorted(
        (n for n, lc in layer_configs.items() if isinstance(lc.spec, AscendMLAAttentionSpec)),
        key=extract_layer_index,
    )
    indexer = sorted(
        (n for n, lc in layer_configs.items() if isinstance(lc.spec, AscendSFAIndexerCacheSpec)),
        key=extract_layer_index,
    )
    if not main or [extract_layer_index(n) for n in main] != [extract_layer_index(n) for n in indexer]:
        raise ValueError("Every sparse MLA layer must own one matching indexer cache.")
    # GLM DSA still needs contiguous SFA and Indexer components, so both specs default to True.
    # TODO: Remove this override with both layout flags once GLM DSA supports page-strided views.
    paired = {
        n: replace(layer_configs[n], spec=replace(layer_configs[n].spec, contiguous_cache_components=False))
        for pair in zip(main, indexer)
        for n in pair
    }
    if len({lc.spec.block_size for lc in paired.values()}) != 1:
        raise ValueError("Paired MLA and indexer must use the same local token block size.")
    recurrent_names = sorted(
        (n for n, lc in layer_configs.items() if isinstance(lc.spec, MambaSpec)),
        key=extract_layer_index,
    )
    recurrent = {n: layer_configs[n] for n in recurrent_names}
    # Each recurrent group overlays at most one main-page slot per target MLA
    # layer. Indexer and draft pages must not enlarge that physical region.
    groups = make_kimi_cache_groups(
        paired,
        recurrent,
        recurrent_group_size=len(main),
    )
    if groups is None:
        raise ValueError("Paired SFA components must share full-attention block semantics.")
    if len(paired) + len(recurrent) != len(layer_configs):
        raise ValueError("Unexpected cache role in paired SFA layout.")
    return groups


def _layout(
    groups: Sequence[KVCacheGroup],
) -> tuple[
    list[str],
    list[str],
    list[KVCacheGroup],
    dict[str, KVCacheSpec],
    int,
    int,
    int,
]:
    specs = groups[0].kv_cache_specs
    names = list(specs)
    # _paired_sfa_target_cache_groups interleaves each target MLA layer with its
    # matching indexer before appending shared draft layers, and PP projection
    # preserves both order and per-layer (MLA, indexer) pairing.
    main = [
        name
        for index, name in enumerate(names)
        if isinstance(specs[name], AscendMLAAttentionSpec)
        and index + 1 < len(names)
        and isinstance(specs[names[index + 1]], AscendSFAIndexerCacheSpec)
        and extract_layer_index(name) == extract_layer_index(names[index + 1])
    ]
    indexer = [name for name, spec in specs.items() if isinstance(spec, AscendSFAIndexerCacheSpec)]
    target_names = set(main) | set(indexer)
    recurrent = [group for group in groups[1:] if is_mamba_group(group)]
    draft = {name: spec for name, spec in specs.items() if name not in target_names}
    for group in groups[1:]:
        if not is_mamba_group(group):
            draft.update(group.kv_cache_specs)
    slots = max([len(main), *(len(group.layer_names) for group in recurrent)])
    if main:
        main_page = specs[main[0]].page_size_bytes
    elif slots:
        # _validate_paired_sfa_pages enforces recurrent page_size_bytes == main_page.
        main_page = next(spec.page_size_bytes for group in recurrent for spec in group.kv_cache_specs.values())
    else:
        main_page = 0
    indexer_page = specs[indexer[0]].page_size_bytes if indexer else 0
    return main, indexer, recurrent, draft, main_page, indexer_page, slots


def paired_sfa_pool_bytes(groups: Sequence[KVCacheGroup]) -> int:
    _, indexer, _, draft, main_page, indexer_page, slots = _layout(groups)
    # Every pool ID still reserves independent target/indexer/draft storage.
    draft_bytes = sum(spec.page_size_bytes for spec in draft.values())
    return slots * main_page + len(indexer) * indexer_page + draft_bytes


def paired_sfa_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: Sequence[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    main_mla_names, indexer_names, kda_groups, draft, main_page_size, indexer_page_size, num_main_slots = _layout(
        kv_cache_groups
    )
    draft_bytes = sum(spec.page_size_bytes for spec in draft.values())
    pool_bytes = num_main_slots * main_page_size + len(indexer_names) * indexer_page_size + draft_bytes
    backing_size = pool_bytes * num_blocks
    main_layer_size = main_page_size * num_blocks
    # Recurrent groups overlay the target MLA region. Their block IDs are
    # disjoint, while indexer and draft layers always own separate regions.
    tensors = [
        KVCacheTensor(
            size=backing_size,
            layers=main_mla_names,
            offset=0,
            layer_stride=main_layer_size,
            block_stride=main_page_size,
        )
    ]
    for group in kda_groups:
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=group.layer_names,
                offset=0,
                layer_stride=main_layer_size,
                block_stride=main_page_size,
            )
        )
    offset = num_main_slots * main_layer_size
    indexer_layer_size = indexer_page_size * num_blocks
    tensors.append(
        KVCacheTensor(
            size=backing_size,
            layers=indexer_names,
            offset=offset,
            layer_stride=indexer_layer_size,
            block_stride=indexer_page_size,
        )
    )
    offset += len(indexer_names) * indexer_layer_size
    for name, spec in draft.items():
        draft_layer_size = spec.page_size_bytes * num_blocks
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=[name],
                offset=offset,
                layer_stride=draft_layer_size,
                block_stride=spec.page_size_bytes,
            )
        )
        offset += draft_layer_size
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[t for t in tensors if t.layers],
        kv_cache_groups=list(kv_cache_groups),
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )


class KimiK31KVCacheConfigBuilder(AscendKVCacheConfigBuilder):
    """Place paired SFA layers and their recurrent overlays."""

    def _get_model_kv_cache_groups(self, vllm_config, layer_configs):
        return paired_sfa_cache_groups(vllm_config, layer_configs)

    def _build_model_kv_cache_config(self, vllm_config, kv_cache_groups, num_blocks):
        return paired_sfa_cache_config(vllm_config, kv_cache_groups, num_blocks)

    def _get_model_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        return paired_sfa_pool_bytes(kv_cache_groups)
