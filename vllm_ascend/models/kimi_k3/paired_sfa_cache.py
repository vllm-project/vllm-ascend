# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired MLA/indexer ownership with native, independently sized A5 pages.

Each full-history block owns both components. Recurrent groups use disjoint
IDs from the same pool and may alias main-page physical slots. Token ownership
never depends on the relative byte sizes of the two attention components.
Full-attention DSpark shares block IDs when its sharding matches the target.
Sliding-window drafts retain separate ownership and unpadded dense pages.
PP prefill can trade larger draft pages for fewer shared block IDs.
"""

from dataclasses import dataclass, field, replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.cache_config import make_kimi_cache_groups


@dataclass(slots=True)
class _PairedSFAKVCacheGroup(KVCacheGroup):
    """Paired SFA group preserving draft-layer ownership across PP projection."""

    draft_layers: frozenset[str] = field(default_factory=frozenset, compare=False)


def _draft_layer_specs(groups: list[KVCacheGroup]) -> dict[str, KVCacheSpec]:
    """Return local draft specs; empty PP-local groups allocate no tensors."""
    result: dict[str, KVCacheSpec] = {}
    for group in groups:
        draft_layers = getattr(group, "draft_layers", frozenset())
        for name, spec in group.kv_cache_specs.items():
            if name in draft_layers:
                result[name] = spec
    return result


def _validate_paired_sfa_pages(layer_configs: dict[str, KVCacheLayerConfig]) -> None:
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


def _paired_sfa_sliding_draft_groups(
    draft: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Group native GQA sliding-window draft layers with unpadded pages.

    Draft layers retain their own dense backing, without padding their K/V
    planes to the target's packed MLA geometry. Group by the original manager
    policies and preserve the backend-selected block size.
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
    return [_PairedSFAKVCacheGroup.from_layers(bucket, draft_layers=frozenset(bucket)) for bucket in buckets]


def paired_sfa_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    draft = {name: lc for name, lc in layer_configs.items() if lc.is_draft}
    if not draft:
        return _paired_sfa_target_cache_groups(vllm_config, layer_configs)
    target = {name: lc for name, lc in layer_configs.items() if not lc.is_draft}
    groups = _paired_sfa_target_cache_groups(vllm_config, target)
    if any(isinstance(lc.spec, AscendMLAAttentionSpec) and lc.spec.uses_packed_sfa_main_cache for lc in draft.values()):
        raise ValueError("Kimi DSpark draft groups require ordinary attention cache specs.")
    full = groups[0]
    windowed: dict[str, KVCacheLayerConfig] = {}
    separate: dict[str, KVCacheLayerConfig] = {}
    shared_draft: dict[str, KVCacheLayerConfig] = {}
    for name, lc in sorted(draft.items(), key=lambda item: extract_layer_index(item[0])):
        is_swa = issubclass(lc.manager_cls, SlidingWindowManager)
        if is_swa and not isinstance(lc.spec, MLAAttentionSpec) and lc.spec.tokens_per_state == 1:
            windowed[name] = lc
        elif is_swa or lc.spec.dcp_sharded != full.dcp_sharded:
            # Windows and different sharding need independent block tables.
            separate[name] = lc
        else:
            shared_draft[name] = lc
    if windowed:
        groups.extend(_paired_sfa_sliding_draft_groups(windowed))
    if separate:
        if not can_share_block_table(separate):
            raise ValueError("Separate draft layers must share attention semantics and logical block size.")
        groups.append(_PairedSFAKVCacheGroup.from_layers(separate, draft_layers=frozenset(separate)))
    if not shared_draft:
        return groups
    # Retain each layer's dtype and layout while target and full-history drafts
    # share logical ownership.
    full_configs = {
        name: replace(layer_configs[name], manager_config=full.manager_config, spec=spec)
        for name, spec in full.kv_cache_specs.items()
    }
    shared = {**full_configs, **shared_draft}
    if any(lc.spec.tokens_per_state != 1 for lc in shared.values()):
        raise ValueError("Shared DSpark ownership requires uncompressed full-history token slots.")
    if not can_share_block_table(shared):
        raise ValueError("Target and DSpark must share full-attention semantics and logical block size.")
    max_len = vllm_config.model_config.max_model_len
    widths = {
        KVCacheGroup.from_layers({name: lc}).max_num_blocks_per_req(vllm_config, max_len) for name, lc in shared.items()
    }
    if len(widths) != 1:
        raise ValueError("Target and DSpark must have identical block-table coverage, including DCP sharding.")
    # Keep target first and keep recurrent group IDs. One request now owns one
    # full-history block sequence instead of two.
    groups[0] = _PairedSFAKVCacheGroup.from_layers(
        shared,
        host_resident=full.host_resident,
        enable_kv_transfer=full.enable_kv_transfer,
        role=full.role,
        draft_layers=frozenset(shared_draft),
    )
    return groups


def _paired_sfa_target_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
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
    paired = {n: layer_configs[n] for pair in zip(main, indexer) for n in pair}
    if len({lc.spec.block_size for lc in paired.values()}) != 1:
        raise ValueError("Paired MLA and indexer must use the same local token block size.")
    recurrent = {n: lc for n, lc in layer_configs.items() if isinstance(lc.spec, MambaSpec)}
    recurrent = {n: recurrent[n] for n in sorted(recurrent, key=extract_layer_index)}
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


def _layout(groups: list[KVCacheGroup]):
    full = next(g for g in groups if any(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in g.distinct_specs))
    draft_layers = getattr(full, "draft_layers", frozenset())
    # Draft layers share logical IDs but must not enlarge the target/KDA
    # overlay or inherit the target's packed page geometry. Retain global
    # specs via distinct_specs: a PP-local group can have no local target MLA layer.
    main = [
        n
        for n, spec in full.kv_cache_specs.items()
        if isinstance(spec, AscendMLAAttentionSpec) and n not in draft_layers
    ]
    indexer = [n for n, spec in full.kv_cache_specs.items() if isinstance(spec, AscendSFAIndexerCacheSpec)]
    recurrent = [g for g in groups if issubclass(g.manager_cls, MambaManager)]
    main_page = (
        full.kv_cache_specs[main[0]].page_size_bytes
        if main
        else next(s.page_size_bytes for s in full.distinct_specs if isinstance(s, AscendMLAAttentionSpec))
    )
    indexer_page = next(s.page_size_bytes for s in full.distinct_specs if isinstance(s, AscendSFAIndexerCacheSpec))
    slots = max([len(main), *(len(g.layer_names) for g in recurrent)])
    return full, main, indexer, recurrent, main_page, indexer_page, slots


def paired_sfa_pool_bytes(groups: list[KVCacheGroup]) -> int:
    _, _, indexer, _, main_page, indexer_page, slots = _layout(groups)
    # Every pool ID still reserves independent target/indexer/draft storage.
    draft_bytes = sum(spec.page_size_bytes for spec in _draft_layer_specs(groups).values())
    return slots * main_page + len(indexer) * indexer_page + draft_bytes


def paired_sfa_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    _, main_mla_names, indexer_names, kda_groups, main_page_size, indexer_page_size, num_main_slots = _layout(
        kv_cache_groups
    )
    pool_bytes = paired_sfa_pool_bytes(kv_cache_groups)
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
    for name, spec in _draft_layer_specs(kv_cache_groups).items():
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
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
