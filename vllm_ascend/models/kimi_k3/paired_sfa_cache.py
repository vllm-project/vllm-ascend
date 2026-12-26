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

from dataclasses import replace
from math import gcd

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.kv_cache_planning import _bucket_layers, can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    MambaSpec,
)

from vllm_ascend.attention.kv_cache_compat import (
    SlidingWindowMLASpec,
    legacy_manager_config,
)
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.cache_config import make_kimi_cache_groups
from vllm_ascend.utils import uses_mooncake_connector


def _validate_paired_sfa_pages(specs) -> None:
    """Check the page geometry settled by NPUPlatform before spec creation."""
    main = [s for s in specs.values() if isinstance(s, AscendMLAAttentionSpec) and not getattr(s, "is_draft", False)]
    recurrent = [s for s in specs.values() if isinstance(s, MambaSpec)]
    if not main:
        raise ValueError("A paired SFA cache requires main MLA specs.")
    page = max(s.real_page_size_bytes for s in main)
    if any(s.real_page_size_bytes != page for s in main):
        raise ValueError("Paired SFA main pages must have identical geometry.")
    if any(replace(s, page_size_padded=None).page_size_bytes > page for s in recurrent):
        raise ValueError("The MLA token block must cover one recurrent checkpoint.")
    if any(s.page_size_bytes != page for s in recurrent):
        raise ValueError("Paired SFA recurrent pages must match the main MLA page size.")


def _window_layer(layer, target_page, target_alignment, resize):
    spec = replace(layer.spec, page_size_padded=None)
    # Only spec-only callers need to choose a manager block. Native configs
    # already carry the backend-selected block size and allocation policy.
    if resize:
        max_ratio = min(target_page // spec.page_size_bytes, target_alignment // spec.block_size)
        for ratio in range(max_ratio, 1, -1):
            if target_alignment % (ratio * spec.block_size) == 0:
                spec = replace(spec, block_size=ratio * spec.block_size)
                break
    return replace(layer, spec=spec)


def paired_sfa_cache_groups(config, specs, *, layer_configs=None) -> list[KVCacheGroup]:
    resize = layer_configs is None
    if layer_configs is None:
        layer_configs = {
            name: KVCacheLayerConfig(legacy_manager_config(spec), spec, is_draft=getattr(spec, "is_draft", False))
            for name, spec in specs.items()
        }
    target = {name: spec for name, spec in specs.items() if not layer_configs[name].is_draft}
    groups = _paired_sfa_target_cache_groups(config, target, layer_configs)
    if len(target) == len(specs):
        return groups
    full = groups[0]
    target_page = next(iter(full.kv_cache_specs.values())).page_size_bytes
    alignment = gcd(*(g.block_size for g in groups))
    if resize and config.cache_config.num_gpu_blocks_override is not None:
        resize = not uses_mooncake_connector(getattr(config, "kv_transfer_config", None))
    windows, separate, shared = {}, {}, {}
    draft_names = sorted((name for name in specs if name not in target), key=extract_layer_index)
    for name in draft_names:
        spec = specs[name]
        if isinstance(spec, AscendMLAAttentionSpec):
            if spec.uses_packed_sfa_main_cache:
                raise ValueError("Kimi DSpark draft groups require ordinary attention cache specs.")
            # Core keeps is_draft on the layer, but PP only projects group specs.
            if not spec.is_draft:
                spec = replace(spec, is_draft=True)
        layer = replace(layer_configs[name], spec=spec)
        sliding = issubclass(layer.manager_cls, (SlidingWindowManager, DFlashSlidingWindowManager))
        if sliding and not isinstance(spec, SlidingWindowMLASpec) and spec.tokens_per_state == 1:
            windows[name] = _window_layer(layer, target_page, alignment, resize)
        elif sliding or spec.dcp_sharded != full.dcp_sharded:
            separate[name] = layer
        else:
            shared[name] = layer

    for layers in (windows, separate):
        groups.extend(KVCacheGroup.from_layers(bucket) for bucket in _bucket_layers(layers))
    if shared:
        owners = {name: replace(layer_configs[name], spec=spec) for name, spec in full.kv_cache_specs.items()}
        owners.update(shared)
        if any(layer.spec.tokens_per_state != 1 for layer in owners.values()):
            raise ValueError("Shared DSpark ownership requires uncompressed full-history token slots.")
        if not can_share_block_table(owners):
            raise ValueError("Target and DSpark must share full-attention semantics and logical block size.")
        widths = {
            KVCacheGroup.from_layers({name: layer}).max_num_blocks_per_req(config, config.model_config.max_model_len)
            for name, layer in owners.items()
        }
        if len(widths) != 1:
            raise ValueError("Target and DSpark must have identical block-table coverage, including DCP sharding.")
        groups[0] = KVCacheGroup.from_layers(owners)
    return groups


def _paired_sfa_target_cache_groups(config, specs, layer_configs):
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("Paired SFA cache requires the hybrid KV cache manager.")
    _validate_paired_sfa_pages(specs)
    main = sorted((n for n, s in specs.items() if isinstance(s, AscendMLAAttentionSpec)), key=extract_layer_index)
    indexer = sorted((n for n, s in specs.items() if isinstance(s, AscendSFAIndexerCacheSpec)), key=extract_layer_index)
    if not main or [extract_layer_index(n) for n in main] != [extract_layer_index(n) for n in indexer]:
        raise ValueError("Every sparse MLA layer must own one matching indexer cache.")
    # GLM DSA still needs contiguous SFA and Indexer components, so both specs default to True.
    # TODO: Remove this override with both layout flags once GLM DSA supports page-strided views.
    paired = {n: replace(specs[n], contiguous_cache_components=False) for pair in zip(main, indexer) for n in pair}
    if len({s.block_size for s in paired.values()}) != 1:
        raise ValueError("Paired MLA and indexer must use the same local token block size.")
    recurrent = {n: s for n, s in specs.items() if isinstance(s, MambaSpec)}
    recurrent = {n: recurrent[n] for n in sorted(recurrent, key=extract_layer_index)}
    if len(paired) + len(recurrent) != len(specs):
        raise ValueError("Unexpected cache role in paired SFA layout.")
    owners = {name: replace(layer_configs[name], spec=spec) for name, spec in paired.items()}
    if not can_share_block_table(owners):
        raise ValueError("Paired SFA components must share full-attention block semantics.")
    return make_kimi_cache_groups(owners, {name: layer_configs[name] for name in recurrent}, len(main))


def paired_sfa_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Derive both regions from local layers, keeping empty scheduler groups intact."""
    main_mla_names, indexer_names, kda_groups = [], [], []
    drafts = {}
    main_sizes, indexer_sizes = set(), set()
    for group in kv_cache_groups:
        if not group.kv_cache_specs:
            continue
        if isinstance(next(iter(group.kv_cache_specs.values())), MambaSpec):
            kda_groups.append(group)
            main_sizes.update(spec.page_size_bytes for spec in group.kv_cache_specs.values())
            continue
        for name, spec in group.kv_cache_specs.items():
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                indexer_names.append(name)
                indexer_sizes.add(spec.page_size_bytes)
            elif isinstance(spec, AscendMLAAttentionSpec) and not spec.is_draft:
                main_mla_names.append(name)
                main_sizes.add(spec.page_size_bytes)
            else:
                drafts[name] = spec

    if len(main_mla_names) != len(indexer_names) or len(main_sizes) > 1 or len(indexer_sizes) > 1:
        raise ValueError("Inconsistent local Kimi MLA, indexer or KDA cache geometry.")
    # A KDA-only stage inherits the padded MLA stride from its local KDA specs.
    main_page_size = next(iter(main_sizes), 0)
    indexer_page_size = next(iter(indexer_sizes), 0)
    num_main_slots = max([len(main_mla_names), *(len(g.layer_names) for g in kda_groups)])
    backing_size = num_blocks * (
        num_main_slots * main_page_size
        + len(indexer_names) * indexer_page_size
        + sum(spec.page_size_bytes for spec in drafts.values())
    )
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
    for name, spec in drafts.items():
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
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
