# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired MLA/indexer ownership with native, independently sized A5 pages.

Each full-history block owns both components. Recurrent groups use disjoint
IDs from the same pool and may alias main-page physical slots. Token ownership
never depends on the relative byte sizes of the two attention components.
DSpark shares full-history block IDs when its sharding matches the target,
with a separate region in the backing for every draft layer.
"""

from dataclasses import replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
)

from vllm_ascend.core.independent_block_pools import IndependentKVCacheConfig, IndependentKVCacheTensor
from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.cache_config import make_kimi_cache_groups
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import KVCacheGroup


def _draft_layer_specs(groups):
    """Return local draft specs; empty PP-local groups allocate no tensors."""
    result = {}
    for group in groups:
        group_spec = group.kv_cache_spec
        for name in group.layer_names:
            spec = group_spec.kv_cache_specs[name] if isinstance(group_spec, UniformTypeKVCacheSpecs) else group_spec
            if getattr(spec, "is_draft", False):
                result[name] = spec
    return result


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


def paired_sfa_cache_groups(config, specs, *, layer_configs=None):
    if layer_configs is None:
        draft = {name: spec for name, spec in specs.items() if getattr(spec, "is_draft", False)}
    else:
        draft = {name: spec for name, spec in specs.items() if layer_configs[name].is_draft}
    if not draft:
        return _paired_sfa_target_cache_groups(config, specs)
    target = {name: spec for name, spec in specs.items() if name not in draft}
    groups = _paired_sfa_target_cache_groups(config, target)
    specs.update(target)
    if any(isinstance(spec, AscendMLAAttentionSpec) and spec.uses_packed_sfa_main_cache for spec in draft.values()):
        raise ValueError("Kimi DSpark draft groups require ordinary attention cache specs.")
    ordered = dict(sorted(draft.items(), key=lambda item: extract_layer_index(item[0])))

    # Share logical ownership while retaining separate physical regions.
    # UniformType retains per-layer dtype/layout/non-causal flags; the strict
    # AscendMLAAttentionSpec.merge must not merge these different MLA specs.
    full = groups[0]
    assert isinstance(full.kv_cache_spec, UniformTypeKVCacheSpecs)
    # Replicated and DCP-sharded attention have different logical coverage.
    # Preserve their own block tables while retaining independent physical
    # regions in the paired backing allocation.
    separate = {name: spec for name, spec in ordered.items() if spec.dcp_sharded != full.kv_cache_spec.dcp_sharded}
    ordered = {name: spec for name, spec in ordered.items() if name not in separate}
    if separate:
        uniform_draft = UniformTypeKVCacheSpecs.from_specs(separate)
        if uniform_draft is None:
            raise ValueError("Draft layers must share full-attention semantics and logical block size.")
        groups.append(
            KVCacheGroupSpec(
                list(separate),
                uniform_draft,
                is_eagle_group=any(getattr(spec, "non_causal_multi_token_decode", False) for spec in separate.values()),
            )
        )
    shared = {**full.kv_cache_spec.kv_cache_specs, **ordered}
    if any(spec.tokens_per_state != 1 for spec in shared.values()):
        raise ValueError("Shared DSpark ownership requires uncompressed full-history token slots.")
    uniform = UniformTypeKVCacheSpecs.from_specs(shared)
    if uniform is None:
        raise ValueError("Target and DSpark must share full-attention semantics and logical block size.")
    max_len = config.model_config.max_model_len
    if layer_configs is None:
        widths = {spec.max_num_blocks_per_req(config, max_len) for spec in shared.values()}
    else:
        widths = {
            KVCacheGroup.from_layers({name: replace(layer_configs[name], spec=spec)}).max_num_blocks_per_req(
                config, max_len
            )
            for name, spec in shared.items()
        }
    if len(widths) != 1:
        raise ValueError("Target and DSpark must have identical block-table coverage, including DCP sharding.")
    # Keep target first for scheduler conversion and keep recurrent group IDs.
    # One request now owns one full-history block sequence instead of two.
    # Retain drafter prefix-tail protection after scheduler spec unwrapping;
    # this flag does not change the target's causal attention metadata.
    groups[0] = replace(
        full,
        layer_names=list(shared),
        kv_cache_spec=uniform,
        is_eagle_group=full.is_eagle_group
        or any(getattr(spec, "non_causal_multi_token_decode", False) for spec in ordered.values()),
    )
    return groups


def _paired_sfa_target_cache_groups(config, specs):
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("Paired SFA cache requires the hybrid KV cache manager.")
    _validate_paired_sfa_pages(specs)
    main = sorted((n for n, s in specs.items() if isinstance(s, AscendMLAAttentionSpec)), key=extract_layer_index)
    indexer = sorted((n for n, s in specs.items() if isinstance(s, AscendSFAIndexerCacheSpec)), key=extract_layer_index)
    if not main or [extract_layer_index(n) for n in main] != [extract_layer_index(n) for n in indexer]:
        raise ValueError("Every sparse MLA layer must own one matching indexer cache.")
    paired = {n: specs[n] for pair in zip(main, indexer) for n in pair}
    if len({s.block_size for s in paired.values()}) != 1:
        raise ValueError("Paired MLA and indexer must use the same local token block size.")
    recurrent = {n: s for n, s in specs.items() if isinstance(s, MambaSpec)}
    recurrent = {n: recurrent[n] for n in sorted(recurrent, key=extract_layer_index)}
    # Each recurrent group overlays at most one main-page slot per target MLA
    # layer. Indexer and draft pages must not enlarge that physical region.
    groups = make_kimi_cache_groups(
        paired,
        recurrent,
        recurrent_group_size=len(main),
        uniform_recurrent=False,
    )
    if groups is None:
        raise ValueError("Paired SFA components must share full-attention block semantics.")
    if len(paired) + len(recurrent) != len(specs):
        raise ValueError("Unexpected cache role in paired SFA layout.")
    return groups


def _layout(groups):
    full = next(
        g
        for g in groups
        if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
        and any(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in g.kv_cache_spec.kv_cache_specs.values())
    )
    specs = full.kv_cache_spec.kv_cache_specs
    # Draft layers share logical IDs but must not enlarge the target/KDA
    # overlay or inherit the target's packed page geometry. Retain global
    # specs here: a PP-local group can have no local target MLA layer.
    target_main = {
        n: spec
        for n, spec in specs.items()
        if isinstance(spec, AscendMLAAttentionSpec) and not getattr(spec, "is_draft", False)
    }
    main = [n for n in full.layer_names if n in target_main]
    indexer = [n for n in full.layer_names if isinstance(specs[n], AscendSFAIndexerCacheSpec)]
    recurrent = [g for g in groups if isinstance(g.kv_cache_spec, MambaSpec)]
    main_page = next(iter(target_main.values())).page_size_bytes
    indexer_page = next(s.page_size_bytes for s in specs.values() if isinstance(s, AscendSFAIndexerCacheSpec))
    slots = max([len(main), *(len(g.layer_names) for g in recurrent)])
    return full, main, indexer, recurrent, main_page, indexer_page, slots


def paired_sfa_pool_bytes(groups):
    _, _, indexer, _, main_page, indexer_page, slots = _layout(groups)
    # Every pool ID still reserves independent target/indexer/draft storage.
    draft_bytes = sum(spec.page_size_bytes for spec in _draft_layer_specs(groups).values())
    return slots * main_page + len(indexer) * indexer_page + draft_bytes


def paired_sfa_independent_draft_blocks(config, groups):
    """Reserve a bounded sliding-window allocator for every active request.

    The per-request maximum includes a scheduler chunk and retained speculative
    tokens. Full-history drafts retain the existing shared-pool semantics.
    """
    result = {}
    # The native manager-config API has its own placement contract. Keep its
    # existing path until independent ranges are supported by that API.
    if not vllm_version_is("0.34.0"):
        return result
    for group_id, group in enumerate(groups):
        spec = group.kv_cache_spec
        specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        specs = tuple(specs)
        if specs and all(s.is_draft and isinstance(s, SlidingWindowSpec) for s in specs):
            pages = max((s.max_memory_usage_bytes(config) + s.page_size_bytes - 1) // s.page_size_bytes for s in specs)
            result[group_id] = config.scheduler_config.max_num_seqs * pages
    return result


def paired_sfa_fixed_pool_bytes(config, groups):
    capacities = paired_sfa_independent_draft_blocks(config, groups)
    total = 0
    preceding_blocks = 0
    for group_id, capacity in capacities.items():
        preceding_blocks += capacity
        total += preceding_blocks * groups[group_id].kv_cache_spec.page_size_bytes
    return total


def paired_sfa_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    _, main_mla_names, indexer_names, kda_groups, main_page_size, indexer_page_size, num_main_slots = _layout(
        kv_cache_groups
    )
    pool_bytes = paired_sfa_pool_bytes(kv_cache_groups)
    capacities = paired_sfa_independent_draft_blocks(vllm_config, kv_cache_groups)
    independent_pool_ranges = {}
    next_block_id = num_blocks
    draft_num_blocks = {}
    for group_id, capacity in capacities.items():
        end = next_block_id + capacity
        independent_pool_ranges[group_id] = (next_block_id, end)
        for name in kv_cache_groups[group_id].layer_names:
            draft_num_blocks[name] = end
        next_block_id = end
    # Leading draft rows preserve global IDs for connectors and deferred frees.
    # Only the small draft pages pay this address-space padding.
    extra_bytes = sum(
        (draft_num_blocks[name] - num_blocks) * spec.page_size_bytes
        for name, spec in _draft_layer_specs(kv_cache_groups).items()
        if name in draft_num_blocks
    )
    backing_size = pool_bytes * num_blocks + extra_bytes
    main_layer_size = main_page_size * num_blocks
    # Recurrent groups overlay the target MLA region. Their block IDs are
    # disjoint, while indexer and draft layers always own separate regions.
    tensor_cls = IndependentKVCacheTensor if independent_pool_ranges else KVCacheTensor
    config_cls = IndependentKVCacheConfig if vllm_version_is("0.34.0") else KVCacheConfig
    tensors = [
        tensor_cls(
            size=backing_size,
            layers=main_mla_names,
            offset=0,
            layer_stride=main_layer_size,
            block_stride=main_page_size,
        )
    ]
    for group in kda_groups:
        tensors.append(
            tensor_cls(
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
        tensor_cls(
            size=backing_size,
            layers=indexer_names,
            offset=offset,
            layer_stride=indexer_layer_size,
            block_stride=indexer_page_size,
        )
    )
    offset += len(indexer_names) * indexer_layer_size
    for name, spec in _draft_layer_specs(kv_cache_groups).items():
        layer_num_blocks = draft_num_blocks.get(name, num_blocks)
        draft_layer_size = spec.page_size_bytes * layer_num_blocks
        tensors.append(
            tensor_cls(
                size=backing_size,
                layers=[name],
                offset=offset,
                layer_stride=draft_layer_size,
                block_stride=spec.page_size_bytes,
                **({"num_blocks": layer_num_blocks} if name in draft_num_blocks else {}),
            )
        )
        offset += draft_layer_size
    assert offset == backing_size
    return config_cls(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        **({"independent_pool_ranges": independent_pool_ranges} if vllm_version_is("0.34.0") else {}),
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
