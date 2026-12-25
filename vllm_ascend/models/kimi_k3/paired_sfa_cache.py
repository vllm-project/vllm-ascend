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
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    legacy_manager_config,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.cache_config import make_kimi_cache_groups
from vllm_ascend.utils import uses_mooncake_connector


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


def _draft_specs_share_block_table(specs, *, layer_configs=None):
    """Check allocation policies as well as physical block geometry."""
    if UniformTypeKVCacheSpecs.from_specs(specs) is None:
        return False
    return can_share_block_table(
        {
            name: KVCacheLayerConfig(manager_config=legacy_manager_config(spec), spec=spec)
            if layer_configs is None
            else replace(layer_configs[name], spec=spec)
            for name, spec in specs.items()
        }
    )


def _paired_sfa_sliding_draft_groups(target_groups, draft, *, layer_configs=None, resize_manager_blocks=True):
    """Size native GQA window pages against the settled target/state page.

    Keep the backend-selected block as the kernel quantum. A larger manager
    block must divide every target block so prefix/scheduler alignment does
    not grow. Draft layers retain their own dense backing, without padding
    their K/V planes to the target's packed MLA geometry.
    Mooncake transfers the native kernel blocks, so peers can retain different
    manager blocks when PCP/DCP changes their target page geometry.
    With native layer configs, group by the original manager policies and
    preserve the backend-selected block size.
    """
    _, _, _, _, target_page, _, _ = _layout(target_groups)
    target_alignment = gcd(*(group.kv_cache_spec.block_size for group in target_groups))
    buckets: list[dict[str, KVCacheSpec]] = []
    for name, spec in draft.items():
        native = replace(spec, page_size_padded=None)
        kernel_block = native.block_size
        max_ratio = min(target_page // native.page_size_bytes, target_alignment // kernel_block)
        if not resize_manager_blocks or max_ratio == 0:
            # Draft pages have independent storage. Keep the native kernel
            # block even when it exceeds the target page or alignment.
            resized = native
        else:
            ratio = next(
                (ratio for ratio in range(max_ratio, 0, -1) if target_alignment % (ratio * kernel_block) == 0),
                1,
            )
            resized = replace(native, block_size=kernel_block * ratio)
        for bucket in buckets:
            if _draft_specs_share_block_table({**bucket, name: resized}, layer_configs=layer_configs):
                bucket[name] = resized
                break
        else:
            buckets.append({name: resized})
    return [
        KVCacheGroupSpec(
            list(bucket),
            UniformTypeKVCacheSpecs.from_specs(bucket),
            is_eagle_group=any(getattr(spec, "non_causal_multi_token_decode", False) for spec in bucket.values()),
        )
        for bucket in buckets
    ]


def paired_sfa_cache_groups(config, specs, *, layer_configs=None):
    if layer_configs is None:
        draft = {name: spec for name, spec in specs.items() if getattr(spec, "is_draft", False)}
    else:
        draft = {name: spec for name, spec in specs.items() if layer_configs[name].is_draft}
    if not draft:
        return _paired_sfa_target_cache_groups(config, specs)
    target = {name: spec for name, spec in specs.items() if name not in draft}
    groups = _paired_sfa_target_cache_groups(config, target)
    if any(isinstance(spec, AscendMLAAttentionSpec) and spec.uses_packed_sfa_main_cache for spec in draft.values()):
        raise ValueError("Kimi DSpark draft groups require ordinary attention cache specs.")
    full = groups[0]
    assert isinstance(full.kv_cache_spec, UniformTypeKVCacheSpecs)
    windowed, separate, shared_draft = {}, {}, {}
    for name, spec in sorted(draft.items(), key=lambda item: extract_layer_index(item[0])):
        if (
            isinstance(spec, SlidingWindowSpec)
            and not isinstance(spec, SlidingWindowMLASpec)
            and spec.tokens_per_state == 1
        ):
            windowed[name] = spec
        elif isinstance(spec, SlidingWindowSpec) or spec.dcp_sharded != full.kv_cache_spec.dcp_sharded:
            # Windows and different sharding need independent block tables.
            separate[name] = spec
        else:
            shared_draft[name] = spec
    if windowed:
        # A fixed pool cannot trade fewer block IDs for larger Mooncake draft pages.
        fixed_mooncake_pool = config.cache_config.num_gpu_blocks_override is not None and uses_mooncake_connector(
            getattr(config, "kv_transfer_config", None)
        )
        groups.extend(
            _paired_sfa_sliding_draft_groups(
                groups,
                windowed,
                layer_configs=layer_configs,
                resize_manager_blocks=layer_configs is None and not fixed_mooncake_pool,
            )
        )
    if separate:
        uniform_draft = UniformTypeKVCacheSpecs.from_specs(separate)
        if uniform_draft is None:
            raise ValueError("Separate draft layers must share attention semantics and logical block size.")
        groups.append(
            KVCacheGroupSpec(
                list(separate),
                uniform_draft,
                is_eagle_group=any(getattr(spec, "non_causal_multi_token_decode", False) for spec in separate.values()),
            )
        )
    if not shared_draft:
        return groups
    # UniformType retains each layer's dtype/layout/non-causal flags while
    # the target and full-history drafts share logical ownership.
    shared = {**full.kv_cache_spec.kv_cache_specs, **shared_draft}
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
        or any(getattr(spec, "non_causal_multi_token_decode", False) for spec in shared_draft.values()),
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
    # GLM DSA still needs contiguous main SFA components, so AscendMLAAttentionSpec defaults to True.
    # TODO: Remove this override once GLM DSA main SFA supports page-strided views.
    paired = {
        n: replace(specs[n], contiguous_cache_components=False)
        if isinstance(specs[n], AscendMLAAttentionSpec)
        else specs[n]
        for pair in zip(main, indexer)
        for n in pair
    }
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


def paired_sfa_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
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
        kv_cache_tensors=[t for t in tensors if t.layers],
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
