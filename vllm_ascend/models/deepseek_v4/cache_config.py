# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek V4 cache grouping and shared KVCacheTensor placement."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import accumulate

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import _approximate_gcd, _bucket_layers
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheTensor

from vllm_ascend.attention.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.models.deepseek_v4 import get_cache_reuse_policy
from vllm_ascend.quantization.methods.kv_cache.turboquant import TURBOQUANT_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache


@dataclass(kw_only=True)
class _C4Group(KVCacheGroup):
    # Core projects groups with dataclasses.replace. Retain the physical page
    # sizes even on PP stages whose local C4 layer dictionary is empty.
    page_sizes: tuple[int, ...]


def is_deepseek_v4_groups(groups: list[KVCacheGroup]) -> bool:
    if groups and isinstance(groups[0], _C4Group):
        return True
    # GLM SFA also uses turboquant_4bit_nc. Its manager pages must stay
    # layer-contiguous when Core splits them into smaller kernel blocks.
    return any(
        getattr(spec, "model_version", None) == "deepseek_v4"
        for group in groups
        for spec in group.kv_cache_specs.values()
    )


def get_deepseek_v4_groups(configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup] | None:
    """Use Core's block-table compatibility rules, then align V4 shared slots."""
    if not any(isinstance(layer.spec, AscendSlidingWindowMLASpec) for layer in configs.values()):
        return None
    turboquant = any(
        getattr(layer.spec, "cache_dtype_str", None) == TURBOQUANT_CACHE_DTYPE for layer in configs.values()
    )
    if not any(getattr(layer.spec, "model_version", None) == "deepseek_v4" for layer in configs.values()):
        return None

    full: list[dict[str, KVCacheLayerConfig]] = []
    windows: list[dict[str, KVCacheLayerConfig]] = []
    for bucket in _bucket_layers(configs):
        first = next(iter(bucket.values()))
        if issubclass(first.manager_cls, FullAttentionManager):
            full.append(bucket)
        else:
            windows.append(bucket)
    if not full:
        return None

    # C4 (main + indexer) precedes C128 even if the first model layer uses C128.
    full.sort(key=lambda bucket: next(iter(bucket.values())).spec.block_size)
    if turboquant:
        return tq_cache.group_specs([KVCacheGroup.from_layers(bucket) for bucket in (*full, *windows)])

    sizes = tuple(sorted({layer.spec.page_size_bytes for layer in full[0].values()}))
    groups: list[KVCacheGroup] = [_C4Group.from_layers(full[0], page_sizes=sizes)]
    groups.extend(KVCacheGroup.from_layers(bucket) for bucket in full[1:])

    # Keep each full-attention group whole. Interleave window layers across
    # groups to balance the number of physical slots per pipeline stage.
    widths = [
        max(Counter(layer.spec.page_size_bytes for layer in bucket.values()).values()) for bucket in (*full, *windows)
    ]
    width = _approximate_gcd(widths, lower_bound=widths[0])
    for bucket in windows:
        by_size: dict[int, list[tuple[str, KVCacheLayerConfig]]] = defaultdict(list)
        for name, layer in bucket.items():
            page = layer.spec.page_size_bytes
            if page > sizes[-1]:
                raise ValueError(
                    f"DeepSeek V4 layer {name!r} needs {page} bytes, larger than the largest C4 page {sizes[-1]}"
                )
            target = next(size for size in sizes if size >= page)
            if page < target:
                layer = replace(layer, spec=replace(layer.spec, page_size_padded=target))
            by_size[target].append((name, layer))
        rows = list(zip(*by_size.values(), strict=True))
        count = cdiv(len(rows), width)
        for i in range(count):
            layers = {name: layer for row in rows[i::count] for name, layer in row}
            groups.append(KVCacheGroup.from_layers(layers))
    return groups


def deepseek_v4_cache_config(groups: list[KVCacheGroup], num_blocks: int) -> list[KVCacheTensor]:
    """Place one shared allocation. Core probes this with one block for sizing."""
    first = groups[0]
    sizes = (
        first.page_sizes
        if isinstance(first, _C4Group)
        else sorted({spec.page_size_bytes for spec in first.kv_cache_specs.values()})
    )
    offsets = dict(zip(sizes, accumulate(sizes, initial=0), strict=False))
    buckets: list[tuple[int, int, list[str]]] = []
    drafts: list[str] = []
    draft_size = 0
    for group in groups:
        layers: dict[int, list[str]] = defaultdict(list)
        for name, spec in group.kv_cache_specs.items():
            size = getattr(spec, "page_size_padded", None) or spec.page_size_bytes
            if size not in offsets:
                raise ValueError(f"DeepSeek V4 layer {name!r} has page size {size} outside the full-MLA buckets")
            if "mtp" in name:
                assert draft_size in (0, size), "DeepSeek V4 MTP layers must have a uniform page size"
                draft_size = size
                drafts.append(name)
            else:
                layers[size].append(name)
        buckets.extend((0, size, layers[size]) for size in sizes if size in layers)

    # Groups share ordinary slots. Each draft reserves a whole trailing slot.
    slots = max((len(names) for _, _, names in buckets), default=0)
    stride = sum(sizes) * num_blocks
    buckets.extend((slot, draft_size, [name]) for slot, name in enumerate(drafts, slots))
    return [
        KVCacheTensor(
            size=stride * (slots + len(drafts)),
            layers=names,
            offset=slot * stride + offsets[size] * num_blocks,
            layer_stride=stride,
            block_stride=size,
        )
        for slot, size, names in buckets
    ]


def place_deepseek_v4_cache(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    tensors: list[KVCacheTensor]
    if tq_cache.uses_turboquant_groups(kv_cache_groups):
        _, tensors = tq_cache.cache_config(kv_cache_groups, num_blocks)
    else:
        tensors = deepseek_v4_cache_config(kv_cache_groups, num_blocks)

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )


class DeepseekV4CacheMixin:
    get_ascend_cache_reuse_policy = staticmethod(get_cache_reuse_policy)

    @classmethod
    def get_kv_cache_groups(cls, vllm_config, layer_configs):
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        groups = get_deepseek_v4_groups(layer_configs)
        if groups is not None:
            return groups
        return get_kv_cache_groups(vllm_config, layer_configs)

    @staticmethod
    def get_ascend_kv_cache_config(config, groups, num_blocks):
        if not is_deepseek_v4_groups(groups):
            return None
        return place_deepseek_v4_cache(config, groups, num_blocks)
