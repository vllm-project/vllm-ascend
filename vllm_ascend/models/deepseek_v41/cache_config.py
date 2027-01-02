# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Framework-side V4.1 cache placements within a shared allocation."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import chain, zip_longest
from typing import Any

import torch
from vllm import envs as vllm_envs
from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.config.cache import _layout_from_name
from vllm.config.utils import hash_config
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import get_layer_pruned_kv_prefill_config
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.utils import normalize_deepseek_v41_config

DSV41_INT8_CACHE_DTYPE = "dsv41_int8"
LONG_KV_INT8_QUANT_GROUP_SIZE = 64
INT8_LONG_KV_SLOTS = 2
STATE_RING_ROWS = 32

# Fixed dimensions accepted by the packaged mixed-quant attention ABI.
# The actual head sizes come from the model config; these bounds reject
# unsupported layouts before allocating caches, rather than override config.
MLA_HEAD_DIM = 512
INDEX_HEAD_DIM = 128
INDEX_FOLD_ROWS = 8
FLASHMLA_SWA_BYTES = 528
FLASHMLA_LONG_BYTES = 288

# Single-head V4.1 caches in place_deepseek_v41_cache's layer-major pool are
# byte-identical in LBNHC and LBHNC; keep LBNHC first as the default order.
SUPPORTED_KV_CACHE_LAYOUTS: tuple[KVCacheLayout, ...] = (
    KVCacheLayout.LBNHC,
    KVCacheLayout.LBHNC,
)


def uses_a5_packed_cache() -> bool:
    """Select the V4.1 cache ABI from the detected hardware profile."""
    return get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE)


def validate_topology(parallel: ParallelConfig) -> None:
    if parallel.pipeline_parallel_size != 1:
        raise ValueError("V4.1 producer DCP requires PP=1.")


def validate_kv_interleave(model_config: ModelConfig, interleave: int) -> None:
    """V4.1 relies on the platform's whole-block check after block-size resolution."""


def validate_producer_dcp_cache_layout(config: VllmConfig) -> None:
    if not uses_a5_packed_cache():
        raise ValueError("V4.1 producer DCP requires the A5 packed cache layout.")
    if config.attention_config.backend is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41:
        raise ValueError("V4.1 producer DCP is incompatible with the FlashMLA backend.")
    # V4.1 producer DCP shards long-context/index pages while keeping SWA
    # replicated inside place_deepseek_v41_cache's layer-major single-backing
    # pool. Pin the resolved layer-major layout here so engine-core
    # resolve_kv_cache_layout does not misclassify mixed dcp_sharded + mixed
    # page-size specs as a replicated draft requiring block-outermost layout.
    requested = config.cache_config.kv_cache_layout or vllm_envs.VLLM_KV_CACHE_LAYOUT
    layout = SUPPORTED_KV_CACHE_LAYOUTS[0] if requested is None else _layout_from_name(requested)
    if layout not in SUPPORTED_KV_CACHE_LAYOUTS:
        raise ValueError(
            f"KV cache layout {requested!r} is not supported for DeepSeek V4.1 producer DCP; "
            f"valid layouts: {[m.name for m in SUPPORTED_KV_CACHE_LAYOUTS]}."
        )
    if config.cache_config.kv_cache_layout is None:
        record_kv_cache_layout(config.cache_config, layout.name)


def prepare_pool_model_identity(config: VllmConfig) -> None:
    """Preserve the scheduler's pool identity across worker-local HF config changes."""
    model = config.model_config
    if not hasattr(model, "_ascend_cp_pool_model_hash"):
        model._ascend_cp_pool_model_hash = hash_config(model)

    # DSpark normalizes the draft HF config in place, changing the speculative hash too.
    spec = config.speculative_config
    if spec is not None and spec.use_dspark() and not hasattr(spec, "_ascend_cp_pool_spec_hash"):
        spec._ascend_cp_pool_spec_hash = hash_config(spec)


def make_swa_cache_spec(
    *, block_size, window_size, head_size, dtype, cache_dtype, bounded_replay=False, use_flashmla=False
) -> KVCacheLayerConfig:
    if uses_a5_packed_cache():
        if head_size != MLA_HEAD_DIM:
            raise ValueError(f"A5 DeepSeek V4.1 requires head size {MLA_HEAD_DIM}, got {head_size}")
        # FP8 values followed by one BF16 scale per 32 values.
        head_size += (head_size // 32) * torch.bfloat16.itemsize
        dtype = torch.uint8
        cache_dtype = "a5_mxfp8_bf16_scale"
        if use_flashmla:
            head_size = FLASHMLA_SWA_BYTES
            cache_dtype = "dsv41_flashmla_swa_fp8_e8m0"
    spec = AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        cache_dtype_str=cache_dtype,
        model_version="deepseek_v41",
        alignment=None,
    )
    return SlidingWindowManager.layer_config(spec, sliding_window=window_size, bounded_replay=bounded_replay)


def make_mla_cache_spec(*, block_size, head_size, compress_ratio, int8_long_kv=False, use_flashmla=False):
    if int8_long_kv:
        if uses_a5_packed_cache() or head_size != MLA_HEAD_DIM:
            raise ValueError(f"INT8 long KV requires A2/A3 and head size {MLA_HEAD_DIM}")
        head_size += (head_size // LONG_KV_INT8_QUANT_GROUP_SIZE) * torch.float32.itemsize
        dtype = torch.int8
        # The FP32 scales occupy the last 32 bytes of the same row.
        scale_dtype = torch.float32
    elif uses_a5_packed_cache():
        if head_size != MLA_HEAD_DIM:
            raise ValueError(f"A5 DeepSeek V4.1 requires head size {MLA_HEAD_DIM}, got {head_size}")
        # Two FP4 values per byte, followed by one BF16 scale per 16 values.
        head_size = head_size // 2 + (head_size // 16) * torch.bfloat16.itemsize
        dtype = torch.uint8
        scale_dtype = torch.bfloat16
        if use_flashmla:
            head_size = FLASHMLA_LONG_BYTES
            scale_dtype = torch.uint8
    else:
        dtype = torch.bfloat16
        scale_dtype = torch.int8
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        tokens_per_state=compress_ratio,
        model_version="deepseek_v41",
        scale_dtype=scale_dtype,
        cache_dtype_str=DSV41_INT8_CACHE_DTYPE if int8_long_kv else None,
    )


def make_index_cache_spec(*, block_size, head_size, compress_ratio):
    if uses_a5_packed_cache():
        if head_size != INDEX_HEAD_DIM:
            raise ValueError(f"A5 DeepSeek V4.1 requires head size {INDEX_HEAD_DIM}, got {head_size}")
        scale_dim = head_size // 32
        head_size //= 2
        dtype = torch.uint8
        scale_dtype = torch.uint8
    else:
        dtype = torch.int8
        scale_dim = 1
        scale_dtype = torch.float16
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        tokens_per_state=compress_ratio,
        model_version="deepseek_v41",
        scale_dim=scale_dim,
        scale_dtype=scale_dtype,
    )


def make_folded_index_cache_spec(*, block_size):
    """QSLI candidate-source view: eight K/scale rows per 544-byte row."""
    if block_size % INDEX_FOLD_ROWS:
        raise ValueError("A5 folded index page must contain full 8-token groups")
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=INDEX_FOLD_ROWS * (INDEX_HEAD_DIM // 2 + INDEX_HEAD_DIM // 32),
        dtype=torch.uint8,
        tokens_per_state=INDEX_FOLD_ROWS,
        model_version="deepseek_v41",
    )


def _is_full_mla(layer_config: KVCacheLayerConfig) -> bool:
    return issubclass(layer_config.manager_cls, FullAttentionManager) and isinstance(
        layer_config.spec, AscendMLAAttentionSpec
    )


def is_deepseek_v41_cache(
    configs_or_groups: Mapping[str, KVCacheLayerConfig] | Sequence[KVCacheGroup],
) -> bool:
    if isinstance(configs_or_groups, Mapping):
        specs = (lc.spec for lc in configs_or_groups.values())
    else:
        specs = (spec for group in configs_or_groups for spec in group.kv_cache_specs.values())
    return any(isinstance(spec, MLAAttentionSpec) and spec.model_version == "deepseek_v41" for spec in specs)


def _layer_number(name):
    return int(name.rsplit(".layers.", 1)[1].split(".", 1)[0])


def _draft_layer_number(name):
    return int(("." + name).rsplit(".mtp.", 1)[1].split(".", 1)[0])


def get_layer_tuples(
    layer_configs: Mapping[str, KVCacheLayerConfig],
) -> tuple[list[int], list[tuple[str, ...]]]:
    """Return DSV4-style ordered layer tuples and their physical page sizes."""
    mla = {name for name, lc in layer_configs.items() if _is_full_mla(lc)}
    state = sorted(
        (name for name, lc in layer_configs.items() if issubclass(lc.manager_cls, CircularBufferManager)),
        key=_layer_number,
    )
    swa = {name for name, lc in layer_configs.items() if issubclass(lc.manager_cls, SlidingWindowManager)}

    full = sorted((name for name in mla if name.endswith(".long_kv_cache")), key=_layer_number)
    target_swa = sorted((name for name in swa if ".mtp." not in f".{name}"), key=_layer_number)
    draft_swa = sorted((name for name in swa if ".mtp." in f".{name}"), key=_draft_layer_number)

    # A reduced backbone may contain only the initial SWA layers. Without
    # full-context source slots, each SWA layer needs its own physical slot.
    if not full and len(swa) == len(layer_configs):
        names = target_swa + draft_swa
        return [layer_configs[name].spec.unpadded_page_size_bytes for name in names], [(name,) for name in names]

    layer_tuples: list[tuple[str, ...]] = []
    page_sizes: list[int] = []
    for slot_idx, kv_name in enumerate(full):
        prefix = kv_name.rsplit(".", 1)[0]
        index_name = prefix + ".indexer.k_cache"
        folded_name = index_name + "_folded"
        folded_lc = layer_configs.get(folded_name)
        index_spec = layer_configs[index_name].spec
        kv_spec = layer_configs[kv_name].spec
        aliases = ([state[slot_idx]] if slot_idx < len(state) else []) + target_swa[slot_idx :: len(full)]
        kv_bytes = kv_spec.unpadded_page_size_bytes
        index_bytes = index_spec.unpadded_page_size_bytes
        folded_bytes = folded_lc.spec.unpadded_page_size_bytes if folded_lc is not None else 0
        if slot_idx < len(draft_swa):
            aliases.append(draft_swa[slot_idx])
        capacity = max(
            kv_bytes + index_bytes + folded_bytes,
            *(layer_configs[name].spec.unpadded_page_size_bytes for name in aliases),
        )
        layer_tuples.append((kv_name, index_name, *((folded_name,) if folded_lc is not None else ()), *aliases))
        page_sizes.append(capacity)
    return page_sizes, layer_tuples


def _has_int8_long_kv(layer_configs: Mapping[str, KVCacheLayerConfig]) -> bool:
    return any(_is_full_mla(lc) and lc.spec.cache_dtype_str == DSV41_INT8_CACHE_DTYPE for lc in layer_configs.values())


def _long_index_pairs(layer_configs: Mapping[str, KVCacheLayerConfig]) -> list[tuple[str, str]]:
    sources = sorted((n for n in layer_configs if n.endswith(".long_kv_cache")), key=_layer_number)
    return [(src, src.rsplit(".", 1)[0] + ".indexer.k_cache") for src in sources]


def _int8_long_kv_groups(layer_configs: Mapping[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    rings = sorted(
        (n for n, lc in layer_configs.items() if issubclass(lc.manager_cls, CircularBufferManager)),
        key=_layer_number,
    )
    swa = [n for n, lc in layer_configs.items() if issubclass(lc.manager_cls, SlidingWindowManager)]
    target = sorted((n for n in swa if ".mtp." not in f".{n}"), key=_layer_number)
    draft = sorted((n for n in swa if ".mtp." in f".{n}"), key=_draft_layer_number)
    # Preserve the long-KV source as the representative spec for the scheduler.
    groups = [list(chain.from_iterable(_long_index_pairs(layer_configs)))]
    for names in (rings, target, draft):
        groups.extend(names[i : i + INT8_LONG_KV_SLOTS] for i in range(0, len(names), INT8_LONG_KV_SLOTS))
    return [KVCacheGroup.from_layers({name: layer_configs[name] for name in names}) for names in groups if names]


def _int8_long_kv_slots(
    configs: Mapping[str, KVCacheLayerConfig], groups: Sequence[KVCacheGroup]
) -> tuple[list[int], list[tuple[str, ...]]]:
    # Keep each source beside its index. Place the largest pair first so one
    # C1 and three C2 sources fit below the two full-size SWA pages.
    pairs = _long_index_pairs(configs)

    def pair_bytes(pair: tuple[str, str]) -> int:
        return sum(configs[n].spec.unpadded_page_size_bytes for n in pair)

    slots: list[list[str]] = [[] for _ in range(INT8_LONG_KV_SLOTS)]
    sizes = [0] * INT8_LONG_KV_SLOTS
    for pair in sorted(pairs, key=lambda p: (-pair_bytes(p), _layer_number(p[0]))):
        slot = min(range(INT8_LONG_KV_SLOTS), key=sizes.__getitem__)
        slots[slot].extend(pair)
        sizes[slot] += pair_bytes(pair)
    for group in groups:
        if _is_full_mla(configs[group.layer_names[0]]):
            continue
        for slot, name in enumerate(group.layer_names):
            slots[slot].append(name)
            sizes[slot] = max(sizes[slot], configs[name].spec.unpadded_page_size_bytes)
    return [size for size in sizes if size], [tuple(slot) for slot in slots if slot]


def group_layer_configs(layer_configs: Mapping[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    """Merge full-context resources and pad layer tuples into native groups."""
    if _has_int8_long_kv(layer_configs):
        return _int8_long_kv_groups(layer_configs)
    if layer_configs and all(issubclass(lc.manager_cls, SlidingWindowManager) for lc in layer_configs.values()):
        return [KVCacheGroup.from_layers({name: lc}) for name, lc in layer_configs.items()]
    page_sizes, layer_tuples = get_layer_tuples(layer_configs)
    padded: dict[str, KVCacheLayerConfig] = {}
    for page_size, layer_tuple in zip(page_sizes, layer_tuples):
        kv_name, index_name, *rest = layer_tuple
        folded_name = index_name + "_folded"
        has_folded = folded_name in rest
        aliases = rest[1:] if has_folded else rest
        kv_bytes = layer_configs[kv_name].spec.unpadded_page_size_bytes
        index_bytes = layer_configs[index_name].spec.unpadded_page_size_bytes
        padded[kv_name] = replace(
            layer_configs[kv_name],
            spec=replace(layer_configs[kv_name].spec, page_size_padded=kv_bytes),
        )
        padded[index_name] = replace(
            layer_configs[index_name],
            spec=replace(
                layer_configs[index_name].spec,
                page_size_padded=index_bytes if has_folded else page_size - kv_bytes,
            ),
        )
        if has_folded:
            padded[folded_name] = replace(
                layer_configs[folded_name],
                spec=replace(layer_configs[folded_name].spec, page_size_padded=page_size - kv_bytes - index_bytes),
            )
        for name in aliases:
            padded[name] = replace(
                layer_configs[name],
                spec=replace(layer_configs[name].spec, page_size_padded=page_size),
            )

    mla_names = [name for name, lc in padded.items() if _is_full_mla(lc)]
    state_names = [name for name, lc in padded.items() if issubclass(lc.manager_cls, CircularBufferManager)]
    # A decoder-only PP stage has no compression state buffers.
    grouped_configs = [{name: padded[name] for name in names} for names in (mla_names, state_names) if names]

    # Transpose the physical tuples. Each scheduler SWA group takes one layer
    # from every tuple, so its members use distinct slots at the same block ID.
    swa_columns = [
        [
            name
            for name in layer_tuple
            if issubclass(padded[name].manager_cls, SlidingWindowManager) and ".mtp." not in f".{name}"
        ]
        for layer_tuple in layer_tuples
    ]
    # Stage-local SWA counts need not be divisible by the number of KV sources.
    for names in zip_longest(*swa_columns):
        column = {name: padded[name] for name in names if name is not None}
        if column:
            grouped_configs.append(column)

    draft_names = [
        name
        for layer_tuple in layer_tuples
        for name in layer_tuple
        if issubclass(padded[name].manager_cls, SlidingWindowManager) and ".mtp." in f".{name}"
    ]
    if draft_names:
        grouped_configs.append({name: padded[name] for name in draft_names})

    return [KVCacheGroup.from_layers(group) for group in grouped_configs if group]


def _layer_configs_from_groups(groups: Sequence[KVCacheGroup]) -> dict[str, KVCacheLayerConfig]:
    return {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in groups
        for name, spec in group.kv_cache_specs.items()
    }


def _get_worker_layer_tuples(groups: Sequence[KVCacheGroup]) -> tuple[list[int], list[tuple[str, ...]]]:
    """Pack scheduler groups whose width may exceed the stage's KV source count."""
    configs = _layer_configs_from_groups(groups)
    if _has_int8_long_kv(configs):
        return _int8_long_kv_slots(configs, groups)
    if configs and all(issubclass(lc.manager_cls, SlidingWindowManager) for lc in configs.values()):
        # Preserve main's independent slots for SWA-only backbones and drafts.
        _, slots = get_layer_tuples(configs)
        return [max(configs[name].spec.page_size_bytes for name in names) for names in slots], slots
    _, source_tuples = get_layer_tuples(configs)
    # A column's entries need distinct slots; different columns may alias.
    columns = [[tuple(name for name in names if _is_full_mla(configs[name])) for names in source_tuples]]
    columns.extend([(name,) for name in group.layer_names if not _is_full_mla(configs[name])] for group in groups)
    slots = [tuple(chain.from_iterable(parts)) for parts in zip_longest(*columns, fillvalue=())]
    page_sizes = [
        max(
            sum(configs[name].spec.page_size_bytes for name in names if _is_full_mla(configs[name])),
            *(configs[name].spec.page_size_bytes for name in names),
        )
        for names in slots
    ]
    return page_sizes, slots


def get_deepseek_v41_pool_bytes_per_block(groups: Sequence[KVCacheGroup]) -> int:
    page_sizes, _ = _get_worker_layer_tuples(groups)
    return sum(page_sizes)


def place_deepseek_v41_cache(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Place stage-local resource pages within one shared backing pool."""
    configs = _layer_configs_from_groups(groups)
    int8_long_kv = _has_int8_long_kv(configs)
    page_sizes, layer_tuples = _get_worker_layer_tuples(groups)
    backing_size = num_blocks * sum(page_sizes)
    tensors: list[KVCacheTensor] = []
    slot_offset = 0
    for page_size, layer_names in zip(page_sizes, layer_tuples):
        # Long KV, split indexer and optional folded indexer are consecutive
        # within a page. State/SWA groups reuse that page from its beginning.
        component_offset = 0
        for name in layer_names:
            lc = configs[name]
            if (
                int8_long_kv
                and issubclass(lc.manager_cls, CircularBufferManager)
                and page_size != lc.spec.unpadded_page_size_bytes
            ):
                raise ValueError(
                    f"INT8 long KV requires contiguous C2 ring pages for {name}, "
                    f"got a {page_size}-byte stride for a {lc.spec.unpadded_page_size_bytes}-byte page."
                )
            is_mla = _is_full_mla(lc)
            tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=[name],
                    offset=slot_offset + (component_offset if is_mla else 0),
                    layer_stride=num_blocks * page_size,
                    block_stride=page_size,
                )
            )
            if is_mla:
                component_offset += lc.spec.unpadded_page_size_bytes
        slot_offset += num_blocks * page_size
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )


def resolve_deepseek_v41_global_kv_boundary(config: Any, *, requested_boundary: int | None = None) -> int:
    """Derive and validate the inclusive global-KV pruning boundary from a V4.1 text config."""
    if not hasattr(config, "kv_source_layer_ids") or not hasattr(config, "index_source_layer_ids"):
        config = normalize_deepseek_v41_config(config)

    num_layers = getattr(config, "num_hidden_layers", None)
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 2:
        raise ValueError(
            "layer_pruned_kv_prefill requires num_hidden_layers >= 2 for DeepSeek-V4.1, "
            f"got num_hidden_layers={num_layers!r}."
        )

    kv_sources = tuple(getattr(config, "kv_source_layer_ids", None) or ())
    index_sources = tuple(getattr(config, "index_source_layer_ids", None) or ())
    if not kv_sources or any(
        isinstance(layer_id, bool) or not isinstance(layer_id, int) or not (0 <= layer_id < num_layers)
        for layer_id in (*kv_sources, *index_sources)
    ):
        raise ValueError(
            "layer_pruned_kv_prefill requires valid in-range kv_source_layer_ids and index_source_layer_ids: "
            f"kv={kv_sources!r}, index={index_sources!r}, num_hidden_layers={num_layers}."
        )
    if not set(kv_sources).issubset(index_sources):
        raise ValueError(
            "layer_pruned_kv_prefill requires index_source_layer_ids to cover all kv_source_layer_ids: "
            f"kv={kv_sources!r}, index={index_sources!r}."
        )

    # Persistent global KV (long_kv_cache) and index-K (indexer.k_cache) caches
    # are physically owned exclusively by kv_source_layer_ids. Later layers in
    # index_source_layer_ids only run query-side indexer projections against the
    # last KV source's k_cache and therefore do not need to be retained on P1.
    derived_boundary = max(kv_sources)
    if requested_boundary is None:
        boundary = derived_boundary
    else:
        if isinstance(requested_boundary, bool) or not isinstance(requested_boundary, int):
            raise ValueError(f"layer_pruned_kv_prefill.boundary_layer must be an int, got {requested_boundary!r}.")
        if requested_boundary < derived_boundary or requested_boundary >= num_layers - 1:
            raise ValueError(
                "layer_pruned_kv_prefill.boundary_layer must be in "
                f"[{derived_boundary}, {num_layers - 2}] to retain all physical global KV/index-K owners "
                f"and prune at least one trailing layer, got {requested_boundary}."
            )
        boundary = requested_boundary

    if boundary >= num_layers - 1:
        raise ValueError(
            "layer_pruned_kv_prefill requires at least one post-boundary layer to prune: "
            f"boundary={boundary}, num_hidden_layers={num_layers}."
        )

    engram_layers = tuple(getattr(config, "engram_layer_ids", None) or ())
    if boundary in engram_layers:
        raise ValueError(
            f"layer_pruned_kv_prefill does not support an Engram layer on boundary layer {boundary}: "
            f"engram_layer_ids={engram_layers!r}."
        )
    return boundary


def validate_global_kv_prefill_config(vllm_config: VllmConfig) -> None:
    """Validate DeepSeek-V4.1 checkpoint topology, positive SWA window, and unpacked cache layout."""
    model_config = vllm_config.model_config
    v41_config = normalize_deepseek_v41_config(getattr(model_config, "hf_text_config", None) or model_config.hf_config)
    prefill_cfg = get_layer_pruned_kv_prefill_config(vllm_config)
    resolve_deepseek_v41_global_kv_boundary(v41_config, requested_boundary=prefill_cfg.boundary_layer)
    sliding_window = getattr(v41_config, "sliding_window", None)
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or sliding_window <= 0:
        raise ValueError(f"layer_pruned_kv_prefill requires a positive integer sliding_window, got {sliding_window!r}.")
    if uses_a5_packed_cache():
        raise ValueError("layer_pruned_kv_prefill requires unpacked DeepSeek-V4.1 KV caches.")
