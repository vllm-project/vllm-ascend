# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Framework-side V4.1 cache placements within a shared allocation."""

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

# Both supported versions expose planning helpers in kv_cache_planning.
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import get_layer_pruned_kv_prefill_config
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    LayerPrunedKVHandoffCapability,
    declared_kwarg,
)
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.utils import normalize_deepseek_v41_config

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
):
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
    return AscendSlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        sliding_window=window_size,
        cache_dtype_str=cache_dtype,
        model_version="deepseek_v41",
        alignment=None,
        **declared_kwarg(AscendSlidingWindowMLASpec, "bounded_replay", bounded_replay),
    )


def make_mla_cache_spec(*, block_size, head_size, compress_ratio, use_flashmla=False):
    if uses_a5_packed_cache():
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


def is_deepseek_v41_cache(specs_or_groups):
    if isinstance(specs_or_groups, dict):
        specs = list(specs_or_groups.values())
    else:
        specs = []
        for item in specs_or_groups:
            if isinstance(item, KVCacheGroup):
                specs.extend(item.kv_cache_specs.values())
                continue
            spec = getattr(item, "kv_cache_spec", item)
            if isinstance(spec, UniformTypeKVCacheSpecs):
                specs.extend(spec.kv_cache_specs.values())
            else:
                specs.append(spec)
    return any(getattr(spec, "model_version", None) == "deepseek_v41" for spec in specs)


def _layer_number(name):
    return int(name.rsplit(".layers.", 1)[1].split(".", 1)[0])


def _draft_layer_number(name):
    return int(("." + name).rsplit(".mtp.", 1)[1].split(".", 1)[0])


def get_layer_tuples(specs):
    """Return DSV4-style ordered layer tuples and their physical page sizes."""
    mla = {name for name, spec in specs.items() if isinstance(spec, AscendMLAAttentionSpec)}
    state = sorted((name for name, spec in specs.items() if isinstance(spec, CircularBufferSpec)), key=_layer_number)
    swa = {name for name, spec in specs.items() if isinstance(spec, AscendSlidingWindowMLASpec)}

    full = sorted((name for name in mla if name.endswith(".long_kv_cache")), key=_layer_number)
    target_swa = sorted((name for name in swa if ".mtp." not in f".{name}"), key=_layer_number)
    draft_swa = sorted((name for name in swa if ".mtp." in f".{name}"), key=_draft_layer_number)

    # A reduced backbone may contain only the initial SWA layers. Without
    # full-context source slots, each SWA layer needs its own physical slot.
    if not full and len(swa) == len(specs):
        names = target_swa + draft_swa
        return [specs[name].unpadded_page_size_bytes for name in names], [(name,) for name in names]

    layer_tuples: list[tuple[str, ...]] = []
    page_sizes: list[int] = []
    for slot_idx, kv_name in enumerate(full):
        prefix = kv_name.rsplit(".", 1)[0]
        index_name = prefix + ".indexer.k_cache"
        folded_name = index_name + "_folded"
        folded_spec = specs.get(folded_name)
        index_spec = specs[index_name]
        kv_spec = specs[kv_name]
        aliases = ([state[slot_idx]] if slot_idx < len(state) else []) + target_swa[slot_idx :: len(full)]
        kv_bytes = kv_spec.unpadded_page_size_bytes
        index_bytes = index_spec.unpadded_page_size_bytes
        folded_bytes = folded_spec.unpadded_page_size_bytes if folded_spec is not None else 0
        if slot_idx < len(draft_swa):
            aliases.append(draft_swa[slot_idx])
        capacity = max(
            kv_bytes + index_bytes + folded_bytes,
            *(specs[name].unpadded_page_size_bytes for name in aliases),
        )
        layer_tuples.append((kv_name, index_name, *((folded_name,) if folded_spec is not None else ()), *aliases))
        page_sizes.append(capacity)
    return page_sizes, layer_tuples


def _group_layer_specs(specs):
    """Merge full-context resources and pad layer tuples without mutating inputs."""
    if specs and all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs.values()):
        return [{name: spec} for name, spec in specs.items()]
    page_sizes, layer_tuples = get_layer_tuples(specs)
    padded = {}
    for page_size, layer_tuple in zip(page_sizes, layer_tuples):
        kv_name, index_name, *rest = layer_tuple
        folded_name = index_name + "_folded"
        has_folded = folded_name in rest
        aliases = rest[1:] if has_folded else rest
        kv_bytes = specs[kv_name].unpadded_page_size_bytes
        index_bytes = specs[index_name].unpadded_page_size_bytes
        padded[kv_name] = replace(specs[kv_name], page_size_padded=kv_bytes)
        padded[index_name] = replace(
            specs[index_name], page_size_padded=index_bytes if has_folded else page_size - kv_bytes
        )
        if has_folded:
            padded[folded_name] = replace(specs[folded_name], page_size_padded=page_size - kv_bytes - index_bytes)
        padded.update((name, replace(specs[name], page_size_padded=page_size)) for name in aliases)

    mla_names = [name for name, spec in padded.items() if isinstance(spec, AscendMLAAttentionSpec)]
    state_names = [name for name, spec in padded.items() if isinstance(spec, CircularBufferSpec)]
    # A decoder-only PP stage has no compression state buffers.
    groups = [{name: padded[name] for name in names} for names in (mla_names, state_names) if names]

    # Transpose the physical tuples. Each scheduler SWA group takes one layer
    # from every tuple, so its members use distinct slots at the same block ID.
    swa_columns = [
        [
            name
            for name in layer_tuple
            if isinstance(padded[name], AscendSlidingWindowMLASpec) and ".mtp." not in f".{name}"
        ]
        for layer_tuple in layer_tuples
    ]
    # Stage-local SWA counts need not be divisible by the number of KV sources.
    for names in zip_longest(*swa_columns):
        groups.append({name: padded[name] for name in names if name is not None})

    draft_names = [
        name
        for layer_tuple in layer_tuples
        for name in layer_tuple
        if isinstance(padded[name], AscendSlidingWindowMLASpec) and ".mtp." in f".{name}"
    ]
    if draft_names:
        groups.append({name: padded[name] for name in draft_names})
    return groups


def group_cache_specs(specs):
    return [UniformTypeKVCacheSpecs.from_specs(group) for group in _group_layer_specs(specs)]


def group_layer_configs(layer_configs):
    """Reuse the V4.1 slot topology with native block-table groups."""
    specs = {name: config.spec for name, config in layer_configs.items()}
    return [
        KVCacheGroup.from_layers({name: replace(layer_configs[name], spec=spec) for name, spec in group.items()})
        for group in _group_layer_specs(specs)
        if group
    ]


def make_cache_groups(grouped_specs):
    return [KVCacheGroupSpec(layer_names=list(s.kv_cache_specs), kv_cache_spec=s) for s in grouped_specs]


def _specs_from_groups(groups):
    specs = {}
    for group in groups:
        if not isinstance(group, KVCacheGroupSpec):
            specs.update(group.kv_cache_specs)
            continue
        for name in group.layer_names:
            group_spec = group.kv_cache_spec
            specs[name] = (
                group_spec.kv_cache_specs[name] if isinstance(group_spec, UniformTypeKVCacheSpecs) else group_spec
            )
    return specs


def _get_worker_layer_tuples(groups):
    """Pack scheduler groups whose width may exceed the stage's KV source count."""
    specs = _specs_from_groups(groups)
    if specs and all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs.values()):
        # Preserve main's independent slots for SWA-only backbones and drafts.
        _, slots = get_layer_tuples(specs)
        return [max(specs[name].page_size_bytes for name in names) for names in slots], slots
    _, source_tuples = get_layer_tuples(specs)
    # A column's entries need distinct slots; different columns may alias.
    columns = [
        [tuple(name for name in names if isinstance(specs[name], AscendMLAAttentionSpec)) for names in source_tuples]
    ]
    columns.extend(
        [(name,) for name in group.layer_names if not isinstance(specs[name], AscendMLAAttentionSpec)]
        for group in groups
    )
    slots = [tuple(chain.from_iterable(parts)) for parts in zip_longest(*columns, fillvalue=())]
    page_sizes = [
        max(
            sum(specs[name].page_size_bytes for name in names if isinstance(specs[name], AscendMLAAttentionSpec)),
            *(specs[name].page_size_bytes for name in names),
        )
        for names in slots
    ]
    return page_sizes, slots


def get_deepseek_v41_pool_bytes_per_block(groups):
    page_sizes, _ = _get_worker_layer_tuples(groups)
    return sum(page_sizes)


def get_deepseek_v41_kv_cache_config(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    return place_deepseek_v41_cache(vllm_config, groups, num_blocks)


def place_deepseek_v41_cache(vllm_config: VllmConfig, groups, num_blocks: int) -> KVCacheConfig:
    """Place stage-local resource pages within one shared backing pool."""
    specs = _specs_from_groups(groups)
    page_sizes, layer_tuples = _get_worker_layer_tuples(groups)
    backing_size = num_blocks * sum(page_sizes)
    tensors: list[KVCacheTensor] = []
    slot_offset = 0
    for page_size, layer_names in zip(page_sizes, layer_tuples):
        # Long KV, split indexer and optional folded indexer are consecutive
        # within a page. State/SWA groups reuse that page from its beginning.
        component_offset = 0
        for name in layer_names:
            spec = specs[name]
            is_mla = isinstance(spec, AscendMLAAttentionSpec)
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
                component_offset += spec.unpadded_page_size_bytes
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


DEEPSEEK_V41_LAYER_PRUNED_KV_HANDOFF_CAPABILITY = LayerPrunedKVHandoffCapability(
    validate_config=validate_global_kv_prefill_config,
)
