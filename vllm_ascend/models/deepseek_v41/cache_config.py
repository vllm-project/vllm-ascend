# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Framework-side V4.1 cache placements within a shared allocation."""

from dataclasses import replace
from itertools import chain, zip_longest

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

from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    declared_kwarg,
)
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)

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


def _has_int8_long_kv(specs):
    return any(
        isinstance(spec, AscendMLAAttentionSpec) and spec.cache_dtype_str == DSV41_INT8_CACHE_DTYPE
        for spec in specs.values()
    )


def _long_index_pairs(specs):
    sources = sorted((n for n in specs if n.endswith(".long_kv_cache")), key=_layer_number)
    return [(src, src.rsplit(".", 1)[0] + ".indexer.k_cache") for src in sources]


def _int8_long_kv_groups(specs):
    rings = sorted((n for n, s in specs.items() if isinstance(s, CircularBufferSpec)), key=_layer_number)
    swa = [n for n, s in specs.items() if isinstance(s, AscendSlidingWindowMLASpec)]
    target = sorted((n for n in swa if ".mtp." not in f".{n}"), key=_layer_number)
    draft = sorted((n for n in swa if ".mtp." in f".{n}"), key=_draft_layer_number)
    # Preserve the long-KV source as the representative spec for the scheduler.
    groups = [list(chain.from_iterable(_long_index_pairs(specs)))]
    for names in (rings, target, draft):
        groups.extend(names[i : i + INT8_LONG_KV_SLOTS] for i in range(0, len(names), INT8_LONG_KV_SLOTS))
    return [{name: specs[name] for name in names} for names in groups]


def _int8_long_kv_slots(specs, groups):
    # Keep each source beside its index. Place the largest pair first so one
    # C1 and three C2 sources fit below the two full-size SWA pages.
    pairs = _long_index_pairs(specs)

    def pair_bytes(pair):
        return sum(specs[n].unpadded_page_size_bytes for n in pair)

    slots: list[list[str]] = [[] for _ in range(INT8_LONG_KV_SLOTS)]
    sizes = [0] * INT8_LONG_KV_SLOTS
    for pair in sorted(pairs, key=lambda p: (-pair_bytes(p), _layer_number(p[0]))):
        slot = min(range(INT8_LONG_KV_SLOTS), key=sizes.__getitem__)
        slots[slot].extend(pair)
        sizes[slot] += pair_bytes(pair)
    for group in groups:
        if isinstance(specs[group.layer_names[0]], AscendMLAAttentionSpec):
            continue
        for slot, name in enumerate(group.layer_names):
            slots[slot].append(name)
            sizes[slot] = max(sizes[slot], specs[name].unpadded_page_size_bytes)
    return [size for size in sizes if size], [slot for slot in slots if slot]


def _group_layer_specs(specs):
    """Merge full-context resources and pad layer tuples without mutating inputs."""
    if _has_int8_long_kv(specs):
        return _int8_long_kv_groups(specs)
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
    if _has_int8_long_kv(specs):
        return _int8_long_kv_slots(specs, groups)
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
    int8_long_kv = _has_int8_long_kv(specs)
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
            if int8_long_kv and isinstance(spec, CircularBufferSpec) and page_size != spec.unpadded_page_size_bytes:
                raise ValueError(
                    f"INT8 long KV requires contiguous C2 ring pages for {name}, "
                    f"got a {page_size}-byte stride for a {spec.unpadded_page_size_bytes}-byte page."
                )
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


class DeepseekV41KVCacheConfigBuilder(AscendKVCacheConfigBuilder):
    """Plan stage-local V4.1 resource slots."""

    def _get_model_kv_cache_groups(self, vllm_config, layer_configs):
        if not is_deepseek_v41_cache([layer.spec for layer in layer_configs.values()]):
            return None
        return group_layer_configs(layer_configs)

    def _build_model_kv_cache_config(self, vllm_config, kv_cache_groups, num_blocks):
        if not is_deepseek_v41_cache(kv_cache_groups):
            return None
        return place_deepseek_v41_cache(vllm_config, kv_cache_groups, num_blocks)

    def _get_model_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        if not is_deepseek_v41_cache(kv_cache_groups):
            return None
        return get_deepseek_v41_pool_bytes_per_block(kv_cache_groups)
