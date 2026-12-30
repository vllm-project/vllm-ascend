# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-Next cache groups and unified single-backing physical pool layout.

The main MLA cache and compressed indexer cache share scheduler block IDs,
while compressor tail and every KDA/Mamba group allocate IDs independently.
Physical storage places shared-slot KV cache descriptors within one backing
allocation using two page-size classes: main MLA/KDA pages and
compressed-indexer/tail pages.
"""

from dataclasses import dataclass, replace
from math import lcm

from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.registry import AttentionBackendEnum

# Both supported versions expose planning helpers in kv_cache_planning.
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
    get_group_physical_specs,
)
from vllm_ascend.core.kv_cache_compat import (
    create_legacy_cache_groups as create_kv_cache_group_specs,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolSpec,
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    get_kv_cache_compression_ratio,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_layerwise_ascend_store_config,
)


def validate_topology(parallel: ParallelConfig) -> None:
    if parallel.pipeline_parallel_size != 1:
        raise ValueError("GLM-5.3-Flash producer DCP requires PP=1.")


def validate_kv_interleave(model_config: ModelConfig, interleave: int) -> None:
    """The platform checks whole-block interleave after resolving the hybrid page size."""


def validate_producer_dcp_cache_layout(config: VllmConfig) -> None:
    if not get_current_hardware_profile().supports(HardwareCapability.GLM_KPOOL_PRODUCER_DCP):
        raise ValueError("GLM-5.3-Flash producer DCP requires Ascend 950.")
    if config.attention_config.backend is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41:
        raise ValueError("GLM-5.3-Flash producer DCP is incompatible with the V4.1 FlashMLA backend.")
    store_config = get_layerwise_ascend_store_config(getattr(config, "kv_transfer_config", None))
    if store_config is None or store_config.get("backend") != "memcache":
        raise ValueError("GLM-5.3-Flash producer DCP requires layerwise MemCache pooling.")
    if not getattr(getattr(config, "cache_config", None), "enable_prefix_caching", False):
        raise ValueError("GLM-5.3-Flash producer DCP requires prefix caching to be enabled.")


@dataclass(frozen=True)
class _Glm5NextCacheLayout:
    full_group: KVCacheGroupSpec
    tail_group: KVCacheGroupSpec
    mamba_groups: tuple[KVCacheGroupSpec, ...]
    draft_groups: tuple[KVCacheGroupSpec, ...]
    mla_names: tuple[str, ...]
    indexer_names: tuple[str, ...]
    tail_names: tuple[str, ...]
    main_page_size: int
    small_page_size: int
    main_slot_count: int
    small_slot_count: int


def _is_glm5_next_spec(spec: KVCacheSpec) -> bool:
    return getattr(spec, "model_version", None) == "glm5_next"


def _unpadded_page_size(spec: KVCacheSpec) -> int:
    if hasattr(spec, "unpadded_page_size_bytes"):
        return spec.unpadded_page_size_bytes
    if hasattr(spec, "real_page_size_bytes"):
        return spec.real_page_size_bytes
    return spec.page_size_bytes


def _sorted_layer_names(layer_names: list[str]) -> tuple[str, ...]:
    try:
        return tuple(sorted(layer_names, key=extract_layer_index))
    except ValueError:
        # Synthetic layer names used by callers or tests need not contain an
        # integer model-layer index. Preserve their registration order.
        return tuple(layer_names)


def _layer_indices(layer_names: tuple[str, ...]) -> tuple[int, ...] | None:
    try:
        return tuple(extract_layer_index(name) for name in layer_names)
    except ValueError:
        return None


def _is_glm5_next_main_spec(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and _is_glm5_next_spec(spec) and get_kv_cache_compression_ratio(spec) == 1


def _is_glm5_next_indexer_spec(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and _is_glm5_next_spec(spec) and get_kv_cache_compression_ratio(spec) > 1


def _is_glm5_next_tail_spec(spec: KVCacheSpec) -> bool:
    return (
        isinstance(spec, AscendIndexerKPoolTailSpec)
        and _is_glm5_next_spec(spec)
        and getattr(spec, "cache_role", None) == "indexer_tail"
    )


def _align_glm5_next_cache_specs(kv_cache_spec: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
    """Return a copy of GLM-Next specs aligned to two physical page-size classes."""

    main_specs = [spec for spec in kv_cache_spec.values() if _is_glm5_next_main_spec(spec)]
    indexer_specs = [spec for spec in kv_cache_spec.values() if _is_glm5_next_indexer_spec(spec)]
    tail_specs = [spec for spec in kv_cache_spec.values() if _is_glm5_next_tail_spec(spec)]
    mamba_specs = [spec for spec in kv_cache_spec.values() if isinstance(spec, MambaSpec)]

    if not main_specs and not indexer_specs and not tail_specs:
        return dict(kv_cache_spec)
    if not main_specs or not indexer_specs or not tail_specs:
        raise ValueError("GLM-Next cache layout requires main MLA, compressed indexer, and compressor-tail specs.")

    main_candidates = (*main_specs, *mamba_specs)
    main_page_size = max(
        max(spec.page_size_bytes for spec in main_candidates),
        max(_unpadded_page_size(spec) for spec in main_candidates),
    )
    packed_main_specs = [spec for spec in main_specs if getattr(spec, "uses_packed_sfa_main_cache", False)]
    if packed_main_specs:
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        # CANN PA_BSND kernels require each kernel block's leading stride to be
        # an integer multiple of the packed token width (e.g. 528 bytes for C8).
        packed_main_alignments = []
        for spec in packed_main_specs:
            supported = AscendSFABackend.get_supported_kernel_block_sizes(spec)
            kernel_block_size = max(
                (size for size in supported if size > 0 and spec.num_states % size == 0),
                default=spec.num_states,
            )
            packed_main_alignments.append(
                (spec.num_states // kernel_block_size) * spec.head_size * get_dtype_size(spec.dtype)
            )
        if packed_main_alignments:
            main_alignment = lcm(*packed_main_alignments)
            main_page_size = (main_page_size + main_alignment - 1) // main_alignment * main_alignment
    small_candidates = (*indexer_specs, *tail_specs)
    small_page_size = max(
        max(spec.page_size_bytes for spec in small_candidates),
        max(_unpadded_page_size(spec) for spec in small_candidates),
    )
    scale_alignments = tuple(
        spec.num_states * get_dtype_size(spec.scale_dtype)
        for spec in indexer_specs
        if isinstance(spec, AscendMLAAttentionSpec) and spec.scale_dim
    )
    if scale_alignments:
        # Quantized keys share pages with the FP32 tail; keep whole tail rows and aligned
        # scales when a scheduler page is split into indexer kernel blocks.
        small_page_alignment = lcm(
            *(_unpadded_page_size(spec) // spec.ring_capacity for spec in tail_specs), *scale_alignments
        )
        small_page_size = (small_page_size + small_page_alignment - 1) // small_page_alignment * small_page_alignment

    aligned: dict[str, KVCacheSpec] = {}
    for name, spec in kv_cache_spec.items():
        if _is_glm5_next_main_spec(spec) or isinstance(spec, MambaSpec):
            is_ascend_mla = isinstance(spec, AscendMLAAttentionSpec)
            if is_ascend_mla:
                # NoPE shares slots with KDA and advances by the physical page stride.
                aligned[name] = replace(spec, page_size_padded=main_page_size, contiguous_cache_components=False)
            else:
                aligned[name] = replace(spec, page_size_padded=main_page_size)
        elif _is_glm5_next_indexer_spec(spec) or _is_glm5_next_tail_spec(spec):
            aligned[name] = replace(spec, page_size_padded=small_page_size)
        else:
            aligned[name] = spec
    return aligned


def _create_glm5_next_attention_groups(
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    """Create the shared full-history group and separate tail group."""

    main_names = _sorted_layer_names([name for name, spec in kv_cache_spec.items() if _is_glm5_next_main_spec(spec)])
    indexer_names = _sorted_layer_names(
        [name for name, spec in kv_cache_spec.items() if _is_glm5_next_indexer_spec(spec)]
    )
    tail_names = _sorted_layer_names([name for name, spec in kv_cache_spec.items() if _is_glm5_next_tail_spec(spec)])

    classified_names = {*main_names, *indexer_names, *tail_names}
    draft_names = _sorted_layer_names([name for name in set(kv_cache_spec) - classified_names])
    if not (len(main_names) == len(indexer_names) == len(tail_names) > 0):
        raise ValueError(
            "Every GLM-Next MLA layer requires one main MLA, compressed indexer, and compressor-tail cache."
        )

    main_indices = _layer_indices(main_names)
    if main_indices is not None and (
        main_indices != _layer_indices(indexer_names) or main_indices != _layer_indices(tail_names)
    ):
        raise ValueError("GLM-Next MLA, indexer, and tail cache layer indices do not match.")

    full_block_sizes = {kv_cache_spec[name].block_size for name in (*main_names, *indexer_names)}
    if len(full_block_sizes) != 1:
        raise ValueError("GLM-Next main MLA and compressed indexer caches must use one logical block size.")

    for main_name, indexer_name, tail_name in zip(main_names, indexer_names, tail_names):
        main_spec = kv_cache_spec[main_name]
        indexer_spec = kv_cache_spec[indexer_name]
        tail_spec = kv_cache_spec[tail_name]
        assert isinstance(main_spec, MLAAttentionSpec)
        assert isinstance(indexer_spec, MLAAttentionSpec)
        assert isinstance(tail_spec, AscendIndexerKPoolTailSpec)

        compress_ratio = get_kv_cache_compression_ratio(indexer_spec)
        if main_spec.block_size % compress_ratio:
            raise ValueError(
                "GLM-Next logical block size must be divisible by the indexer "
                f"compression ratio: block_size={main_spec.block_size}, "
                f"compress_ratio={compress_ratio}."
            )
        if tail_spec.compress_ratio != compress_ratio or tail_spec.ring_capacity < compress_ratio:
            raise ValueError(
                f"GLM-Next tail must use compression ratio {compress_ratio} and have at least that ring capacity."
            )

    # Main and indexer caches deliberately share scheduler block IDs. Keep a
    # main spec first because the scheduler unwraps the first nested spec and
    # must select FullAttentionManager for this combined group.
    full_names = [
        name for main_name, indexer_name in zip(main_names, indexer_names) for name in (main_name, indexer_name)
    ]
    full_specs = {name: kv_cache_spec[name] for name in full_names}
    full_uniform_spec = UniformTypeKVCacheSpecs.from_specs(full_specs)
    if full_uniform_spec is None:
        raise ValueError(
            "GLM-Next main MLA and compressed indexer caches must have uniform full-attention block-table semantics."
        )

    tail_specs = {name: kv_cache_spec[name] for name in tail_names}
    tail_uniform_spec = UniformTypeKVCacheSpecs.from_specs(tail_specs)
    if tail_uniform_spec is None:
        raise ValueError("GLM-Next compressor-tail caches must have uniform fixed-block circular semantics.")

    draft_groups = [KVCacheGroupSpec([name], kv_cache_spec[name]) for name in draft_names]
    return [
        KVCacheGroupSpec(full_names, full_uniform_spec),
        KVCacheGroupSpec(list(tail_names), tail_uniform_spec),
        *draft_groups,
    ]


def _get_glm5_next_cache_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> _Glm5NextCacheLayout | None:
    """Recognize validated GLM-Next groups and derive physical slot counts."""

    if not kv_cache_groups:
        return None

    full_groups: list[KVCacheGroupSpec] = []
    tail_groups: list[KVCacheGroupSpec] = []
    mamba_groups: list[KVCacheGroupSpec] = []
    draft_groups: list[KVCacheGroupSpec] = []
    for group in kv_cache_groups:
        group_spec = group.kv_cache_spec
        if isinstance(group_spec, MambaSpec):
            mamba_groups.append(group)
            continue
        if not isinstance(group_spec, UniformTypeKVCacheSpecs):
            # The native group view can represent identical tail layers with one spec.
            if _is_glm5_next_tail_spec(group_spec):
                tail_groups.append(group)
            elif not _is_glm5_next_spec(group_spec):
                draft_groups.append(group)
            continue

        values = list(group_spec.kv_cache_specs.values())
        if (
            values
            and all(isinstance(spec, MLAAttentionSpec) and _is_glm5_next_spec(spec) for spec in values)
            and any(_is_glm5_next_main_spec(spec) for spec in values)
            and any(_is_glm5_next_indexer_spec(spec) for spec in values)
        ):
            full_groups.append(group)
        elif values and all(_is_glm5_next_tail_spec(spec) for spec in values):
            tail_groups.append(group)
        elif values and all(not _is_glm5_next_spec(spec) for spec in values):
            draft_groups.append(group)

    has_glm5_next_group = bool(full_groups or tail_groups)
    if not has_glm5_next_group:
        return None
    if len(full_groups) != 1 or len(tail_groups) != 1:
        raise ValueError(
            "GLM-Next requires exactly one combined main/indexer group and one compressor-tail KV cache group."
        )
    if len(full_groups) + len(tail_groups) + len(mamba_groups) + len(draft_groups) != len(kv_cache_groups):
        raise ValueError("GLM-Next KV cache groups contain an unsupported cache spec.")

    full_group = full_groups[0]
    tail_group = tail_groups[0]
    assert isinstance(full_group.kv_cache_spec, UniformTypeKVCacheSpecs)
    full_specs = full_group.kv_cache_spec.kv_cache_specs
    tail_spec = tail_group.kv_cache_spec
    tail_layouts = tail_spec.kv_cache_specs.values() if isinstance(tail_spec, UniformTypeKVCacheSpecs) else (tail_spec,)
    mla_names = _sorted_layer_names(
        [name for name in full_group.layer_names if _is_glm5_next_main_spec(full_specs[name])]
    )
    indexer_names = _sorted_layer_names(
        [name for name in full_group.layer_names if _is_glm5_next_indexer_spec(full_specs[name])]
    )
    tail_names = _sorted_layer_names(tail_group.layer_names)
    if not (len(mla_names) == len(indexer_names) == len(tail_names)):
        raise ValueError("Every GLM-Next MLA layer must own one compressed indexer and one compressor-tail cache.")
    mla_indices = _layer_indices(mla_names)
    if mla_indices is not None and (
        mla_indices != _layer_indices(indexer_names) or mla_indices != _layer_indices(tail_names)
    ):
        raise ValueError("GLM-Next MLA, indexer, and tail cache layer indices do not match.")

    # Pipeline-parallel projection keeps empty groups with their global spec.
    # Derive the two canonical page classes from the retained specs, while the
    # slot counts below use only this worker's projected layer names.
    main_page_sizes = {spec.page_size_bytes for spec in full_specs.values() if _is_glm5_next_main_spec(spec)} | {
        group.kv_cache_spec.page_size_bytes for group in mamba_groups
    }
    small_page_sizes = {spec.page_size_bytes for spec in full_specs.values() if _is_glm5_next_indexer_spec(spec)} | {
        spec.page_size_bytes for spec in tail_layouts
    }
    if len(main_page_sizes) != 1 or len(small_page_sizes) != 1:
        raise ValueError("GLM-Next cache specs were not aligned to two physical page sizes.")

    main_slot_count = max(
        (
            len(mla_names),
            *(len(group.layer_names) for group in mamba_groups),
        )
    )
    return _Glm5NextCacheLayout(
        full_group=full_group,
        tail_group=tail_group,
        mamba_groups=tuple(mamba_groups),
        draft_groups=tuple(draft_groups),
        mla_names=mla_names,
        indexer_names=indexer_names,
        tail_names=tail_names,
        main_page_size=next(iter(main_page_sizes)),
        small_page_size=next(iter(small_page_sizes)),
        main_slot_count=main_slot_count,
        small_slot_count=len(indexer_names),
    )


def _group_glm5_next_mamba_layer_names(
    kv_cache_spec: dict[str, KVCacheSpec],
    mamba_specs: dict[str, MambaSpec],
) -> list[list[str]]:
    """Recover recurrent runs without depending on spec insertion order."""

    layer_is_mamba: dict[int, bool] = {}
    mamba_name_by_index: dict[int, str] = {}
    for name, spec in kv_cache_spec.items():
        if name not in mamba_specs and not _is_glm5_next_spec(spec):
            continue
        try:
            layer_idx = extract_layer_index(name)
        except ValueError as exc:
            raise ValueError(
                f"GLM-Next Mamba grouping requires layer names with numeric indices, got {name!r}."
            ) from exc

        is_mamba = name in mamba_specs
        previous_kind = layer_is_mamba.setdefault(layer_idx, is_mamba)
        if previous_kind != is_mamba:
            raise ValueError(
                f"A GLM-Next model layer cannot contain both Mamba and MLA cache specs: layer index {layer_idx}."
            )
        if is_mamba:
            if layer_idx in mamba_name_by_index:
                raise ValueError(
                    f"A GLM-Next model layer must own exactly one Mamba cache spec: layer index {layer_idx}."
                )
            mamba_name_by_index[layer_idx] = name

    max_run_length = 0
    run_length = 0
    previous_layer_idx: int | None = None
    for layer_idx in sorted(layer_is_mamba):
        is_consecutive = previous_layer_idx is not None and layer_idx == previous_layer_idx + 1
        if layer_is_mamba[layer_idx]:
            run_length = run_length + 1 if is_consecutive else 1
            max_run_length = max(max_run_length, run_length)
        else:
            run_length = 0
        previous_layer_idx = layer_idx

    if max_run_length == 0:
        raise ValueError("GLM-Next Mamba specs were provided but no Mamba layers were found.")

    sorted_mamba_names = [mamba_name_by_index[index] for index in sorted(mamba_name_by_index)]
    return [sorted_mamba_names[offset::max_run_length] for offset in range(max_run_length)]


def _create_mamba_groups(
    mamba_specs: dict[str, MambaSpec],
    grouped_layer_names: list[list[str]],
) -> list[KVCacheGroupSpec]:
    sorted_groups = [list(_sorted_layer_names(layer_names)) for layer_names in grouped_layer_names]
    return create_kv_cache_group_specs(mamba_specs, sorted_groups)


def get_glm5_next_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    """Build GLM-Next scheduler groups and align their physical page sizes."""

    if not any(_is_glm5_next_spec(spec) for spec in kv_cache_spec.values()):
        raise ValueError("Expected GLM-Next cache specs.")

    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if getattr(scheduler_config, "disable_hybrid_kv_cache_manager", False):
        raise ValueError("GLM-Next's paired MLA/indexer and fixed tail layout requires the hybrid KV cache manager.")

    aligned_specs = _align_glm5_next_cache_specs(kv_cache_spec)
    mamba_specs = {name: spec for name, spec in aligned_specs.items() if isinstance(spec, MambaSpec)}
    attention_specs = {name: spec for name, spec in aligned_specs.items() if not isinstance(spec, MambaSpec)}
    groups = _create_glm5_next_attention_groups(attention_specs)
    if not mamba_specs:
        # The standalone MTP runner has the same attention/tail pairing but
        # no recurrent groups.
        return groups

    grouped_names = _group_glm5_next_mamba_layer_names(aligned_specs, mamba_specs)
    groups.extend(_create_mamba_groups(mamba_specs, grouped_names))
    return groups


def get_glm5_next_pool_bytes_per_block(groups: list[KVCacheGroupSpec]) -> int:
    """Return physical bytes represented by one global block ID."""

    layout = _get_glm5_next_cache_layout(groups)
    if layout is None:
        raise ValueError("Expected GLM-Next cache groups.")
    draft_bytes = sum(group.kv_cache_spec.page_size_bytes * len(group.layer_names) for group in layout.draft_groups)
    return (
        layout.main_slot_count * layout.main_page_size + layout.small_slot_count * layout.small_page_size + draft_bytes
    )


def get_glm5_next_kv_cache_config(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe physical cache slots within one shared backing allocation."""

    layout = _get_glm5_next_cache_layout(groups)
    if layout is None:
        raise ValueError("Expected GLM-Next cache groups.")

    backing_size = get_glm5_next_pool_bytes_per_block(groups) * num_blocks
    main_slot_bytes = layout.main_page_size * num_blocks
    small_slot_bytes = layout.small_page_size * num_blocks
    tensors: list[KVCacheTensor] = []

    # Emit one homogeneous KVCacheTensor per scheduler group with positive
    # layer_stride = num_blocks * block_stride (matching upstream LBNHC).
    # Independent groups overlay the same slot base offset because their block
    # IDs are allocated disjointly from the single global BlockPool.
    if layout.mla_names:
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=list(layout.mla_names),
                offset=0,
                layer_stride=main_slot_bytes,
                block_stride=layout.main_page_size,
            )
        )
    for group in layout.mamba_groups:
        if group.layer_names:
            tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=list(group.layer_names),
                    offset=0,
                    layer_stride=main_slot_bytes,
                    block_stride=layout.main_page_size,
                )
            )

    offset = layout.main_slot_count * main_slot_bytes
    for group in layout.draft_groups:
        if not group.layer_names:
            continue
        page_size = group.kv_cache_spec.page_size_bytes
        layer_stride = page_size * num_blocks
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=list(group.layer_names),
                offset=offset,
                layer_stride=layer_stride,
                block_stride=page_size,
            )
        )
        offset += len(group.layer_names) * layer_stride

    if layout.indexer_names:
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=list(layout.indexer_names),
                offset=offset,
                layer_stride=small_slot_bytes,
                block_stride=layout.small_page_size,
            )
        )
    if layout.tail_names:
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=list(layout.tail_names),
                offset=offset,
                layer_stride=small_slot_bytes,
                block_stride=layout.small_page_size,
            )
        )
    offset += layout.small_slot_count * small_slot_bytes

    assert offset == backing_size
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
    # KDA state must be restorable at the same boundary as the sharded indexer page.
    config.requires_full_dcp_page_checkpoints = bool(layout.mamba_groups) and any(
        isinstance(spec, AscendIndexerKPoolSpec) and spec.dcp_sharded
        for spec in get_group_physical_specs(layout.full_group)
    )
    return config
