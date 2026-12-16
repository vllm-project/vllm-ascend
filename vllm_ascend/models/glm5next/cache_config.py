# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-Next cache groups and source-compatible physical pool layout.

The main MLA cache and compressed indexer cache share scheduler block IDs,
while compressor tail and every KDA/Mamba group allocate IDs independently.
Physical storage uses standard unpacked KV cache descriptors with two page-size
classes: main MLA/KDA pages and compressed-indexer/tail pages.
"""

from dataclasses import dataclass, replace
from math import lcm

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
)


@dataclass(frozen=True)
class _Glm5NextCacheLayout:
    full_group: KVCacheGroup
    tail_group: KVCacheGroup
    mamba_groups: tuple[KVCacheGroup, ...]
    draft_groups: tuple[KVCacheGroup, ...]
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
    return isinstance(spec, MLAAttentionSpec) and _is_glm5_next_spec(spec) and int(spec.tokens_per_state) == 1


def _is_glm5_next_indexer_spec(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and _is_glm5_next_spec(spec) and int(spec.tokens_per_state) > 1


def _is_glm5_next_tail_spec(spec: KVCacheSpec) -> bool:
    return (
        isinstance(spec, AscendIndexerKPoolTailSpec)
        and _is_glm5_next_spec(spec)
        and getattr(spec, "cache_role", None) == "indexer_tail"
    )


def _align_glm5_next_cache_configs(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """Return a copy of GLM-Next layer configs aligned to two physical page-size classes."""

    main_specs = [lc.spec for lc in layer_configs.values() if _is_glm5_next_main_spec(lc.spec)]
    indexer_specs = [lc.spec for lc in layer_configs.values() if _is_glm5_next_indexer_spec(lc.spec)]
    tail_specs = [lc.spec for lc in layer_configs.values() if _is_glm5_next_tail_spec(lc.spec)]
    mamba_specs = [lc.spec for lc in layer_configs.values() if isinstance(lc.spec, MambaSpec)]

    if not main_specs and not indexer_specs and not tail_specs:
        return dict(layer_configs)
    if not main_specs or not indexer_specs or not tail_specs:
        raise ValueError("GLM-Next cache layout requires main MLA, compressed indexer, and compressor-tail specs.")

    main_candidates = (*main_specs, *mamba_specs)
    main_page_size = max(
        max(spec.page_size_bytes for spec in main_candidates),
        max(_unpadded_page_size(spec) for spec in main_candidates),
    )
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

    aligned: dict[str, KVCacheLayerConfig] = {}
    for name, lc in layer_configs.items():
        spec = lc.spec
        if _is_glm5_next_main_spec(spec) or isinstance(spec, MambaSpec):
            aligned[name] = replace(lc, spec=replace(spec, page_size_padded=main_page_size))
        elif _is_glm5_next_indexer_spec(spec) or _is_glm5_next_tail_spec(spec):
            aligned[name] = replace(lc, spec=replace(spec, page_size_padded=small_page_size))
        else:
            aligned[name] = lc
    return aligned


def _create_glm5_next_attention_groups(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Create the shared full-history group and separate tail group."""

    main_names = _sorted_layer_names([name for name, lc in layer_configs.items() if _is_glm5_next_main_spec(lc.spec)])
    indexer_names = _sorted_layer_names(
        [name for name, lc in layer_configs.items() if _is_glm5_next_indexer_spec(lc.spec)]
    )
    tail_names = _sorted_layer_names([name for name, lc in layer_configs.items() if _is_glm5_next_tail_spec(lc.spec)])

    classified_names = {*main_names, *indexer_names, *tail_names}
    draft_names = _sorted_layer_names([name for name in set(layer_configs) - classified_names])
    if not (len(main_names) == len(indexer_names) == len(tail_names) > 0):
        raise ValueError(
            "Every GLM-Next MLA layer requires one main MLA, compressed indexer, and compressor-tail cache."
        )

    main_indices = _layer_indices(main_names)
    if main_indices is not None and (
        main_indices != _layer_indices(indexer_names) or main_indices != _layer_indices(tail_names)
    ):
        raise ValueError("GLM-Next MLA, indexer, and tail cache layer indices do not match.")

    full_block_sizes = {layer_configs[name].spec.block_size for name in (*main_names, *indexer_names)}
    if len(full_block_sizes) != 1:
        raise ValueError("GLM-Next main MLA and compressed indexer caches must use one logical block size.")

    for main_name, indexer_name, tail_name in zip(main_names, indexer_names, tail_names):
        main_spec = layer_configs[main_name].spec
        indexer_spec = layer_configs[indexer_name].spec
        tail_spec = layer_configs[tail_name].spec
        assert isinstance(main_spec, MLAAttentionSpec)
        assert isinstance(indexer_spec, MLAAttentionSpec)
        assert isinstance(tail_spec, AscendIndexerKPoolTailSpec)

        compress_ratio = int(indexer_spec.tokens_per_state)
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

    # Main and indexer caches deliberately share scheduler block IDs.
    full_names = [
        name for main_name, indexer_name in zip(main_names, indexer_names) for name in (main_name, indexer_name)
    ]
    full_configs = {name: layer_configs[name] for name in full_names}
    if not can_share_block_table(full_configs):
        raise ValueError(
            "GLM-Next main MLA and compressed indexer caches must have uniform full-attention block-table semantics."
        )

    tail_configs = {name: layer_configs[name] for name in tail_names}
    if not can_share_block_table(tail_configs):
        raise ValueError("GLM-Next compressor-tail caches must have uniform fixed-block circular semantics.")

    draft_groups = [KVCacheGroup.from_layers({name: layer_configs[name]}) for name in draft_names]
    return [
        KVCacheGroup.from_layers(full_configs),
        KVCacheGroup.from_layers(tail_configs),
        *draft_groups,
    ]


def _get_glm5_next_cache_layout(
    kv_cache_groups: list[KVCacheGroup],
) -> _Glm5NextCacheLayout | None:
    """Recognize validated GLM-Next groups and derive physical slot counts."""

    if not kv_cache_groups:
        return None

    full_groups: list[KVCacheGroup] = []
    tail_groups: list[KVCacheGroup] = []
    mamba_groups: list[KVCacheGroup] = []
    draft_groups: list[KVCacheGroup] = []
    for group in kv_cache_groups:
        if issubclass(group.manager_cls, MambaManager):
            mamba_groups.append(group)
            continue
        specs = group.distinct_specs
        if (
            specs
            and all(isinstance(spec, MLAAttentionSpec) and _is_glm5_next_spec(spec) for spec in specs)
            and any(_is_glm5_next_main_spec(spec) for spec in specs)
            and any(_is_glm5_next_indexer_spec(spec) for spec in specs)
        ):
            full_groups.append(group)
        elif specs and all(_is_glm5_next_tail_spec(spec) for spec in specs):
            tail_groups.append(group)
        elif specs and all(not _is_glm5_next_spec(spec) for spec in specs):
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
    full_specs = full_group.kv_cache_specs
    mla_names = _sorted_layer_names([name for name, spec in full_specs.items() if _is_glm5_next_main_spec(spec)])
    indexer_names = _sorted_layer_names([name for name, spec in full_specs.items() if _is_glm5_next_indexer_spec(spec)])
    tail_names = _sorted_layer_names(tail_group.layer_names)
    if not (len(mla_names) == len(indexer_names) == len(tail_names)):
        raise ValueError("Every GLM-Next MLA layer must own one compressed indexer and one compressor-tail cache.")
    mla_indices = _layer_indices(mla_names)
    if mla_indices is not None and (
        mla_indices != _layer_indices(indexer_names) or mla_indices != _layer_indices(tail_names)
    ):
        raise ValueError("GLM-Next MLA, indexer, and tail cache layer indices do not match.")

    # Pipeline-parallel projection keeps empty groups with their global specs
    # in ``distinct_specs``. Derive the two canonical page classes from the
    # retained specs, while the slot counts below use only this worker's
    # projected layer names.
    main_page_sizes = {spec.page_size_bytes for spec in full_group.distinct_specs if _is_glm5_next_main_spec(spec)} | {
        spec.page_size_bytes for group in mamba_groups for spec in group.distinct_specs
    }
    small_page_sizes = {
        spec.page_size_bytes for spec in full_group.distinct_specs if _is_glm5_next_indexer_spec(spec)
    } | {spec.page_size_bytes for spec in tail_group.distinct_specs}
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
    layer_configs: dict[str, KVCacheLayerConfig],
    mamba_configs: dict[str, KVCacheLayerConfig],
) -> list[list[str]]:
    """Recover recurrent runs without depending on spec insertion order."""

    layer_is_mamba: dict[int, bool] = {}
    mamba_name_by_index: dict[int, str] = {}
    for name in layer_configs:
        try:
            layer_idx = extract_layer_index(name)
        except ValueError as exc:
            raise ValueError(
                f"GLM-Next Mamba grouping requires layer names with numeric indices, got {name!r}."
            ) from exc

        is_mamba = name in mamba_configs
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
    mamba_configs: dict[str, KVCacheLayerConfig],
    grouped_layer_names: list[list[str]],
) -> list[KVCacheGroup]:
    return [
        KVCacheGroup.from_layers({name: mamba_configs[name] for name in _sorted_layer_names(layer_names)})
        for layer_names in grouped_layer_names
    ]


def get_glm5_next_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Build GLM-Next scheduler groups and align their physical page sizes."""

    if not any(_is_glm5_next_spec(lc.spec) for lc in layer_configs.values()):
        raise ValueError("Expected GLM-Next cache specs.")

    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM-Next's paired MLA/indexer and fixed tail layout requires the hybrid KV cache manager.")

    aligned_configs = _align_glm5_next_cache_configs(layer_configs)
    mamba_configs = {name: lc for name, lc in aligned_configs.items() if isinstance(lc.spec, MambaSpec)}
    attention_configs = {name: lc for name, lc in aligned_configs.items() if not isinstance(lc.spec, MambaSpec)}
    groups = _create_glm5_next_attention_groups(attention_configs)
    if not mamba_configs:
        # The standalone MTP runner has the same attention/tail pairing but
        # no recurrent groups.
        return groups

    grouped_names = _group_glm5_next_mamba_layer_names(aligned_configs, mamba_configs)
    groups.extend(_create_mamba_groups(mamba_configs, grouped_names))
    return groups


def get_glm5_next_pool_bytes_per_block(groups: list[KVCacheGroup]) -> int:
    """Return physical bytes represented by one global block ID."""

    layout = _get_glm5_next_cache_layout(groups)
    if layout is None:
        raise ValueError("Expected GLM-Next cache groups.")
    draft_bytes = sum(spec.page_size_bytes for group in layout.draft_groups for spec in group.kv_cache_specs.values())
    return (
        layout.main_slot_count * layout.main_page_size + layout.small_slot_count * layout.small_page_size + draft_bytes
    )


def get_glm5_next_kv_cache_config(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe one standard unpacked tensor per physical cache slot."""

    layout = _get_glm5_next_cache_layout(groups)
    if layout is None:
        raise ValueError("Expected GLM-Next cache groups.")

    tensors: list[KVCacheTensor] = []

    def make_tensor(size: int, layer_names: list[str], page_size: int) -> KVCacheTensor:
        return KVCacheTensor(
            size=size,
            layers=layer_names,
            offset=0,
            layer_stride=0,
            block_stride=page_size,
        )

    # Layers in independent scheduler groups can reuse the same physical slot
    # because their block IDs are allocated independently. A standard unpacked
    # descriptor lets the existing model-runner allocator create one backing
    # tensor per slot without a model-specific allocation path.
    for slot in range(layout.main_slot_count):
        shared_by: list[str] = []
        if slot < len(layout.mla_names):
            shared_by.append(layout.mla_names[slot])
        for group in layout.mamba_groups:
            if slot < len(group.layer_names):
                shared_by.append(group.layer_names[slot])
        tensors.append(
            make_tensor(
                layout.main_page_size * num_blocks,
                shared_by,
                layout.main_page_size,
            )
        )

    for group in layout.draft_groups:
        for layer_name, spec in group.kv_cache_specs.items():
            page_size = spec.page_size_bytes
            tensors.append(
                make_tensor(
                    page_size * num_blocks,
                    [layer_name],
                    page_size,
                )
            )

    for indexer_name, tail_name in zip(layout.indexer_names, layout.tail_names):
        tensors.append(
            make_tensor(
                layout.small_page_size * num_blocks,
                [indexer_name, tail_name],
                layout.small_page_size,
            )
        )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
