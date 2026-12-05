# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Assemble native and pooled layouts over the Core HiSparse planner."""

from collections import defaultdict
from collections.abc import Collection

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_cache_planning
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    KVCacheGroupRole,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse import require_hybrid_hisparse_core
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec

    _DERIVED_PAGE_SPECS: tuple[type[KVCacheSpec], ...] = (HiSparseHotSpec, HiSparseResidentSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec, KVCacheGroup

    _DERIVED_PAGE_SPECS = (HiSparsePageSpec,)


def get_hisparse_layer_specs(layer_configs) -> dict[str, KVCacheSpec]:
    if vllm_version_is("0.34.0"):
        return layer_configs
    return {name: layer_config.spec for name, layer_config in layer_configs.items()}


def _make_recurrent_groups(layer_configs, layer_names):
    if vllm_version_is("0.34.0"):
        return kv_cache_planning.create_kv_cache_group_specs(layer_configs, layer_names)
    # Native Core stores recurrent policy separately from tensor geometry.
    return [
        KVCacheGroup.from_layers(bucket)
        for names in layer_names
        for bucket in kv_cache_planning._bucket_layers({name: layer_configs[name] for name in names})
    ]


def _has_draft_cache(layer_config) -> bool:
    if vllm_version_is("0.34.0"):
        return layer_config.is_draft or (isinstance(layer_config, MambaSpec) and layer_config.num_speculative_blocks)
    return layer_config.is_draft or bool(getattr(layer_config.manager_config.params, "num_speculative_blocks", 0))


def _is_native_indexer(spec: KVCacheSpec) -> bool:
    return isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_role is SparseCacheRole.INDEXER


def _is_sparse_mla(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE


def has_hybrid_sfa_hisparse_specs(specs: Collection[KVCacheSpec]) -> bool:
    """Recognize native sparse attention combined with recurrent state specs."""
    return (
        any(_is_native_indexer(spec) for spec in specs)
        and any(isinstance(spec, MambaSpec) for spec in specs)
        and any(_is_sparse_mla(spec) for spec in specs)
    )


def has_hybrid_sfa_hisparse_groups(groups: list[KVCacheGroupSpec]) -> bool:
    """Recognize recurrent state with a native HiSparse indexer in the device pool."""
    has_recurrent = any(
        isinstance(spec, MambaSpec) for group in groups for spec in get_group_layer_layouts(group).values()
    )
    return has_recurrent and any(
        group.role is KVCacheGroupRole.HISPARSE_INDEXER
        and all(_is_native_indexer(spec) for spec in get_group_layer_layouts(group).values())
        for group in groups
    )


def get_hybrid_sfa_hisparse_groups(vllm_config: VllmConfig, layer_configs) -> list[KVCacheGroupSpec] | None:
    """Give native indexers one manager block per kernel page beside recurrent groups."""
    attention_config = getattr(vllm_config, "attention_config", None)
    if getattr(attention_config, "hisparse_config", None) is None:
        return None

    specs = get_hisparse_layer_specs(layer_configs)
    if not has_hybrid_sfa_hisparse_specs(specs.values()):
        return None

    require_hybrid_hisparse_core()
    if vllm_config.speculative_config is not None or any(_has_draft_cache(config) for config in layer_configs.values()):
        raise ValueError("Ascend hybrid SFA HiSparse does not support speculative decoding or draft caches.")

    sparse_layers = {}
    names_by_spec: dict[MambaSpec, list[str]] = defaultdict(list)
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            names_by_spec[spec].append(name)
        elif _is_native_indexer(spec) or _is_sparse_mla(spec):
            sparse_layers[name] = layer_configs[name]
        elif not isinstance(spec, _DERIVED_PAGE_SPECS):
            raise ValueError(f"Unsupported cache spec in Ascend hybrid SFA HiSparse: {name} ({type(spec).__name__}).")

    # Core uses regular groups to enlarge indexer manager blocks. Lay out
    # attention separately so the Ascend indexer keeps its native slot mapping.
    sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layers)
    assert sparse_groups is not None
    device_groups = [group for group in sparse_groups if not group.host_resident]
    logical_row_bytes = max(
        sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values()) for group in device_groups
    )

    def make_groups(row_bytes: int) -> list[KVCacheGroupSpec]:
        recurrent_layers: list[list[str]] = []
        for spec, names in names_by_spec.items():
            layers_per_group = max(1, row_bytes // spec.page_size_bytes)
            group_count = cdiv(len(names), layers_per_group)
            recurrent_layers.extend(names[index::group_count] for index in range(group_count))
        return sparse_groups + _make_recurrent_groups(layer_configs, recurrent_layers)

    # Once the backend layout is known, the aligned stride may fit more
    # state layers per block.
    if vllm_config.cache_config.kv_cache_layout is None:
        return make_groups(logical_row_bytes)

    candidates = {logical_row_bytes, kv_cache_planning._pool_bytes_per_block(vllm_config, device_groups)}
    candidates.update(
        spec.page_size_bytes * count
        for spec, names in names_by_spec.items()
        for count in range(1, len(names) + 1)
        if spec.page_size_bytes * count > logical_row_bytes
    )
    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    return min(
        (make_groups(row_bytes) for row_bytes in sorted(candidates)),
        key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups),
    )


def group_interleaved_mamba_layers(
    kv_cache_spec: dict[str, KVCacheSpec],
    mamba_specs: dict[str, MambaSpec],
) -> list[list[str]]:
    """Recover recurrent runs without depending on spec insertion order."""

    layer_is_mamba: dict[int, bool] = {}
    mamba_name_by_index: dict[int, str] = {}
    for name in kv_cache_spec:
        try:
            layer_idx = extract_layer_index(name)
        except ValueError as exc:
            raise ValueError(
                f"Interleaved Mamba grouping requires layer names with numeric indices, got {name!r}."
            ) from exc

        is_mamba = name in mamba_specs
        previous_kind = layer_is_mamba.setdefault(layer_idx, is_mamba)
        if previous_kind != is_mamba:
            raise ValueError(
                f"An interleaved layer cannot contain both Mamba and MLA cache specs: layer index {layer_idx}."
            )
        if is_mamba:
            if layer_idx in mamba_name_by_index:
                raise ValueError(
                    f"An interleaved layer must own exactly one Mamba cache spec: layer index {layer_idx}."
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
        raise ValueError("Mamba specs were provided but no Mamba layers were found.")

    sorted_mamba_names = [mamba_name_by_index[index] for index in sorted(mamba_name_by_index)]
    return [sorted_mamba_names[offset::max_run_length] for offset in range(max_run_length)]


def regroup_pooled_hisparse_kda(layer_configs, groups: list[KVCacheGroupSpec]) -> list[KVCacheGroupSpec]:
    """Split pooled HiSparse KDA groups to bound the physical cache pitch."""
    kv_cache_spec = get_hisparse_layer_specs(layer_configs)
    mamba_specs = {name: spec for name, spec in kv_cache_spec.items() if isinstance(spec, MambaSpec)}
    if not mamba_specs:
        return groups
    # Cap state layers per physical block so C8 retains enough global IDs
    # after charging for both the device slab and the compact KPool region.
    max_layers_per_group = 6
    native_groups = group_interleaved_mamba_layers(kv_cache_spec, mamba_specs)
    split_groups = [
        names[start : start + max_layers_per_group]
        for names in native_groups
        for start in range(0, len(names), max_layers_per_group)
    ]
    kda_groups = _make_recurrent_groups(layer_configs, split_groups)
    # Other groups retain their block tables and logical page sizes. Core
    # materializes the finished group list with the new aligned slab stride.
    other_groups = [group for group in groups if all(name not in mamba_specs for name in group.layer_names)]
    logger.info_once(
        "HiSparse pooled KDA groups: %d -> %d, layers per group: %s",
        len(groups) - len(other_groups),
        len(kda_groups),
        tuple(len(group.layer_names) for group in kda_groups),
    )
    return [*other_groups, *kda_groups]
