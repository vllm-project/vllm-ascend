# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Kimi K3.1 cache grouping for the vLLM 0.34 HiSparse shared device pool."""

import math
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block
from vllm.v1.hisparse.layout import _lay_out_hisparse_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

_DRAFT_SLOT_ALIGNMENT = 64


def _draft_pages_per_block(slab_bytes: int, spec: AttentionSpec) -> int:
    """Pack whole draft kernel pages into the shared device block stride."""
    alignment = math.lcm(_DRAFT_SLOT_ALIGNMENT, spec.dtype.itemsize)
    max_pages = max(slab_bytes // spec.page_size_bytes, 1)
    for pages in range(max_pages, 0, -1):
        if slab_bytes % (pages * alignment) == 0:
            return pages
    return 1


def get_kimi_k31_hisparse_kv_cache_groups(
    vllm_config: VllmConfig, specs: dict[str, KVCacheSpec]
) -> list[KVCacheGroupSpec]:
    """Offload only target sparse MLA. Keep KDA and DSpark resident."""
    targets: dict[str, KVCacheSpec] = {}
    recurrent: list[KVCacheGroupSpec] = []
    drafts: list[tuple[str, AttentionSpec]] = []
    for name in sorted(specs, key=extract_layer_index):
        spec = specs[name]
        if isinstance(spec, (HiSparseResidentSpec, HiSparseHotSpec)):
            continue
        if isinstance(spec, MambaSpec):
            # One shared pool block holds one layer's KDA checkpoint.
            recurrent.append(KVCacheGroupSpec([name], spec))
        elif isinstance(spec, AttentionSpec) and spec.is_draft:
            drafts.append((name, spec))
        elif isinstance(spec, MLAAttentionSpec):
            targets[name] = spec
        else:
            raise ValueError(f"Unsupported Kimi K3.1 HiSparse cache for {name}: {type(spec).__name__}.")

    target_spec = UniformTypeKVCacheSpecs.from_specs(targets) if targets else None
    if target_spec is None:
        raise ValueError("Kimi K3.1 HiSparse requires compatible sparse MLA and indexer caches.")
    groups = _lay_out_hisparse_groups(vllm_config, [KVCacheGroupSpec(list(targets), target_spec), *recurrent])
    if not drafts:
        return groups

    device_groups = [group for group in groups if not group.host_resident]
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    slab_bytes = _get_kv_cache_bytes_per_block(device_groups, layout)
    draft_groups = []
    for name, spec in drafts:
        pages = _draft_pages_per_block(slab_bytes, spec)
        alignment = math.lcm(_DRAFT_SLOT_ALIGNMENT, spec.dtype.itemsize)
        scaled = replace(
            spec.copy_with_new_block_size(spec.block_size * pages),
            page_size_padded=None,
            block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), pages * alignment),
        )
        draft_groups.append(
            KVCacheGroupSpec(
                [name],
                scaled,
                is_eagle_group=bool(getattr(spec, "non_causal_multi_token_decode", False)),
            )
        )
    first_recurrent = len(groups) - len(recurrent)
    return [*groups[:first_recurrent], *draft_groups, *recurrent]
