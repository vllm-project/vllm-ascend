# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HiSparse shared-slab HMA grouping for Kimi K3.1 Pro + DSpark.

Maps Kimi K3.1's hybrid components cleanly onto Core HiSparse's single shared
BLHNC device slab (and LBNHC Host DRAM source pool):
  - Target DSA Main KV (24L) -> HISPARSE_SOURCE (Host DRAM) + Hot + Resident
  - Target DSA Indexer (24L) -> HISPARSE_INDEXER (multiple dense kernel pages per block)
  - Target KDA Mamba (69/72L) -> single-layer groups (1L each, avoiding 69x slab blowup)
  - DSpark Draft MLA (5L) -> single-layer groups (1L each, scaled to p*128 tokens so
    every kernel block k = b*p + j sits at uniform slot_stride = slab // p with zero
    inter-block gaps).
"""

from __future__ import annotations

import math
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv
from vllm.v1.hisparse.layout import _fill_hisparse_groups
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MambaSpec, MLAAttentionSpec, SparseCacheRole

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec, KVCacheGroupSpec

    _SYNTHETIC_SPECS = (HiSparseHotSpec, HiSparseResidentSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec, KVCacheGroup, KVCacheLayerConfig

    _SYNTHETIC_SPECS = (HiSparsePageSpec,)

KIMI_HISPARSE_BLOCK_SIZE = 128

# Minimum byte alignment for each DSpark kernel-block slot inside a shared slab.
_DRAFT_SLOT_ALIGNMENT = 64


def _choose_draft_pages_per_block(
    expected_slab: int,
    base_page_bytes: int,
    dtype_itemsize: int,
) -> int:
    """Pick the largest sub-page count `p` fitting `expected_slab` with exact uniform slot stride."""
    slot_align = math.lcm(_DRAFT_SLOT_ALIGNMENT, dtype_itemsize)
    max_p = max(expected_slab // base_page_bytes, 1)
    for p in range(max_p, 0, -1):
        if expected_slab % (p * slot_align) == 0 and expected_slab // p >= base_page_bytes:
            return p
    return 1


def get_kimi_k31_hisparse_kv_cache_groups(
    vllm_config: VllmConfig,
    layers: dict[str, KVCacheSpec] | dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroupSpec] | list[KVCacheGroup]:
    """Build HiSparse HMA groups for Kimi K3.1 Pro (+ optional DSpark draft)."""
    native = not vllm_version_is("0.34.0")
    kv_cache_spec = {name: config.spec for name, config in layers.items()} if native else layers
    target_mla_specs: dict[str, KVCacheSpec] = {}
    draft_specs: dict[str, KVCacheSpec] = {}
    mamba_specs: dict[str, MambaSpec] = {}
    other_specs: dict[str, KVCacheSpec] = {}

    for name, spec in kv_cache_spec.items():
        if isinstance(spec, _SYNTHETIC_SPECS):
            # Core's _fill_hisparse_groups derives Resident/Hot from source_specs.
            continue
        if getattr(layers[name], "is_draft", False) or getattr(spec, "is_draft", False):
            draft_specs[name] = spec
        elif isinstance(spec, MLAAttentionSpec):
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                spec = replace(
                    spec,
                    block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), spec.page_size_bytes),
                )
            target_mla_specs[name] = spec
        elif isinstance(spec, MambaSpec):
            mamba_specs[name] = replace(spec, block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), 16))
        else:
            other_specs[name] = spec

    if not target_mla_specs:
        raise ValueError("Kimi K3.1 HiSparse requires target sparse-MLA and indexer specs.")

    # Split KDA Mamba layers into single-layer groups so one global HMA block
    # holds 1 KDA layer (~6.3 MiB) instead of 69-72 layers (~440 MiB).
    ordered_mamba = sorted(mamba_specs.items(), key=lambda item: extract_layer_index(item[0]))

    def single_layer_group(name, spec):
        if native:
            return KVCacheGroup.from_layers({name: replace(layers[name], spec=spec)}, enable_kv_transfer=True)
        return KVCacheGroupSpec(
            layer_names=[name],
            kv_cache_spec=spec,
            enable_kv_transfer=True,
            is_eagle_group=bool(getattr(spec, "non_causal_multi_token_decode", False)),
        )

    kda_groups = [single_layer_group(name, spec) for name, spec in ordered_mamba]
    kda_block_bytes = max((spec.page_size_bytes for _, spec in ordered_mamba), default=0)

    # Compute the exact shared-slab alignment & size that Core will select for
    # the device pool (lcm of C8 source/hot row bytes, dense indexer page bytes,
    # and 16B KDA alignment). Include HiSparseHotSpec/HiSparseResidentSpec and
    # source row width explicitly so _choose_draft_pages_per_block never picks a
    # sub-page count whose prime factors blow up Core's final lcm alignment.
    expected_align = 16
    for spec in kv_cache_spec.values():
        if isinstance(spec, _SYNTHETIC_SPECS):
            expected_align = math.lcm(expected_align, spec.get_block_stride_alignment())
    for spec in target_mla_specs.values():
        expected_align = math.lcm(expected_align, spec.get_block_stride_alignment())
        if isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.INDEXER:
            expected_align = math.lcm(expected_align, spec.page_size_bytes)
        elif isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE:
            expected_align = math.lcm(expected_align, spec.page_size_bytes // spec.block_size)

    expected_slab = cdiv(kda_block_bytes, expected_align) * expected_align if kda_block_bytes > 0 else expected_align

    # Place each DSpark draft layer in its own single-layer group and scale its
    # manager block size to p * 128 tokens so p kernel blocks pack evenly across
    # expected_slab (slot_stride = expected_slab // p, zero inter-block gap).
    ordered_draft = sorted(draft_specs.items(), key=lambda item: extract_layer_index(item[0]))
    draft_groups = []
    for name, spec in ordered_draft:
        if isinstance(spec, AttentionSpec):
            p = _choose_draft_pages_per_block(expected_slab, spec.page_size_bytes, spec.dtype.itemsize)
            slot_align = math.lcm(_DRAFT_SLOT_ALIGNMENT, spec.dtype.itemsize)
            scaled = replace(
                spec.copy_with_new_block_size(spec.block_size * p),
                page_size_padded=None,
                block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), p * slot_align),
            )
            spec = scaled
        draft_groups.append(single_layer_group(name, spec))

    regular_groups = [*draft_groups, *kda_groups]
    if other_specs:
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        other_layers = {name: layers[name] for name in other_specs} if native else other_specs
        regular_groups.extend(get_kv_cache_groups(vllm_config, other_layers))

    # Fill the aligned slab with dense C8 indexer subpages. Its byte stride
    # must be a multiple of one physical page for attention and PD Pull.
    block_bytes = max(
        [expected_slab, *(g.page_size_bytes if native else g.kv_cache_spec.page_size_bytes for g in regular_groups)],
        default=0,
    )
    return _fill_hisparse_groups(
        vllm_config,
        {name: replace(layers[name], spec=spec) for name, spec in target_mla_specs.items()}
        if native
        else target_mla_specs,
        regular_groups,
        block_bytes,
        spread_indexer_pages=False,
    )
