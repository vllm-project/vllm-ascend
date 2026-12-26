# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from collections import Counter
from math import prod

from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
)


def get_310p_shared_cache_slots(kv_cache_groups, layout) -> dict[str, int]:
    """Map layers to slots when uniform Mamba groups can share storage."""
    if not (layout.is_layer_compact and layout.is_block_compact) or not kv_cache_groups:
        return {}

    page_sizes = set()
    attention_group_count = 0
    mamba_spec = None
    mamba_group_size = None
    shared_slots: dict[str, int] = {}
    for group in kv_cache_groups:
        if not group.kv_cache_specs:
            return {}
        has_attention = False
        has_mamba = False
        for slot, (layer_name, spec) in enumerate(group.kv_cache_specs.items()):
            page_sizes.add(spec.page_size_bytes)
            if isinstance(spec, AttentionSpec):
                has_attention = True
            elif isinstance(spec, MambaSpec):
                has_mamba = True
                if mamba_spec is not None and spec != mamba_spec:
                    return {}
                mamba_spec = spec
                shared_slots[layer_name] = slot
            else:
                return {}
        if has_attention and has_mamba:
            return {}
        attention_group_count += has_attention
        if has_mamba:
            # MTP may add attention layers, but Mamba groups still share slots.
            if mamba_group_size is not None and len(group.kv_cache_specs) != mamba_group_size:
                return {}
            mamba_group_size = len(group.kv_cache_specs)

    if len(page_sizes) != 1 or attention_group_count != 1 or mamba_spec is None:
        return {}
    return shared_slots


def get_dflash_state_page_bytes(spec: MambaSpec) -> int:
    """Bytes of the component-contiguous ND state used by the 310P allocator."""
    if len(set(spec.dtypes)) != 1:
        return spec.page_size_bytes
    return sum(prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(spec.shapes, spec.dtypes))


def get_dflash_cache_pools(groups, layout, config):
    """Share compatible slots across groups without aliasing within a group."""
    spec_config = getattr(config, "speculative_config", None)
    if getattr(spec_config, "method", None) != "dflash" or not (layout.is_layer_compact and layout.is_block_compact):
        return {}, 0, 0

    pools = {}
    pool_bytes = {}
    planner_page = 0
    for group in groups:
        specs = group.kv_cache_specs
        if not specs or getattr(group, "host_resident", False):
            return {}, 0, 0
        slots = Counter()
        group_bytes = 0
        # _adjust_kernel_block_sizes selects one kernel size for the whole
        # group. A draft layer grouped with wider target heads can therefore
        # have a different NZ view from an otherwise identical sliding layer.
        max_head_size = max((s.head_size for s in specs.values() if isinstance(s, AttentionSpec)), default=0)
        for name, spec in specs.items():
            group_bytes += round_up(spec.page_size_bytes, spec.get_block_stride_alignment())
            if isinstance(spec, MambaSpec):
                key = ("state", spec)
                physical_page = get_dflash_state_page_bytes(spec)
            elif (
                isinstance(spec, AttentionSpec)
                and spec.num_states == spec.block_size
                and spec.head_size_v == spec.head_size
            ):
                key = (
                    "attention",
                    getattr(spec, "is_draft", False),
                    max_head_size,
                    spec.block_size,
                    spec.num_kv_heads,
                    spec.head_size,
                    spec.dtype,
                    spec.page_size_bytes,
                )
                physical_page = spec.page_size_bytes
            else:
                return {}, 0, 0
            # The scheduler gives each group distinct block IDs, but all layers
            # inside a group use the same IDs. Give equal layouts separate
            # slots within a group and reuse corresponding slots across groups.
            pool_key = (*key, slots[key])
            slots[key] += 1
            pools[name] = pool_key
            pool_bytes[pool_key] = physical_page
        planner_page = max(planner_page, group_bytes)

    return pools, planner_page, sum(pool_bytes.values())
