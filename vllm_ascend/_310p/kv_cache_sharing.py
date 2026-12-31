# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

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


def get_310p_private_pool_bytes_per_block(vllm_config, groups) -> int | None:
    """Only private 310P buffers need a capacity override."""
    device_groups = [group for group in groups if not group.host_resident]
    if len(device_groups) <= 1:
        return None
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if get_310p_shared_cache_slots(device_groups, layout):
        return None
    return sum(spec.page_size_bytes for group in device_groups for spec in group.kv_cache_specs.values())
