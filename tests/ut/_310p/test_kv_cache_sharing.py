# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend._310p.kv_cache_sharing import get_310p_shared_cache_slots


def _make_group(layer_names: list[str], spec: AttentionSpec | MambaSpec) -> KVCacheGroup:
    manager_config = FullAttentionManager.config() if isinstance(spec, AttentionSpec) else MambaManager.config()
    return KVCacheGroup(
        kv_cache_specs={name: spec for name in layer_names},
        manager_config=manager_config,
        block_size=spec.block_size,
    )


def _make_groups() -> list[KVCacheGroup]:
    attention = AttentionSpec(block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float16)
    mamba = MambaSpec(block_size=4, shapes=((16,),), dtypes=(torch.float32,))
    assert attention.page_size_bytes == mamba.page_size_bytes
    return [
        _make_group(["L3", "L7"], attention),
        _make_group(["L0", "L4"], mamba),
        _make_group(["L1", "L5"], mamba),
        _make_group(["L2", "L6"], mamba),
    ]


def test_shares_matching_mamba_slots_across_groups_only() -> None:
    assert get_310p_shared_cache_slots(_make_groups(), KVCacheLayout.LBHNC) == {
        "L0": 0,
        "L4": 1,
        "L1": 0,
        "L5": 1,
        "L2": 0,
        "L6": 1,
    }


def test_mtp_attention_layer_does_not_disable_mamba_slot_sharing() -> None:
    groups = _make_groups()
    expected_slots = get_310p_shared_cache_slots(groups, KVCacheLayout.LBNHC)
    assert expected_slots
    attn_spec = next(iter(groups[0].kv_cache_specs.values()))
    groups[0] = _make_group([*groups[0].layer_names, "mtp.layers.0.self_attn.attn"], attn_spec)

    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBNHC) == expected_slots


@pytest.mark.parametrize("layout", [KVCacheLayout.LHBNC, KVCacheLayout.BLHNC])
def test_rejects_layout_without_contiguous_per_layer_pages(layout: KVCacheLayout) -> None:
    assert get_310p_shared_cache_slots(_make_groups(), layout) == {}


def test_rejects_nonuniform_group_sizes_and_mamba_specs() -> None:
    groups = _make_groups()
    assert get_310p_shared_cache_slots(groups[:1], KVCacheLayout.LBHNC) == {}

    mamba_spec = next(iter(groups[2].kv_cache_specs.values()))
    groups[2] = _make_group(["L1"], mamba_spec)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}

    groups = _make_groups()
    different_mamba = MambaSpec(block_size=4, shapes=((32,),), dtypes=(torch.float16,))
    assert different_mamba.page_size_bytes == next(iter(groups[1].kv_cache_specs.values())).page_size_bytes
    groups[2] = _make_group(["L1", "L5"], different_mamba)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}


def test_rejects_mismatched_page_sizes_or_multiple_attention_groups() -> None:
    groups = _make_groups()
    smaller_mamba = MambaSpec(block_size=4, shapes=((8,),), dtypes=(torch.float32,))
    for index in range(1, len(groups)):
        groups[index] = _make_group(groups[index].layer_names, smaller_mamba)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}

    groups = _make_groups()
    attn_spec = next(iter(groups[0].kv_cache_specs.values()))
    groups[2] = _make_group(groups[2].layer_names, attn_spec)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}


def test_rejects_mixed_or_mismatched_per_layer_specs_in_group() -> None:
    groups = _make_groups()
    attn_spec = next(iter(groups[0].kv_cache_specs.values()))
    mamba_spec = next(iter(groups[1].kv_cache_specs.values()))
    groups[1] = KVCacheGroup(
        kv_cache_specs={"L0": mamba_spec, "L4": attn_spec},
        manager_config=MambaManager.config(),
        block_size=mamba_spec.block_size,
    )
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBNHC) == {}
