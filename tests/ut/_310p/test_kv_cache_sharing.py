# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend._310p.kv_cache_sharing import get_310p_shared_cache_slots
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec


def _make_group(layer_names: list[str], spec: AttentionSpec | MambaSpec) -> KVCacheGroup:
    mgr = FullAttentionManager if isinstance(spec, AttentionSpec) else MambaManager
    return KVCacheGroup(dict.fromkeys(layer_names, spec), mgr.config(), spec.block_size)


def _spec(group: KVCacheGroup):
    return next(iter(group.kv_cache_specs.values()))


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
    groups[0] = _make_group([*groups[0].layer_names, "mtp.layers.0.self_attn.attn"], _spec(groups[0]))
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBNHC) == expected_slots


@pytest.mark.parametrize("layout", [KVCacheLayout.LHBNC, KVCacheLayout.BLHNC])
def test_rejects_layout_without_contiguous_per_layer_pages(layout: KVCacheLayout) -> None:
    assert get_310p_shared_cache_slots(_make_groups(), layout) == {}


def test_rejects_nonuniform_group_sizes_and_mamba_specs() -> None:
    groups = _make_groups()
    assert get_310p_shared_cache_slots(groups[:1], KVCacheLayout.LBHNC) == {}

    groups[2] = _make_group(["L1"], _spec(groups[2]))
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}

    groups = _make_groups()
    different_mamba = MambaSpec(block_size=4, shapes=((32,),), dtypes=(torch.float16,))
    assert different_mamba.page_size_bytes == _spec(groups[1]).page_size_bytes
    groups[2] = _make_group(["L1", "L5"], different_mamba)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}


def test_rejects_mismatched_page_sizes_or_multiple_attention_groups() -> None:
    groups = _make_groups()
    smaller_mamba = MambaSpec(block_size=4, shapes=((8,),), dtypes=(torch.float32,))
    for index in range(1, len(groups)):
        groups[index] = _make_group(groups[index].layer_names, smaller_mamba)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}

    groups = _make_groups()
    groups[2] = _make_group(groups[2].layer_names, _spec(groups[0]))
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBHNC) == {}


def test_rejects_mixed_or_mismatched_per_layer_specs_in_group() -> None:
    groups = _make_groups()
    groups[1] = KVCacheGroup({"L0": _spec(groups[1]), "L4": _spec(groups[0])}, MambaManager.config(), 4)
    assert get_310p_shared_cache_slots(groups, KVCacheLayout.LBNHC) == {}


def test_dflash_singleton_groups_share_only_compatible_storage():
    from dataclasses import replace
    from types import SimpleNamespace

    from vllm_ascend._310p.kv_cache_sharing import get_dflash_cache_pools

    target = FullAttentionSpec(block_size=8, num_kv_heads=1, head_size=32, dtype=torch.float16)
    draft = replace(target, block_size=4, num_kv_heads=2, is_draft=True)
    mamba = MambaSpec(block_size=4, shapes=((256,),), dtypes=(torch.float32,))
    groups = [_make_group([name], spec) for name, spec in zip("abcdef", (target, target, draft, draft, mamba, mamba))]
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="dflash"))
    pools, page, physical = get_dflash_cache_pools(groups, KVCacheLayout.LBNHC, config)
    assert pools["a"] == pools["b"]
    assert pools["c"] == pools["d"]
    assert pools["e"] == pools["f"]
    assert len(set(pools.values())) == 3
    assert page == 1024 and physical == 3072
    groups[0] = _make_group(["a", "g"], target)
    pools, page, physical = get_dflash_cache_pools(groups, KVCacheLayout.LBNHC, config)
    assert pools["a"] == pools["b"]
    assert pools["a"] != pools["g"]
    assert page == 2048 and physical == 4096


def test_dflash_multilayer_hybrid_pools_compact_state_and_share_draft_slots():
    from dataclasses import replace
    from types import SimpleNamespace

    from vllm_ascend._310p.kv_cache_sharing import get_dflash_cache_pools

    target = FullAttentionSpec(block_size=896, num_kv_heads=2, head_size=256, dtype=torch.float16)
    draft = replace(target, num_kv_heads=4, head_size=128, head_size_v=128, is_draft=True)
    state = MambaSpec(
        block_size=10240,
        shapes=((10, 5120), (24, 128, 128)),
        dtypes=(torch.float16, torch.float16),
        page_size_padded=target.page_size_bytes,
    )
    full_layers = {f"target{i}": target for i in range(16)}
    full_layers["draft4"] = draft
    groups = [
        KVCacheGroup(full_layers, FullAttentionManager.config(), 896),
        _make_group([f"draft{i}" for i in range(4)], draft),
        *[_make_group([f"state{group}_{i}" for i in range(16)], state) for group in range(3)],
    ]
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="dflash"))
    pools, planner_page, physical_page = get_dflash_cache_pools(groups, KVCacheLayout.LBNHC, config)
    assert len(pools) == 69
    assert len(set(pools.values())) == 37
    assert pools["draft4"] != pools["draft0"]
    assert pools["state0_0"] == pools["state1_0"] == pools["state2_0"]
    assert pools["state0_0"] != pools["state0_1"]
    assert planner_page == 31_195_136
    assert physical_page == 52_756_480
