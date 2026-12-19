# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real cache-builder coverage for PP boundaries inside a GDN/QSA period."""

import pytest

from tests.ut.models.test_qwen4_exp_cache_config import _groups
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.models.qwen4_exp.cache_config import build_qwen4_kv_cache_layout


@pytest.mark.parametrize(
    "parts,expected_slots",
    [((12, 12, 12, 12), (3, 3, 3, 3)), ((12, 13, 13, 10), (3, 4, 4, 3)), ((13, 13, 13, 9), (4, 4, 4, 3))],
)
def test_projected_hybrid_groups_accept_nonuniform_stage_members(parts, expected_slots):
    templates = _groups()
    sources = [f"model.layers.{i}.self_attn" for i in range(3, 48, 4)]
    groups = [
        KVCacheGroupSpec([s + ".attn" for s in sources], templates[0].kv_cache_spec),
        KVCacheGroupSpec([s + ".indexer.raw_key_cache" for s in sources], templates[1].kv_cache_spec),
        KVCacheGroupSpec([s + ".indexer.compressed_key_cache" for s in sources], templates[2].kv_cache_spec),
        *[
            KVCacheGroupSpec([f"model.layers.{i}.linear_attn" for i in range(g, 48, 4)], templates[3].kv_cache_spec)
            for g in range(3)
        ],
        KVCacheGroupSpec(["model.layers.1.ple"], templates[4].kv_cache_spec),
    ]
    start = 0
    for rank, count in enumerate(parts):
        end = start + count
        names = {
            name
            for group in groups
            for name in group.layer_names
            if start <= int(name.split("layers.")[1].split(".")[0]) < end
        }
        projected = [KVCacheGroupSpec([n for n in g.layer_names if n in names], g.kv_cache_spec) for g in groups]
        layout = build_qwen4_kv_cache_layout(projected, num_blocks=3)
        assert layout is not None
        assert {owner.layer_name for owner in layout.owners} == names
        assert layout.slot_count == expected_slots[rank]
        assert sum(owner.role == "qsa_main" for owner in layout.owners) == 3
        assert sum(owner.role == "ple" for owner in layout.owners) == int(rank == 0)
        # Projection preserves global group IDs even when PLE is absent locally.
        assert all(
            owner.group_id == group_id
            for group_id, group in enumerate(projected)
            for owner in layout.owners
            if owner.layer_name in group.layer_names
        )
        start = end
    assert start == 48
