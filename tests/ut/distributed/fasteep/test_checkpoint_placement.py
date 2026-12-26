# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise checkpoint expert IDs against non-contiguous serving layouts."""

import json
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

from vllm_ascend.distributed.fasteep.placement import generate_log2phy_map, load_layer_placement
from vllm_ascend.distributed.fasteep.policy import local_physical_mask
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.patch.platform import patch_eplb


def test_checkpoint_load_and_gathered_routing_match_logical_experts(tmp_path):
    path = tmp_path / "placement.json"
    devices = [{"device_expert": ids} for ids in [[0, 1], [1, 2], [2, 3], [0, 3]]]
    path.write_text(json.dumps({"moe_layer_count": 1, "layer_list": [{"device_list": devices}]}))
    placements = load_layer_placement(str(path), 0, logical=4, ranks=4, capacity=2)
    checkpoint = torch.tensor([2.0, 3.0, 5.0, 7.0])
    weights = []
    for row in placements:
        layer = SimpleNamespace(
            _static_logical_to_local_slot={eid: slot for eid, slot in enumerate(row) if slot >= 0},
            moe_config=SimpleNamespace(num_logical_experts=4),
        )
        local = torch.full((2,), float("nan"))
        for logical in range(4):
            slot = AscendRoutedExperts._map_global_expert_id_to_local_expert_id(layer, logical)
            if slot >= 0:
                local[slot] = checkpoint[logical]
        weights.append(local)
    for active in (4, 3):
        ids = generate_log2phy_map(placements[:active], 0).long()
        contributions = []
        for rank in range(active):
            mask = local_physical_mask(ids, rank, 2)
            contributions.append(weights[rank][ids % 2] * mask)
        torch.testing.assert_close(torch.stack(contributions).sum(0), checkpoint)


def test_checkpoint_mapping_emits_logical_entries_only():
    patch_eplb._patch_initial_expert_layout()
    layer = SimpleNamespace(
        _static_logical_to_local_slot={1: 0, 2: 1},
        moe_config=SimpleNamespace(num_experts=8, num_logical_experts=4, ep_size=4, is_act_and_mul=True),
        expert_map_manager=SimpleNamespace(num_fused_shared_experts=0),
        build_expert_params_mapping=RoutedExperts.build_expert_params_mapping,
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        lora_base_layer_prefix="",
    )
    mappings = RoutedExperts.get_expert_mapping(layer)
    assert {logical for _, _, logical, _ in mappings} == set(range(4))
    for _, checkpoint_name, logical, _ in mappings:
        assert checkpoint_name.startswith(f"experts.{logical}.")


def test_placement_rejects_duplicate_experts_on_one_rank(tmp_path):
    path = tmp_path / "placement.json"
    devices = [{"device_expert": [0, 0]}, {"device_expert": [0, 1]}]
    path.write_text(json.dumps({"moe_layer_count": 1, "layer_list": [{"device_list": devices}]}))
    with pytest.raises(ValueError, match="distinct valid experts"):
        load_layer_placement(str(path), 0, logical=2, ranks=2, capacity=2)
