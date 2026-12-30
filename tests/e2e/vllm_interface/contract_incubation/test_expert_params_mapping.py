# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the expert params mapping used by MoE weight loading.

Targets ``RoutedExperts.make_expert_params_mapping`` and its public wrapper
``fused_moe_make_expert_params_mapping``. Pure CPU and vendor-neutral: no
platform kernels, no distributed initialization, no real model instantiation.

Complements tests/models/test_deepseek_v4_aiter_mega_moe.py, which exercises
the AMD mega-MoE EP local-slot load path; here we pin the mapping contract
itself (structure, naming, redundant-expert placement, FSE staging redirect)
that every hand-rolled ``load_weights`` consumer relies on.
"""

import pytest
import torch
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.online.shared_expert import (
    OnlineSharedExpertLoader,
)

GATE, DOWN, UP = "gate_proj", "down_proj", "up_proj"


def _make_mapping(
    model=None,
    *,
    num_experts=4,
    num_redundant_experts=0,
    prefix="routed_experts",
    up=UP,
):
    return fused_moe_make_expert_params_mapping(
        model if model is not None else torch.nn.Module(),
        ckpt_gate_proj_name=GATE,
        ckpt_down_proj_name=DOWN,
        ckpt_up_proj_name=up,
        num_experts=num_experts,
        num_redundant_experts=num_redundant_experts,
        routed_experts_prefix=prefix,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_experts", [1, 4])
@pytest.mark.parametrize("num_redundant_experts", [0, 3])
@pytest.mark.parametrize("up", [UP, None])
def test_mapping_covers_every_physical_expert_and_shard(num_experts, num_redundant_experts, up):
    mapping = _make_mapping(num_experts=num_experts, num_redundant_experts=num_redundant_experts, up=up)
    shards = {"w1", "w2"} if up is None else {"w1", "w2", "w3"}
    num_physical = num_experts + num_redundant_experts
    assert len(mapping) == num_physical * len(shards)
    by_expert: dict[int, set[str]] = {}
    for _, _, expert_id, shard_id in mapping:
        by_expert.setdefault(expert_id, set()).add(shard_id)
    assert set(by_expert) == set(range(num_physical))
    assert all(s == shards for s in by_expert.values())


@pytest.mark.cpu_test
@pytest.mark.parametrize("prefix", ["", "routed_experts", "mlp"])
def test_param_names_route_gate_up_to_w13_and_down_to_w2(prefix):
    mapping = _make_mapping(prefix=prefix)
    stem = f"experts.{prefix}." if prefix else "experts."
    for param_name, _, _, shard_id in mapping:
        assert param_name == stem + ("w2_" if shard_id == "w2" else "w13_")


@pytest.mark.cpu_test
def test_redundant_experts_map_to_logical_checkpoint_names():
    mapping = _make_mapping(num_experts=4, num_redundant_experts=3, prefix="")
    # Documented initial EPLB placement: [logical experts, round-robin
    # replicas]. Check every shard entry so a physical expert cannot mix
    # shards from different logical experts.
    expected = [0, 1, 2, 3, 0, 1, 2]
    assert {expert_id for _, _, expert_id, _ in mapping} == set(range(len(expected)))
    for _, weight_name, expert_id, shard_id in mapping:
        assert int(weight_name.split(".")[1]) == expected[expert_id], (
            f"physical expert {expert_id} shard {shard_id} mapped to {weight_name}"
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("suffix", ["weight", "weight_scale"])
def test_checkpoint_names_replace_into_param_names(suffix):
    # Consumers load via ``name.replace(weight_name, param_name)``; the
    # trailing dot must keep expert 1 from matching expert 11's tensors.
    num_experts, num_redundant = 12, 4
    mapping = _make_mapping(num_experts=num_experts, num_redundant_experts=num_redundant, prefix="")
    total_matches = 0
    for logical in range(num_experts):
        for shard, proj in (("w1", GATE), ("w2", DOWN), ("w3", UP)):
            ckpt_name = f"experts.{logical}.{proj}.{suffix}"
            matches = [(p, w, s) for p, w, _, s in mapping if ckpt_name.startswith(w)]
            assert matches, f"no mapping entry loads {ckpt_name}"
            for param_name, weight_name, shard_id in matches:
                assert int(weight_name.split(".")[1]) == logical
                assert shard_id == shard
                expected_stem = "w2_" if shard == "w2" else "w13_"
                assert ckpt_name.replace(weight_name, param_name) == (f"experts.{expected_stem}{suffix}")
            total_matches += len(matches)
    # Every mapping entry serves some checkpoint tensor: no dead entries.
    assert total_matches == len(mapping)


@pytest.mark.cpu_test
def test_model_without_routed_experts_returns_base_mapping():
    model = torch.nn.Module()
    model.ffn = torch.nn.Module()
    assert _make_mapping(model, num_redundant_experts=2) == (
        RoutedExperts.build_expert_params_mapping(GATE, DOWN, UP, 4, 2, "routed_experts")
    )


@pytest.mark.cpu_test
def test_public_wrapper_delegates_to_static_method():
    model = torch.nn.Module()
    kwargs = dict(
        ckpt_gate_proj_name=GATE,
        ckpt_down_proj_name=DOWN,
        ckpt_up_proj_name=UP,
        num_experts=4,
        num_redundant_experts=2,
        routed_experts_prefix="",
    )
    assert fused_moe_make_expert_params_mapping(model, **kwargs) == (
        RoutedExperts.make_expert_params_mapping(model, **kwargs)
    )


def _bare_routed_experts(loader):
    # Bypass the kernel/config-heavy constructor: the mapping path only reads
    # ``shared_expert_online_loader`` from the first RoutedExperts module.
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.shared_expert_online_loader = loader
    return layer


def _staging_loader(num_logical, num_fused, staged):
    loader = OnlineSharedExpertLoader.__new__(OnlineSharedExpertLoader)
    loader.num_logical_experts = num_logical
    loader.num_fused_shared_experts = num_fused
    loader.staging_parameters = {"online_w13_weight": torch.nn.Parameter(torch.empty(1))} if staged else {}
    return loader


@pytest.mark.cpu_test
@pytest.mark.parametrize("staged", [False, True])
def test_fused_shared_experts_redirect_to_staging_params(staged):
    model = torch.nn.Module()
    model.experts = _bare_routed_experts(_staging_loader(4, 1, staged))
    # num_experts includes the fused shared expert (id 4), as callers pass it.
    mapping = _make_mapping(model, num_experts=5, prefix="")
    for param_name, _, expert_id, shard_id in mapping:
        stem = "w2_" if shard_id == "w2" else "w13_"
        if staged and expert_id == 4:
            assert param_name == f"experts.online_{stem}"
        else:
            assert param_name == f"experts.{stem}"
