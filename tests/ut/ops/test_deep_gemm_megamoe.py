# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the DeepGEMM MegaMoE backend selection logic. CPU only: nothing here
imports deep_gemm or touches an NPU.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe import deep_gemm_megamoe as backend

HIDDEN = 5120
INTERMEDIATE = 2304
NUM_EXPERTS = 384
EP_SIZE = 8


def _linear_map(rank: int) -> torch.Tensor:
    local = NUM_EXPERTS // EP_SIZE
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32)
    expert_map[rank * local : (rank + 1) * local] = torch.arange(local, dtype=torch.int32)
    return expert_map


def _round_robin_map(rank: int) -> torch.Tensor:
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32)
    owned = torch.arange(rank, NUM_EXPERTS, EP_SIZE)
    expert_map[owned] = torch.arange(owned.numel(), dtype=torch.int32)
    return expert_map


def _layer(
    w13_shape=(NUM_EXPERTS // EP_SIZE, 2 * INTERMEDIATE, HIDDEN // 2),
    expert_map="linear",
    redundant: int = 0,
    layout=None,
):
    layer = SimpleNamespace(
        w13_weight=torch.zeros(w13_shape, dtype=torch.uint8),
        w13_weight_scale=torch.zeros((w13_shape[0],), dtype=torch.uint8),
        w2_weight=torch.zeros((NUM_EXPERTS // EP_SIZE, HIDDEN, INTERMEDIATE // 2), dtype=torch.uint8),
        w2_weight_scale=torch.zeros((NUM_EXPERTS // EP_SIZE,), dtype=torch.uint8),
        global_redundant_expert_num=redundant,
        moe_config=SimpleNamespace(hidden_dim=HIDDEN, intermediate_size=INTERMEDIATE),
    )
    if expert_map == "linear":
        layer.ascend_expert_map = _linear_map(3)
    elif expert_map == "round_robin":
        layer.ascend_expert_map = _round_robin_map(3)
    else:
        layer.ascend_expert_map = None
    if layout is not None:
        layer.mega_moe_expert_layout = layout
    return layer


@pytest.mark.parametrize(
    "layout, expected",
    [
        (backend.ExpertLayout(HIDDEN, INTERMEDIATE), True),
        # Intermediate size must be a multiple of 128 and at least 512.
        (backend.ExpertLayout(HIDDEN, 2000), False),
        (backend.ExpertLayout(HIDDEN, 384), False),
        # The scale uses one exponent per 64 elements, so hidden size must be divisible by 64.
        (backend.ExpertLayout(5000, INTERMEDIATE), False),
        (backend.ExpertLayout(0, INTERMEDIATE), False),
    ],
)
def test_validate_layout(layout, expected):
    assert backend._validate_layout(layout) is expected


@pytest.mark.parametrize(
    "gate_up, packed_n, packed_k",
    [
        (True, 2 * INTERMEDIATE, HIDDEN // 2),
        (False, HIDDEN, INTERMEDIATE // 2),
    ],
)
def test_packed_geometry(gate_up, packed_n, packed_k):
    layout = backend.ExpertLayout(HIDDEN, INTERMEDIATE)
    assert layout.packed_n(gate_up) == packed_n
    assert layout.packed_k(gate_up) == packed_k


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, True),
        ({"expert_map": None}, True),
        ({"expert_map": "round_robin"}, False),
        ({"redundant": 8}, False),
        # An explicit kn_major layout allows [E, K/2, N].
        (
            {
                "w13_shape": (NUM_EXPERTS // EP_SIZE, HIDDEN // 2, 2 * INTERMEDIATE),
                "layout": backend.ExpertLayout(HIDDEN, INTERMEDIATE, kn_major=True),
            },
            True,
        ),
        # Reject N or K that disagrees with the declared layout.
        ({"w13_shape": (NUM_EXPERTS // EP_SIZE, 4096, HIDDEN // 2)}, False),
        ({"w13_shape": (2 * INTERMEDIATE, HIDDEN // 2)}, False),
        # An explicit layout can override the geometry from moe_config.
        ({"w13_shape": (16, 2 * 2048, 3584 // 2), "layout": backend.ExpertLayout(3584, 2048)}, True),
    ],
)
def test_is_supported_layer(kwargs, expected):
    assert backend.is_supported_layer(_layer(**kwargs)) is expected


def test_support_decision_is_cached(monkeypatch):
    """The hot path asks every step; the expert-map probe must run only once."""
    calls = []
    original = backend._linear_placement

    def counting_placement(layer):
        calls.append(1)
        return original(layer)

    monkeypatch.setattr(backend, "_linear_placement", counting_placement)
    layer = _layer()
    for _ in range(3):
        assert backend.is_supported_layer(layer) is True
    assert len(calls) == 1


def test_missing_weights_are_not_cached():
    """Not cached while weights are missing."""
    layer = _layer()
    del layer.w13_weight
    assert backend.is_supported_layer(layer) is False
    assert not hasattr(layer, backend._SUPPORTED_ATTR)


def test_placement_change_invalidates_the_cached_decision():
    """A dynamic-EPLB rewrite after the decision must invalidate the cache: the kernel maps
    ids linearly, so serving a re-placed layer would read the wrong experts.
    """
    layer = _layer()
    assert backend.is_supported_layer(layer) is True
    assert getattr(layer, backend._SUPPORTED_ATTR) is True

    # Swap in a non-linear map at runtime.
    layer.ascend_expert_map = _round_robin_map(3)

    assert backend.is_supported_layer(layer) is False
    assert layer._deep_gemm_supported is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda layer: setattr(layer, "ascend_expert_map", _round_robin_map(3)),
        lambda layer: setattr(layer, "n_physical_experts", 384),
        lambda layer: setattr(layer, "n_redundant_experts", 8),
        lambda layer: setattr(layer, "num_local_physical_experts", 48),
        lambda layer: setattr(layer, "global_redundant_expert_num", 8),
    ],
)
def test_placement_fingerprint_tracks_placement(mutate):
    """The fingerprint tracks the map identity and the physical-expert counters, without
    touching the device.
    """
    layer = _layer()
    before = backend._placement_fingerprint(layer)
    mutate(layer)
    assert backend._placement_fingerprint(layer) != before


_OK = dict(
    enabled=True,
    fused_mc2=1,
    enable_expert_parallel=True,
    enable_eplb=False,
    has_lora=False,
    fused_or_capacity_policy=True,
    ep_world_size=8,
)


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, True),
        ({"enabled": False}, False),
        # Fused MC2 was not requested.
        ({"fused_mc2": 0}, False),
        # Disabled EP or an EP size of 1 selects ALLGATHER.
        ({"enable_expert_parallel": False}, False),
        ({"ep_world_size": 1}, False),
        # LoRA selects ALLTOALL.
        ({"has_lora": True}, False),
        # Only the FUSED_OR_CAPACITY policy can select FUSED_MC2.
        ({"fused_or_capacity_policy": False}, False),
        # The selector requires an EP group of at most 32 ranks.
        ({"ep_world_size": 32}, True),
        ({"ep_world_size": 33}, False),
        # EPLB can rearrange experts and use a list of weights.
        ({"enable_eplb": True}, False),
    ],
)
def test_serving_preconditions(overrides, expected):
    """The weights are only released when all hold."""
    kwargs = {**_OK, **overrides}
    assert backend._serving_preconditions_ok(**kwargs) is expected
