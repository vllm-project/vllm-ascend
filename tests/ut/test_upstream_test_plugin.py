# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

from tests import upstream_test_plugin


def _build_distributed_map(num_routed_experts: int, num_redundant_experts: int, ep_size: int) -> list[int]:
    if num_redundant_experts == 0:
        return list(range(num_routed_experts))
    num_physical_experts = num_routed_experts + num_redundant_experts
    slots_per_rank = num_physical_experts // ep_size
    result: list[int] = []
    primary_begin = 0
    for rank in range(ep_size):
        redundant_count = num_redundant_experts // ep_size + (rank < num_redundant_experts % ep_size)
        primary_end = primary_begin + slots_per_rank - redundant_count
        result.extend(range(primary_begin, primary_end))
        result.extend((primary_end + index) % num_routed_experts for index in range(redundant_count))
        primary_begin = primary_end
    return result


def test_upstream_plugin_skips_only_append_layout_eplb_cases():
    items = [
        SimpleNamespace(
            nodeid="tests/model_executor/model_loader/test_ep_weight_filter.py::TestComputeEplbLocalExpertIds::test_redundant_slots_pull_remote_logical_experts",
            markers=[],
            add_marker=None,
        ),
        SimpleNamespace(
            nodeid="tests/model_executor/model_loader/test_ep_weight_filter.py::TestComputeEplbLocalExpertIds::test_matches_model_side_placement",
            markers=[],
            add_marker=None,
        ),
        SimpleNamespace(
            nodeid="tests/model_executor/model_loader/test_ep_weight_filter.py::TestEpFilterOnSyntheticMoeWeights::test_eplb_redundant_slot_weights_not_skipped",
            markers=[],
            add_marker=None,
        ),
        SimpleNamespace(
            nodeid="tests/model_executor/model_loader/test_ep_weight_filter.py::TestComputeEplbLocalExpertIds::test_full_coverage_no_starved_experts",
            markers=[],
            add_marker=None,
        ),
    ]
    for item in items:
        item.add_marker = item.markers.append

    upstream_test_plugin.pytest_collection_modifyitems(None, items)

    assert [len(item.markers) for item in items] == [1, 1, 1, 0]
    assert all(item.markers[0].name == "skip" for item in items[:3])


def test_distributed_eplb_layout_covers_all_experts_and_matches_rank_slices():
    for num_experts, num_redundant, ep_size in [(8, 2, 2), (256, 32, 16), (384, 16, 8)]:
        initial_map = _build_distributed_map(num_experts, num_redundant, ep_size)
        slots_per_rank = (num_experts + num_redundant) // ep_size
        union_ids: set[int] = set()
        for ep_rank in range(ep_size):
            rank_slice = initial_map[ep_rank * slots_per_rank : (ep_rank + 1) * slots_per_rank]
            local_ids = set(rank_slice)
            assert len(local_ids) <= slots_per_rank
            union_ids |= local_ids
        assert union_ids == set(range(num_experts))
