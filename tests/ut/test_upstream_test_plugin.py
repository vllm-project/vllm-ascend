# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

from tests import upstream_test_plugin


def test_upstream_plugin_skips_only_append_layout_eplb_cases():
    module = "tests/model_executor/model_loader/test_ep_weight_filter.py"
    cases = [
        "TestComputeEplbLocalExpertIds::test_redundant_slots_pull_remote_logical_experts",
        "TestComputeEplbLocalExpertIds::test_matches_model_side_placement",
        "TestEpFilterOnSyntheticMoeWeights::test_eplb_redundant_slot_weights_not_skipped",
    ]
    nodeids = [f"{module}::{case}" for case in cases]
    nodeids.append(f"{module}::{cases[0]}[ep2]")
    controls = [
        f"{module}::TestComputeEplbLocalExpertIds::test_full_coverage_no_starved_experts",
        f"tests/another_module.py::{cases[0]}",
        f"{module}::{cases[0]}_extra",
    ]
    markers = {nodeid: [] for nodeid in nodeids + controls}
    items = [SimpleNamespace(nodeid=nodeid, add_marker=seen.append) for nodeid, seen in markers.items()]

    upstream_test_plugin.pytest_collection_modifyitems(None, items)

    for nodeid in nodeids:
        assert [marker.name for marker in markers[nodeid]] == ["skip"]
    for nodeid in controls:
        assert not markers[nodeid]
