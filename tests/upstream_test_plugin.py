import pytest

# Upstream tests that hardcode vLLM's append-at-end initial EPLB redundant-expert
# layout (ep_size=1). vllm-ascend intentionally spreads initial redundant experts
# across EP ranks via `_build_distributed_initial_expert_map` (see #24921).
_ASCEND_DISTRIBUTED_EPLB_UPSTREAM_SKIPS = frozenset(
    {
        "tests/model_executor/model_loader/test_ep_weight_filter.py::TestComputeEplbLocalExpertIds::test_redundant_slots_pull_remote_logical_experts",
        "tests/model_executor/model_loader/test_ep_weight_filter.py::TestComputeEplbLocalExpertIds::test_matches_model_side_placement",
        "tests/model_executor/model_loader/test_ep_weight_filter.py::TestEpFilterOnSyntheticMoeWeights::test_eplb_redundant_slot_weights_not_skipped",
    }
)


def pytest_configure(config):
    from vllm_ascend.utils import adapt_patch

    adapt_patch(is_global_patch=True)
    adapt_patch()
    _use_spawn_for_upstream_tests()


def pytest_collection_modifyitems(config, items):
    skip_marker = pytest.mark.skip(
        reason="vllm-ascend distributes initial redundant EPLB experts across EP ranks rather than appending at the end"
    )
    for item in items:
        base_nodeid = item.nodeid.split("[", 1)[0]
        if base_nodeid in _ASCEND_DISTRIBUTED_EPLB_UPSTREAM_SKIPS:
            item.add_marker(skip_marker)


def _use_spawn_for_upstream_tests():
    import tests.utils as vllm_test_utils  # type: ignore[import-untyped]

    vllm_test_utils.requires_spawn_multiprocessing = lambda: True
