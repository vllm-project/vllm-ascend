# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager

from vllm_ascend.dynamic_spec import PHYSICAL_K_RECOMMEND_INTERVAL
from vllm_ascend.worker.v2.spec_decode.physical_k_profile import (
    configure_physical_k_profiling,
    physical_k_profile_scope,
    profiling_physical_k,
)


@pytest.fixture(autouse=True)
def single_rank_budget_group(monkeypatch):
    group = SimpleNamespace(broadcast_object=lambda budget, src: budget)
    monkeypatch.setattr("vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group", lambda: group)
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.av_budget.get_tp_group", lambda: group)


class FakeManager:
    num_speculative_steps = 4

    def __init__(self, max_num_reqs=8):
        self.req_states = SimpleNamespace(
            req_id_to_index={str(i): i for i in range(max_num_reqs)},
            num_computed_tokens_np=np.full(max_num_reqs, 100),
            prefill_len=SimpleNamespace(np=np.zeros(max_num_reqs)),
            max_num_reqs=max_num_reqs,
        )
        self._stale_idx = 0
        self._pending_resets = []
        self.num_bonus_tokens = 1
        self._max_total_logits = 128
        self._stale_confidences = [
            SimpleNamespace(np=np.full((max_num_reqs, 4), 0.9)),
            SimpleNamespace(np=np.full((max_num_reqs, 4), 0.9)),
        ]
        self.cost_tables = None

    def batches_to_profile(self, capture_sizes):
        del capture_sizes
        for _ in range(2):
            yield {"num_tokens": 8, "context_len": 1024}

    def set_initial_cost_curves(self, samples):
        assert all(sample.physical_k == 4 for sample in samples)
        self.cost_tables = (np.ones(self.req_states.max_num_reqs + 1), np.ones(128))

    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
        del draft_tokens
        return sum(num_tokens_per_req.values())

    def record_confidences(self, confidence_probs, input_batch):
        # These pricing tests need only the native buffer-index protocol.
        # The separate provenance tests execute the real native record method.
        ready_idx = self._stale_idx ^ 1
        if self._pending_resets:
            self._stale_confidences[ready_idx].np[self._pending_resets] = 1.0
            self._pending_resets.clear()
        self._stale_idx, write_idx = ready_idx, self._stale_idx
        self._stale_confidences[write_idx].np[input_batch.idx_mapping_np] = confidence_probs


def record_fixture_confidences(manager, physical_k):
    values = manager._stale_confidences[manager._stale_idx].np.copy()
    batch = SimpleNamespace(
        num_reqs=len(values),
        idx_mapping_np=np.arange(len(values)),
        _vllm_ascend_produced_confidence_k=physical_k,
    )
    manager.record_confidences(values, batch)


def seed_full_confidences(manager):
    # A snapshot becomes native-readable on the following record call.
    record_fixture_confidences(manager, manager.num_speculative_steps)
    record_fixture_confidences(manager, manager.num_speculative_steps)


def config():
    return SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
        additional_config={
            "dynamic_spec_config": {
                "method": "dspark",
                "physical_k": {"min_k": 3},
            }
        },
    )


def test_tp16_keeps_upstream_adaptive_manager_unmodified():
    high_tp_config = config()
    high_tp_config.parallel_config = SimpleNamespace(tensor_parallel_size=16)
    manager = FakeManager()

    assert configure_physical_k_profiling(manager, high_tp_config) is manager
    assert not hasattr(manager, "_physical_k_profile_cases")


def test_noop_minimum_keeps_upstream_adaptive_manager_unmodified():
    no_op_config = config()
    no_op_config.additional_config["dynamic_spec_config"]["physical_k"] = {"min_k": 4}
    manager = FakeManager()

    assert configure_physical_k_profiling(manager, no_op_config) is manager
    assert not hasattr(manager, "_physical_k_profile_cases")


def test_tp8_profiles_physical_k_candidates():
    tp8_config = config()
    tp8_config.parallel_config = SimpleNamespace(tensor_parallel_size=8)
    manager = configure_physical_k_profiling(FakeManager(), tp8_config)

    assert hasattr(manager, "_physical_k_profile_cases")
    assert {case["profile_physical_k"] for case in manager.batches_to_profile([8])} == {3, 4}


def profiled_manager(cost_k3: float, cost_k4: float):
    manager = configure_physical_k_profiling(FakeManager(16), config())
    cases = list(manager.batches_to_profile([8, 16]))
    costs = {3: cost_k3, 4: cost_k4}
    manager.set_initial_cost_curves(
        [
            SimpleNamespace(
                num_reqs=case["num_tokens"],
                drafter_ms=costs[case["profile_physical_k"]],
                physical_k=case["profile_physical_k"],
            )
            for case in cases
        ]
    )
    seed_full_confidences(manager)
    return manager


def test_profile_scope_is_nested_and_restored():
    assert profiling_physical_k() is None
    with physical_k_profile_scope(3):
        assert profiling_physical_k() == 3
        with physical_k_profile_scope(4):
            assert profiling_physical_k() == 4
        assert profiling_physical_k() == 3
    assert profiling_physical_k() is None


def test_small_config_profiles_all_non_empty_batch_buckets():
    manager = configure_physical_k_profiling(FakeManager(), config())
    cases = list(manager.batches_to_profile([8]))
    buckets_by_k = {
        physical_k: {case["num_tokens"] for case in cases if case["profile_physical_k"] == physical_k}
        for physical_k in (3, 4)
    }
    assert buckets_by_k == {3: {1, 2, 4, 8}, 4: {1, 2, 4, 8}}


def test_lower_k_profile_replays_are_sparse_but_max_k_is_unchanged():
    manager = FakeManager(16)

    def batches_to_profile(self, capture_sizes):
        del self, capture_sizes
        for _ in range(3):
            yield {"num_tokens": 8, "context_len": 1024}

    manager.batches_to_profile = MethodType(batches_to_profile, manager)
    manager = configure_physical_k_profiling(manager, config())
    cases = list(manager.batches_to_profile([8]))
    lower_k = [case for case in cases if case["profile_physical_k"] == 3]
    max_k = [case for case in cases if case["profile_physical_k"] == 4]
    assert len(lower_k) == 15
    assert {case["num_tokens"] for case in lower_k} == {1, 2, 4, 8, 16}
    assert len(max_k) == 15


def test_profile_finishes_native_av_sweep_before_interleaving_widths():
    manager = configure_physical_k_profiling(FakeManager(), config())
    cases = list(manager.batches_to_profile([8]))
    assert cases[:2] == [{"num_tokens": 8, "context_len": 1024, "profile_physical_k": 4}] * 2
    assert manager._physical_k_profile_is_upstream == [True, True] + [False] * (len(cases) - 2)
    assert [case["profile_physical_k"] for case in cases[2:8]] == [3, 4, 3, 4, 3, 4]


def test_lower_k_profile_median_ignores_one_cold_replay():
    manager = configure_physical_k_profiling(FakeManager(), config())
    cases = list(manager.batches_to_profile([8]))
    slow_replay_seen = False
    samples = []
    for case in cases:
        slow_replay = case["profile_physical_k"] == 3 and case["num_tokens"] == 1 and not slow_replay_seen
        if slow_replay:
            slow_replay_seen = True
        samples.append(
            SimpleNamespace(
                num_reqs=case["num_tokens"],
                drafter_ms=6000.0 if slow_replay else 10.0,
                physical_k=case["profile_physical_k"],
                full_cudagraph=True,
            )
        )
    manager.set_initial_cost_curves(samples)
    assert manager._physical_k_draft_costs[3][1] == 10.0


def test_profile_grid_extends_through_large_rl_batch_buckets():
    manager = FakeManager()
    manager.req_states.max_num_reqs = 64
    manager = configure_physical_k_profiling(manager, config())
    cases = list(manager.batches_to_profile([8]))
    by_k = {
        physical_k: {case["num_tokens"] for case in cases if case["profile_physical_k"] == physical_k}
        for physical_k in (3, 4)
    }
    expected = {1, 2, 4, 8, 16, 32, 64}
    assert by_k == {3: expected, 4: expected}


def test_worker_recommends_k_from_profile_cost_and_confidence():
    manager = profiled_manager(1.0, 10.0)
    per_req = {str(i): 5 for i in range(16)}
    drafts = {str(i): [1, 2, 3, 4] for i in range(16)}
    manager.get_num_tokens(per_req, drafts)
    batch_size, physical_k = manager._physical_k_recommendation
    assert batch_size == 16
    assert physical_k == 3
    assert manager._physical_k_cost_saving == 3


@pytest.mark.parametrize(("gain", "expected_k"), [(0.02, 4), (0.06, 3)])
def test_downshift_requires_a_material_predicted_gain(gain, expected_k):
    # With zero prefix survival, both candidate widths produce only bonus
    # tokens. The 1 ms verify cost then gives precisely the requested gain.
    manager = profiled_manager(4.0, 5.0 * (1.0 + gain) - 1.0)
    manager._stale_confidences[manager._stale_idx].np.fill(0)

    manager.get_num_tokens({"0": 5}, {"0": [1, 2, 3, 4]})

    assert manager._physical_k_recommendation == (1, expected_k)


def test_small_batch_gets_runtime_recommendation():
    manager = profiled_manager(1.0, 10.0)
    per_req = {str(i): 5 for i in range(8)}
    drafts = {str(i): [1, 2, 3, 4] for i in range(8)}
    manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation == (8, 3)


def test_runtime_scoring_is_throttled_per_batch_bucket():
    manager = profiled_manager(1.0, 10.0)
    per_req = {str(i): 5 for i in range(8)}
    drafts = {str(i): [1, 2, 3, 4] for i in range(8)}

    manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation == (8, 3)
    for _ in range(PHYSICAL_K_RECOMMEND_INTERVAL - 1):
        manager.get_num_tokens(per_req, drafts)
        assert manager._physical_k_recommendation is None
    manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation == (8, 3)


def test_new_single_request_is_scored_without_waiting_for_periodic_timer():
    manager = profiled_manager(10.0, 1.0)
    manager.req_states.req_id_to_index["new"] = 1
    manager.get_num_tokens({"0": 5}, {"0": [1, 2, 3, 4]})
    assert manager._physical_k_recommendation == (1, 4)
    manager.get_num_tokens({"0": 5}, {"0": [1, 2, 3, 4]})
    assert manager._physical_k_recommendation is None

    manager.get_num_tokens({"new": 5}, {"new": [1, 2, 3, 4]})
    assert manager._physical_k_recommendation == (1, 4)


def test_full_width_snapshot_rescores_on_the_native_readable_step():
    manager = profiled_manager(1.0, 10.0)
    per_req = {str(i): 5 for i in range(8)}
    full_drafts = {str(i): [1, 2, 3, 4] for i in range(8)}
    narrow_drafts = {str(i): [1, 2, 3] for i in range(8)}

    manager.get_num_tokens(per_req, full_drafts)
    assert manager._physical_k_recommendation == (8, 3)
    record_fixture_confidences(manager, 3)
    manager.get_num_tokens(per_req, narrow_drafts)
    assert manager._physical_k_recommendation is None
    record_fixture_confidences(manager, 4)
    manager.get_num_tokens(per_req, full_drafts)
    assert manager._physical_k_recommendation is None
    record_fixture_confidences(manager, 3)
    manager.get_num_tokens(per_req, narrow_drafts)
    assert manager._physical_k_recommendation == (8, 3)


def test_narrow_cpu_snapshot_does_not_replace_full_width_recommendation():
    manager = profiled_manager(5.0, 1.0)
    record_fixture_confidences(manager, 3)
    record_fixture_confidences(manager, 3)
    per_req = {str(i): 4 for i in range(16)}
    drafts = {str(i): [1, 2, 3] for i in range(16)}
    manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation is None


def test_cost_floor_rejects_shorter_k_dominated_by_wider_graph():
    manager = profiled_manager(10.0, 2.0)
    per_req = {str(i): 5 for i in range(16)}
    drafts = {str(i): [1, 2, 3, 4] for i in range(16)}
    manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation == (16, 4)


def test_eager_target_samples_do_not_price_draft_k():
    manager = configure_physical_k_profiling(FakeManager(16), config())
    cases = list(manager.batches_to_profile([8]))
    samples = []
    for index, case in enumerate(cases):
        physical_k = case["profile_physical_k"]
        is_eager = index == 0 or index == len(cases) - 1
        samples.append(
            SimpleNamespace(
                num_reqs=case["num_tokens"],
                drafter_ms=1.0 if physical_k == 3 else 2.0,
                physical_k=physical_k,
                full_cudagraph=not is_eager,
            )
        )
    manager.set_initial_cost_curves(samples)
    assert manager._physical_k_draft_costs == {
        3: {1: 1.0, 2: 1.0, 4: 1.0, 8: 1.0, 16: 1.0},
        4: {1: 2.0, 2: 2.0, 4: 2.0, 8: 2.0, 16: 2.0},
    }


def test_profile_cost_is_not_extrapolated_to_larger_batch():
    manager = profiled_manager(1.0, 2.0)
    manager.req_states.req_id_to_index.update({str(i): i for i in range(16, 32)})
    manager.req_states.num_computed_tokens_np = np.full(32, 100)
    manager.req_states.prefill_len.np = np.zeros(32)
    manager._stale_confidences[0].np = np.full((32, 4), 0.9)
    per_req = {str(i): 5 for i in range(32)}
    drafts = {str(i): [1, 2, 3, 4] for i in range(32)}
    manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation is None


def test_nonzero_tp_rank_skips_runtime_scoring():
    manager = profiled_manager(1.0, 2.0)
    per_req = {str(i): 5 for i in range(16)}
    drafts = {str(i): [1, 2, 3, 4] for i in range(16)}
    with patch(
        "vllm_ascend.worker.v2.spec_decode.physical_k_profile._is_tp_rank_zero",
        return_value=False,
    ):
        manager.get_num_tokens(per_req, drafts)
    assert manager._physical_k_recommendation is None


def _native_budget_manager(verify_bucket8=15.5, cost_k4=10.5):
    """Use native AV budget selection with explicit monotone graph costs."""
    manager = FakeManager(1)
    manager.num_speculative_steps = 7
    manager.get_num_tokens = MethodType(AdaptiveVerificationManager.get_num_tokens, manager)
    cfg = config()
    cfg.speculative_config.num_speculative_tokens = 7
    manager = configure_physical_k_profiling(manager, cfg)
    manager._stale_confidences = [
        SimpleNamespace(np=np.array([[0.9, 0.9, 0.9, 0.9, 0.01, 0.01, 0.01]])),
        SimpleNamespace(np=np.array([[0.9, 0.9, 0.9, 0.9, 0.01, 0.01, 0.01]])),
    ]
    manager.cost_tables = (
        np.full(2, 20.0),
        np.array([0.0, 1.0, 2.0, 12.0, 12.0] + [verify_bucket8] * 4),
    )
    manager._physical_k_draft_costs = {
        k: {1: cost} for k, cost in {3: 10.0, 4: cost_k4, 5: 15.0, 6: 18.0, 7: 20.0}.items()
    }
    seed_full_confidences(manager)
    return manager


def test_physical_recommendation_prices_the_native_verification_budget():
    manager = _native_budget_manager()
    tables = [table.copy() for table in manager.cost_tables]
    manager.get_num_tokens({"0": 8}, {"0": list(range(7))})
    # K3 realizes3.439/22; K4 realizes4.0951/26. A hypothetical K3 budget1
    # scores1.9/12, but native AV selects budget3 using its unchanged curve.
    assert manager._physical_k_recommendation == (1, 4)
    assert manager._batch_budget[2] == 7
    for actual, original in zip(manager.cost_tables, tables):
        np.testing.assert_array_equal(actual, original)


def test_equal_draft_cost_does_not_prune_better_narrow_native_budget():
    manager = _native_budget_manager(verify_bucket8=17.0, cost_k4=10.0)
    manager.get_num_tokens({"0": 8}, {"0": list(range(7))})
    # Equal draft costs do not dominate: K4's larger native budget costs
    # more to verify, so K3 realizes3.439/22 versusK4's4.0951/27.
    assert manager._physical_k_recommendation == (1, 3)


def test_full_k_native_budget_is_preserved_when_scoring_full_k():
    manager = _native_budget_manager()
    manager._physical_k_draft_costs = {k: {1: 20.0} for k in range(3, 8)}
    manager.get_num_tokens({"0": 8}, {"0": list(range(7))})
    assert manager._physical_k_recommendation == (1, 7)
    assert manager._batch_budget[2] == 7


@pytest.mark.parametrize(("tolerance", "budget", "recommended_k"), [(0, 3, 4), (0.01, 4, 3)])
def test_physical_recommendation_prices_toleranced_budget(monkeypatch, tolerance, budget, recommended_k):
    monkeypatch.setenv("VLLM_ASCEND_AV_SCORE_TOLERANCE", str(tolerance))
    manager = FakeManager(1)
    manager.get_num_tokens = MethodType(AdaptiveVerificationManager.get_num_tokens, manager)
    configure_physical_k_profiling(manager, config())
    manager._stale_confidences = [SimpleNamespace(np=np.array([[0.8, 0.5, 0.5, 0.5]])) for _ in range(2)]
    manager.cost_tables = (np.ones(2), np.array([0.0, 0.5, 0.7, 0.9, 1.0, 1.096]))
    manager._physical_k_draft_costs = {3: {1: 0.945}, 4: {1: 1.0}}
    seed_full_confidences(manager)

    assert manager.get_num_tokens({"0": 5}, {"0": list(range(4))}) == budget + 1
    assert manager._batch_budget[2] == budget
    # The larger K4 budget crosses a cost boundary while K3 still sends three,
    # taking its predicted gain just above the 3% downshift threshold.
    assert manager._physical_k_recommendation == (1, recommended_k)
