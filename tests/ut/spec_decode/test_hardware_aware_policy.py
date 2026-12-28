# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from vllm_ascend.dynamic_spec import (
    AdaptiveDraftKController,
    _create_controller,
    _update_controller,
    physical_k_runtime_enabled,
    resolve_physical_k,
)


def compact(**physical):
    return {"method": "dspark", "physical_k": physical}


def test_physical_k_is_opt_in_and_requires_a_positive_minimum():
    assert resolve_physical_k({"method": "dspark"}) is None
    assert resolve_physical_k(compact())["min_k"] == 3
    with pytest.raises(ValueError):
        resolve_physical_k(compact(min_k=0))


def test_downshift_and_batch_bucket_switch_are_debounced():
    controller = AdaptiveDraftKController(max_k=5, min_k=3)
    controller.recommend(16, 3)
    for _ in range(2):
        controller.observe([5] * 16, [[0]] * 16)
        assert controller.cap(5, 16) == 5
    controller.observe([5] * 16, [[0]] * 16)
    assert controller.cap(5, 16) == 3
    # A new bucket must persist for two steps before its independent state is
    # used; one transient batch-size change keeps the previous stable K.
    assert controller.cap(5, 32) == 3
    assert controller.cap(5, 32) == 5


@pytest.mark.parametrize("accepted_tokens,expected_k", [(0, 3), (5, 5)])
def test_cost_saving_profile_uses_tail_acceptance(accepted_tokens, expected_k):
    controller = AdaptiveDraftKController(max_k=5, min_k=3)
    controller.recommend(4, 5, cost_saving_k=3)
    for _ in range(8):
        controller.observe([5] * 4, [[0] * (1 + accepted_tokens)] * 4)
    assert controller.cap(5, 4) == expected_k


def test_missing_profile_uses_acceptance_fallback():
    controller = AdaptiveDraftKController(max_k=5, min_k=4)
    controller.cap(5, 16)
    for _ in range(3):
        controller.observe([5] * 16, [[0]] * 16)
    assert controller.cap(5, 16) == 4


def test_adaptive_verification_waits_for_cost_profile_before_downshift():
    controller = AdaptiveDraftKController(max_k=5, min_k=3, require_profile_for_downshift=True)
    controller.cap(5, 16)
    for _ in range(8):
        controller.observe([5] * 16, [[0]] * 16)
    assert controller._state(16).empirical_k == 3
    assert controller.cap(5, 16) == 5

    controller.recommend(16, 3)
    for _ in range(3):
        controller.advance_profile(16)
    assert controller.cap(5, 16) == 3


def test_new_single_request_does_not_inherit_previous_prompt_width():
    controller = AdaptiveDraftKController(max_k=5, min_k=3)
    scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens={"first": [1] * 5})
    model_output = SimpleNamespace(
        physical_k_recommendation=(1, 3),
        req_ids=["first"],
        sampled_token_ids=[[1, 2]],
    )
    for _ in range(3):
        _update_controller(controller, scheduler_output, model_output)
    assert controller.cap(5, 1) == 3

    scheduler_output.scheduled_spec_decode_tokens = {"second": [1] * 3}
    model_output.req_ids = ["second"]
    model_output.physical_k_recommendation = None
    _update_controller(controller, scheduler_output, model_output)
    assert controller.cap(5, 1) == 5
    assert controller._state(1).profile_k is None


def test_worker_recommendation_is_not_applied_to_a_different_batch_bucket():
    controller = AdaptiveDraftKController(max_k=5, min_k=3)
    scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens={str(i): [1] * 5 for i in range(8)})
    model_output = SimpleNamespace(
        physical_k_recommendation=(1, 3),
        req_ids=[str(i) for i in range(8)],
        sampled_token_ids=[[1, 2] for _ in range(8)],
    )
    _update_controller(controller, scheduler_output, model_output)
    assert controller._state(8).profile_k == 5
    assert controller._state(1).profile_k is None


@pytest.mark.parametrize("tp,min_k,auto,enabled", [(8, 3, True, True), (1, 5, True, False), (16, 3, True, False)])
def test_controller_configuration(tp, min_k, auto, enabled):
    config = SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        additional_config={"dynamic_spec_config": compact(min_k=min_k, auto_tune=auto)},
        speculative_config=SimpleNamespace(num_speculative_tokens=5, enable_adaptive_verification=True),
    )
    assert physical_k_runtime_enabled(config) == enabled
    controller = _create_controller(config)
    assert (controller is not None) == enabled
    if enabled:
        assert controller.auto_tune == auto
