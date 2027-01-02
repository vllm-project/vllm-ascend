# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import numpy as np
import pytest

from vllm_ascend.distributed.eplb.policy.deepinfer_planner import (
    _align_local_slots,
    _place,
    plan_deepinfer_placement,
    temporal_peak_cost,
)


def test_temporal_hotspots_with_equal_mean_load():
    # Mean load is five for every expert; summing the history loses which
    # pairs peak together. The current layout costs 20 + 20, the new one 10 + 10.
    samples = np.array([[[10, 10, 0, 0]], [[0, 0, 10, 10]]])
    current = np.array([[0, 1, 2, 3]])
    result = plan_deepinfer_placement(samples, 4, 2, current)
    assert temporal_peak_cost(samples[:, 0], current[0], 2) == 40
    assert temporal_peak_cost(samples[:, 0], result[0], 2) == 20


@pytest.mark.parametrize(
    "history,expected",
    [
        ([[0, 0, 0, 0, 0, 0]], [0, 1, 2, 3, 4, 5]),
        ([[10, 0, 0, 0, 0, 0], [0, 6, 4, 0, 0, 0]], [0, 1, 3, 2, 4, 5]),
        ([[1, 1, 1, 1, 1, 1]], [0, 2, 4, 1, 3, 5]),
        ([[10, 0, 6, 0, 4, 0], [0, 10, 0, 6, 0, 4]], [0, 1, 5, 2, 3, 4]),
    ],
)
def test_deepinfer_reference_placement_examples(history, expected):
    # Fixed expected placements from DeepInfer's policy tests exercise its
    # peak objective, stable expert ordering, capacity, and smallest-rank ties.
    load = np.array(history, dtype=np.float64)
    np.testing.assert_array_equal(_place(load, np.arange(6), np.ones(6), 3), expected)


def test_redundant_budget_targets_hot_expert():
    samples = np.array([[[100, 1, 1, 1]], [[100, 1, 1, 1]]])
    current = np.array([[0, 1, 2, 3, 0, 1, 2, 3]])
    result = plan_deepinfer_placement(samples, 8, 4, current)
    assert np.count_nonzero(result[0] == 0) > 2
    assert set(result[0]) == set(range(4))
    assert temporal_peak_cost(samples[:, 0], result[0], 4) < temporal_peak_cost(samples[:, 0], current[0], 4)


@pytest.mark.parametrize(
    "steps,layers,experts,physical,ranks",
    [(1, 1, 4, 4, 2), (5, 3, 4, 32, 8), (3, 2, 16, 24, 8), (2, 0, 4, 8, 2), (2, 1, 1, 4, 4)],
)
def test_layout_is_complete_deterministic_and_non_regressing(steps, layers, experts, physical, ranks):
    rng = np.random.default_rng(19)
    samples = rng.integers(0, 1000, (steps, layers, experts)).astype(np.float32)
    original = samples.copy()
    current = np.broadcast_to(np.arange(physical) % experts, (layers, physical)).copy()
    current_original = current.copy()
    result = plan_deepinfer_placement(samples, physical, ranks, current)
    np.testing.assert_array_equal(result, plan_deepinfer_placement(samples, physical, ranks, current))
    np.testing.assert_array_equal(samples, original)
    np.testing.assert_array_equal(current, current_original)
    assert result.shape == current.shape
    assert result.dtype == np.int64
    for layer in range(layers):
        assert np.all(np.bincount(result[layer], minlength=experts) > 0)
        assert temporal_peak_cost(samples[:, layer], result[layer], ranks) <= temporal_peak_cost(
            samples[:, layer], current[layer], ranks
        )


@pytest.mark.parametrize("value", [0, 10])
def test_no_pointless_movement_for_uniform_or_zero_load(value):
    current = np.array([[2, 0, 3, 1]])
    np.testing.assert_array_equal(plan_deepinfer_placement(np.full((3, 1, 4), value), 4, 2, current), current)


def test_keeps_already_optimal_mapping():
    current = np.array([[0, 2, 1, 3]])
    load = np.array([[[10, 10, 0, 0]], [[0, 0, 10, 10]]])
    np.testing.assert_array_equal(plan_deepinfer_placement(load, 4, 2, current), current)


def test_alignment_retains_rank_multisets_with_duplicate_replicas():
    target = np.array([2, 0, 0, 3, 1, 1])
    current = np.array([0, 2, 1, 1, 3, 0])
    actual = _align_local_slots(target, current, 2)
    np.testing.assert_array_equal(actual, [0, 2, 0, 1, 3, 1])
    np.testing.assert_array_equal(np.sort(actual.reshape(2, 3)), np.sort(target.reshape(2, 3)))
    np.testing.assert_array_equal(target, [2, 0, 0, 3, 1, 1])


def test_single_sample_and_noncontiguous_history():
    load = np.array([[[10, 10, 0, 0]], [[0, 0, 10, 10]]])
    noncontiguous = np.repeat(load, 2, axis=-1)[..., ::2]
    np.testing.assert_array_equal(plan_deepinfer_placement(noncontiguous, 4, 2), plan_deepinfer_placement(load, 4, 2))
    np.testing.assert_array_equal(plan_deepinfer_placement(load[0], 4, 2), plan_deepinfer_placement(load[:1], 4, 2))


@pytest.mark.parametrize(
    "load",
    [
        np.empty((0, 1, 4)),
        np.empty((1, 1, 0)),
        np.ones(4),
        np.full((1, 1, 4), -1),
        np.full((1, 1, 4), np.nan),
        np.full((1, 1, 4), np.inf),
    ],
)
def test_rejects_invalid_load(load):
    with pytest.raises(ValueError):
        plan_deepinfer_placement(load, 4, 2)


@pytest.mark.parametrize("physical,ranks", [(3, 1), (5, 2), (4, 0), (4, True), (4.0, 2)])
def test_rejects_invalid_capacity(physical, ranks):
    with pytest.raises(ValueError):
        plan_deepinfer_placement(np.ones((2, 1, 4)), physical, ranks)


@pytest.mark.parametrize(
    "mapping",
    [
        np.array([[0, 1, 2, -1]]),
        np.array([[0, 1, 2, 4]]),
        np.array([[0, 0, 1, 2]]),
        np.zeros((2, 4), dtype=np.int64),
        np.arange(4, dtype=float)[None],
    ],
)
def test_rejects_invalid_current_mapping(mapping):
    with pytest.raises(ValueError, match="mapping"):
        plan_deepinfer_placement(np.ones((2, 1, 4)), 4, 2, mapping)
