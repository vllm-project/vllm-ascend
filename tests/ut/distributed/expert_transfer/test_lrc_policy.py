# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy


def test_observe_maintains_recent_window_frequency():
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=8,
        cache_size=4,
        topk=2,
        recent_window=2,
        ema_beta=0.5,
        age_weight=0.0,
    )
    layer_idx = 0

    policy.observe(layer_idx, [[1, 2]])
    policy.observe(layer_idx, [[2, 3]])
    policy.observe(layer_idx, [[3, 4]])

    state = policy.layer_states[layer_idx]
    assert state.freq[1] == 0
    assert state.freq[2] == 1
    assert state.freq[3] == 2
    assert state.freq[4] == 1


def test_router_score_contributes_to_hotness():
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=8,
        cache_size=4,
        topk=2,
        recent_window=4,
        ema_beta=0.5,
        recent_weight=0.0,
        ema_weight=0.0,
        router_weight=1.0,
        age_weight=0.0,
    )
    layer_idx = 0

    policy.observe(layer_idx, [[1, 2]], router_scores=[[0.1, 0.9]])
    slot_owner = {0: 1, 1: 2, 2: 3, 3: 4}

    assert policy.choose_victims(layer_idx, slot_owner, protected={5, 6}, count=1) == [3]


def test_layer_steps_are_tracked_independently():
    policy = LRCExpertCachePolicy(
        num_layers=2,
        num_experts=8,
        cache_size=4,
        topk=2,
    )

    policy.observe(0, [[1, 2], [2, 3]])
    policy.observe(1, [[4, 5]])

    assert policy.layer_step(0) == 2
    assert policy.layer_step(1) == 1


def test_ema_matches_reference_formula():
    """Vectorized EMA must match the per-expert float64 reference within f32.

    Rows ``[2, 3, 5, 5]`` and ``[1, 1, 1, 1]`` carry duplicate ids, so this also
    locks in that a hit never contributes more than (1-beta) per step — numpy
    indexed ``+=`` does not accumulate duplicate indices, matching the original
    ``set()``-based hit semantics.
    """
    num_experts = 16
    beta = 0.9
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=num_experts,
        cache_size=4,
        topk=4,
        recent_window=8,
        ema_beta=beta,
    )
    rows = [[1, 2, 3, 4], [2, 3, 5, 5], [0, 1, 2, 9], [1, 1, 1, 1]]
    policy.observe(0, rows)

    ref = [0.0] * num_experts
    for row in rows:
        hit = set(row)
        for eid in range(num_experts):
            ref[eid] = beta * ref[eid] + (1.0 - beta) * (1.0 if eid in hit else 0.0)

    ema = policy.layer_states[0].ema
    for eid in range(num_experts):
        assert abs(float(ema[eid]) - ref[eid]) < 1e-6, (eid, ema[eid], ref[eid])


def test_hotness_returns_python_float():
    policy = LRCExpertCachePolicy(num_layers=1, num_experts=8, cache_size=4, topk=2)
    policy.observe(0, [[1, 2]])
    assert isinstance(policy.hotness(0, 1), float)


def test_choose_victims_ranks_residents_once_and_respects_protection():
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=8,
        cache_size=4,
        topk=2,
        recent_weight=0.0,
        ema_weight=0.0,
        router_weight=1.0,
        age_weight=0.0,
    )
    state = policy.layer_states[0]
    state.router_score[1] = 0.4
    state.router_score[2] = 0.1
    state.router_score[3] = 0.3
    state.router_score[4] = 0.2
    slot_owner = {0: 1, 1: 2, 2: 3, 3: 4}

    assert policy.choose_victims(0, slot_owner, protected={2}, count=2) == [4, 3]
    assert policy.choose_victims(0, slot_owner, protected={2}, count=8) == [4, 3, 1]
    assert policy.choose_victims(0, slot_owner, protected={2}, count=0) == []
    with pytest.raises(ValueError, match="victim count must be >= 0"):
        policy.choose_victims(0, slot_owner, protected=set(), count=-1)


@pytest.mark.parametrize("count", [1, 3, 120, 256])
def test_choose_victims_matches_scalar_ranking(count):
    rng = np.random.default_rng(586)
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=256,
        cache_size=120,
        topk=6,
        recent_weight=0.7,
        ema_weight=0.37,
        router_weight=0.29,
        age_weight=0.013,
    )
    state = policy.layer_states[0]
    for _ in range(30):
        state.step = 1000
        state.freq = rng.integers(0, 33, 256).tolist()
        state.ema = rng.random(256).astype(np.float32)
        state.router_score = rng.random(256).tolist()
        state.last_used = rng.integers(-1, 1001, 256).tolist()
        residents = rng.choice(256, 120, replace=False).tolist()
        slot_owner = dict(enumerate(residents))
        protected = set(residents[:5])
        expected = sorted(
            (eid for eid in residents if eid not in protected),
            key=lambda eid: policy._victim_key(0, eid),
        )[:count]
        assert policy.choose_victims(0, slot_owner, protected, count) == expected


@pytest.mark.parametrize("count", [1, 2, 8])
def test_choose_victims_preserves_score_age_and_id_ties(count):
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=8,
        cache_size=4,
        topk=2,
        age_weight=0.0,
    )
    state = policy.layer_states[0]
    state.last_used[6], state.last_used[7], state.last_used[3] = 11, 5, 5
    slot_owner = {0: 6, 1: 7, 2: 3, 3: 1}
    assert policy.choose_victims(0, slot_owner, {1}, count) == [3, 7, 6][:count]
    assert policy.choose_victims(0, slot_owner, {1, 3, 6, 7}, count) == []
    assert policy.choose_victims(0, {}, set(), count) == []


@pytest.mark.parametrize("ema_weight, ema_contribution", [(0.0, 0.0), (0.37, 0.185)])
def test_choose_victims_preserves_scalar_precision(ema_weight, ema_contribution):
    policy = LRCExpertCachePolicy(
        num_layers=1,
        num_experts=8,
        cache_size=2,
        topk=2,
        recent_weight=0.0,
        ema_weight=ema_weight,
        router_weight=1.0,
        age_weight=0.0,
    )
    state = policy.layer_states[0]
    state.ema[[6, 7]] = 0.5
    state.router_score[6] = 1.0 + 2.0**-29
    state.router_score[7] = 1.0 + 2.0**-30
    slot_owner = {0: 6, 1: 7}
    expected = [7, 6]
    assert policy.hotness(0, 6) == ema_contribution + state.router_score[6]
    assert policy.hotness(0, 7) == ema_contribution + state.router_score[7]
    assert sorted(slot_owner.values(), key=lambda eid: policy._victim_key(0, eid)) == expected
    assert policy.choose_victims(0, slot_owner, set(), 1) == expected[:1]
    assert policy.choose_victims(0, slot_owner, set(), 2) == expected

    state.step = 2**25 + 17
    state.last_used[6], state.last_used[7] = 2**25, 2**25 + 1
    policy.router_weight, policy.age_weight = 0.0, 1.0
    assert policy.choose_victims(0, slot_owner, set(), 2) == [6, 7]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_choose_victims_preserves_nonfinite_score_order(score):
    policy = LRCExpertCachePolicy(num_layers=1, num_experts=8, cache_size=4, topk=2)
    policy.layer_states[0].router_score[3] = score
    slot_owner = {0: 6, 1: 3, 2: 1, 3: 7}
    expected = sorted(slot_owner.values(), key=lambda eid: policy._victim_key(0, eid))
    assert policy.choose_victims(0, slot_owner, set(), 1) == expected[:1]
    assert policy.choose_victims(0, slot_owner, set(), 8) == expected


@pytest.mark.parametrize(
    "options",
    [
        {"num_layers": 0},
        {"num_experts": 0},
        {"cache_size": 0},
        {"topk": 0},
        {"recent_window": 0},
        {"ema_beta": -0.1},
        {"ema_beta": 1.0},
    ],
)
def test_invalid_dimensions_and_decay(options):
    defaults = dict(num_layers=1, num_experts=8, cache_size=4, topk=2)
    with pytest.raises(ValueError):
        LRCExpertCachePolicy(**(defaults | options))


def test_invalid_ids_preserve_original_router_score_positions():
    policy = LRCExpertCachePolicy(num_layers=1, num_experts=4, cache_size=2, topk=2)
    assert policy.observe(0, [[-1, 2, 8, 1]], [[0.9, 0.2, 0.8, 0.1]]) == {1, 2}
    assert policy.layer_states[0].router_score == [0.0, 0.1, 0.2, 0.0]


@pytest.mark.parametrize("scores", [[], [[0.1]], [[0.1, 0.2], [0.3, 0.4]]])
def test_invalid_score_shape_fails_before_mutating_history(scores):
    policy = LRCExpertCachePolicy(num_layers=1, num_experts=4, cache_size=2, topk=2)
    with pytest.raises(ValueError, match="same shape"):
        policy.observe(0, [[1, 2]], scores)
    assert policy.layer_step(0) == 0
    assert not any(policy.layer_states[0].freq)


def test_empty_observation_does_not_advance_history():
    policy = LRCExpertCachePolicy(num_layers=1, num_experts=4, cache_size=2, topk=2)
    assert policy.observe(0, [], []) == set()
    assert policy.layer_step(0) == 0
