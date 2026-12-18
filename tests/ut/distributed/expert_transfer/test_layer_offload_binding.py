# SPDX-License-Identifier: Apache-2.0
import pytest


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Defaults.
        (
            {},
            dict(
                recent_window=32,
                ema_beta=0.9,
                recent_weight=1.0,
                ema_weight=0.5,
                router_weight=0.3,
                age_weight=0.01,
                stats_log_interval=0,
            ),
        ),
        # Explicit tuning.
        (
            dict(
                cache_recent_window=8,
                cache_ema_beta=0.8,
                cache_recent_weight=2.0,
                cache_ema_weight=0.7,
                cache_router_weight=0.4,
                cache_age_weight=0.02,
                cache_stats_log_interval=3,
            ),
            dict(
                recent_window=8,
                ema_beta=0.8,
                recent_weight=2.0,
                ema_weight=0.7,
                router_weight=0.4,
                age_weight=0.02,
                stats_log_interval=3,
            ),
        ),
        # Boundary values are accepted.
        (
            dict(
                cache_recent_window=1,
                cache_ema_beta=0.0,
                cache_recent_weight=0.0,
                cache_ema_weight=0.0,
                cache_router_weight=0.0,
                cache_age_weight=0.0,
                cache_stats_log_interval=0,
            ),
            dict(
                recent_window=1,
                ema_beta=0.0,
                recent_weight=0.0,
                ema_weight=0.0,
                router_weight=0.0,
                age_weight=0.0,
                stats_log_interval=0,
            ),
        ),
    ],
)
def test_cache_tuning_values(expert_factory, kwargs, expected):
    layer, _ = expert_factory(**kwargs)
    binding = layer._expert_offload_binding
    assert binding.lrc.recent_window == expected["recent_window"]
    assert binding.lrc.ema_beta == expected["ema_beta"]
    assert binding.lrc.recent_weight == expected["recent_weight"]
    assert binding.lrc.ema_weight == expected["ema_weight"]
    assert binding.lrc.router_weight == expected["router_weight"]
    assert binding.lrc.age_weight == expected["age_weight"]
    assert binding.cache_stats_log_interval == expected["stats_log_interval"]


@pytest.mark.parametrize("value", [0, -1, 1.5, float("inf"), "8"])
def test_invalid_recent_window(expert_factory, value):
    with pytest.raises(ValueError, match="cache_recent_window"):
        expert_factory(cache_recent_window=value)


@pytest.mark.parametrize("value", [-0.1, 1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_ema_beta(expert_factory, value):
    with pytest.raises(ValueError, match="cache_ema_beta"):
        expert_factory(cache_ema_beta=value)


@pytest.mark.parametrize(
    "field", ["cache_recent_weight", "cache_ema_weight", "cache_router_weight", "cache_age_weight"]
)
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_cache_weights(expert_factory, field, value):
    with pytest.raises(ValueError, match=field):
        expert_factory(**{field: value})


@pytest.mark.parametrize("value", [-1, 1.5, float("nan"), float("inf"), "3"])
def test_invalid_stats_log_interval(expert_factory, value):
    with pytest.raises(ValueError, match="cache_stats_log_interval"):
        expert_factory(cache_stats_log_interval=value)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Off by default, and the band is ignored while it is off.
        ({}, None),
        (dict(substitution_band=0.5), None),
        # On, with the band the engine fixes and the widest one it accepts.
        (dict(resident_substitution=True), 0.04),
        (dict(resident_substitution=True, substitution_band=1.0), 1.0),
    ],
)
def test_substitution_band(expert_factory, kwargs, expected):
    layer, _ = expert_factory(**kwargs)
    assert layer._expert_offload_binding.substitution_threshold == expected


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5, True, float("nan"), float("inf"), -float("inf")])
def test_invalid_substitution_band(expert_factory, value):
    with pytest.raises(ValueError, match="substitution_band"):
        expert_factory(substitution_band=value)
