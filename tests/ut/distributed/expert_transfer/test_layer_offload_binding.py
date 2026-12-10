# SPDX-License-Identifier: Apache-2.0
import pytest


def test_default_cache_tuning(expert_factory):
    layer, _ = expert_factory()
    binding = layer._expert_offload_binding
    assert binding.lrc.recent_window == 32
    assert binding.lrc.ema_beta == 0.9
    assert binding.lrc.recent_weight == 1.0
    assert binding.lrc.ema_weight == 0.5
    assert binding.lrc.router_weight == 0.3
    assert binding.lrc.age_weight == 0.01
    assert binding.cache_stats_log_interval == 0


def test_explicit_cache_tuning(expert_factory):
    layer, _ = expert_factory(
        cache_recent_window=8,
        cache_ema_beta=0.8,
        cache_recent_weight=2.0,
        cache_ema_weight=0.7,
        cache_router_weight=0.4,
        cache_age_weight=0.02,
        cache_stats_log_interval=3,
    )
    binding = layer._expert_offload_binding
    assert binding.lrc.recent_window == 8
    assert binding.lrc.ema_beta == 0.8
    assert binding.lrc.recent_weight == 2.0
    assert binding.lrc.ema_weight == 0.7
    assert binding.lrc.router_weight == 0.4
    assert binding.lrc.age_weight == 0.02
    assert binding.cache_stats_log_interval == 3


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


def test_cache_tuning_accepts_boundary_values(expert_factory):
    layer, _ = expert_factory(
        cache_recent_window=1,
        cache_ema_beta=0.0,
        cache_recent_weight=0.0,
        cache_ema_weight=0.0,
        cache_router_weight=0.0,
        cache_age_weight=0.0,
        cache_stats_log_interval=0,
    )
    binding = layer._expert_offload_binding
    assert binding.lrc.recent_window == 1
    assert binding.lrc.ema_beta == 0.0
    assert binding.lrc.router_weight == 0.0
    assert binding.cache_stats_log_interval == 0
