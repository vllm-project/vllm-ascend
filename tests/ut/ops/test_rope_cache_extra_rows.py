# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
from __future__ import annotations

from types import SimpleNamespace

from vllm_ascend.ops.rope_cache import (
    ROPE_CACHE_COMPILE_VERSION,
    rope_cache_compile_factors,
    rope_cache_extra_rows,
)


def _config(*, speculative_tokens=3, verification_capacity=8192):
    return SimpleNamespace(
        speculative_config=(
            None if speculative_tokens is None else SimpleNamespace(num_speculative_tokens=speculative_tokens)
        ),
        scheduler_config=SimpleNamespace(decode_verification_capacity=verification_capacity),
    )


def test_extra_rows_is_twice_the_speculative_token_count_when_capacity_is_active():
    assert rope_cache_extra_rows(_config()) == 6


def test_extra_rows_is_zero_without_active_verification_capacity():
    # Single-node speculative decoding keeps its historical RoPE cache shape.
    assert rope_cache_extra_rows(_config(verification_capacity=None)) == 0
    assert rope_cache_extra_rows(SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=3))) == 0


def test_extra_rows_is_zero_without_static_speculation():
    assert rope_cache_extra_rows(_config(speculative_tokens=None)) == 0
    assert rope_cache_extra_rows(_config(speculative_tokens=0)) == 0
    assert (
        rope_cache_extra_rows(
            SimpleNamespace(
                speculative_config=SimpleNamespace(num_speculative_tokens=None),
                scheduler_config=SimpleNamespace(decode_verification_capacity=8192),
            )
        )
        == 0
    )


def test_extra_rows_ignores_mock_values():
    from unittest.mock import MagicMock

    assert rope_cache_extra_rows(MagicMock()) == 0
    assert rope_cache_extra_rows(_config(speculative_tokens=MagicMock())) == 0


def test_extra_rows_without_current_config(monkeypatch):
    import vllm.config

    def fail():
        raise AssertionError("no current config")

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", fail)
    assert rope_cache_extra_rows() == 0


def test_compile_factors_always_version_and_only_active_rows():
    assert rope_cache_compile_factors(_config()) == {
        "vllm_ascend_rope_cache_version": ROPE_CACHE_COMPILE_VERSION,
        "vllm_ascend_verification_rope_rows": 6,
    }
    assert rope_cache_compile_factors(_config(verification_capacity=None)) == {
        "vllm_ascend_rope_cache_version": ROPE_CACHE_COMPILE_VERSION,
    }


def test_patched_compile_factors_include_cache_version_and_active_rows():
    from tests.ut.kv_offload.utils import create_vllm_config
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    config = create_vllm_config(speculative_method="ngram", num_speculative_tokens=3)
    config.scheduler_config = RecomputeSchedulerConfig.initialize_from_config(config)
    config.scheduler_config.decode_verification_capacity = 8192

    factors = config.compile_factors()
    assert factors["vllm_ascend_rope_cache_version"] == ROPE_CACHE_COMPILE_VERSION
    assert factors["vllm_ascend_verification_rope_rows"] == 6

    config.scheduler_config.decode_verification_capacity = None
    factors = config.compile_factors()
    assert factors["vllm_ascend_rope_cache_version"] == ROPE_CACHE_COMPILE_VERSION
    assert "vllm_ascend_verification_rope_rows" not in factors
