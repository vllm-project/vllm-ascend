# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
from __future__ import annotations

from types import SimpleNamespace

from vllm_ascend.ops.rope_cache import (
    VERIFICATION_ROPE_CACHE_VERSION,
    rope_cache_extra_rows,
    verification_rope_cache_compile_factors,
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


def test_extra_rows_ignores_mock_values():
    from unittest.mock import MagicMock

    assert rope_cache_extra_rows(SimpleNamespace(speculative_config=MagicMock())) == 0


def test_extra_rows_without_current_config(monkeypatch):
    import vllm.config

    def fail():
        raise AssertionError("no current config")

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", fail)
    assert rope_cache_extra_rows() == 0


def test_compile_factors_are_added_only_for_an_active_capacity():
    assert verification_rope_cache_compile_factors(_config()) == {
        "vllm_ascend_verification_rope_rows": 6,
        "vllm_ascend_verification_rope_cache_version": VERIFICATION_ROPE_CACHE_VERSION,
    }
    assert verification_rope_cache_compile_factors(_config(verification_capacity=None)) == {}


def test_patched_compile_factors_include_the_verification_factor():
    from unittest.mock import patch

    import vllm_ascend.patch.platform.patch_verification_compile as compile_patch
    from tests.ut.core.test_dyntra_lb_scheduler import make_dyntra_test_config

    config = make_dyntra_test_config()
    with patch.object(
        compile_patch,
        "verification_rope_cache_compile_factors",
        return_value={"vllm_ascend_verification_rope_rows": 6},
    ):
        factors = config.compile_factors()
    assert factors["vllm_ascend_verification_rope_rows"] == 6
