# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
from __future__ import annotations

from types import SimpleNamespace

from vllm_ascend.ops.rope_cache import rope_cache_extra_rows


def test_extra_rows_is_twice_the_speculative_token_count():
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    assert rope_cache_extra_rows(config) == 6


def test_extra_rows_is_zero_without_static_speculation():
    assert rope_cache_extra_rows(SimpleNamespace(speculative_config=None)) == 0
    assert rope_cache_extra_rows(SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=0))) == 0
    assert rope_cache_extra_rows(SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=None))) == 0


def test_extra_rows_ignores_mock_values():
    from unittest.mock import MagicMock

    assert rope_cache_extra_rows(SimpleNamespace(speculative_config=MagicMock())) == 0


def test_extra_rows_without_current_config(monkeypatch):
    import vllm.config

    def fail():
        raise AssertionError("no current config")

    monkeypatch.setattr(vllm.config, "get_current_vllm_config", fail)
    assert rope_cache_extra_rows() == 0
