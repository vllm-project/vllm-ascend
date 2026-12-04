# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the startup KV capacity self-check patch.

CPU only: the check is pure block arithmetic, so fake specs are enough and no
NPU or real engine is required.
"""

from types import SimpleNamespace
from typing import Any

import pytest

from vllm_ascend.patch.platform import patch_kv_cache_startup_check as kvcap

PAGE = 1 << 20


class _LogRecorder:
    """Captures the patch log lines without depending on logging propagation."""

    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    def _capture(self, level: str):
        def log(message: str, *args, **kwargs) -> None:
            self.records.append((level, message % args if args else message))

        return log

    def __getattr__(self, name: str):
        if name in {"debug", "info", "warning", "error", "exception"}:
            return self._capture(name)
        raise AttributeError(name)

    def messages(self, level: str | None = None) -> list[str]:
        return [msg for lvl, msg in self.records if level is None or lvl == level]


@pytest.fixture
def logs(monkeypatch):
    recorder = _LogRecorder()
    monkeypatch.setattr(kvcap, "logger", recorder)
    return recorder


class _FixedSpec:
    """Length-independent reservation, e.g. the capped DeepSeek-V4 groups."""

    def __init__(self, cap_pages: int) -> None:
        self.cap_pages = cap_pages

    @property
    def page_size_bytes(self) -> int:
        return PAGE

    def max_memory_usage_bytes(self, vllm_config) -> int:
        return self.cap_pages * PAGE


class _ScalingSpec:
    """Demand grows with the sequence length, e.g. the 128/4096 groups."""

    def __init__(self, tokens_per_block: int) -> None:
        self.tokens_per_block = tokens_per_block

    @property
    def page_size_bytes(self) -> int:
        return PAGE

    def max_memory_usage_bytes(self, vllm_config) -> int:
        length = vllm_config.model_config.max_model_len
        return -(-length // self.tokens_per_block) * PAGE


def _build(
    max_model_len: int,
    *,
    pool: int,
    fixed_pages: int,
    tokens_per_block: int = 100,
    additional_config: Any = None,
    host_pool: int | None = None,
    reported_tokens: int = -1,
):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384, scheduler_reserve_full_isl=True),
        cache_config=SimpleNamespace(kv_cache_size_tokens=reported_tokens),
        additional_config=additional_config if additional_config is not None else {},
    )
    groups = [
        SimpleNamespace(kv_cache_spec=_FixedSpec(fixed_pages), host_resident=False),
        SimpleNamespace(kv_cache_spec=_ScalingSpec(tokens_per_block), host_resident=False),
    ]
    kv_cache_config = SimpleNamespace(num_blocks=pool, hisparse_host_num_blocks=host_pool, kv_cache_groups=groups)
    return vllm_config, kv_cache_config


def test_longest_admissible_len_subtracts_fixed_reservation():
    # 1000 blocks, 700 of them reserved: only 300 blocks scale with the length,
    # and one block covers 100 tokens.
    vllm_config, kv_cache_config = _build(40000, pool=1000, fixed_pages=700, tokens_per_block=100)
    assert kvcap.longest_admissible_len(vllm_config, kv_cache_config) == 30000


def test_dense_only_cache_is_admissible_at_configured_length():
    # No fixed reservation: 1000 blocks x 100 tokens is plenty for 40000 tokens.
    vllm_config, kv_cache_config = _build(40000, pool=1000, fixed_pages=0, tokens_per_block=100)
    assert kvcap.longest_admissible_len(vllm_config, kv_cache_config) == 40000


def test_warn_mode_corrects_capacity_and_logs(logs):
    vllm_config, kv_cache_config = _build(
        40000,
        pool=1000,
        fixed_pages=700,
        tokens_per_block=100,
        additional_config={"kv_capacity_check": {"mode": "warn"}},
    )
    kvcap._startup_check(vllm_config, kv_cache_config)
    assert vllm_config.cache_config.kv_cache_size_tokens == 30000
    warnings = logs.messages("warning")
    assert any("[KVCAP]" in message and "30000" in message for message in warnings)


def test_missing_config_defaults_to_warn(logs):
    vllm_config, kv_cache_config = _build(40000, pool=1000, fixed_pages=700, tokens_per_block=100)
    kvcap._startup_check(vllm_config, kv_cache_config)
    assert vllm_config.cache_config.kv_cache_size_tokens == 30000
    assert any("[KVCAP]" in message for message in logs.messages("warning"))


def test_error_mode_aborts_startup():
    vllm_config, kv_cache_config = _build(
        40000,
        pool=1000,
        fixed_pages=700,
        tokens_per_block=100,
        additional_config={"kv_capacity_check": {"mode": "error"}},
    )
    with pytest.raises(ValueError, match=r"\[KVCAP\] max_model_len=40000"):
        kvcap._startup_check(vllm_config, kv_cache_config)


def test_off_mode_is_inert(logs):
    vllm_config, kv_cache_config = _build(
        40000,
        pool=1000,
        fixed_pages=700,
        tokens_per_block=100,
        additional_config={"kv_capacity_check": {"mode": "off"}},
    )
    kvcap._startup_check(vllm_config, kv_cache_config)
    assert vllm_config.cache_config.kv_cache_size_tokens == -1
    assert not any("[KVCAP]" in message for message in logs.messages())


def test_invalid_mode_falls_back_to_warn(logs):
    vllm_config, kv_cache_config = _build(
        40000,
        pool=1000,
        fixed_pages=700,
        tokens_per_block=100,
        additional_config={"kv_capacity_check": {"mode": "loud"}},
    )
    kvcap._startup_check(vllm_config, kv_cache_config)
    assert vllm_config.cache_config.kv_cache_size_tokens == 30000
    assert any("[KVCAP]" in message for message in logs.messages("warning"))


def test_admissible_configuration_does_not_warn(logs):
    vllm_config, kv_cache_config = _build(20000, pool=1000, fixed_pages=700, tokens_per_block=100)
    kvcap._startup_check(vllm_config, kv_cache_config)
    assert vllm_config.cache_config.kv_cache_size_tokens == -1
    assert not any("[KVCAP]" in message for message in logs.messages("warning"))


def test_apply_patch_is_idempotent():
    import vllm.v1.core.kv_cache_utils as kv_cache_utils

    wrapped = kv_cache_utils.update_kv_cache_capacity
    assert getattr(wrapped, "_ascend_kvcap", False) is True
    kvcap.apply_patch()
    assert kv_cache_utils.update_kv_cache_capacity is wrapped


def test_mode_reads_object_style_additional_config():
    # ``additional_config`` may be a parsed config object (AscendConfig or a
    # SupportsHash payload) instead of a plain dict.
    additional_config = SimpleNamespace(kv_capacity_check=SimpleNamespace(mode="error"))
    vllm_config, kv_cache_config = _build(
        40000, pool=1000, fixed_pages=700, tokens_per_block=100, additional_config=additional_config
    )
    assert kvcap._mode(vllm_config) == "error"
    with pytest.raises(ValueError, match=r"\[KVCAP\] max_model_len=40000"):
        kvcap._startup_check(vllm_config, kv_cache_config)


def test_raw_config_wins_over_the_initialised_ascend_config(monkeypatch):
    # AscendConfig is a process-wide singleton; when another test initialised it
    # first, its default mode must not mask what this engine configured.
    import vllm_ascend.ascend_config as ascend_config

    monkeypatch.setattr(
        ascend_config,
        "get_ascend_config",
        lambda: SimpleNamespace(kv_capacity_check=SimpleNamespace(mode="warn")),
    )
    vllm_config, kv_cache_config = _build(
        40000,
        pool=1000,
        fixed_pages=700,
        tokens_per_block=100,
        additional_config={"kv_capacity_check": {"mode": "off"}},
    )
    assert kvcap._mode(vllm_config) == "off"
    kvcap._startup_check(vllm_config, kv_cache_config)
    assert vllm_config.cache_config.kv_cache_size_tokens == -1


def test_off_mode_keeps_reported_capacity(monkeypatch, logs):
    vllm_config, kv_cache_config = _build(
        40000,
        pool=1000,
        fixed_pages=700,
        tokens_per_block=100,
        additional_config={"kv_capacity_check": {"mode": "off"}},
    )
    monkeypatch.setattr(kvcap, "_original_get_kv_cache_capacity", lambda cfg, kv: (40000, 1.0))
    assert kvcap._patched_get_kv_cache_capacity(vllm_config, kv_cache_config) == (40000, 1.0)
    assert vllm_config.cache_config.kv_cache_size_tokens == -1
    assert not any("[KVCAP]" in message for message in logs.messages())


def test_get_kv_cache_capacity_stores_corrected_value(monkeypatch, logs):
    vllm_config, kv_cache_config = _build(40000, pool=1000, fixed_pages=700, tokens_per_block=100)
    monkeypatch.setattr(kvcap, "_original_get_kv_cache_capacity", lambda cfg, kv: (40000, 1.0))
    assert kvcap._patched_get_kv_cache_capacity(vllm_config, kv_cache_config) == (30000, 1.0)
    assert vllm_config.cache_config.kv_cache_size_tokens == 30000


def test_startup_check_reuses_stored_capacity(monkeypatch, logs):
    # The capacity was already corrected by the patched getter: the check must
    # not run the binary search again.
    vllm_config, kv_cache_config = _build(
        40000, pool=1000, fixed_pages=700, tokens_per_block=100, reported_tokens=30000
    )

    def _no_search(*args, **kwargs):
        raise AssertionError("longest_admissible_len must not run twice")

    monkeypatch.setattr(kvcap, "longest_admissible_len", _no_search)
    kvcap._startup_check(vllm_config, kv_cache_config)
    warnings = logs.messages("warning")
    assert any("[KVCAP]" in message and "30000" in message for message in warnings)
