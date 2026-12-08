# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""The platform forces vLLM's FX-based AOT cache instead of mega artifacts."""

import functools
import os

import pytest
import vllm.envs as envs_vllm

import vllm_ascend
import vllm_ascend.platform as platform
import vllm_ascend.utils as ascend_utils

MEGA_AOT_ENV = "VLLM_USE_MEGA_AOT_ARTIFACT"


@pytest.fixture(autouse=True)
def _fresh_envs(monkeypatch):
    monkeypatch.delenv(MEGA_AOT_ENV, raising=False)
    envs_vllm.disable_envs_cache()
    yield


def test_explicit_enable_is_overridden(monkeypatch):
    monkeypatch.setenv(MEGA_AOT_ENV, "1")
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is True
    platform._force_fx_aot_cache()
    assert os.environ[MEGA_AOT_ENV] == "0"
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is False


def test_cached_getter_is_invalidated(monkeypatch):
    monkeypatch.setenv(MEGA_AOT_ENV, "1")
    cached = functools.cache(envs_vllm.__getattr__)
    monkeypatch.setattr(envs_vllm, "__getattr__", cached, raising=False)
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is True
    platform._force_fx_aot_cache()
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is False


def test_other_compilation_controls_are_untouched(monkeypatch):
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")
    platform._force_fx_aot_cache()
    assert envs_vllm.VLLM_USE_AOT_COMPILE is True


def test_stale_value_surviving_the_override_warns(monkeypatch):
    monkeypatch.setitem(vars(envs_vllm), MEGA_AOT_ENV, True)
    warned: list[str] = []
    monkeypatch.setattr(platform.logger, "warning_once", warned.append)

    platform._force_fx_aot_cache()

    assert warned and MEGA_AOT_ENV in warned[0]


def test_plugin_entry_point_applies_the_guard(monkeypatch):
    monkeypatch.setenv(MEGA_AOT_ENV, "1")
    monkeypatch.setattr(ascend_utils, "adapt_patch", lambda **_: None)
    monkeypatch.setattr(vllm_ascend, "_GLOBAL_PATCH_APPLIED", False)

    vllm_ascend._ensure_global_patch()

    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is False
