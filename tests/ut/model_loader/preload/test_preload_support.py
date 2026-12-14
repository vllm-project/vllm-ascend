# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace

import pytest

from vllm_ascend import platform
from vllm_ascend.model_loader import preload


def _find_spec(available):
    real = preload.importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == preload.PRELOAD_MODULE:
            return object() if available else None
        return real(name, *args, **kwargs)

    return find_spec


@pytest.fixture
def old_vllm(monkeypatch):
    monkeypatch.setattr(preload.importlib.util, "find_spec", _find_spec(False))


def _config(load_format):
    return SimpleNamespace(load_config=SimpleNamespace(load_format=load_format))


def test_preload_requires_vllm_preload_module(old_vllm):
    assert not preload.preload_supported()
    with pytest.raises(ValueError, match=r"requires a vLLM build that provides vllm\.preload"):
        platform._validate_preload_config(_config("ipc_cache"))


@pytest.mark.parametrize("load_format", ["auto", "safetensors", "dummy"])
def test_other_load_formats_start_on_older_vllm(old_vllm, load_format):
    platform._validate_preload_config(_config(load_format))


def test_older_vllm_registers_no_loader_or_patch(old_vllm, monkeypatch):
    from vllm.model_executor import model_loader

    from vllm_ascend.patch.platform import patch_preload

    registry = dict(model_loader._LOAD_FORMAT_TO_MODEL_LOADER)
    monkeypatch.setattr(model_loader, "register_model_loader", lambda *_: pytest.fail("registered a loader"))
    preload.register_preload_loader()
    patch_preload.apply_preload_patch()
    assert registry == model_loader._LOAD_FORMAT_TO_MODEL_LOADER


def test_vllm_with_preload_module_accepts_ipc_cache(monkeypatch):
    monkeypatch.setattr(preload.importlib.util, "find_spec", _find_spec(True))
    assert preload.preload_supported()
    platform._validate_preload_config(_config("ipc_cache"))


def test_detection_matches_installed_vllm():
    import importlib.util

    assert preload.preload_supported() == (importlib.util.find_spec("vllm.preload") is not None)
