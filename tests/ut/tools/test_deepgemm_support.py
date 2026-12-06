# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    ("enabled", "a5", "cores", "bundled", "expected"),
    [
        (False, True, 32, True, False),
        (True, False, 32, True, False),
        (True, True, 24, True, False),
        (True, True, 32, False, False),
        (True, True, 32, True, True),
    ],
)
def test_deepgemm_requires_enabled_runtime_and_a5_with_32_cube_cores(
    monkeypatch, enabled, a5, cores, bundled, expected
):
    props = Mock(return_value=SimpleNamespace(cube_core_num=cores))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=SimpleNamespace(VLLM_USE_DEEP_GEMM=enabled)))
    monkeypatch.setitem(sys.modules, "vllm_ascend.device.device_config", SimpleNamespace(is_950=lambda: a5))
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu=SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, get_device_properties=props)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.third_party.deepgemm",
        SimpleNamespace(has_bundled_deepgemm=lambda: bundled),
    )
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "deepgemm_support", root / "vllm_ascend/third_party/deepgemm_support.py"
    )
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    monkeypatch.setattr(support, "find_spec", lambda _: object())

    assert support.is_deepgemm_available_on_a5() == expected
    assert props.call_count == int(enabled and a5)
