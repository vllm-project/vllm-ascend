# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the vendored flash-linear-attention registry."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY_DIR = ROOT / "vllm_ascend" / "ops" / "third_party_ops"
PACKAGE_DIR = THIRD_PARTY_DIR / "flash_linear_attention"
PARENT_NAME = "_vllm_ascend_third_party_ops_fla_under_test"
EXTERNAL_ROOT = "vllm.third_party.flash_linear_attention"
EXTERNAL_OPS = f"{EXTERNAL_ROOT}.ops"


def _load_fla_wrapper():
    parent = ModuleType(PARENT_NAME)
    parent.__path__ = [str(THIRD_PARTY_DIR)]
    sys.modules[PARENT_NAME] = parent

    base_spec = importlib.util.spec_from_file_location(f"{PARENT_NAME}._base", THIRD_PARTY_DIR / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)

    package_name = f"{PARENT_NAME}.flash_linear_attention"
    spec = importlib.util.spec_from_file_location(
        package_name,
        PACKAGE_DIR / "__init__.py",
        submodule_search_locations=[str(PACKAGE_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    spec.loader.exec_module(module)
    return module


flash_linear_attention = _load_fla_wrapper()


def _production_python_files():
    for path in (ROOT / "vllm_ascend").rglob("*.py"):
        if PACKAGE_DIR in path.parents:
            continue
        yield path


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture
def fla_modules(monkeypatch):
    modules = {
        "vllm": _module("vllm"),
        "vllm.third_party": _module("vllm.third_party"),
        EXTERNAL_ROOT: _module(EXTERNAL_ROOT),
        EXTERNAL_OPS: _module(EXTERNAL_OPS),
        f"{EXTERNAL_OPS}.fused_recurrent": _module(
            f"{EXTERNAL_OPS}.fused_recurrent",
            fused_recurrent_gated_delta_rule=MagicMock(),
        ),
        f"{EXTERNAL_OPS}.l2norm": _module(f"{EXTERNAL_OPS}.l2norm", l2norm_fwd=MagicMock()),
        f"{EXTERNAL_OPS}.kda": _module(f"{EXTERNAL_OPS}.kda", FusedRMSNormGated=MagicMock()),
        f"{EXTERNAL_OPS}.layernorm_guard": _module(
            f"{EXTERNAL_OPS}.layernorm_guard",
            layernorm_fn=MagicMock(),
        ),
        f"{EXTERNAL_OPS}.utils": _module(
            f"{EXTERNAL_OPS}.utils",
            SUPPRESS_LEVEL=16,
            tensor_cache=MagicMock(),
        ),
        f"{EXTERNAL_OPS}.index": _module(f"{EXTERNAL_OPS}.index", prepare_lens=MagicMock()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules


def test_registry_is_self_consistent():
    specs = flash_linear_attention.describe()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert flash_linear_attention.operator_names() == frozenset(names)
    assert {spec.group for spec in specs} == {"config", "gdn", "index", "normalization", "utility"}


def test_production_code_does_not_bypass_vendored_fla_wrapper():
    violations: list[str] = []

    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == EXTERNAL_ROOT or alias.name.startswith(f"{EXTERNAL_ROOT}."):
                        violations.append(f"{path}:{node.lineno}: direct import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == EXTERNAL_ROOT or module.startswith(f"{EXTERNAL_ROOT}."):
                    violations.append(f"{path}:{node.lineno}: direct import from {module}")
                if module.startswith("vllm_ascend.ops.third_party_ops.flash_linear_attention."):
                    violations.append(f"{path}:{node.lineno}: bypass import from {module}")

    assert violations == []


def test_compatibility_getters_use_registry(fla_modules):
    assert (
        flash_linear_attention.get_fused_recurrent_gated_delta_rule()
        is fla_modules[f"{EXTERNAL_OPS}.fused_recurrent"].fused_recurrent_gated_delta_rule
    )
    assert flash_linear_attention.get_l2norm_fwd() is fla_modules[f"{EXTERNAL_OPS}.l2norm"].l2norm_fwd
    assert flash_linear_attention.get_fused_rms_norm_gated() is fla_modules[f"{EXTERNAL_OPS}.kda"].FusedRMSNormGated
    assert flash_linear_attention.get_suppress_level() == 16
    assert flash_linear_attention.get_index_module() is fla_modules[f"{EXTERNAL_OPS}.index"]


def test_lazy_tensor_cache_resolves_once(fla_modules):
    tensor_cache = MagicMock()
    tensor_cache.return_value = lambda *args, **kwargs: ("cached", args, kwargs)
    fla_modules[f"{EXTERNAL_OPS}.utils"].tensor_cache = tensor_cache

    @flash_linear_attention.lazy_tensor_cache
    def compute(value):
        return value

    tensor_cache.assert_not_called()
    assert compute(1) == ("cached", (1,), {})
    assert compute(2) == ("cached", (2,), {})
    tensor_cache.assert_called_once()


def test_missing_package_and_symbol_are_classified(monkeypatch):
    for name in (EXTERNAL_ROOT, EXTERNAL_OPS, f"{EXTERNAL_OPS}.l2norm"):
        monkeypatch.setitem(sys.modules, name, None)

    assert flash_linear_attention.get("l2norm_fwd") is None
    with pytest.raises(flash_linear_attention.FlashLinearAttentionUnavailableError) as missing_package:
        flash_linear_attention.require("l2norm_fwd")
    assert missing_package.value.reason == "missing_package"

    monkeypatch.setitem(sys.modules, EXTERNAL_ROOT, _module(EXTERNAL_ROOT))
    monkeypatch.setitem(sys.modules, EXTERNAL_OPS, _module(EXTERNAL_OPS))
    monkeypatch.setitem(sys.modules, f"{EXTERNAL_OPS}.l2norm", _module(f"{EXTERNAL_OPS}.l2norm"))
    with pytest.raises(flash_linear_attention.FlashLinearAttentionUnavailableError) as missing_symbol:
        flash_linear_attention.require("l2norm_fwd")
    assert missing_symbol.value.reason == "missing_operator"
