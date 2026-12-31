# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the CATLASS dependency registry."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY_DIR = ROOT / "vllm_ascend" / "ops" / "third_party_ops"
PACKAGE_DIR = THIRD_PARTY_DIR / "catlass"
PARENT_NAME = "_vllm_ascend_third_party_ops_catlass_under_test"


def _load_catlass():
    parent = ModuleType(PARENT_NAME)
    parent.__path__ = [str(THIRD_PARTY_DIR)]
    sys.modules[PARENT_NAME] = parent

    base_spec = importlib.util.spec_from_file_location(f"{PARENT_NAME}._base", THIRD_PARTY_DIR / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)

    package_name = f"{PARENT_NAME}.catlass"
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


catlass = _load_catlass()


def _production_python_files():
    for path in (ROOT / "vllm_ascend").rglob("*.py"):
        if PACKAGE_DIR in path.parents:
            continue
        yield path


def test_registry_is_self_consistent():
    specs = catlass.describe()
    assert [spec.name for spec in specs] == ["tla"]
    assert catlass.operator_names() == {"tla"}
    assert catlass.TLA_MODULE == "catlass.tla"


def test_production_code_does_not_import_catlass_directly():
    violations: list[str] = []

    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "catlass" or alias.name.startswith("catlass."):
                        violations.append(f"{path}:{node.lineno}: direct import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level == 0 and (module == "catlass" or module.startswith("catlass.")):
                    violations.append(f"{path}:{node.lineno}: direct import from {module}")
                if module.startswith("vllm_ascend.ops.third_party_ops.catlass."):
                    violations.append(f"{path}:{node.lineno}: bypass import from {module}")

    assert violations == []


def test_tla_resolves_even_without_parent_package_object(monkeypatch):
    tla = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "catlass.tla", tla)

    assert catlass.get_tla_module() is tla
    assert catlass.is_available("tla") is True


def test_missing_tla_is_classified(monkeypatch):
    monkeypatch.setitem(sys.modules, "catlass.tla", None)

    assert catlass.get("tla") is None
    with pytest.raises(catlass.CatlassUnavailableError) as missing:
        catlass.require_tla()
    assert missing.value.reason == "missing_package"
