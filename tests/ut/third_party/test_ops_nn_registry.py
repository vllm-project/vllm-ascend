# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the declarative CANN ops-nn registry."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY_DIR = ROOT / "vllm_ascend" / "ops" / "third_party_ops"
PACKAGE_DIR = THIRD_PARTY_DIR / "ops_nn"
PARENT_NAME = "_vllm_ascend_third_party_ops_nn_under_test"
BUILDER_MODULE = "cann_ops_nn.ops.index.union_sparse_gen.union_sparse_gen"


def _load_ops_nn():
    parent = ModuleType(PARENT_NAME)
    parent.__path__ = [str(THIRD_PARTY_DIR)]
    sys.modules[PARENT_NAME] = parent

    base_spec = importlib.util.spec_from_file_location(f"{PARENT_NAME}._base", THIRD_PARTY_DIR / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)

    package_name = f"{PARENT_NAME}.ops_nn"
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


ops_nn = _load_ops_nn()


def _production_python_files():
    for path in (ROOT / "vllm_ascend").rglob("*.py"):
        if PACKAGE_DIR in path.parents:
            continue
        yield path


def _is_torch_cann_ops_nn(node: ast.AST) -> bool:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name) or current.id != "torch":
        return False
    parts.reverse()
    return len(parts) >= 2 and parts[:2] == ["ops", "cann_ops_nn"]


def test_registry_is_self_consistent():
    specs = ops_nn.describe()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert ops_nn.operator_names() == frozenset(names)
    assert {spec.group for spec in specs} == {"attention", "quant"}
    assert {spec.source for spec in specs} == {"python", "submodule", "torch"}


def test_production_code_does_not_bypass_ops_nn_wrapper():
    violations: list[str] = []

    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "cann_ops_nn" or alias.name.startswith("cann_ops_nn."):
                        violations.append(f"{path}:{node.lineno}: direct import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "cann_ops_nn" or module.startswith("cann_ops_nn."):
                    violations.append(f"{path}:{node.lineno}: direct import from {module}")
                if module.startswith("vllm_ascend.ops.third_party_ops.ops_nn."):
                    violations.append(f"{path}:{node.lineno}: bypass import from {module}")
            elif isinstance(node, ast.Attribute) and _is_torch_cann_ops_nn(node):
                violations.append(f"{path}:{node.lineno}: direct torch.ops.cann_ops_nn access")

    assert violations == []


def test_root_exports_resolve_lazily(monkeypatch):
    situ = MagicMock()
    sparse = MagicMock()
    launch = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_nn",
        SimpleNamespace(
            situ_mx_quant=situ,
            union_sparse_gen=sparse,
            union_sparse_gen_launch=launch,
        ),
    )

    assert ops_nn.get_situ_mx_quant() is situ
    assert ops_nn.get_union_sparse_gen() is sparse
    assert ops_nn.get_union_sparse_gen_launch() is launch
    assert ops_nn.has_union_sparse_gen_launch() is True
    assert ops_nn.is_available("situ_mx_quant") is True


def test_builder_resolution_and_readiness(monkeypatch):
    builder = SimpleNamespace(load=MagicMock())
    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, BUILDER_MODULE, SimpleNamespace(union_sparse_gen_builder=builder))

    assert ops_nn.get_union_sparse_gen_builder() is builder
    assert ops_nn.union_sparse_gen_ready() is True
    builder.load.assert_called_once_with()


def test_builder_readiness_reports_load_failure(monkeypatch):
    builder = SimpleNamespace(load=MagicMock(side_effect=RuntimeError("broken extension")))
    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, BUILDER_MODULE, SimpleNamespace(union_sparse_gen_builder=builder))

    assert ops_nn.union_sparse_gen_ready() is False


def test_turbo_quant_resolves_torch_binding(monkeypatch):
    turbo_quant = MagicMock()
    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace())
    monkeypatch.setattr(
        ops_nn.loader.torch,
        "ops",
        SimpleNamespace(cann_ops_nn=SimpleNamespace(turbo_quant=turbo_quant)),
    )

    assert ops_nn.get_turbo_quant() is turbo_quant


def test_missing_package_and_symbol_are_classified(monkeypatch):
    monkeypatch.setitem(sys.modules, "cann_ops_nn", None)
    monkeypatch.setitem(sys.modules, BUILDER_MODULE, None)

    assert ops_nn.get("union_sparse_gen") is None
    with pytest.raises(ops_nn.CannOpsNNUnavailableError) as missing_package:
        ops_nn.require("union_sparse_gen")
    assert missing_package.value.reason == "missing_package"

    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace())
    assert ops_nn.get("situ_mx_quant") is None
    with pytest.raises(ops_nn.CannOpsNNUnavailableError) as missing_symbol:
        ops_nn.require("situ_mx_quant")
    assert missing_symbol.value.reason == "missing_operator"
