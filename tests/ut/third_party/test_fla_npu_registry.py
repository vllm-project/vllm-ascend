# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the declarative fla_npu registry and capability probes."""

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
PACKAGE_DIR = THIRD_PARTY_DIR / "fla_npu"
PARENT_NAME = "_vllm_ascend_third_party_ops_fla_npu_under_test"


def _load_fla_npu():
    parent = ModuleType(PARENT_NAME)
    parent.__path__ = [str(THIRD_PARTY_DIR)]
    sys.modules[PARENT_NAME] = parent

    base_spec = importlib.util.spec_from_file_location(f"{PARENT_NAME}._base", THIRD_PARTY_DIR / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)

    package_name = f"{PARENT_NAME}.fla_npu"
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


fla_npu = _load_fla_npu()


def _production_python_files():
    for path in (ROOT / "vllm_ascend").rglob("*.py"):
        if PACKAGE_DIR in path.parents:
            continue
        yield path


@pytest.fixture
def ascendc_modules(monkeypatch):
    package = ModuleType("fla_npu")
    ops = ModuleType("fla_npu.ops")
    ascendc = ModuleType("fla_npu.ops.ascendc")
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", ops)
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", ascendc)
    return ops, ascendc


def test_registry_is_self_consistent():
    specs = fla_npu.describe()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert fla_npu.operator_names() == frozenset(names)
    assert {spec.group for spec in specs} == {"conv", "gdn", "kda"}
    assert all(spec.module == fla_npu.ASCENDC_MODULE for spec in specs)


def test_production_code_does_not_bypass_fla_npu_wrapper():
    violations: list[str] = []

    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "fla_npu" or alias.name.startswith("fla_npu."):
                        violations.append(f"{path}:{node.lineno}: direct import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "fla_npu" or module.startswith("fla_npu."):
                    violations.append(f"{path}:{node.lineno}: direct import from {module}")
                if module.startswith("vllm_ascend.ops.third_party_ops.fla_npu."):
                    violations.append(f"{path}:{node.lineno}: bypass import from {module}")

    assert violations == []


def test_operators_resolve_from_ascendc_module(ascendc_modules):
    _, ascendc = ascendc_modules
    causal_conv = MagicMock()
    causal_conv.__signature__ = object()
    ascendc.causal_conv1d_fn = causal_conv
    ascendc.recurrent_kda = MagicMock()

    assert fla_npu.get_causal_conv1d_fn() is causal_conv
    assert fla_npu.get_recurrent_kda() is ascendc.recurrent_kda
    assert fla_npu.is_available("causal_conv1d_fn") is True


def test_runtime_attached_backend_takes_precedence(ascendc_modules):
    ops, ascendc = ascendc_modules
    attached = SimpleNamespace(chunk_kda_fwd=MagicMock())
    ops.ascendc = attached
    ascendc.chunk_kda_fwd = MagicMock()

    assert fla_npu.get_chunk_kda_fwd() is attached.chunk_kda_fwd


def test_runtime_submodule_is_honored_without_parent_attribute(ascendc_modules):
    _, ascendc = ascendc_modules
    ascendc.chunk_kda_fwd = MagicMock()

    assert fla_npu.get_ascendc_module() is ascendc


def test_gdn_prefill_signature_policy(ascendc_modules):
    _, ascendc = ascendc_modules

    def extended(*, output_beta_eff=True):
        return output_beta_eff

    ascendc.chunk_gated_delta_rule_fwd = extended

    op = fla_npu.get_gdn_prefill_op(supports_chunk32=True)
    assert op is not None and op() is False
    assert fla_npu.get_gdn_prefill_op(supports_chunk32=False) is extended


def test_gdn_prefill_missing_operator_uses_fallback(ascendc_modules):
    assert fla_npu.get_gdn_prefill_op(supports_chunk32=True) is None


def test_recurrent_capability_probe_uses_runtime_resolver(ascendc_modules):
    ops, _ = ascendc_modules
    backend = SimpleNamespace()
    ops.ascendc = backend
    required = {"use_qk_l2norm_in_kernel", "A_log"}

    def supported(*, use_qk_l2norm_in_kernel, A_log):
        pass

    backend._get_direct_op = MagicMock(return_value=supported)
    assert fla_npu.supports_recurrent_gated_delta_rule(required, MagicMock()) is True
    backend._get_direct_op.assert_called_once_with("npu_recurrent_gated_delta_rule")


def test_missing_package_and_symbol_are_classified(monkeypatch):
    monkeypatch.setitem(sys.modules, "fla_npu", None)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", None)
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", None)

    assert fla_npu.get("causal_conv1d_fn") is None
    with pytest.raises(fla_npu.FlaNpuUnavailableError) as missing_package:
        fla_npu.require("causal_conv1d_fn")
    assert missing_package.value.reason == "missing_package"

    package = ModuleType("fla_npu")
    ops = ModuleType("fla_npu.ops")
    ascendc = ModuleType("fla_npu.ops.ascendc")
    ops.ascendc = ascendc
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", ops)
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", ascendc)
    with pytest.raises(fla_npu.FlaNpuUnavailableError) as missing_symbol:
        fla_npu.require("causal_conv1d_fn")
    assert missing_symbol.value.reason == "missing_operator"
