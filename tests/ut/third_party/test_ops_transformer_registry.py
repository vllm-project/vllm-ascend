# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the declarative ops-transformer registry and its guard rails."""

import ast
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY_DIR = ROOT / "vllm_ascend" / "ops" / "third_party_ops"
PACKAGE_DIR = THIRD_PARTY_DIR / "ops_transformer"
PARENT_NAME = "_vllm_ascend_third_party_ops_under_test"

PUBLIC_API = frozenset(
    {
        "CANN_OPS_MODULE",
        "CANN_OPS_PACKAGE",
        "CannOpsUnavailableError",
        "OP_SPECS",
        "OpSpec",
        "capabilities",
        "describe",
        "errors",
        "get",
        "get_spec",
        "is_available",
        "loader",
        "operator_names",
        "pair",
        "preload",
        "registry",
        "require",
        "supports",
        "supports_operator",
    }
)


def _load_ops_transformer():
    parent = ModuleType(PARENT_NAME)
    parent.__path__ = [str(THIRD_PARTY_DIR)]
    sys.modules[PARENT_NAME] = parent

    base_spec = importlib.util.spec_from_file_location(f"{PARENT_NAME}._base", THIRD_PARTY_DIR / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)

    package_name = f"{PARENT_NAME}.ops_transformer"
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


ops_transformer = _load_ops_transformer()


def _production_python_files():
    for path in (ROOT / "vllm_ascend").rglob("*.py"):
        if PACKAGE_DIR in path.parents:
            continue
        yield path


def _is_torch_cann_ops(node: ast.AST) -> bool:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name) or current.id != "torch":
        return False
    parts.reverse()
    return len(parts) >= 2 and parts[:2] == ["ops", "cann_ops_transformer"]


def test_registry_is_self_consistent():
    specs = ops_transformer.describe()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert ops_transformer.operator_names() == frozenset(names)
    assert {spec.group for spec in specs} == {"attention", "mla", "mhc", "moe", "mc2"}
    assert issubclass(ops_transformer.CannOpsUnavailableError, ops_transformer.ThirdPartyOpsUnavailableError)

    by_name = {spec.name: spec for spec in specs}
    for spec in specs:
        assert spec.source in ("python", "torch", "dual", "submodule")
        if spec.companion is not None:
            companion = by_name[spec.companion]
            assert companion.companion == spec.name
        assert spec.features <= ops_transformer.capabilities.feature_names()


def test_production_code_only_uses_registered_operators():
    registered = ops_transformer.operator_names()
    violations: list[str] = []

    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "cann_ops_transformer" or alias.name.startswith("cann_ops_transformer."):
                        violations.append(f"{path}:{node.lineno}: direct import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "cann_ops_transformer" or module.startswith("cann_ops_transformer."):
                    violations.append(f"{path}:{node.lineno}: direct import from {module}")
                if module.startswith("vllm_ascend.ops.third_party_ops.ops_transformer."):
                    violations.append(f"{path}:{node.lineno}: bypass import from {module}")
            elif isinstance(node, ast.Attribute):
                if _is_torch_cann_ops(node):
                    violations.append(f"{path}:{node.lineno}: direct torch.ops.cann_ops_transformer access")
                elif isinstance(node.value, ast.Name) and node.value.id == "ops_transformer":
                    attr = node.attr
                    if attr not in PUBLIC_API and attr not in registered:
                        violations.append(f"{path}:{node.lineno}: unregistered ops_transformer.{attr}")
            elif isinstance(node, ast.Call):
                func = node.func
                call_name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                if call_name != "import_module" or not node.args:
                    continue
                target = node.args[0]
                if not isinstance(target, ast.Constant) or not isinstance(target.value, str):
                    continue
                if (
                    target.value == "cann_ops_transformer"
                    or target.value.startswith("cann_ops_transformer.")
                    or target.value.startswith("vllm_ascend.ops.third_party_ops.ops_transformer.")
                ):
                    violations.append(f"{path}:{node.lineno}: bypass import_module({target.value!r})")

    assert violations == []


def test_python_operator_resolution_and_errors(monkeypatch):
    flash_attn, flash_attn_metadata = MagicMock(), MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer.ops",
        SimpleNamespace(flash_attn=flash_attn, flash_attn_metadata=flash_attn_metadata),
    )

    assert ops_transformer.require("flash_attn") is flash_attn
    assert ops_transformer.get("flash_attn") is flash_attn
    assert ops_transformer.is_available("flash_attn") is True
    assert ops_transformer.pair("flash_attn") == (flash_attn, flash_attn_metadata)

    assert ops_transformer.get("mla_prolog") is None
    assert ops_transformer.is_available("mla_prolog") is False
    with pytest.raises(ops_transformer.CannOpsUnavailableError) as missing:
        ops_transformer.require("mla_prolog")
    assert missing.value.op == "mla_prolog"
    assert missing.value.reason == "missing_operator"
    assert "mla_prolog" in str(missing.value)

    with pytest.raises(ValueError, match="no metadata companion"):
        ops_transformer.pair("mla_prolog")
    with pytest.raises(AttributeError):
        _ = ops_transformer.not_a_registered_operator


def test_legacy_submodule_import_path_remains_available(monkeypatch):
    external_name = "cann_ops_transformer.ops.attention.quant_mla_prolog"
    external_module = SimpleNamespace(quant_mla_prolog=MagicMock())
    monkeypatch.setitem(sys.modules, external_name, external_module)
    alias = f"{ops_transformer.__name__}.attention.quant_mla_prolog"
    parent_alias = f"{ops_transformer.__name__}.attention"
    try:
        assert importlib.import_module(alias) is external_module
    finally:
        sys.modules.pop(alias, None)
        sys.modules.pop(parent_alias, None)


def test_loader_module_patch_reaches_facade(monkeypatch):
    sentinel = MagicMock()
    monkeypatch.setattr(ops_transformer.loader, "resolve", lambda name: sentinel)

    assert ops_transformer.require("flash_attn") is sentinel


def test_dual_operator_prefers_python_then_falls_back_to_torch(monkeypatch):
    python_op, torch_op = MagicMock(), MagicMock()
    ops = SimpleNamespace(lightning_indexer=python_op, lightning_indexer_metadata=torch_op)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    namespace = SimpleNamespace(lightning_indexer=torch_op, lightning_indexer_metadata=python_op)
    fake_torch = SimpleNamespace(ops=SimpleNamespace(cann_ops_transformer=namespace))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace())
    monkeypatch.setattr(ops_transformer.loader, "torch", fake_torch)

    assert ops_transformer.require("lightning_indexer") is python_op

    del ops.lightning_indexer
    assert ops_transformer.require("lightning_indexer") is torch_op


def test_torch_operator_reports_missing_namespace(monkeypatch):
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace())
    monkeypatch.setattr(ops_transformer.loader, "torch", SimpleNamespace(ops=SimpleNamespace()))

    with pytest.raises(ops_transformer.CannOpsUnavailableError) as missing:
        ops_transformer.require("key_pool")
    assert missing.value.reason == "missing_package"
    assert "key_pool" in str(missing.value)

    monkeypatch.setattr(
        ops_transformer.loader,
        "torch",
        SimpleNamespace(ops=SimpleNamespace(cann_ops_transformer=SimpleNamespace())),
    )
    with pytest.raises(ops_transformer.CannOpsUnavailableError) as missing_attr:
        ops_transformer.require("key_pool")
    assert missing_attr.value.reason == "missing_operator"
    assert "key_pool" in str(missing_attr.value)


def test_submodule_entries_preload_current_and_legacy_paths(monkeypatch):
    builder = MagicMock()
    current = SimpleNamespace(comm_context_op_builder=builder)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops.mc2.common.comm_context", current)

    assert ops_transformer.preload("comm_context") is current
    assert ops_transformer.preload("comm_context") is current
    builder.load.assert_called_once_with()

    monkeypatch.delitem(sys.modules, "cann_ops_transformer.ops.mc2.common.comm_context")
    manager = MagicMock()
    legacy = SimpleNamespace(CommContextManager=manager)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops.comm_context", legacy)

    assert ops_transformer.preload("comm_context") is legacy
    manager._ensure_loaded.assert_called_once_with()


def test_submodule_symbol_and_quant_mla_prolog_resolve(monkeypatch):
    builder_cls = type("CommChannelBuilderManager", (), {})
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer.ops.mc2.common",
        SimpleNamespace(CommChannelBuilderManager=builder_cls),
    )
    assert ops_transformer.require("comm_channel_builder_manager") is builder_cls

    quant_mla_prolog = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer.ops.attention.quant_mla_prolog.quant_mla_prolog",
        SimpleNamespace(quant_mla_prolog=quant_mla_prolog),
    )
    assert ops_transformer.require("quant_mla_prolog") is quant_mla_prolog


def test_capability_probe_gates_feature_requirements(monkeypatch):
    def legacy_index_score(query, topk):
        return query

    def fused_index_score(query, topk, return_choice=1):
        return query

    def legacy_mega_moe(shared_l1_weights=None):
        return None

    def mixed_int_mega_moe(
        shared_l1_weights=None,
        shared_l2_weights=None,
        shared_l1_weights_sf=None,
        shared_l2_weights_sf=None,
        shared_expert_quant_out_dtype=None,
        shared_weight1_type=None,
        shared_weight2_type=None,
    ):
        return None

    ops = SimpleNamespace(msa_index_score=legacy_index_score, mega_moe=legacy_mega_moe)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)

    assert ops_transformer.supports_operator("msa_index_score", "return_choice") is False
    assert ops_transformer.supports_operator("mega_moe", "mixed_int_shared") is False
    with pytest.raises(ops_transformer.CannOpsUnavailableError) as missing_feature:
        ops_transformer.require("msa_index_score", "return_choice")
    assert missing_feature.value.reason == "missing_feature"

    ops.msa_index_score = fused_index_score
    ops.mega_moe = mixed_int_mega_moe
    assert ops_transformer.supports_operator("msa_index_score", "return_choice") is True
    assert ops_transformer.supports_operator("mega_moe", "mixed_int_shared") is True
    assert ops_transformer.require("msa_index_score", "return_choice") is fused_index_score

    with pytest.raises(ValueError, match="unknown ops-transformer feature"):
        ops_transformer.supports(fused_index_score, "does_not_exist")
