# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the declarative FlashInfer consumer registry."""

import ast
import builtins
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY_DIR = ROOT / "vllm_ascend" / "ops" / "third_party_ops"
PACKAGE_DIR = THIRD_PARTY_DIR / "flashinfer"
PARENT_NAME = "_vllm_ascend_third_party_ops_flashinfer_under_test"


def _load_flashinfer_wrapper():
    parent = ModuleType(PARENT_NAME)
    parent.__path__ = [str(THIRD_PARTY_DIR)]
    sys.modules[PARENT_NAME] = parent

    base_spec = importlib.util.spec_from_file_location(f"{PARENT_NAME}._base", THIRD_PARTY_DIR / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)

    package_name = f"{PARENT_NAME}.flashinfer"
    spec = importlib.util.spec_from_file_location(
        package_name,
        PACKAGE_DIR / "__init__.py",
        submodule_search_locations=[str(PACKAGE_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    with patch.dict(
        sys.modules,
        {"vllm_ascend.logger": SimpleNamespace(init_logger_ascend=lambda name: Mock())},
    ):
        spec.loader.exec_module(module)
    return module


flashinfer = _load_flashinfer_wrapper()


def _production_python_files():
    for path in (ROOT / "vllm_ascend").rglob("*.py"):
        if PACKAGE_DIR in path.parents:
            continue
        yield path


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        parts = [node.func.attr]
        current = node.func.value
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            return ".".join(reversed(parts))
    return None


def test_registry_is_self_consistent():
    specs = flashinfer.describe()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert flashinfer.operator_names() == frozenset(names)

    by_name = {spec.name: spec for spec in specs}
    for spec in specs:
        assert spec.group
        assert spec.paths
        for module, attr in spec.paths:
            assert module == "flashinfer" or module.startswith("flashinfer.")
            assert attr and "." not in attr
        if spec.companion is not None:
            companion = by_name[spec.companion]
            assert companion.companion == spec.name
        if spec.policy is not None:
            assert spec.policy in flashinfer.policies._POLICY_RESOLVERS


def test_production_code_only_uses_the_flashinfer_facade():
    violations: list[str] = []

    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "flashinfer" or alias.name.startswith("flashinfer."):
                        violations.append(f"{path}:{node.lineno}: direct import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "flashinfer" or module.startswith("flashinfer."):
                    violations.append(f"{path}:{node.lineno}: direct import from {module}")
                if module.startswith("vllm_ascend.ops.third_party_ops.flashinfer."):
                    violations.append(f"{path}:{node.lineno}: bypass import from {module}")
            elif isinstance(node, ast.Call):
                call_name = _call_name(node)
                if (
                    call_name is not None
                    and call_name.endswith("import_module")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and (node.args[0].value == "flashinfer" or node.args[0].value.startswith("flashinfer."))
                ):
                    violations.append(f"{path}:{node.lineno}: direct import_module({node.args[0].value!r})")

    assert violations == []


def test_flat_operator_resolution_and_pair(monkeypatch):
    attention_op, metadata_op = MagicMock(), MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(
            quant_flash_attn=attention_op,
            quant_flash_attn_metadata=metadata_op,
        ),
    )

    assert flashinfer.require("attention.quant_flash_attn") is attention_op
    assert flashinfer.is_available("attention.quant_flash_attn") is True
    assert flashinfer.pair("attention.quant_flash_attn") == (attention_op, metadata_op)


def test_domain_export_is_a_fallback_for_generic_operators(monkeypatch):
    attention_op = MagicMock()
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.attention",
        SimpleNamespace(quant_flash_attn=attention_op),
    )
    assert flashinfer.require("attention.quant_flash_attn") is attention_op


def test_synthesized_model_namespace_resolves_through_parent(monkeypatch):
    key_pool_norm = MagicMock()
    namespace = SimpleNamespace(key_pool_norm=key_pool_norm)
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(hy_v4=namespace))
    monkeypatch.delitem(sys.modules, "flashinfer.hy_v4", raising=False)

    assert flashinfer.require("hy_v4.key_pool_norm") is key_pool_norm


def test_missing_package_operator_and_key_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    assert flashinfer.get("attention.quant_flash_attn") is None
    with pytest.raises(flashinfer.FlashInferUnavailableError) as missing_package:
        flashinfer.require("attention.quant_flash_attn")
    assert missing_package.value.op == "attention.quant_flash_attn"
    assert missing_package.value.reason == "missing_package"

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "flashinfer.attention", raising=False)
    assert flashinfer.is_available("attention.quant_flash_attn") is False
    with pytest.raises(flashinfer.FlashInferUnavailableError) as missing_operator:
        flashinfer.require("attention.quant_flash_attn")
    assert missing_operator.value.reason == "missing_operator"

    with pytest.raises(KeyError, match="unknown FlashInfer operator"):
        flashinfer.require("attention.not_registered")


def test_unrelated_missing_dependency_is_not_masked(monkeypatch):
    def fail_import(module_name):
        raise ModuleNotFoundError("missing dependency", name="unrelated_dependency")

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "flashinfer.attention", raising=False)
    monkeypatch.setattr(flashinfer.loader, "import_module", fail_import)
    with pytest.raises(ModuleNotFoundError) as missing:
        flashinfer.require("attention.quant_flash_attn")
    assert missing.value.name == "unrelated_dependency"


def test_dsl_policy_check_order_and_fallbacks(monkeypatch):
    public_op = MagicMock()
    kernel = MagicMock()
    config = SimpleNamespace(jit_disabled=lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(glm_v5=SimpleNamespace(mixed_qsfa_gather=public_op)),
    )
    monkeypatch.delitem(sys.modules, "flashinfer.glm_v5", raising=False)
    monkeypatch.setitem(sys.modules, "catlass.tla", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "flashinfer.config", config)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.catlass_dsl.models.glm_v5.mixed_qsfa_gather.kernels",
        SimpleNamespace(run_full_miss_fused=kernel),
    )

    assert flashinfer.require("glm_v5.mixed_qsfa_gather") is kernel

    config.jit_disabled = lambda: True
    assert flashinfer.get("glm_v5.mixed_qsfa_gather") is None
    with pytest.raises(flashinfer.FlashInferUnavailableError) as disabled:
        flashinfer.require("glm_v5.mixed_qsfa_gather")
    assert disabled.value.reason == "missing_feature"

    config.jit_disabled = lambda: False
    monkeypatch.setitem(sys.modules, "catlass.tla", None)
    with pytest.raises(flashinfer.FlashInferUnavailableError) as dependency:
        flashinfer.require("glm_v5.mixed_qsfa_gather")
    assert dependency.value.reason == "missing_dependency"


def test_capture_safe_kernel_policy_pins_one_descriptor(monkeypatch):
    backend = Mock(return_value="fused")
    registry = Mock()
    runtime = SimpleNamespace(
        Backend=SimpleNamespace(ASCENDC="ascendc"),
        GraphCapability=SimpleNamespace(CAPTURE_SAFE="capture_safe"),
        current_hardware=lambda: SimpleNamespace(soc_model="Ascend910C"),
        get_global_registry=lambda: registry,
    )
    descriptor = SimpleNamespace(
        kernel_id="capture/kernel",
        backend="ascendc",
        target_soc="Ascend910C",
        graph_capability="capture_safe",
        graph_param_updates=(),
    )
    registry.descriptors.return_value = (descriptor,)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.fused_moe",
        SimpleNamespace(add_rms_norm_moe=backend),
    )
    monkeypatch.setitem(sys.modules, "flashinfer.runtime", runtime)

    pinned = flashinfer.pin_capture_safe_kernel("fused_moe.add_rms_norm_moe")
    assert pinned(1) == "fused"
    backend.assert_called_once_with(1, kernel_id="capture/kernel")
    registry.descriptors.assert_called_once_with("fused_moe.add_rms_norm_moe")


def test_compatibility_helpers_delegate_to_registry(monkeypatch):
    key_pool_norm = MagicMock()
    legacy_hy_v4 = MagicMock()
    glm_op = MagicMock()
    legacy_glm_v5 = MagicMock()
    quant_attn = MagicMock()
    hy_v4 = SimpleNamespace(key_pool_norm=key_pool_norm, legacy_hy_v4=legacy_hy_v4)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(
            hy_v4=hy_v4,
            glm_v5=SimpleNamespace(
                quant_sparse_flash_attention=glm_op,
                legacy_glm_v5=legacy_glm_v5,
            ),
            quant_flash_attn=quant_attn,
        ),
    )
    monkeypatch.delitem(sys.modules, "flashinfer.hy_v4", raising=False)
    monkeypatch.delitem(sys.modules, "flashinfer.glm_v5", raising=False)

    assert flashinfer.has_hy_v4_ops("key_pool_norm") is True
    assert flashinfer.has_hy_v4_ops("legacy_hy_v4") is True
    assert flashinfer.has_hy_v4_ops("missing_hy_v4") is False
    assert flashinfer.get_hy_v4_namespace() is hy_v4
    assert flashinfer.get_hy_v4_op("key_pool_norm") is key_pool_norm
    assert flashinfer.get_glm_v5_op("quant_sparse_flash_attention") is glm_op
    assert flashinfer.get_glm_v5_op("legacy_glm_v5") is legacy_glm_v5
    assert flashinfer.get_quant_flash_attn() is quant_attn
    assert issubclass(flashinfer.FlashInferUnavailableError, flashinfer.ThirdPartyOpsUnavailableError)


def test_builtins_import_failures_preserve_legacy_propagation(monkeypatch):
    original_import = builtins.__import__

    for error in (
        ModuleNotFoundError("missing dependency", name="flashinfer_dependency"),
        RuntimeError("broken ABI"),
    ):

        def fail_flashinfer(name, *args, _error=error, **kwargs):
            if name == "flashinfer":
                raise _error
            return original_import(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "flashinfer", raising=False)
        monkeypatch.delitem(sys.modules, "flashinfer.hy_v4", raising=False)
        monkeypatch.setattr(builtins, "__import__", fail_flashinfer)
        with pytest.raises(type(error)) as raised:
            flashinfer.is_available("hy_v4.key_pool_norm")
        assert raised.value is error


def test_bootstrap_env_imports_the_package_once(monkeypatch):
    imported: list[str] = []
    monkeypatch.setattr(flashinfer.bootstrap, "is_module_available", lambda name: True)
    monkeypatch.setattr(flashinfer.bootstrap, "import_module", imported.append)

    flashinfer.bootstrap_env()

    assert imported == ["flashinfer"]
