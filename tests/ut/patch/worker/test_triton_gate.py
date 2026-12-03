# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import builtins
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("standard_patches", [False, True])
@pytest.mark.parametrize("triton_supported", [False, True])
def test_worker_patch_selection_and_order(standard_patches, triton_supported):
    """Execute bundle registration without applying process-wide patches."""
    imported = []
    profile = SimpleNamespace(supports=lambda capability: standard_patches)
    hardware = SimpleNamespace(
        HardwareCapability=SimpleNamespace(STANDARD_WORKER_PATCHES=object()),
        get_current_hardware_profile=lambda: profile,
    )
    utils = SimpleNamespace(supports_triton=lambda: triton_supported, vllm_version_is=lambda *args, **kwargs: False)

    def capture_import(name, *args, **kwargs):
        imported.append(name)
        if name == "vllm_ascend.device.hardware_profile":
            return hardware
        if name == "vllm_ascend.utils":
            return utils
        return MagicMock()

    source = REPO_ROOT / "vllm_ascend/patch/worker/__init__.py"
    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)

    prefix = "vllm_ascend.patch.worker."
    assert (prefix + "patch_triton" in imported) is triton_supported
    assert (prefix + "patch_ascend_ops" in imported) is triton_supported
    if triton_supported:
        assert imported.index(prefix + "patch_ascend_ops") < imported.index(prefix + "patch_triton")
    assert (prefix + "patch_qwen3_5" in imported) is standard_patches
    assert (prefix + "patch_idex_310" in imported) is not standard_patches
    assert (prefix + "patch_spec_decode_310" in imported) is not standard_patches
    assert prefix + "patch_mamba_utils" in imported


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen4ExpForCausalLM",
        "Step5ForCausalLM",
        "Glm5NextForCausalLM",
        "DeepseekV41ForCausalLM",
        "MiniMaxM3SparseForCausalLM",
    ],
)
@pytest.mark.parametrize("argument_type", [str, list, tuple])
def test_model_level_gate_rejects_triton_only_architecture(monkeypatch, architecture, argument_type):
    profile = SimpleNamespace(supports=lambda capability: False)
    hardware = SimpleNamespace(
        HardwareCapability=SimpleNamespace(TRITON_KERNELS=object()),
        get_current_hardware_profile=lambda: profile,
    )
    source = REPO_ROOT / "vllm_ascend/device/triton_gate.py"

    def capture_import(name, *args, **kwargs):
        if name == "vllm_ascend.device.hardware_profile":
            return hardware
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    config = SimpleNamespace(architecture=architecture, hf_config=SimpleNamespace(architectures=[architecture]))

    with pytest.raises(ValueError, match="requires Triton-Ascend"):
        namespace["validate_model_triton_compatibility"](config)
    values = architecture if argument_type is str else argument_type([architecture])
    with pytest.raises(ValueError, match="requires Triton-Ascend"):
        namespace["validate_architectures_triton_compatibility"](values)


@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "DeepseekV4ForCausalLM"])
@pytest.mark.parametrize("triton_supported", [False, True])
def test_model_level_gate_allows_native_or_supported_architecture(monkeypatch, architecture, triton_supported):
    profile = SimpleNamespace(supports=lambda capability: triton_supported)
    hardware = SimpleNamespace(
        HardwareCapability=SimpleNamespace(TRITON_KERNELS=object()),
        get_current_hardware_profile=lambda: profile,
    )
    source = REPO_ROOT / "vllm_ascend/device/triton_gate.py"

    def capture_import(name, *args, **kwargs):
        if name == "vllm_ascend.device.hardware_profile":
            return hardware
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    config = SimpleNamespace(architecture=architecture, hf_config=SimpleNamespace(architectures=[architecture]))

    namespace["validate_model_triton_compatibility"](config)


@pytest.mark.parametrize("triton_supported", [False, True])
@pytest.mark.parametrize("registry_as_class", [False, True])
def test_cold_registry_gate_runs_before_lazy_model_import(triton_supported, registry_as_class):
    """A cold ModelConfig registry lookup must gate before loading the model class."""
    imported = []

    class FakeRegistry:
        def _try_inspect_model_cls(self, architecture):
            imported.append(architecture)
            return "model-info"

        def inspect_model_cls(self, architectures, model_config):
            for architecture in architectures:
                info = self._try_inspect_model_cls(architecture)
                if info is not None:
                    return info, architecture
            raise ValueError("No model could be inspected")

    profile = SimpleNamespace(supports=lambda capability: triton_supported)
    hardware = SimpleNamespace(
        HardwareCapability=SimpleNamespace(TRITON_KERNELS=object()),
        get_current_hardware_profile=lambda: profile,
    )
    source = REPO_ROOT / "vllm_ascend/device/triton_gate.py"

    def capture_import(name, *args, **kwargs):
        if name == "vllm_ascend.device.hardware_profile":
            return hardware
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    registry = FakeRegistry()
    target = FakeRegistry if registry_as_class else registry
    namespace["install_model_registry_gate"](target)
    wrapped = FakeRegistry.inspect_model_cls
    namespace["install_model_registry_gate"](target)
    assert FakeRegistry.inspect_model_cls is wrapped

    if triton_supported:
        assert registry.inspect_model_cls(["Qwen4ExpForCausalLM"], SimpleNamespace()) == (
            "model-info",
            "Qwen4ExpForCausalLM",
        )
        assert imported == ["Qwen4ExpForCausalLM"]
    else:
        with pytest.raises(ValueError, match="requires Triton-Ascend"):
            registry.inspect_model_cls(["Qwen4ExpForCausalLM"], SimpleNamespace())
        assert imported == []

    native_architectures = ["LlamaForCausalLM"]
    assert registry.inspect_model_cls(native_architectures, SimpleNamespace()) == ("model-info", "LlamaForCausalLM")
    assert imported[-1] == native_architectures[0]


@pytest.mark.parametrize("triton_supported", [False, True])
@pytest.mark.parametrize(
    "architectures,selected",
    [
        (["Qwen2ForCausalLM", "Qwen4ExpForCausalLM"], "Qwen2ForCausalLM"),
        (["Qwen4ExpForCausalLM", "Qwen2ForCausalLM"], "Qwen2ForCausalLM"),
        (["MissingModel", "Qwen2ForCausalLM", "Qwen4ExpForCausalLM"], "Qwen2ForCausalLM"),
    ],
)
def test_ordered_registry_gate_keeps_first_success(monkeypatch, architectures, selected, triton_supported):
    """Exercise real selection order without importing registered model modules."""
    source = REPO_ROOT / "vllm_ascend/device/triton_gate.py"
    inspected = []
    profile = SimpleNamespace(supports=lambda _: triton_supported)

    def capture_import(name, *args, **kwargs):
        if name == "vllm_ascend.device.hardware_profile":
            return SimpleNamespace(
                HardwareCapability=SimpleNamespace(TRITON_KERNELS=object()),
                get_current_hardware_profile=lambda: profile,
            )
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)

    class Registry:
        def _try_inspect_model_cls(self, architecture):
            inspected.append(architecture)
            if architecture == "MissingModel":
                return None
            return "info"

        def inspect_model_cls(self, candidates, config):
            for architecture in candidates:
                info = self._try_inspect_model_cls(architecture)
                if info is not None:
                    return info, architecture
            raise ValueError("Upstream inspection failed")

    registry = Registry()
    namespace["install_model_registry_gate"](registry)
    if triton_supported and architectures[0] == "Qwen4ExpForCausalLM":
        selected = architectures[0]
    assert registry.inspect_model_cls(architectures, SimpleNamespace()) == ("info", selected)
    assert inspected[-1] == selected
    if not triton_supported:
        assert "Qwen4ExpForCausalLM" not in inspected
    config = SimpleNamespace(architecture=selected, hf_config=SimpleNamespace(architectures=architectures))
    namespace["validate_model_triton_compatibility"](config)
    with pytest.raises(ValueError, match="Upstream inspection failed"):
        registry.inspect_model_cls(["MissingModel"], config)
