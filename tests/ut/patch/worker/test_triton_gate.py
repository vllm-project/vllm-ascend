# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import ast
import builtins
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]


def load_model_registrations():
    """Load production declarations, forbidding eager model-module imports."""
    source = REPO_ROOT / "vllm_ascend/models/__init__.py"

    def capture_import(name, *args, **kwargs):
        if name == "vllm":
            return SimpleNamespace(ModelRegistry=object())
        assert not name.startswith("vllm_ascend"), f"Registration imported {name}"
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    return namespace


def registry_entries(registrations=None):
    if registrations is None:
        registrations = load_model_registrations()["MODEL_REGISTRATIONS"]
    return {
        architecture: SimpleNamespace(
            module_name=entry.model_path.split(":")[0], class_name=entry.model_path.split(":")[1]
        )
        for architecture, entry in registrations.items()
    }


class RegistryLoadPath:
    models = registry_entries()

    def _try_inspect_model_cls(self, architecture):
        raise NotImplementedError

    def _try_load_model_cls(self, architecture):
        return self._try_inspect_model_cls(architecture)

    def resolve_model_cls(self, architectures, model_config):
        for architecture in architectures:
            cls = self._try_load_model_cls(architecture)
            if cls is not None:
                return cls, architecture
        raise ValueError("No model could be loaded")


def load_gate(triton_supported, registrations=None):
    if registrations is None:
        registrations = load_model_registrations()["MODEL_REGISTRATIONS"]
    registry = SimpleNamespace(models=registry_entries(registrations))
    profile = SimpleNamespace(supports=lambda capability: triton_supported)
    hardware = SimpleNamespace(
        HardwareCapability=SimpleNamespace(TRITON_KERNELS=object()),
        get_current_hardware_profile=lambda: profile,
    )
    source = REPO_ROOT / "vllm_ascend/device/triton_gate.py"

    def capture_import(name, *args, **kwargs):
        if name == "vllm_ascend.device.hardware_profile":
            return hardware
        if name == "vllm_ascend.models":
            return SimpleNamespace(MODEL_REGISTRATIONS=registrations, ModelRegistry=registry)
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    namespace["test_registry"] = registry
    return namespace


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
        "DSparkMiniMaxDraftModel",
    ],
)
@pytest.mark.parametrize("argument_type", [str, list, tuple])
def test_model_level_gate_rejects_triton_only_architecture(monkeypatch, architecture, argument_type):
    namespace = load_gate(False)
    config = SimpleNamespace(
        registry=namespace["test_registry"],
        architecture=architecture,
        hf_config=SimpleNamespace(architectures=[architecture]),
    )

    with pytest.raises(ValueError, match="requires Triton-Ascend"):
        namespace["validate_model_triton_compatibility"](config)
    values = architecture if argument_type is str else argument_type([architecture])
    with pytest.raises(ValueError, match="requires Triton-Ascend"):
        namespace["validate_architectures_triton_compatibility"](values)


@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "DeepseekV4ForCausalLM"])
@pytest.mark.parametrize("triton_supported", [False, True])
def test_model_level_gate_allows_native_or_supported_architecture(monkeypatch, architecture, triton_supported):
    namespace = load_gate(triton_supported)
    config = SimpleNamespace(
        registry=namespace["test_registry"],
        architecture=architecture,
        hf_config=SimpleNamespace(architectures=[architecture]),
    )

    namespace["validate_model_triton_compatibility"](config)


@pytest.mark.parametrize("triton_supported", [False, True])
@pytest.mark.parametrize("registry_as_class", [False, True])
def test_cold_registry_gate_runs_before_lazy_model_import(triton_supported, registry_as_class):
    """A cold ModelConfig registry lookup must gate before loading the model class."""
    imported = []

    class FakeRegistry(RegistryLoadPath):
        def _try_inspect_model_cls(self, architecture):
            imported.append(architecture)
            return "model-info"

        def inspect_model_cls(self, architectures, model_config):
            for architecture in architectures:
                info = self._try_inspect_model_cls(architecture)
                if info is not None:
                    return info, architecture
            raise ValueError("No model could be inspected")

    namespace = load_gate(triton_supported)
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
    inspected = []
    namespace = load_gate(triton_supported)

    class Registry(RegistryLoadPath):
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
    config = SimpleNamespace(
        registry=registry, architecture=selected, hf_config=SimpleNamespace(architectures=architectures)
    )
    namespace["validate_model_triton_compatibility"](config)
    with pytest.raises(ValueError, match="Upstream inspection failed"):
        registry.inspect_model_cls(["MissingModel"], config)


@pytest.mark.parametrize("triton_supported", [False, True])
def test_gate_reads_requirement_for_new_registration(triton_supported):
    """A new marked model needs no change to a second architecture list."""
    models = load_model_registrations()
    registration = models["LazyModelRegistration"]
    gate = load_gate(
        triton_supported,
        {
            "NewTritonModel": registration("unimported.model:TritonModel", requires_triton=True),
            "NewNativeModel": registration("unimported.model:NativeModel"),
        },
    )
    validate = gate["validate_architectures_triton_compatibility"]
    validate(["NewNativeModel", "MissingModel"])
    if triton_supported:
        validate("NewTritonModel")
    else:
        with pytest.raises(ValueError, match="requires Triton-Ascend.*NewTritonModel"):
            validate("NewTritonModel")
    # The old model name is not implicitly blocked by another architecture list.
    validate("Qwen4ExpForCausalLM")


def test_registration_passes_lazy_targets_in_declaration_order():
    models = load_model_registrations()
    declarations = models["MODEL_REGISTRATIONS"]
    calls = []
    registry = SimpleNamespace(register_model=lambda name, target: calls.append((name, target)))
    gate_calls = []

    def capture_import(name, *args, **kwargs):
        assert name == "vllm_ascend.device.triton_gate"
        return SimpleNamespace(install_model_registry_gate=lambda target: gate_calls.append(target))

    models["ModelRegistry"] = registry
    models["__builtins__"]["__import__"] = capture_import
    models["register_model"]()

    assert gate_calls == [registry]
    assert calls == [(name, entry.model_path) for name, entry in declarations.items()]
    assert all(isinstance(target, str) for _, target in calls)
    with pytest.raises(TypeError):
        declarations["NewModel"] = next(iter(declarations.values()))


@pytest.mark.parametrize(
    "architecture,registration",
    list(load_model_registrations()["MODEL_REGISTRATIONS"].items()),
)
def test_every_registration_requirement_matches_pre_import_gate(architecture, registration):
    gate = load_gate(False)
    validate = gate["validate_architectures_triton_compatibility"]
    if registration.requires_triton:
        with pytest.raises(ValueError, match=rf"requires Triton-Ascend.*{architecture}"):
            validate(architecture)
    else:
        validate(architecture)


@pytest.mark.parametrize("triton_supported", [False, True])
def test_gate_can_import_before_vllm_registry_initialization(triton_supported):
    """Platform discovery must not eagerly initialize vLLM's model registry."""
    imported = []
    source = REPO_ROOT / "vllm_ascend/device/triton_gate.py"

    def capture_import(name, *args, **kwargs):
        imported.append(name)
        if name == "vllm_ascend.device.hardware_profile":
            return SimpleNamespace(
                HardwareCapability=SimpleNamespace(TRITON_KERNELS=object()),
                get_current_hardware_profile=lambda: SimpleNamespace(supports=lambda _: triton_supported),
            )
        assert not name.startswith(("vllm.", "vllm_ascend.models")), "Registry initialized during discovery"
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    if triton_supported:
        namespace["validate_architectures_triton_compatibility"]("AnyModel")
    assert "vllm_ascend.models" not in imported


@pytest.mark.parametrize("compatibility", [False, True])
@pytest.mark.parametrize("triton_supported", [False, True])
def test_platform_dispatcher_gate_runs_before_override_table_import(compatibility, triton_supported):
    """Run the production hook while recording both native and Triton imports."""
    source = REPO_ROOT / "vllm_ascend/platform.py"
    tree = ast.parse(source.read_text())
    platform = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUPlatform")
    hook = next(
        node
        for node in platform.body
        if isinstance(node, ast.FunctionDef) and node.name == "register_triton_kernel_overrides"
    )
    hook.decorator_list = []
    imported, registered = [], []
    family = object()

    def capture_import(name, *args, **kwargs):
        imported.append(name)
        if name == "vllm_ascend._310p.worker.v2.sample.dispatch":
            return SimpleNamespace(register_sampling_kernel_overrides=lambda: registered.append("native"))
        if name == "vllm_ascend.triton_kernel_overrides":
            assert triton_supported and not compatibility
            return SimpleNamespace(register_triton_kernels=lambda: registered.append("triton"))
        raise AssertionError(f"Unexpected import: {name}")

    namespace: dict[str, Any] = {
        "__builtins__": {**vars(builtins), "__import__": capture_import},
        "DeviceAdaptorFamily": SimpleNamespace(COMPATIBILITY=family),
        "get_current_hardware_profile": lambda: SimpleNamespace(
            device_adaptor_family=family if compatibility else object()
        ),
        "supports_triton": lambda: triton_supported,
    }
    exec(compile(ast.Module(body=[hook], type_ignores=[]), str(source), "exec"), namespace)
    namespace["register_triton_kernel_overrides"](object())
    assert registered == (["native"] if compatibility else ["triton"] if triton_supported else [])
    assert ("vllm_ascend.triton_kernel_overrides" in imported) is (triton_supported and not compatibility)


@pytest.mark.parametrize("triton_supported", [False, True])
@pytest.mark.parametrize("target_kind", ["default", "native-lazy", "native-eager", "blocked-alias"])
def test_active_target_gates_inspection_and_worker_loading(triton_supported, target_kind):
    """Overrides and aliases are decided by the active entry, in both processes."""
    namespace = load_gate(triton_supported)
    inspected, loaded = [], []
    architecture = "Qwen4ExpForCausalLM"
    entries = registry_entries()
    if target_kind == "native-lazy":
        entries[architecture] = SimpleNamespace(module_name="native.model", class_name="NativeModel")
    elif target_kind == "native-eager":
        entries[architecture] = SimpleNamespace(model_cls=type("NativeModel", (), {"__module__": "native.model"}))
    elif target_kind == "blocked-alias":
        entries["NativeAlias"] = entries[architecture]
        architecture = "NativeAlias"

    class Registry(RegistryLoadPath):
        models = entries

        def _try_inspect_model_cls(self, architecture):
            inspected.append(architecture)
            return "info"

        def _try_load_model_cls(self, architecture):
            loaded.append(architecture)
            return "model-class"

        def inspect_model_cls(self, architectures, model_config):
            for architecture in architectures:
                info = self._try_inspect_model_cls(architecture)
                if info is not None:
                    return info, architecture
            raise ValueError("Upstream inspection failed")

    registry = Registry()
    namespace["install_model_registry_gate"](registry)
    names = ("inspect_model_cls", "_try_inspect_model_cls", "resolve_model_cls", "_try_load_model_cls")
    methods = [getattr(Registry, name) for name in names]
    namespace["install_model_registry_gate"](registry)
    assert methods == [getattr(Registry, name) for name in names]
    config = SimpleNamespace(registry=registry, architecture=architecture)
    blocked = not triton_supported and target_kind in ("default", "blocked-alias")
    for lookup in (registry.inspect_model_cls, registry.resolve_model_cls):
        if blocked:
            with pytest.raises(ValueError, match="requires Triton-Ascend"):
                lookup([architecture], config)
        else:
            assert lookup([architecture], config)[1] == architecture
    if blocked:
        with pytest.raises(ValueError, match="requires Triton-Ascend"):
            namespace["validate_model_triton_compatibility"](config)
        assert inspected == loaded == []
    else:
        namespace["validate_model_triton_compatibility"](config)
        assert inspected == loaded == [architecture]

    candidates = [architecture, "Qwen2ForCausalLM"]
    selected = "Qwen2ForCausalLM" if blocked else architecture
    assert registry.inspect_model_cls(candidates, config)[1] == selected
    assert registry.resolve_model_cls(candidates, config)[1] == selected
    if blocked:
        assert architecture not in inspected + loaded
