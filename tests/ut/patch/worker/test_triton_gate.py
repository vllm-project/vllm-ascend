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


class FakeRegistry:
    def __init__(self, entries):
        self.models = entries
        self.inspected = []
        self.loaded = []

    def _try_inspect_model_cls(self, architecture):
        self.inspected.append(architecture)
        return "info" if architecture in self.models else None

    def _try_load_model_cls(self, architecture):
        self.loaded.append(architecture)
        return "model-class" if architecture in self.models else None

    def _lookup(self, architectures, candidate):
        for architecture in architectures:
            value = candidate(architecture)
            if value is not None:
                return value, architecture
        raise ValueError("No model could be selected")

    def inspect_model_cls(self, architectures, model_config):
        return self._lookup(architectures, self._try_inspect_model_cls)

    def resolve_model_cls(self, architectures, model_config):
        return self._lookup(architectures, self._try_load_model_cls)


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
    assert prefix + "patch_triton" not in imported  # Removed upstream.
    assert (prefix + "patch_ascend_ops" in imported) is triton_supported
    assert (prefix + "patch_qwen3_5" in imported) is standard_patches
    assert (prefix + "patch_idex_310" in imported) is not standard_patches
    assert (prefix + "patch_spec_decode_310" in imported) is not standard_patches
    assert prefix + "patch_mamba_utils" in imported


@pytest.mark.parametrize(
    "architecture,argument_type",
    [
        ("Qwen4ExpForCausalLM", str),
        ("Step5ForCausalLM", list),
        ("Glm5NextForCausalLM", tuple),
        ("DeepseekV41ForCausalLM", list),
        ("MiniMaxM3SparseForCausalLM", list),
        ("DSparkMiniMaxDraftModel", list),
        ("HYV4FlashForCausalLM", list),
        ("HYV4FlashVLForConditionalGeneration", list),
    ],
)
def test_model_level_gate_rejects_triton_only_architecture(architecture, argument_type):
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
def test_model_level_gate_allows_native_or_supported_architecture(architecture, triton_supported):
    namespace = load_gate(triton_supported)
    config = SimpleNamespace(
        registry=namespace["test_registry"],
        architecture=architecture,
        hf_config=SimpleNamespace(architectures=[architecture]),
    )

    namespace["validate_model_triton_compatibility"](config)


def test_split_hy4_target_is_rejected_before_import():
    namespace = load_gate(False)
    registry = namespace["test_registry"]
    registry.models["HYV4FlashForCausalLM"] = SimpleNamespace(
        module_name="vllm_ascend.models.hy_v4_flash.native_model",
        class_name="AscendHYV4FlashForCausalLM",
    )
    with pytest.raises(ValueError, match="requires Triton-Ascend.*HYV4FlashForCausalLM"):
        namespace["validate_architectures_triton_compatibility"]("HYV4FlashForCausalLM")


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


@pytest.mark.parametrize("split_hy4_installed", [False, True])
def test_registration_passes_lazy_targets_in_declaration_order(split_hy4_installed):
    models = load_model_registrations()
    declarations = models["MODEL_REGISTRATIONS"]
    calls = []
    registry = SimpleNamespace(register_model=lambda name, target: calls.append((name, target)))
    gate_calls = []
    dfly_configs = {"hy_v4_flash": "upstream.config"}

    def capture_import(name, *args, **kwargs):
        if name == "vllm_ascend.device.triton_gate":
            return SimpleNamespace(install_model_registry_gate=lambda target: gate_calls.append(target))
        assert name == "vllm.v1.worker.gpu.spec_decode"
        return SimpleNamespace(speculator_config=SimpleNamespace(_CONFIG_BY_TARGET_MODEL_TYPE={"dfly": dfly_configs}))

    models["ModelRegistry"] = registry
    models["find_spec"] = lambda _: object() if split_hy4_installed else None
    models["__builtins__"]["__import__"] = capture_import
    models["register_model"]()

    assert gate_calls == [registry]
    expected = [(name, entry.model_path) for name, entry in declarations.items()]
    if split_hy4_installed:
        expected += [
            (name, entry.alternate_model_path) for name, entry in declarations.items() if entry.alternate_model_path
        ]
    assert calls == expected
    assert dfly_configs["hy_v4_flash"] == "vllm_ascend.models.hy_v4_flash.dfly_config.AscendFlashDFlyConfig"
    assert all(isinstance(target, str) for _, target in calls)
    with pytest.raises(TypeError):
        declarations["NewModel"] = next(iter(declarations.values()))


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
    architecture = "Qwen4ExpForCausalLM"
    entries = registry_entries()
    if target_kind == "native-lazy":
        entries[architecture] = SimpleNamespace(module_name="native.model", class_name="NativeModel")
    elif target_kind == "native-eager":
        entries[architecture] = SimpleNamespace(model_cls=type("NativeModel", (), {"__module__": "native.model"}))
    elif target_kind == "blocked-alias":
        entries["NativeAlias"] = entries[architecture]
        architecture = "NativeAlias"

    class Registry(FakeRegistry):
        pass

    entries["Qwen2ForCausalLM"] = SimpleNamespace(module_name="native.model", class_name="NativeModel")
    registry = Registry(entries)
    namespace["install_model_registry_gate"](registry)
    names = ("inspect_model_cls", "_try_inspect_model_cls", "resolve_model_cls", "_try_load_model_cls")
    methods = [getattr(Registry, name) for name in names]
    namespace["install_model_registry_gate"](Registry)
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
        assert registry.inspected == registry.loaded == []
    else:
        namespace["validate_model_triton_compatibility"](config)
        assert registry.inspected == registry.loaded == [architecture]

    for candidates, selected in (
        ([architecture, "Qwen2ForCausalLM"], "Qwen2ForCausalLM" if blocked else architecture),
        (["Qwen2ForCausalLM", architecture], "Qwen2ForCausalLM"),
        (["MissingModel", "Qwen2ForCausalLM", architecture], "Qwen2ForCausalLM"),
    ):
        config.hf_config = SimpleNamespace(architectures=candidates)
        config.architecture = selected
        namespace["validate_model_triton_compatibility"](config)
        for lookup in (registry.inspect_model_cls, registry.resolve_model_cls):
            assert lookup(candidates, config)[1] == selected
            with pytest.raises(ValueError, match="No model could be selected"):
                lookup(["MissingModel"], config)
    if blocked:
        assert architecture not in registry.inspected + registry.loaded
