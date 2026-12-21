# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Model-level validation for Triton-only Ascend implementations.

Some OOT model modules import Triton kernels while the module is imported.
Those models cannot be made safe by an operator-level dispatch check: on 310P
the import itself must be rejected before vLLM resolves the model class.
"""

from collections.abc import Iterable
from functools import wraps
from typing import Any

from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)


def _unsupported_architectures(architectures: Iterable[str] | str, registry=None) -> tuple[str, ...]:
    if get_current_hardware_profile().supports(HardwareCapability.TRITON_KERNELS):
        return ()
    # Read the active target without importing its module. Architecture names
    # alone are insufficient: model_class_overrides can replace an OOT target.
    from vllm_ascend.models import MODEL_REGISTRATIONS, ModelRegistry

    if registry is None:
        registry = ModelRegistry
    triton_targets = {
        path
        for entry in MODEL_REGISTRATIONS.values()
        if entry.requires_triton
        for path in (entry.model_path, entry.alternate_model_path)
        if path is not None
    }
    if isinstance(architectures, str):
        architectures = (architectures,)
    unsupported = []
    for architecture in architectures:
        if not isinstance(architecture, str):
            continue
        entry = registry.models.get(architecture)
        if entry is None:
            continue
        module_name = getattr(entry, "module_name", None)
        class_name = getattr(entry, "class_name", None)
        if module_name is None or class_name is None:
            model_cls = getattr(entry, "model_cls", None)
            module_name = getattr(model_cls, "__module__", None)
            class_name = getattr(model_cls, "__name__", None)
        if f"{module_name}:{class_name}" in triton_targets:
            unsupported.append(architecture)
    return tuple(dict.fromkeys(unsupported))


def validate_architectures_triton_compatibility(architectures: Iterable[str] | str, registry=None) -> None:
    """Reject Triton-only architectures before the lazy registry imports them."""
    unsupported = _unsupported_architectures(architectures, registry)
    if not unsupported:
        return

    models = ", ".join(unsupported)
    raise ValueError(
        "The selected model requires Triton-Ascend, but the current hardware "
        "does not support Triton kernels (including 310P). "
        f"Unsupported architecture(s): {models}. Select a model with a native "
        "310P implementation or run this model on A2/A3/A5 hardware."
    )


def install_model_registry_gate(registry) -> None:
    """Gate vLLM's lazy model registry before it imports a model module.

    ``ModelConfig`` may inspect the registry while it is being constructed,
    before ``NPUPlatform.check_and_update_config`` runs.  Wrap the registry's
    per-candidate inspection and loading methods at registration time so blocked
    modules cannot reach their module-level imports on unsupported hardware.
    The outer lookup retains upstream's ordered selection, normalization and
    backend fallbacks; it only translates an exhausted lookup's error.
    Model registration also installs this gate for callers constructing a
    ``ModelConfig`` directly without going through ``EngineArgs``.
    Remove these wrappers when both upstream paths invoke a platform eligibility
    hook before importing a lazy model.
    """
    registry_type: Any = registry if isinstance(registry, type) else type(registry)

    def wrap_candidate(original):
        @wraps(original)
        def candidate(self, architecture):
            if _unsupported_architectures((architecture,), self):
                return None
            return original(self, architecture)

        candidate._ascend_triton_gate = True  # type: ignore[attr-defined]
        return candidate

    def wrap_lookup(original):
        @wraps(original)
        def lookup(self, architectures, model_config):
            try:
                return original(self, architectures, model_config)
            except ValueError:
                validate_architectures_triton_compatibility(architectures, self)
                raise

        lookup._ascend_triton_gate = True  # type: ignore[attr-defined]
        return lookup

    # Inspection runs in the front end; resolution runs again in each worker
    # from the original HF list. Both must gate before the entry's import hook.
    for name, wrapper in (
        ("_try_inspect_model_cls", wrap_candidate),
        ("_try_load_model_cls", wrap_candidate),
        ("inspect_model_cls", wrap_lookup),
        ("resolve_model_cls", wrap_lookup),
    ):
        original = getattr(registry_type, name)
        if getattr(original, "_ascend_triton_gate", False) is not True:
            setattr(registry_type, name, wrapper(original))


def validate_model_triton_compatibility(model_config) -> None:
    """Validate the architecture actually selected by a built ModelConfig.

    Hardware capability is intentionally checked here rather than package
    availability. An installed ``triton`` wheel cannot enable Triton-Ascend
    on 310P, and the error points users at a model path that can run there.
    """
    validate_architectures_triton_compatibility((model_config.architecture,), model_config.registry)
