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

# These model implementations currently import Triton-only operators during
# model-module import and do not provide a 310P native implementation.
TRITON_ONLY_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
        "Step5ForCausalLM",
        "Step5ForConditionalGeneration",
        "Step5MTP",
        "Glm5NextForCausalLM",
        "Glm5NextForConditionalGeneration",
        "Glm5NextMTPModel",
        "DeepseekV41ForCausalLM",
        "DeepseekV41ForConditionalGeneration",
        "DeepseekV41DSparkModel",
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    }
)


def _unsupported_architectures(architectures: Iterable[str] | str) -> tuple[str, ...]:
    if get_current_hardware_profile().supports(HardwareCapability.TRITON_KERNELS):
        return ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    return tuple(
        dict.fromkeys(
            architecture
            for architecture in architectures
            if isinstance(architecture, str) and architecture in TRITON_ONLY_ARCHITECTURES
        )
    )


def validate_architectures_triton_compatibility(architectures: Iterable[str] | str) -> None:
    """Reject Triton-only architectures before the lazy registry imports them."""
    unsupported = _unsupported_architectures(architectures)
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
    per-candidate inspection method at platform registration time so Triton-only
    modules cannot reach their module-level imports on unsupported hardware.
    The outer lookup retains upstream's ordered selection, normalization and
    backend fallbacks; it only translates an exhausted lookup's error.
    Model registration also installs this gate for callers constructing a
    ``ModelConfig`` directly without going through ``EngineArgs``.
    Remove this wrapper when vLLM's inspection path invokes the platform's
    ``verify_model_arch`` hook before importing a lazy model.
    """
    registry_type: Any = registry if isinstance(registry, type) else type(registry)
    original = registry_type.inspect_model_cls
    if getattr(original, "_ascend_triton_gate", False) is True:
        return

    original_try_inspect = registry_type._try_inspect_model_cls

    @wraps(original_try_inspect)
    def try_inspect_model_cls(self, architecture):
        if _unsupported_architectures((architecture,)):
            return None
        return original_try_inspect(self, architecture)

    @wraps(original)
    def inspect_model_cls(self, architectures, model_config):
        try:
            return original(self, architectures, model_config)
        except ValueError:
            values = (architectures,) if isinstance(architectures, str) else architectures
            validate_architectures_triton_compatibility(values)
            raise

    inspect_model_cls._ascend_triton_gate = True  # type: ignore[attr-defined]
    registry_type._try_inspect_model_cls = try_inspect_model_cls
    registry_type.inspect_model_cls = inspect_model_cls


def validate_model_triton_compatibility(model_config) -> None:
    """Validate the architecture actually selected by a built ModelConfig.

    Hardware capability is intentionally checked here rather than package
    availability. An installed ``triton`` wheel cannot enable Triton-Ascend
    on 310P, and the error points users at a model path that can run there.
    """
    validate_architectures_triton_compatibility((model_config.architecture,))
