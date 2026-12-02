# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model- and checkpoint-supplied MX quantization scale policy types.

Keep this module free of ``torch_npu`` and model-layer imports so model
classes, worker patches, quantization configs, and CPU unit tests can share
the policy contract without circular or device dependencies.
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from functools import wraps
from inspect import signature
from typing import Any
from weakref import WeakKeyDictionary


class DynamicMXQuantScaleAlg(IntEnum):
    MAX_EXPONENT = 0
    CEIL = 1


@dataclass(frozen=True)
class MXQuantScalePolicy:
    """Separate MX quantization scale choices for FP8 and MC2 paths.

    ``fp8_scale_alg`` selects the ``DynamicMxQuantV3`` scale algorithm for FP8
    weight requantization and FP8 dynamic activation quantization.
    ``mc2_scale_alg`` separately selects the MC2 expert-parallel dispatch and
    combine policy (``CEIL`` switches MC2 dispatch to explicit pre-dispatch
    ``scale_alg=1`` quantization and BF16 combine instead of inline MXFP8
    communication quantization).
    """

    fp8_scale_alg: DynamicMXQuantScaleAlg = DynamicMXQuantScaleAlg.MAX_EXPONENT
    mc2_scale_alg: DynamicMXQuantScaleAlg = DynamicMXQuantScaleAlg.MAX_EXPONENT

    def __post_init__(self) -> None:
        object.__setattr__(self, "fp8_scale_alg", DynamicMXQuantScaleAlg(self.fp8_scale_alg))
        object.__setattr__(self, "mc2_scale_alg", DynamicMXQuantScaleAlg(self.mc2_scale_alg))


DEFAULT_MX_QUANT_SCALE_POLICY = MXQuantScalePolicy()

# Scoped to the model currently being constructed by ``initialize_model`` so
# target and draft models never leak model-owned defaults across a shared
# ``quant_config`` instance.
_ACTIVE_INIT_MODEL_POLICY: ContextVar[MXQuantScalePolicy | None] = ContextVar(
    "_vllm_ascend_active_init_mx_quant_scale_policy",
    default=None,
)

# Non-mutating weak map from each model's ``ModelConfig`` to its model-owned
# policy (avoids mutating frozen config objects; non-weakrefable mutable
# objects such as ``SimpleNamespace`` fall back to a private attribute).
_BOUND_MODEL_POLICIES: WeakKeyDictionary[Any, MXQuantScalePolicy] = WeakKeyDictionary()
_BOUND_MODEL_POLICY_ATTR = "_vllm_ascend_bound_mx_quant_scale_policy"


def extract_mx_quant_scale_policy(provider: Any) -> MXQuantScalePolicy | None:
    """Return an explicit ``MXQuantScalePolicy`` from a quant config, model
    class, or model config, ignoring unset or mock attributes."""
    if provider is None:
        return None
    policy = getattr(provider, "mx_quant_scale_policy", None)
    if isinstance(policy, MXQuantScalePolicy):
        return policy
    return None


def bind_model_mx_quant_scale_policy(model_config: Any, model_class: type[Any]) -> MXQuantScalePolicy | None:
    """Record ``model_class.mx_quant_scale_policy`` for ``model_config``
    without mutating ``quant_config`` or frozen config objects."""
    model_policy = extract_mx_quant_scale_policy(model_class)
    if model_config is None:
        return model_policy
    try:
        if model_policy is not None:
            _BOUND_MODEL_POLICIES[model_config] = model_policy
        else:
            _BOUND_MODEL_POLICIES.pop(model_config, None)
    except TypeError:
        try:
            if model_policy is not None:
                setattr(model_config, _BOUND_MODEL_POLICY_ATTR, model_policy)
            elif hasattr(model_config, _BOUND_MODEL_POLICY_ATTR):
                delattr(model_config, _BOUND_MODEL_POLICY_ATTR)
        except (AttributeError, TypeError):
            pass
    return model_policy


def get_active_init_mx_quant_scale_policy() -> MXQuantScalePolicy | None:
    return _ACTIVE_INIT_MODEL_POLICY.get()


def get_bound_mx_quant_scale_policy(model_config: Any) -> MXQuantScalePolicy | None:
    if model_config is None:
        return None
    try:
        bound = _BOUND_MODEL_POLICIES.get(model_config)
    except TypeError:
        bound = None
    if bound is not None:
        return bound
    private_bound = getattr(model_config, _BOUND_MODEL_POLICY_ATTR, None)
    if isinstance(private_bound, MXQuantScalePolicy):
        return private_bound
    return extract_mx_quant_scale_policy(model_config)


_PATCH_MARKER = "_vllm_ascend_mx_quant_policy_patched"


def patch_initialize_model_mx_quant_policy() -> None:
    """Wrap vLLM's ``initialize_model`` so each loaded model class's
    ``mx_quant_scale_policy`` is scoped to its own construction and bound to
    its ``ModelConfig``, without mutating shared ``quant_config`` objects."""
    import vllm.model_executor.model_loader.base_loader as base_loader
    import vllm.model_executor.model_loader.utils as loader_utils

    original = loader_utils.initialize_model
    if getattr(original, _PATCH_MARKER, False):
        return

    init_signature = signature(original)

    @wraps(original)
    def _initialize_model(*args, **kwargs):
        bound = init_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        vllm_config = bound.arguments["vllm_config"]
        model_config = bound.arguments.get("model_config") or getattr(vllm_config, "model_config", None)
        model_class = bound.arguments.get("model_class")

        if getattr(vllm_config, "quant_config", None) is None:
            active_policy = DEFAULT_MX_QUANT_SCALE_POLICY
        else:
            if model_class is None and model_config is not None:
                model_class, _ = loader_utils.get_model_architecture(model_config)
            model_policy = bind_model_mx_quant_scale_policy(model_config, model_class) if model_class else None
            active_policy = model_policy if model_policy is not None else DEFAULT_MX_QUANT_SCALE_POLICY

        token = _ACTIVE_INIT_MODEL_POLICY.set(active_policy)
        try:
            return original(*args, **kwargs)
        finally:
            _ACTIVE_INIT_MODEL_POLICY.reset(token)

    setattr(_initialize_model, _PATCH_MARKER, True)
    loader_utils.initialize_model = _initialize_model
    if getattr(base_loader, "initialize_model", None) is original:
        base_loader.initialize_model = _initialize_model
    for mod_name, mod in list(sys.modules.items()):
        if (
            mod_name.startswith("vllm.model_executor.model_loader.")
            and getattr(mod, "initialize_model", None) is original
        ):
            mod.initialize_model = _initialize_model
