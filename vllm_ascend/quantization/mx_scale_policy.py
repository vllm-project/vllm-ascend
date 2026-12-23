# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model- and checkpoint-supplied MX quantization scale policy types.

Keep this module free of ``torch_npu`` and model-layer imports so model
classes, worker patches, quantization configs, and CPU unit tests can share
the policy contract without circular or device dependencies.

Resolution scope note: during ``initialize_model``, an active ``ContextVar``
scopes the policy to the exact model class being constructed (isolating target
and draft/MTP models that share a ``quant_config``). Post-init runtime lookups
outside ``initialize_model`` (such as forward-context construction and token
dispatch) resolve statelessly from ``vllm_config.model_config`` via vLLM's
cached ``get_model_architecture`` lookup, which assumes draft/MTP runtime paths
share the target model's policy unless an explicit ``quant_config`` override is
provided.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from functools import wraps
from inspect import signature
from typing import Any

from vllm_ascend.device.hardware_profile import HardwareCapability

logger = logging.getLogger(__name__)


class DynamicMXQuantScaleAlg(IntEnum):
    MAX_EXPONENT = 0
    CEIL = 1
    FP4_CEIL = 2


@dataclass(frozen=True)
class MXQuantScalePolicy:
    """Separate MX quantization scale choices for FP8, FP4, and MC2 paths.

    ``fp8_scale_alg`` selects the ``DynamicMxQuantV3`` scale algorithm for FP8
    weight requantization, explicit norm+quant fusion, and FP8 dynamic
    activation quantization.
    ``fp4_scale_alg`` separately selects the scale algorithm for packed MXFP4
    (``float4_e2m1fn_x2``) activation quantization; when omitted (``None``),
    ``fp8_scale_alg == CEIL`` maps to ``FP4_CEIL`` and other values pass
    through.
    ``mc2_scale_alg`` separately selects the MC2 expert-parallel dispatch and
    combine policy (``CEIL`` switches MC2 dispatch to explicit pre-dispatch
    ``scale_alg=1`` quantization and BF16 combine instead of inline MXFP8
    communication quantization).
    ``required_capability`` optionally gates non-default scale choices behind
    an additional ``HardwareCapability`` (beyond
    ``DYNAMIC_MX_QUANT_SCALE_ALG_ONE``) so model-specific policies only
    activate on verified hardware profiles.
    """

    fp8_scale_alg: DynamicMXQuantScaleAlg = DynamicMXQuantScaleAlg.MAX_EXPONENT
    mc2_scale_alg: DynamicMXQuantScaleAlg = DynamicMXQuantScaleAlg.MAX_EXPONENT
    fp4_scale_alg: DynamicMXQuantScaleAlg | None = None
    required_capability: HardwareCapability | None = None

    def __post_init__(self) -> None:
        fp8_alg = DynamicMXQuantScaleAlg(self.fp8_scale_alg)
        mc2_alg = DynamicMXQuantScaleAlg(self.mc2_scale_alg)
        if self.fp4_scale_alg is None:
            fp4_alg = DynamicMXQuantScaleAlg.FP4_CEIL if fp8_alg == DynamicMXQuantScaleAlg.CEIL else fp8_alg
        else:
            fp4_alg = DynamicMXQuantScaleAlg(self.fp4_scale_alg)
            if fp4_alg == DynamicMXQuantScaleAlg.CEIL:
                fp4_alg = DynamicMXQuantScaleAlg.FP4_CEIL
        if self.required_capability is not None and not isinstance(self.required_capability, HardwareCapability):
            cap_type = type(self.required_capability).__name__
            raise TypeError(f"required_capability must be a HardwareCapability or None, got {cap_type}")
        object.__setattr__(self, "fp8_scale_alg", fp8_alg)
        object.__setattr__(self, "mc2_scale_alg", mc2_alg)
        object.__setattr__(self, "fp4_scale_alg", fp4_alg)


DEFAULT_MX_QUANT_SCALE_POLICY = MXQuantScalePolicy()

# Scoped to the model currently being constructed by ``initialize_model`` so
# target and draft models never leak model-owned defaults across a shared
# ``quant_config`` instance.
_ACTIVE_INIT_MODEL_POLICY: ContextVar[MXQuantScalePolicy | None] = ContextVar(
    "_vllm_ascend_active_init_mx_quant_scale_policy",
    default=None,
)


def extract_mx_quant_scale_policy(provider: Any) -> MXQuantScalePolicy | None:
    """Return an explicit ``MXQuantScalePolicy`` from a quant config, model
    class, or model config, ignoring unset or mock attributes."""
    if provider is None:
        return None
    policy = getattr(provider, "mx_quant_scale_policy", None)
    if isinstance(policy, MXQuantScalePolicy):
        return policy
    return None


def get_active_init_mx_quant_scale_policy() -> MXQuantScalePolicy | None:
    return _ACTIVE_INIT_MODEL_POLICY.get()


def resolve_model_mx_quant_scale_policy(model_config: Any) -> MXQuantScalePolicy | None:
    """Statelessly resolve a model class's ``mx_quant_scale_policy`` for
    ``model_config`` without mutating ``quant_config`` or ``ModelConfig``."""
    if model_config is None:
        return None
    direct_policy = extract_mx_quant_scale_policy(model_config)
    if direct_policy is not None:
        return direct_policy
    try:
        import vllm.model_executor.model_loader.utils as loader_utils

        model_class, _ = loader_utils.get_model_architecture(model_config)
    except (AttributeError, ImportError, TypeError, ValueError) as exc:
        logger.debug("Skipping model-class MX scale policy lookup for %r: %s", model_config, exc)
        return None
    return extract_mx_quant_scale_policy(model_class)


_PATCH_MARKER = "_vllm_ascend_mx_quant_policy_patched"
_LOADER_MODULE_PREFIXES = (
    "vllm.model_executor.model_loader.",
    "vllm_ascend.model_loader.",
)


def patch_initialize_model_mx_quant_policy() -> None:
    """Wrap vLLM's ``initialize_model`` so each loaded model class's
    ``mx_quant_scale_policy`` is scoped to its own construction without
    mutating shared ``quant_config`` or ``ModelConfig`` objects."""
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
            model_policy = extract_mx_quant_scale_policy(model_class)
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
        if mod_name.startswith(_LOADER_MODULE_PREFIXES) and getattr(mod, "initialize_model", None) is original:
            mod.initialize_model = _initialize_model
