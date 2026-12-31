# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-specific resolution policies for FlashInfer entry points."""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from importlib import import_module
from typing import Any

from .. import catlass
from ..catlass.errors import CatlassUnavailableError
from .errors import FlashInferUnavailableError
from .registry import FlashInferOpSpec


def _import_cached(module_name: str) -> Any:
    module = sys.modules.get(module_name)
    if module is not None:
        return module
    return import_module(module_name)


def _resolve_dsl_full_miss_fused(spec: FlashInferOpSpec, public_op: Any) -> Callable:
    """Use the graph-capturable DSL launch behind the public GLM operator."""
    del public_op
    for requirement in spec.requirements:
        try:
            if requirement == catlass.TLA_MODULE:
                catlass.require("tla")
            else:
                _import_cached(requirement)
        except (CatlassUnavailableError, ImportError, OSError) as exc:
            raise FlashInferUnavailableError(
                f"operator '{spec.name}' requires '{requirement}', which is unavailable.",
                op=spec.name,
                reason="missing_dependency",
            ) from exc

    try:
        config = _import_cached("flashinfer.config")
        if config.jit_disabled():
            raise FlashInferUnavailableError(
                f"operator '{spec.name}' requires FlashInfer JIT support.",
                op=spec.name,
                reason="missing_feature",
            )
        kernels = _import_cached("flashinfer.catlass_dsl.models.glm_v5.mixed_qsfa_gather.kernels")
        kernel = kernels.run_full_miss_fused
    except FlashInferUnavailableError:
        raise
    except (ImportError, AttributeError, OSError) as exc:
        raise FlashInferUnavailableError(
            f"operator '{spec.name}' has no available DSL launch: {exc}",
            op=spec.name,
            reason="missing_feature",
        ) from exc

    if not callable(kernel):
        raise FlashInferUnavailableError(
            f"operator '{spec.name}' resolved a non-callable DSL launch.",
            op=spec.name,
            reason="missing_operator",
        )
    return kernel


_POLICY_RESOLVERS: dict[str, Callable[[FlashInferOpSpec, Any], Callable]] = {
    "dsl_full_miss_fused": _resolve_dsl_full_miss_fused,
}


def resolve(spec: FlashInferOpSpec, public_op: Any) -> Any:
    """Apply a registered policy to the resolved public FlashInfer entry."""
    if spec.policy is None:
        return public_op
    try:
        resolver = _POLICY_RESOLVERS[spec.policy]
    except KeyError as exc:
        raise ValueError(f"unknown FlashInfer resolver policy '{spec.policy}'") from exc
    return resolver(spec, public_op)


def pin_capture_safe_kernel(require: Callable[[str], Any], name: str) -> Callable:
    """Pin the unique capture-safe Ascend C kernel for one FlashInfer operator."""
    op = require(name)
    runtime = _import_cached("flashinfer.runtime")
    Backend = runtime.Backend
    GraphCapability = runtime.GraphCapability
    current_hardware = runtime.current_hardware
    get_global_registry = runtime.get_global_registry

    try:
        soc = current_hardware().soc_model
        kernel_ids = [
            descriptor.kernel_id
            for descriptor in get_global_registry().descriptors(name)
            if descriptor.backend == Backend.ASCENDC
            and descriptor.target_soc == soc
            and descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
            and not descriptor.graph_param_updates
        ]
    except (AttributeError, KeyError) as exc:
        raise ValueError("Missing FlashInfer kernel metadata") from exc
    if len(kernel_ids) != 1:
        raise ValueError(f"Expected one capture-safe kernel for {name!r} on {soc}, found {len(kernel_ids)}")
    return partial(op, kernel_id=kernel_ids[0])
