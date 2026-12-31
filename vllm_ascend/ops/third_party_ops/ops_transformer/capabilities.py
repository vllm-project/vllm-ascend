# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Central capability probes for version-gated CANN ops-transformer operators.

An operator's signature or registered contract evolves across CANN builds. The
registry names the features an operator gates on, and this module owns the
probe that answers whether the installed binding exposes one.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from . import loader

FeatureProbe = Callable[[Any], bool]

_MIXED_INT_SHARED_REQUIRED = frozenset(
    {
        "shared_l1_weights",
        "shared_l2_weights",
        "shared_l1_weights_sf",
        "shared_l2_weights_sf",
        "shared_expert_quant_out_dtype",
        "shared_weight1_type",
        "shared_weight2_type",
    }
)


def _probe_return_choice(op: Any) -> bool:
    """Whether the fused TopK keyword was added to the index-score operator."""
    return "return_choice" in inspect.signature(op).parameters


def _probe_mixed_int_shared(op: Any) -> bool:
    """Whether MegaMoE accepts INT4 routed and INT8 shared weights independently."""
    parameters = inspect.signature(op).parameters
    keyword_parameters = {
        name
        for name, parameter in parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return _MIXED_INT_SHARED_REQUIRED.issubset(keyword_parameters)


_FEATURE_PROBES: dict[str, FeatureProbe] = {
    "return_choice": _probe_return_choice,
    "mixed_int_shared": _probe_mixed_int_shared,
}


def feature_names() -> frozenset[str]:
    """Return the names of all registered capability probes."""
    return frozenset(_FEATURE_PROBES)


def supports(op: Any, feature: str) -> bool:
    """Return whether a resolved operator binding supports ``feature``."""
    try:
        probe = _FEATURE_PROBES[feature]
    except KeyError as exc:
        raise ValueError(f"unknown ops-transformer feature '{feature}'") from exc
    try:
        return bool(probe(op))
    except Exception:  # noqa: BLE001 -- optional toolchain, probing must not raise
        return False


def supports_operator(name: str, feature: str) -> bool:
    """Resolve ``name`` and report whether it supports ``feature``.

    Unavailable packages, missing symbols, and broken optional toolchains all
    report ``False``; callers use this to select a fallback implementation.
    """
    try:
        op = loader.resolve(name)
    except Exception:  # noqa: BLE001 -- optional toolchain, any failure -> unsupported
        return False
    return supports(op, feature)
