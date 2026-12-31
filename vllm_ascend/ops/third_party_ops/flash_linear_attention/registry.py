# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative registry of vendored FLA entries consumed by vllm-ascend.

vllm-ascend intentionally targets the vLLM-vendored copy at
``vllm.third_party.flash_linear_attention`` rather than the standalone ``fla``
distribution. This registry centralizes the symbols that cross that boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..common.registry import BaseOpSpec, BaseRegistry

PACKAGE = "vllm.third_party.flash_linear_attention"
OPS_MODULE = f"{PACKAGE}.ops"


@dataclass(frozen=True)
class FlashLinearAttentionEntry(BaseOpSpec):
    """One managed symbol or module from the vendored FLA package."""

    module: str
    attr: str | None = None


OP_SPECS: tuple[FlashLinearAttentionEntry, ...] = (
    FlashLinearAttentionEntry(
        "fused_recurrent_gated_delta_rule",
        "gdn",
        f"{OPS_MODULE}.fused_recurrent",
        "fused_recurrent_gated_delta_rule",
    ),
    FlashLinearAttentionEntry("l2norm_fwd", "normalization", f"{OPS_MODULE}.l2norm", "l2norm_fwd"),
    FlashLinearAttentionEntry("fused_rms_norm_gated", "normalization", f"{OPS_MODULE}.kda", "FusedRMSNormGated"),
    FlashLinearAttentionEntry("layernorm_fn", "normalization", f"{OPS_MODULE}.layernorm_guard", "layernorm_fn"),
    FlashLinearAttentionEntry("suppress_level", "config", f"{OPS_MODULE}.utils", "SUPPRESS_LEVEL"),
    FlashLinearAttentionEntry("prepare_lens", "index", f"{OPS_MODULE}.index", "prepare_lens"),
    FlashLinearAttentionEntry("tensor_cache", "utility", f"{OPS_MODULE}.utils", "tensor_cache"),
    FlashLinearAttentionEntry("index_module", "index", f"{OPS_MODULE}.index"),
)


class FlashLinearAttentionRegistry(BaseRegistry[FlashLinearAttentionEntry]):
    """Validate entries that target the vendored flash-linear-attention tree."""

    def _validate_spec(self, spec: FlashLinearAttentionEntry) -> None:
        super()._validate_spec(spec)
        self._validate_module(spec, spec.module, OPS_MODULE)
        self._validate_attr(spec, spec.attr)


_registry = FlashLinearAttentionRegistry(OP_SPECS, package=PACKAGE, display_name="FLA")


def get_spec(name: str) -> FlashLinearAttentionEntry | None:
    """Return the spec for ``name`` or ``None`` when it is not registered."""
    return _registry.get_spec(name)


def operator_names() -> frozenset[str]:
    """Return all managed FLA entry names."""
    return _registry.operator_names()
