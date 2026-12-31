# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative registry of the ``fla_npu`` AscendC operators used here.

The public package exports several convolution, GDN, and KDA entry points from
``fla_npu.ops.ascendc``. Keeping their names and groups here gives callers one
inventory and one lazy-resolution path.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..common.registry import BaseOpSpec, BaseRegistry

PACKAGE = "fla_npu"
ASCENDC_MODULE = f"{PACKAGE}.ops.ascendc"


@dataclass(frozen=True)
class FlaNpuOpSpec(BaseOpSpec):
    """One managed AscendC entry point from ``fla_npu``."""

    attr: str
    module: str = ASCENDC_MODULE


OP_SPECS: tuple[FlaNpuOpSpec, ...] = (
    FlaNpuOpSpec("causal_conv1d_fn", "conv", "causal_conv1d_fn"),
    FlaNpuOpSpec("causal_conv1d_update", "conv", "causal_conv1d_update"),
    FlaNpuOpSpec("recurrent_gated_delta_rule", "gdn", "recurrent_gated_delta_rule"),
    FlaNpuOpSpec("chunk_gated_delta_rule_fwd", "gdn", "chunk_gated_delta_rule_fwd"),
    FlaNpuOpSpec("chunk_kda_fwd", "kda", "chunk_kda_fwd"),
    FlaNpuOpSpec("recurrent_kda", "kda", "recurrent_kda"),
)


class FlaNpuRegistry(BaseRegistry[FlaNpuOpSpec]):
    """Validate the fla_npu AscendC inventory."""

    def _validate_spec(self, spec: FlaNpuOpSpec) -> None:
        super()._validate_spec(spec)
        if spec.module != ASCENDC_MODULE:
            raise ValueError(f"fla_npu operator '{spec.name}' has unexpected module '{spec.module}'")
        self._validate_attr(spec, spec.attr, required=True)


_registry = FlaNpuRegistry(OP_SPECS, package=PACKAGE, display_name="fla_npu")


def get_spec(name: str) -> FlaNpuOpSpec | None:
    """Return the spec for ``name`` or ``None`` when it is not registered."""
    return _registry.get_spec(name)


def operator_names() -> frozenset[str]:
    """Return all managed ``fla_npu`` operator names."""
    return _registry.operator_names()
