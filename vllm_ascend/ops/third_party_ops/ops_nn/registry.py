# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative registry of the CANN ``cann_ops_nn`` entry points used here.

Every Python export, builder helper, and torch operator consumed by
vllm-ascend is declared once in :data:`OP_SPECS`. New operators only need one
entry here plus their normal compatibility helper in the package facade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..common.registry import BaseOpSpec, BaseRegistry

PACKAGE = "cann_ops_nn"
OpSource = Literal["python", "submodule", "torch"]


@dataclass(frozen=True)
class CannOpsNNEntry(BaseOpSpec):
    """One managed entry point from ``cann_ops_nn``.

    Attributes:
        name: Public name exposed by the ``ops_nn`` facade.
        group: Functional area used by inventory and coverage checks.
        source: Where the entry point lives: a package-top-level Python
            attribute, a Python submodule attribute, or a ``torch.ops`` binding.
        module: Absolute external module that provides the entry point.
        attr: Attribute read from ``module`` (or from ``torch.ops.cann_ops_nn``
            for ``torch`` entries).
    """

    source: OpSource
    module: str
    attr: str


OP_SPECS: tuple[CannOpsNNEntry, ...] = (
    CannOpsNNEntry("union_sparse_gen", "attention", "python", PACKAGE, "union_sparse_gen"),
    CannOpsNNEntry("union_sparse_gen_launch", "attention", "python", PACKAGE, "union_sparse_gen_launch"),
    CannOpsNNEntry(
        "union_sparse_gen_builder",
        "attention",
        "submodule",
        f"{PACKAGE}.ops.index.union_sparse_gen.union_sparse_gen",
        "union_sparse_gen_builder",
    ),
    CannOpsNNEntry("situ_mx_quant", "quant", "python", PACKAGE, "situ_mx_quant"),
    CannOpsNNEntry("turbo_quant", "quant", "torch", PACKAGE, "turbo_quant"),
)


class CannOpsNNRegistry(BaseRegistry[CannOpsNNEntry]):
    """Validate CANN ops-nn entries and their binding sources."""

    def _validate_spec(self, spec: CannOpsNNEntry) -> None:
        super()._validate_spec(spec)
        if spec.source not in {"python", "submodule", "torch"}:
            raise ValueError(f"cann_ops_nn entry '{spec.name}' has unknown source '{spec.source}'")
        self._validate_module(spec, spec.module, self.package)
        self._validate_attr(spec, spec.attr, required=True)
        if spec.source == "submodule" and spec.module == self.package:
            raise ValueError(f"submodule entry '{spec.name}' must declare a submodule path")


_registry = CannOpsNNRegistry(OP_SPECS, package=PACKAGE, display_name="cann_ops_nn")


def get_spec(name: str) -> CannOpsNNEntry | None:
    """Return the spec for ``name`` or ``None`` when it is not registered."""
    return _registry.get_spec(name)


def operator_names() -> frozenset[str]:
    """Return all managed ``cann_ops_nn`` entry-point names."""
    return _registry.operator_names()
