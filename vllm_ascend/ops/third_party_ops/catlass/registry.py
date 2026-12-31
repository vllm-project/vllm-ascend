# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative registry of CATLASS modules consumed by vllm-ascend."""

from __future__ import annotations

from dataclasses import dataclass

from ..common.registry import BaseOpSpec, BaseRegistry

PACKAGE = "catlass"
TLA_MODULE = f"{PACKAGE}.tla"


@dataclass(frozen=True)
class CatlassEntry(BaseOpSpec):
    """One managed CATLASS module or symbol."""

    module: str
    attr: str | None = None


OP_SPECS: tuple[CatlassEntry, ...] = (CatlassEntry("tla", "dsl", TLA_MODULE),)


class CatlassRegistry(BaseRegistry[CatlassEntry]):
    """Validate the CATLASS entries consumed by vLLM."""

    def _validate_spec(self, spec: CatlassEntry) -> None:
        super()._validate_spec(spec)
        self._validate_module(spec, spec.module, self.package)
        self._validate_attr(spec, spec.attr)


_registry = CatlassRegistry(OP_SPECS, package=PACKAGE, display_name="CATLASS")


def get_spec(name: str) -> CatlassEntry | None:
    """Return the spec for ``name`` or ``None`` when it is not registered."""
    return _registry.get_spec(name)


def operator_names() -> frozenset[str]:
    """Return all managed CATLASS entry names."""
    return _registry.operator_names()
