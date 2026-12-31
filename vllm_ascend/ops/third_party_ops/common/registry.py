# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared declarative registry primitives for managed third-party operators."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar


@dataclass(frozen=True)
class BaseOpSpec:
    """Fields common to every managed third-party operator entry."""

    name: str
    group: str


SpecT = TypeVar("SpecT", bound=BaseOpSpec)


class BaseRegistry(Generic[SpecT]):
    """Validate and index a package's declarative operator inventory.

    Package-specific registries override ``_validate_spec`` and
    ``_validate_registry`` only for constraints that are unique to their
    external library. Duplicate detection, lookup, and inventory APIs remain
    shared.
    """

    def __init__(
        self,
        specs: Iterable[SpecT],
        *,
        package: str,
        display_name: str,
    ) -> None:
        self.package = package
        self.display_name = display_name
        self._specs = tuple(specs)
        self._specs_by_name: dict[str, SpecT] = {}
        for spec in self._specs:
            self._validate_spec(spec)
            self._specs_by_name[spec.name] = spec
        self._validate_registry()

    def _validate_spec(self, spec: SpecT) -> None:
        if not spec.name or not spec.group:
            raise ValueError(f"{self.display_name} entry must declare a name and group")
        if spec.name in self._specs_by_name:
            raise ValueError(f"duplicate {self.display_name} entry '{spec.name}'")

    def _validate_registry(self) -> None:
        """Validate cross-entry constraints after all specs are indexed."""

    def _validate_module(self, spec: SpecT, module: str, allowed_root: str) -> None:
        if module != allowed_root and not module.startswith(f"{allowed_root}."):
            raise ValueError(f"{self.display_name} entry '{spec.name}' has invalid module '{module}'")

    def _validate_attr(self, spec: SpecT, attr: str | None, *, required: bool = False) -> None:
        if attr is None:
            if required:
                raise ValueError(f"{self.display_name} entry '{spec.name}' must declare an attribute")
            return
        if not attr or "." in attr:
            raise ValueError(f"{self.display_name} entry '{spec.name}' has invalid attribute '{attr}'")

    def _validate_companions(self) -> None:
        for spec in self._specs:
            companion_name = getattr(spec, "companion", None)
            if companion_name is None:
                continue
            companion = self._specs_by_name.get(companion_name)
            if companion is None or getattr(companion, "companion", None) != spec.name:
                raise ValueError(f"{self.display_name} entry '{spec.name}' has asymmetric companion '{companion_name}'")

    @property
    def specs(self) -> tuple[SpecT, ...]:
        """Return registered specs in declaration order."""
        return self._specs

    def get_spec(self, name: str) -> SpecT | None:
        """Return the spec for ``name`` or ``None`` when it is not registered."""
        return self._specs_by_name.get(name)

    def operator_names(self) -> frozenset[str]:
        """Return all managed entry names."""
        return frozenset(self._specs_by_name)
