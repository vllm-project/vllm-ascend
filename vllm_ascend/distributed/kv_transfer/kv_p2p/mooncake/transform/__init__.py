# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Local KV page transforms for Mooncake V2."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import torch


@dataclass(frozen=True)
class Plane:
    """One contiguous component per token in a kernel page."""

    width: int
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return self.width * self.dtype.itemsize


class KVTransform(ABC):
    """Per-worker conversion. The worker owns memory, scheduling and transport."""

    mode: ClassVar[str] = ""

    @abstractmethod
    def layouts(self, spec: Any, producer: bool) -> tuple[tuple[Plane, ...], tuple[Plane, ...]] | None:
        """Return source and target layouts, or None for passthrough layers."""

    def convert(self, *parts: torch.Tensor) -> torch.Tensor:
        """Convert a batch of token rows to one packed destination plane."""
        raise NotImplementedError


class FusedPullTransform(KVTransform):
    """A local D-side writer. No transport handles or peer addresses."""

    scratch_bytes: ClassVar[int] = 0  # per input row

    @abstractmethod
    def bind_target(self, caches: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Validate the local views and return the kernel's output alias."""

    @abstractmethod
    def convert_into(
        self, *parts: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, scratch: torch.Tensor
    ) -> None:
        """Enqueue writes on the caller's stream. All temporary views are borrowed."""


def create_transform(name: str) -> KVTransform | None:
    """Build a registered transform; importing SFA lazily keeps quantizers out of startup."""
    if not isinstance(name, str) or not name:
        return None
    from .kv_converters import TRANSFORMS

    factory = TRANSFORMS.get(name)
    if factory is None:
        return None
    if issubclass(factory, FusedPullTransform):
        raise ValueError(f"{name} requires a Pull profile with mapped slots")
    return factory()
