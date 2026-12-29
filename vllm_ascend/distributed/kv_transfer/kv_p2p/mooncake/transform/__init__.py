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

    @abstractmethod
    def convert(self, *parts: torch.Tensor) -> torch.Tensor:
        """Convert a batch of token rows to one packed destination plane."""


def create_transform(name: str) -> KVTransform | None:
    """Build a registered transform; importing SFA lazily keeps quantizers out of startup."""
    if not isinstance(name, str) or not name:
        return None
    from .kv_converters import TRANSFORMS

    factory = TRANSFORMS.get(name)
    return factory() if factory is not None else None
