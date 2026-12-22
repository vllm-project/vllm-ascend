# SPDX-License-Identifier: Apache-2.0
"""Local KV page transforms for Mooncake V2."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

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

    @abstractmethod
    def layouts(self, spec: Any, producer: bool) -> tuple[tuple[Plane, ...], tuple[Plane, ...]] | None:
        """Return source and target layouts, or None for passthrough layers."""

    @abstractmethod
    def convert(self, *parts: torch.Tensor) -> torch.Tensor:
        """Convert a batch of token rows to one packed destination plane."""


def create_transform(name: str) -> KVTransform:
    # Keep quantizers and device operators out of ordinary worker startup.
    from .sfa import BF16ToC8, BF16ToTQ4, C8ToTQ4

    registry: dict[str, type[KVTransform]] = {"c8_to_tq4": C8ToTQ4, "bf16_to_tq4": BF16ToTQ4, "bf16_to_c8": BF16ToC8}
    if not isinstance(name, str) or name not in registry:
        raise ValueError(f"Unknown Mooncake kv_transform {name!r}, expected one of {sorted(registry)}")
    return registry[name]()
