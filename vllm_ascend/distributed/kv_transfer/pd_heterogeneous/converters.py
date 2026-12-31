# SPDX-License-Identifier: Apache-2.0
"""Converter registry keyed by the peer/local row format pair."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging import STAGING_ROW_BYTES

_DTYPE_TOKENS = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.int8: "int8",
    torch.float8_e4m3fn: "fp8",
}


def dtype_token(*tensors: torch.Tensor) -> str:
    """Describe one cache's row format, e.g. ``bf16`` or ``int8+fp16``."""
    return "+".join(_DTYPE_TOKENS.get(tensor.dtype, str(tensor.dtype).removeprefix("torch.")) for tensor in tensors)


def parse_convert_key(key: str) -> dict[str, str]:
    """Parse the advertised ``name=token;name=token`` mapping."""
    if not key:
        return {}
    mapping = {}
    for item in key.split(";"):
        name, _, token = item.partition("=")
        mapping[name] = token
    return mapping


class TransferConvert(ABC):
    """Turn staged peer rows into local cache slots."""

    key: ClassVar[str]
    # Staging bytes one source row occupies, across all source components.
    row_bytes: ClassVar[int]

    def __init__(self, max_rows: int) -> None:
        self.max_rows = max_rows

    @abstractmethod
    def staging_components(self) -> tuple[tuple[int, int], ...]:
        """``(byte offset, bytes per row)`` of every source component in a staging buffer."""

    @abstractmethod
    def bind(self, target_cache: Any) -> None:
        """Validate the local target cache and derive the views the kernel writes."""

    @abstractmethod
    def convert(self, staging: torch.Tensor, rows: int, slots: torch.Tensor) -> None:
        """Convert ``rows`` staged rows into the bound target cache at ``slots``."""


CONVERTERS: dict[str, type[TransferConvert]] = {}


def register(key: str) -> Callable[[type[TransferConvert]], type[TransferConvert]]:
    def _register(cls: type[TransferConvert]) -> type[TransferConvert]:
        if cls.row_bytes > STAGING_ROW_BYTES:
            raise ValueError(
                f"Converter {key} needs {cls.row_bytes} staging bytes per row, pool holds {STAGING_ROW_BYTES}"
            )
        cls.key = key
        CONVERTERS[key] = cls
        return cls

    return _register


def get_converter(key: str, max_rows: int) -> TransferConvert | None:
    cls = CONVERTERS.get(key)
    return None if cls is None else cls(max_rows)
