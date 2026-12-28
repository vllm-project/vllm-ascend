# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared single-JITImpl AscendTileLangJitKernel adapter and layout helpers for GDN RecoverSSM."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any, TypeVar

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

from . import PLAN_ROWS, TABLE_ROWS

# Flat dynamic arguments only need representative storage for compilation.
WARMUP_ELEMENTS = 16
# Bound the number of cached device wrappers separately from tensor layout metadata.
DEVICE_CACHE_SIZE = 16
_LAYOUT_CACHE_SIZE = 512

CompileKeyT = TypeVar("CompileKeyT")

_STR_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
}


def torch_dtype_from_name(name: str) -> torch.dtype:
    return _STR_TO_TORCH_DTYPE[name]


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def device_index_for(tensor: torch.Tensor) -> int:
    if tensor.device.index is not None:
        return int(tensor.device.index)
    return int(torch.npu.current_device()) if tensor.device.type == "npu" else 0


@lru_cache(maxsize=_LAYOUT_CACHE_SIZE)
def layout_from_metadata(
    shape: tuple[int, ...], strides: tuple[int, ...], dtype: torch.dtype
) -> tuple[int, tuple[int, ...], str]:
    if any(stride < 0 for stride in strides):
        raise ValueError("negative strides are unsupported")
    span = 0 if 0 in shape else 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    return span, strides, dtype_name(dtype)


def tensor_layout(tensor: torch.Tensor) -> tuple[int, tuple[int, ...], str]:
    return layout_from_metadata(tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)


@lru_cache(maxsize=_LAYOUT_CACHE_SIZE)
def validate_write_layout(shape: tuple[int, ...], strides: tuple[int, ...]) -> None:
    """Allow padded and transposed dense axes, but never broadcast writable pages."""
    span = 1
    for stride, size in sorted(zip(strides, shape)):
        if size > 1:
            if stride < span:
                raise ValueError("GDN writable tensor has overlapping strides")
            span += (size - 1) * stride


def flatten_strided(tensor: torch.Tensor) -> torch.Tensor:
    span, strides, _ = tensor_layout(tensor)
    if tensor.ndim == 1 and strides == (1,):
        return tensor
    return tensor.as_strided((max(span, 1),), (1,))


class _GDNTileLangJitKernel(AscendTileLangJitKernel[CompileKeyT]):
    """Per-worker single-JITImpl AscendTileLangJitKernel."""

    def __init__(self) -> None:
        super().__init__()
        self._jit: Any = None

    @abstractmethod
    def _build_jit(self) -> Any:
        raise NotImplementedError

    def get_warmup_keys(self, keys: Iterable[CompileKeyT]) -> Iterable[CompileKeyT]:
        return keys

    def kernel(self) -> Any:
        if self._jit is None:
            self._jit = self._build_jit()
        return self._jit


class _CommitTableJitKernel(_GDNTileLangJitKernel[CompileKeyT]):
    """Shared launcher & warmup inputs for (state_table, conv_table, page_ids, plan, batch, pages) kernels."""

    def warmup_inputs(self, compile_key: Any) -> dict[str, Any]:
        return {
            "compile_key": compile_key,
            "state_table": make_tilelang_warmup_tensor(torch.int64, TABLE_ROWS * compile_key.layers),
            "conv_table": make_tilelang_warmup_tensor(torch.int64, TABLE_ROWS * compile_key.layers),
            "page_ids": make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.index_dtype), WARMUP_ELEMENTS),
            "plan": make_tilelang_warmup_tensor(torch.int32, PLAN_ROWS * compile_key.capacity),
            "batch": 1,
            "pages": 2,
        }

    @kernel_launcher
    def __call__(
        self,
        compile_key: CompileKeyT,
        state_table: Any,
        conv_table: Any,
        page_ids: Any,
        plan: Any,
        batch: int,
        pages: int,
    ) -> tuple[tuple[()], tuple[Any, ...], Mapping[str, Any]]:
        return (), (state_table, conv_table, page_ids, plan, batch, pages), {"key": compile_key}
