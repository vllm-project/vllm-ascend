# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import VllmTileLangJitKernel

CompileKeyT = TypeVar("CompileKeyT")


class AscendTileLangJitKernel(VllmTileLangJitKernel[CompileKeyT]):
    """Upstream TileLang warmup with NPU device and ACL Graph checks."""

    def __init__(self, *, compile_keys: Callable[[Iterable[CompileKeyT]], None] | None = None) -> None:
        super().__init__()
        self._device_index: int | None = None
        self._compile_keys = compile_keys

    def get_warmup_keys(self, keys: Iterable[CompileKeyT], /) -> list[CompileKeyT]:
        return list(keys)

    def warmup_inputs(self, compile_key: CompileKeyT) -> dict[str, Any]:
        raise NotImplementedError

    def compile(self, compile_key: CompileKeyT) -> None:
        if self._compile_keys is None:
            super().compile(compile_key)
        else:
            self._compile_keys((compile_key,))

    def compile_many(self, compile_keys: Iterable[CompileKeyT]) -> None:
        if self._compile_keys is None:
            super().compile_many(compile_keys)
        else:
            self._compile_keys(compile_keys)

    def _check_device(self) -> None:
        device_index = torch.npu.current_device()
        if self._device_index is None:
            self._device_index = device_index
        elif self._device_index != device_index:
            raise RuntimeError("Use a separate TileLang kernel wrapper for each NPU worker device.")

    def launch(
        self,
        jit_impl: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        self._check_device()
        if torch.npu.is_current_stream_capturing():
            cached = False
            if self._warming_key is None and jit_impl._kernel_cache:
                call_kwargs = dict(kwargs or {})
                call_kwargs.update(call_kwargs.pop("__tune_params", {}))
                key, _ = jit_impl.func.parse_args(*args, **call_kwargs)
                cached = jit_impl._kernel_cache.get(key) is not None
            if not cached:
                raise RuntimeError("TileLang specialization was not warmed before ACL Graph capture.")
        return super().launch(jit_impl, args, kwargs)
