# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import VllmTileLangJitKernel

CompileKeyT = TypeVar("CompileKeyT")


class AscendTileLangJitKernel(VllmTileLangJitKernel[CompileKeyT]):
    """Upstream TileLang warmup with NPU device and ACL Graph checks."""

    def __init__(self) -> None:
        super().__init__()
        self._device_index: int | None = None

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
