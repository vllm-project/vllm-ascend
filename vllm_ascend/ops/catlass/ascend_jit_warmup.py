# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from abc import abstractmethod
from typing import TypeVar

import torch
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel

CompileKeyT = TypeVar("CompileKeyT")


class AscendCatlassJitKernel(VllmJitKernel[CompileKeyT]):
    """Warm up backend-owned CATLASS caches before ACL Graph capture."""

    def __init__(self) -> None:
        super().__init__()
        self._device_index: int | None = None

    @abstractmethod
    def compile_kernel(self, compile_key: CompileKeyT) -> None:
        """Populate the backend cache without launching the kernel."""

    def compile(self, compile_key: CompileKeyT) -> None:
        device_index = torch.npu.current_device()
        if self._device_index is None:
            self._device_index = device_index
        elif self._device_index != device_index:
            raise RuntimeError("Use a separate CATLASS kernel wrapper for each NPU worker device.")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(f"CATLASS specialization {compile_key!r} was not warmed before ACL Graph capture.")
        self.compile_kernel(compile_key)
