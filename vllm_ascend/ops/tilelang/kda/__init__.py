# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import abstractmethod
from typing import TypeVar

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

HEAD_DIM = 128
PROBE_ROWS = 16  # Each speculative token needs one Q and one K probe.
SUPPORTED_VERIFY_WINDOWS = range(2, PROBE_ROWS // 2 + 1)


def supports_kda(device: torch.device, state_dtype: torch.dtype) -> bool:
    if device.type != "npu" or state_dtype != torch.float32:
        logger.debug_once("TileLang KDA requires an FP32 checkpoint on NPU, got %s on %s.", state_dtype, device)
        return False
    if not is_ascend_tilelang_available():
        logger.debug_once("TileLang KDA is unavailable on this worker.")
        return False
    return True


_Key = TypeVar("_Key")


class KDAJitKernel(AscendTileLangJitKernel[_Key]):
    """Share one lazy factory between compile-only warmup and executor lookup."""

    def __init__(self):
        super().__init__()
        self._jit_impl = None

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        return {"key": compile_key}

    @abstractmethod
    def _make_kernel(self): ...

    def kernel(self):
        if self._jit_impl is None:
            self._jit_impl = self._make_kernel()
        return self._jit_impl

    @staticmethod
    def _args(key: _Key):
        return (key,)

    @kernel_launcher
    def __call__(self, key: _Key):
        return (), self._args(key)

    def executor(self, key: _Key, *, capturing: bool):
        # Check before constructing a factory or probing a graph cache. Warm eager launches check in launch().
        if capturing or self._jit_impl is None:
            self._check_device()
        if capturing and (self._jit_impl is None or not self.is_jit_cached(self._jit_impl, self._args(key))):
            return None
        return self(key)
