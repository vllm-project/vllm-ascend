# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lazy Ascend TileLang wrapper for the pure top-p kernel."""

from functools import cached_property
from importlib.util import find_spec
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG


class TopPOnlyKernel:
    """One lazy TileLang factory per worker device and vocabulary."""

    _by_device: dict[tuple[torch.device, int], "TopPOnlyKernel | None"] = {}

    def __init__(self, device: torch.device, vocab_size: int):
        self.device = device
        self.vocab_size = vocab_size
        self._executor: Any = None
        self._device_index: int | None = None
        with torch.npu.device(device):
            self._check_device()

    def _check_device(self) -> None:
        device_index = torch.npu.current_device()
        if self._device_index is None:
            self._device_index = device_index
        elif self._device_index != device_index:
            raise RuntimeError("Use a separate TileLang kernel wrapper for each NPU worker device.")

    @cached_property
    def jit(self):
        # Defer compiler import and UB checks until first use.
        try:
            from vllm_ascend.ops.tilelang.top_p_only import make_top_p_only_jit, supports_vocab_size
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        with torch.npu.device(self.device):
            return make_top_p_only_jit() if supports_vocab_size(self.vocab_size) else None

    def run(self, logits: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor | None:
        self._check_device()
        jit = self.jit
        if jit is None:
            return None
        if self._executor is None:
            with torch.npu.device(self.device):
                # The lazy JIT takes only static arguments and returns an executor.
                self._executor = jit(self.vocab_size)
        output = logits.new_empty(logits.shape)
        self._executor(logits, top_p, output)
        return output


def _sampling_enabled() -> bool:
    if not HAS_TRITON or not HAS_TILELANG:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG):
        return False
    if find_spec("tile_kernels") is None:
        return False
    from vllm_ascend.triton_kernel_overrides import kernels_registered

    return kernels_registered()


def configure_top_p_only(device: torch.device, vocab_size: int) -> TopPOnlyKernel | None:
    if device.type == "npu" and device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = (device, vocab_size)
    if key in TopPOnlyKernel._by_device:
        return TopPOnlyKernel._by_device[key]
    if not _sampling_enabled():
        # ``None`` marks a device/vocabulary without TileLang top-p sampling,
        # so the hot path skips capability checks on later calls.
        TopPOnlyKernel._by_device[key] = None
        return None
    kernel = TopPOnlyKernel(device, vocab_size)
    TopPOnlyKernel._by_device[key] = kernel
    return kernel


def _valid_top_p(value: torch.Tensor, rows: int, device: torch.device) -> bool:
    return (
        value.device == device
        and value.dtype == torch.float32
        and value.ndim == 1
        and value.shape[0] == rows
        and value.stride(0) >= 1
    )


def try_apply_top_p_only(logits: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor | None:
    if logits.ndim != 2 or logits.dtype != torch.float32:
        return None
    device = logits.device
    vocab_size = logits.shape[1]
    key = (device, vocab_size)
    kernel = TopPOnlyKernel._by_device.get(key)
    if kernel is None:
        if device.type != "npu" or key in TopPOnlyKernel._by_device:
            return None
        kernel = configure_top_p_only(device, vocab_size)
        if kernel is None:
            return None
    # Empty views may have arbitrary strides. No tensor is read on this path.
    if logits.shape[0] == 0:
        return logits
    if logits.stride(1) != 1 or logits.stride(0) < logits.shape[1]:
        return None
    if not _valid_top_p(top_p, logits.shape[0], device):
        return None
    return kernel.run(logits, top_p)
