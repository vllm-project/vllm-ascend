# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""V2 sampling through the shared Ascend TileLang warmup registry."""

from functools import cached_property
from importlib.util import find_spec

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

_Mode = tuple[bool, bool]  # (has_top_p, has_top_k)
_MODES = ((False, True), (True, False), (True, True))


class TopKTopPKernel(AscendTileLangJitKernel[_Mode]):
    """One lazy TileLang factory per worker device and vocabulary."""

    _by_device: dict[torch.device, "TopKTopPKernel"] = {}

    def __init__(self, device: torch.device, vocab_size: int):
        super().__init__()
        self.device = device
        self.vocab_size = vocab_size
        self._disabled: tuple[torch.Tensor, torch.Tensor] | None = None
        with torch.npu.device(device):
            self._check_device()

    @cached_property
    def jit(self):
        # Defer compiler import and UB checks until profiling or key expansion.
        try:
            from vllm_ascend.ops.tilelang.top_k_top_p import make_top_k_top_p_jit, supports_vocab_size
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        with torch.npu.device(self.device):
            return make_top_k_top_p_jit() if supports_vocab_size(self.vocab_size) else None

    def kernel(self):
        return self.jit

    def get_warmup_keys(self) -> list[_Mode]:
        # A previous configuration may still be registered with this runner.
        if self._by_device.get(self.device) is not self or self.jit is None:
            return []
        return [mode for mode in _MODES if mode not in self._compiled_cache]

    def warmup_inputs(self, compile_key: _Mode):
        return {"mode": compile_key}

    @kernel_launcher
    def __call__(self, mode: _Mode):
        # The lazy JIT takes only static arguments and returns an executor.
        return (), (self.vocab_size, *mode)

    def compile(self, compile_key: _Mode) -> None:
        if compile_key in self._compiled_cache:
            return
        with torch.npu.device(self.device):
            super().compile(compile_key)
            executor = self(compile_key)
            # A cold TVM executable can still need host linking. A loaded
            # disk module is already runnable. Neither path invokes main().
            export = getattr(executor.adapter, "get_exportable_executable", None)
            if callable(export):
                link = getattr(export(), "jit", None)
                if callable(link):
                    link()
            self._compiled_cache[compile_key] = executor

    def run(self, logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None) -> torch.Tensor | None:
        self._check_device()
        mode = (top_p is not None, top_k is not None)
        executor = self._compiled_cache.get(mode)
        cold = executor is None
        if cold:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("TileLang specialization was not warmed before ACL Graph capture.")
            if self.jit is None:
                return None
            executor = self(mode)

        if top_p is None or top_k is None:
            rows = logits.shape[0]
            if self._disabled is None or self._disabled[0].numel() < rows:
                self._disabled = (logits.new_empty(rows), logits.new_empty(rows, dtype=torch.int32))
            top_p = self._disabled[0][:rows] if top_p is None else top_p
            top_k = self._disabled[1][:rows] if top_k is None else top_k
        output = logits.new_empty(logits.shape)
        executor(logits, top_p, top_k, output)
        if cold:
            self._compiled_cache[mode] = executor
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


def configure_top_k_top_p(
    device: torch.device, vocab_size: int, jit_warmup_registry: JitWarmupRegistry | None = None
) -> TopKTopPKernel | None:
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    if not _sampling_enabled():
        TopKTopPKernel._by_device.pop(device, None)
        return None
    kernel = TopKTopPKernel._by_device.get(device)
    if kernel is None or kernel.vocab_size != vocab_size:
        kernel = TopKTopPKernel(device, vocab_size)
        TopKTopPKernel._by_device[device] = kernel
    if jit_warmup_registry is not None:
        with jit_warmup_registry.activate():
            kernel.register_warmup()
    return kernel


def _valid_optional_tensor(value: torch.Tensor | None, rows: int, device: torch.device, dtype: torch.dtype) -> bool:
    return value is None or (
        value.device == device
        and value.dtype == dtype
        and value.ndim == 1
        and value.shape[0] == rows
        and value.stride(0) >= 1
    )


def try_apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> torch.Tensor | None:
    kernel = TopKTopPKernel._by_device.get(logits.device)
    if kernel is None or logits.ndim != 2 or logits.dtype != torch.float32 or logits.shape[1] != kernel.vocab_size:
        return None
    # Empty views may have arbitrary strides. No tensor is read on this path.
    if logits.shape[0] == 0:
        return logits
    if (
        logits.stride(1) != 1
        or logits.stride(0) < logits.shape[1]
        or not _valid_optional_tensor(top_p, logits.shape[0], logits.device, torch.float32)
        or not _valid_optional_tensor(top_k, logits.shape[0], logits.device, torch.int32)
    ):
        return None
    if top_k is None and top_p is None:
        return logits
    # MRv2 samples eagerly. Only tracing and tensor subclasses (including
    # FakeTensor) need the dispatcher boundary around the mutable cache.
    if torch.compiler.is_compiling() or type(logits) is not torch.Tensor:
        return torch.ops.vllm_ascend.tilelang_top_k_top_p.default(logits, top_k, top_p)
    return kernel.run(logits, top_k, top_p)


@torch.library.custom_op("vllm_ascend::tilelang_top_k_top_p", mutates_args=())
def _tilelang_top_k_top_p(logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None) -> torch.Tensor:
    kernel = TopKTopPKernel._by_device[logits.device]
    if logits.shape[1] != kernel.vocab_size:
        raise RuntimeError("TileLang sampling vocabulary changed after tracing.")
    result = kernel.run(logits, top_k, top_p)
    if result is None:
        # A cold trace cannot inspect the UB limit. Only CANN-compatible
        # FP32 inputs on Ascend 950 reach this custom op.
        import torch_npu

        return torch_npu.npu_top_k_top_p(logits, k=top_k, p=top_p)
    return result


@_tilelang_top_k_top_p.register_fake
def _tilelang_top_k_top_p_fake(
    logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None
) -> torch.Tensor:
    return logits.new_empty(logits.shape)
