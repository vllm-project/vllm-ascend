# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Optional TileLang top-k/top-p filtering and its per-device JIT lifecycle."""

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

_Mode = tuple[bool, bool]  # (has_top_p, has_top_k)
_USE_TILELANG_TOP_K_TOP_P = HAS_TILELANG and get_current_hardware_profile().supports(
    HardwareCapability.TILELANG_TOP_K_TOP_P
)


class TopKTopPKernel(AscendTileLangJitKernel[_Mode]):
    """One worker device and vocabulary share all three filter modes."""

    _by_device: dict[torch.device, "TopKTopPKernel"] = {}

    def __init__(self, device: torch.device, vocab_size: int):
        super().__init__()
        self.device = device
        self.vocab_size = vocab_size
        with torch.npu.device(device):
            # Optional inputs keep a stable descriptor when their variant does not read them.
            self._disabled_top_p = torch.empty(1, dtype=torch.float32, device=device)
            self._disabled_top_k = torch.empty(1, dtype=torch.int32, device=device)

    def _disabled_for_rows(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Contiguous placeholders sized to the launch rows, grown on demand."""
        if self._disabled_top_p.numel() < rows:
            self._disabled_top_p = torch.empty(rows, dtype=torch.float32, device=self.device)
            self._disabled_top_k = torch.empty(rows, dtype=torch.int32, device=self.device)
        return self._disabled_top_p[:rows], self._disabled_top_k[:rows]

    def get_warmup_keys(self) -> list[_Mode]:
        # The memory profile can run the combined mode before kernel_warmup().
        modes = ((False, True), (True, False), (True, True))
        return [mode for mode in modes if mode not in self._compiled_cache]

    def warmup_inputs(self, compile_key: _Mode):
        # The lazy factory returns an executor without a tensor launch.
        return {}

    def compile(self, compile_key: _Mode) -> None:
        if compile_key in self._compiled_cache:
            return
        from vllm_ascend.ops.tilelang.top_k_top_p import top_k_top_p_tl

        with torch.npu.device(self.device):
            self._check_device()
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("TileLang specialization was not warmed before ACL Graph capture.")
            has_top_p, has_top_k = compile_key
            self._compiled_cache[compile_key] = top_k_top_p_tl(
                vocab_size=self.vocab_size, has_top_p=has_top_p, has_top_k=has_top_k
            )

    def __call__(self, logits, top_p, top_k, output):
        self._check_device()
        executor = self._get_or_compile((top_p is not None, top_k is not None))
        rows = logits.shape[0]
        if top_p is None or top_k is None:
            disabled_p, disabled_k = self._disabled_for_rows(rows)
            top_p = disabled_p if top_p is None else top_p
            top_k = disabled_k if top_k is None else top_k
        executor(logits, top_p, top_k, output)


def configure_top_k_top_p(
    device: torch.device,
    vocab_size: int,
    jit_warmup_registry: JitWarmupRegistry | None,
) -> None:
    if not _USE_TILELANG_TOP_K_TOP_P:
        return
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    # Do not retain an obsolete executor when reconfiguring a worker.
    TopKTopPKernel._by_device.pop(device, None)
    try:
        from vllm_ascend.ops.tilelang.top_k_top_p import supports_vocab_size
    except ModuleNotFoundError as exc:
        if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
            raise
        return
    if not supports_vocab_size(vocab_size):
        return
    kernel = TopKTopPKernel(device, vocab_size)
    TopKTopPKernel._by_device[device] = kernel
    if jit_warmup_registry is not None:
        with jit_warmup_registry.activate():
            kernel.register_warmup()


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
    if (
        kernel is None
        or logits.ndim != 2
        or logits.dtype != torch.float32
        or logits.shape[1] != kernel.vocab_size
        or logits.stride(1) != 1
        or logits.stride(0) < logits.shape[1]
        or not _valid_optional_tensor(top_p, logits.shape[0], logits.device, torch.float32)
        or not _valid_optional_tensor(top_k, logits.shape[0], logits.device, torch.int32)
    ):
        return None
    if top_k is None and top_p is None:
        return logits
    output = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    kernel(logits, top_p, top_k, output)
    return output
