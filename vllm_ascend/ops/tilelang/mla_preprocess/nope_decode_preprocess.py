# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import cache
from typing import Any, NamedTuple

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

from .nope_decode_eligibility import PACKED_KV_BYTES, Q_WIDTH, supports_decode_norm

_GROUPED_ROWS = 3
_MIN_GROUPED_ROWS = 192
_SLOT_DTYPES = {torch.int32: "int32", torch.int64: "int64"}


DecodeNormOutput = tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]
DecodeNormLaunch = Callable[[torch.Tensor, torch.Tensor], DecodeNormOutput]


class _CompileKey(NamedTuple):
    slot_dtype: torch.dtype
    rows_per_task: int


class NoPEDecodeNorm(AscendTileLangJitKernel[_CompileKey]):
    CompileKey = _CompileKey

    def __init__(self, q_eps: float, kv_eps: float, quantize_q: bool):
        super().__init__()
        self._jit_impl = None
        self._check_device()
        self.q_eps = q_eps
        self.kv_eps = kv_eps
        self.quantize_q = quantize_q

    def dispatch(self, slot_dtype: torch.dtype, rows: int) -> _CompileKey:
        return self.CompileKey(
            slot_dtype=slot_dtype,
            rows_per_task=_GROUPED_ROWS if self.quantize_q and rows >= _MIN_GROUPED_ROWS else 1,
        )

    def get_warmup_keys(self) -> tuple[_CompileKey, ...]:
        row_counts = (1, _MIN_GROUPED_ROWS) if self.quantize_q else (1,)
        return tuple(self.dispatch(dtype, rows) for dtype in _SLOT_DTYPES for rows in row_counts)

    def warmup_inputs(self, compile_key: _CompileKey) -> dict[str, Any]:
        return {"key": compile_key}

    def _make_kernel(self):
        from .fused_rmsnorm_kv_cache import make_decode_norm

        return make_decode_norm(self.q_eps, self.kv_eps, self.quantize_q)

    def kernel(self):
        if self._jit_impl is None:
            self._jit_impl = self._make_kernel()
        return self._jit_impl

    @staticmethod
    def _args(key: _CompileKey):
        return _SLOT_DTYPES[key.slot_dtype], key.rows_per_task

    @kernel_launcher
    def __call__(self, key: _CompileKey):
        return (), self._args(key)

    def _get_executor(self, qkv: torch.Tensor, slots: torch.Tensor) -> Callable | None:
        self._check_device()
        if qkv.device.index != self._device_index:
            raise RuntimeError("NoPE decode normalization requires the worker NPU used at initialization.")
        key = self.dispatch(slots.dtype, qkv.size(0))
        if self._jit_impl is None or not self.is_jit_cached(self._jit_impl, self._args(key)):
            return None
        return self(key)

    def prepare(
        self, qkv: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor, packed_head_dim: int
    ) -> DecodeNormLaunch | None:
        """Select before Q/KV splitting, then defer the write until the connector is ready."""
        if not supports_decode_norm(qkv, slots, cache, packed_head_dim):
            return None
        executor = self._get_executor(qkv, slots)
        if executor is None:
            return None

        def launch(gamma_q: torch.Tensor, gamma_kv: torch.Tensor):
            return self._run(executor, qkv, gamma_q, gamma_kv, slots, cache)

        return launch

    def _run(
        self,
        executor: Callable,
        qkv: torch.Tensor,
        gamma_q: torch.Tensor,
        gamma_kv: torch.Tensor,
        slots: torch.Tensor,
        cache: torch.Tensor,
    ) -> DecodeNormOutput:
        rows = qkv.size(0)
        norm = qkv.new_empty((rows, Q_WIDTH))
        write_slots = slots[:rows]
        cache_rows = cache.view(-1, PACKED_KV_BYTES).view(torch.int32)
        args = (qkv, gamma_q, gamma_kv, write_slots, norm, cache_rows)
        # Bind the dimensions once here and avoid per-launch TVM symbol formatting.
        dims = (rows, cache_rows.size(0), write_slots.size(0))
        if self.quantize_q:
            codes = norm.new_empty(norm.shape, dtype=torch.float8_e4m3fn)
            scales = norm.new_empty((rows, Q_WIDTH // 64, 2), dtype=torch.uint8)
            executor(*args, codes, scales, *dims)
            return norm, (codes, scales)
        executor(*args, *dims)
        return norm, None


@cache
def get_nope_decode_norm(device_index: int, q_eps: float, kv_eps: float, quantize_q: bool) -> NoPEDecodeNorm:
    with torch.npu.device(device_index):
        return NoPEDecodeNorm(q_eps, kv_eps, quantize_q)
