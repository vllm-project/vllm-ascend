# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

KEYPOOL_HISTORY = 2048
_KEYPOOL_SIZE = 4
_CANDIDATES = KEYPOOL_HISTORY + _KEYPOOL_SIZE - 1
_QUERY_HEADS = 64
_PAGE_SIZE = 128
_KV_DIM = 512
_PACKED_SLOT_BYTES = 528
_MIN_A5_CUBE_CORES = 28


def uses_packed_keypool(config) -> bool:
    return (getattr(config, "index_topk", None), getattr(config, "index_kpool", None)) == (
        KEYPOOL_HISTORY,
        _KEYPOOL_SIZE,
    )


class _QsfaPrefillKernel(AscendTileLangJitKernel[float]):
    def get_warmup_keys(self, scale: float) -> list[float]:
        return [scale]

    def warmup_inputs(self, compile_key):
        return {"scale": compile_key}

    def kernel(self, key):
        from vllm_ascend.ops.tilelang.qsfa_nope_ordered_prefill import qsfa_ordered_prefill_kernel

        return qsfa_ordered_prefill_kernel

    @kernel_launcher
    def __call__(self, scale):
        return (scale,), (scale,)


@cache
def _device_kernel(device: torch.device) -> _QsfaPrefillKernel:
    return _QsfaPrefillKernel()


@cache
def _executable(device: torch.device, scale: float):
    return _device_kernel(device)(scale)


def register_qsfa_prefill_warmup(scale: float) -> None:
    _device_kernel(torch.device("npu", torch.npu.current_device())).register_warmup(scale)


@cache
def _cube_core_count(device: torch.device) -> int:
    count = getattr(torch.npu.get_device_properties(device), "cube_core_num", None)
    return count if count is not None and count > 0 else _MIN_A5_CUBE_CORES


def _supports_prefill_layout(query, kv, indices, table, query_ends, kv_lengths):
    return (
        query.device.type == "npu"
        and query.ndim == 3
        and query.shape[0] > 0
        and query.shape[1:] == (_QUERY_HEADS, _KV_DIM)
        and query.dtype == torch.bfloat16
        and kv.ndim == 4
        and 0 < kv.shape[0] <= (1 << 31) // _PAGE_SIZE
        and kv.shape[1:] == (_PAGE_SIZE, 1, _PACKED_SLOT_BYTES)
        and kv.dtype == torch.float8_e4m3fn
        and kv.is_contiguous()
        and kv.storage_offset() % 4 == 0
        and kv.device == query.device
        and indices.shape == (query.shape[0], 1, _CANDIDATES)
        and indices.stride(-1) == 1
        and indices.stride(0) >= _CANDIDATES
        and table.ndim == 2
        and table.shape[0] > 0
        and table.shape[1] > 0
        and query_ends.shape == kv_lengths.shape == (table.shape[0],)
        and all(t.dtype == torch.int32 and t.device == query.device for t in (indices, table, query_ends, kv_lengths))
    )


def run_qsfa_prefill(
    query: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    query_ends: torch.Tensor,
    kv_lengths: torch.Tensor,
    scale: float,
) -> torch.Tensor | None:
    """Launch eager packed KeyPool prefill or request the caller's native path."""
    if (
        torch.compiler.is_compiling()
        or not _supports_prefill_layout(query, kv, indices, table, query_ends, kv_lengths)
        or torch.npu.is_current_stream_capturing()
    ):
        return None

    q = query.contiguous()
    output = torch.empty_like(q)
    _executable(q.device, scale)(
        q,
        kv.squeeze(2).view(torch.float32),
        indices.squeeze(1),
        table.contiguous(),
        query_ends.contiguous(),
        kv_lengths.contiguous(),
        output,
        min(q.shape[0], _cube_core_count(q.device)),
    )
    return output
