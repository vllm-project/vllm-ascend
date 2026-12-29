# SPDX-License-Identifier: Apache-2.0
"""Fused local-argmax pair packing and Tensor-Parallel reduction for greedy argmax.

Each TP rank selects a local argmax, packs ``(ordered_logit_key, global_token_id)``
into an int32 pair, and exchanges only those pairs instead of gathering the full
``[rows, vocab]`` logits tensor. The reduction keeps the lowest token ID on ties
by preferring the first (lowest-rank) shard for equal keys. Shared by target
top-token selection and MTP draft sampling; the NaN ordering policy is selected
per caller through ``nan_as_neg_inf``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend import envs
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_NAN_ORDERED_KEY = 0x7FFFFFFF
# Ordered int32 key of float32 -inf. Callers whose logits treat NaN as -inf
# (greedy_argmax draft sampling) pass this key so an all-NaN shard loses to
# finite candidates, matching the masked full-vocabulary argmax.
_NEG_INF_ORDERED_KEY = -2139095041
_ARGMAX_PAIR_BLOCK_M = 16


def _float32_to_ordered_int32_torch(vals: torch.Tensor, nan_key: int = _NAN_ORDERED_KEY) -> torch.Tensor:
    """Encode Ascend ArgMax ordering, including NaNs and signed zero."""
    bits = vals.to(torch.float32).contiguous().view(torch.int32)
    is_nan = torch.bitwise_and(bits, 0x7FFFFFFF) > 0x7F800000
    ordered = torch.where(bits < 0, torch.bitwise_xor(bits, 0x7FFFFFFF), bits)
    return torch.where(is_nan, torch.full_like(ordered, nan_key), ordered)


@triton.jit(do_not_specialize=["rows", "vocab_start"])
def _pack_local_argmax_pair_kernel(
    logits_ptr,
    indices_ptr,
    out_pair_ptr,
    logits_stride_0,
    logits_stride_1,
    rows,
    vocab_start,
    NAN_KEY: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    local_idx = tl.load(indices_ptr + row, mask=mask, other=0).to(tl.int32)
    offset = row.to(tl.int64) * logits_stride_0 + local_idx.to(tl.int64) * logits_stride_1
    val = tl.load(logits_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    bits = val.to(tl.int32, bitcast=True)
    # Match Ascend ArgMax ordering: +0.0 ranks ahead of -0.0. NaN ordering is
    # caller-selected through NAN_KEY: target top-token selection ranks NaNs
    # above all numbers; greedy_argmax draft sampling ranks them as -inf so an
    # all-NaN shard loses to finite candidates. Equal keys keep the first shard.
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    ordered_key = tl.where(bits < 0, bits ^ 2147483647, bits)
    ordered_key = tl.where(is_nan, NAN_KEY, ordered_key)
    global_idx = local_idx + vocab_start
    tl.store(out_pair_ptr + row * 2, ordered_key, mask=mask)
    tl.store(out_pair_ptr + row * 2 + 1, global_idx, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _reduce_tp_argmax_pairs_kernel(
    gathered_pair_ptr,
    out_ids_ptr,
    rows,
    TP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    best_key = tl.load(gathered_pair_ptr + row * 2, mask=mask, other=0)
    best_id = tl.load(gathered_pair_ptr + row * 2 + 1, mask=mask, other=0).to(tl.int64)
    for r in tl.static_range(1, TP_SIZE):
        base = (r * rows + row) * 2
        cand_key = tl.load(gathered_pair_ptr + base, mask=mask, other=0)
        cand_id = tl.load(gathered_pair_ptr + base + 1, mask=mask, other=0).to(tl.int64)
        better = cand_key > best_key
        best_key = tl.where(better, cand_key, best_key)
        best_id = tl.where(better, cand_id, best_id)
    tl.store(out_ids_ptr + row, best_id, mask=mask)


class PackLocalArgmaxPairKernel(AscendTritonJitKernel["PackLocalArgmaxPairKernel.CompileKey"]):
    """Compile-only warmup owner for ``_pack_local_argmax_pair_kernel``."""

    kernel = _pack_local_argmax_pair_kernel
    bind_launch_inputs = False

    # Runtime logits are contiguous [rows, local_vocab] with stride(1) == 1.
    # The shard width is a multiple of 64 / tp_size, so stride(0) is either a
    # multiple of 16 or an unaligned scalar; both Triton specialization classes
    # are warmed regardless of the configured TP size.
    _ROW_STRIDE_REPS = (16, 2)

    @dataclass(frozen=True)
    class CompileKey:
        logits_dtype: torch.dtype
        row_stride_rep: int
        nan_as_neg_inf: bool

    def dispatch(self, *, logits_dtype: torch.dtype, row_stride_rep: int, nan_as_neg_inf: bool) -> CompileKey:
        return self.CompileKey(
            logits_dtype=logits_dtype,
            row_stride_rep=int(row_stride_rep),
            nan_as_neg_inf=bool(nan_as_neg_inf),
        )

    def get_warmup_keys(self, logits_dtype: torch.dtype) -> list[CompileKey]:
        return [
            self.dispatch(logits_dtype=logits_dtype, row_stride_rep=rep, nan_as_neg_inf=nan_as_neg_inf)
            for nan_as_neg_inf in (False, True)
            for rep in self._ROW_STRIDE_REPS
        ]

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        stride = compile_key.row_stride_rep
        return dict(
            logits=TritonWarmupTensor(compile_key.logits_dtype, shape=(1, stride), strides=(stride, 1)),
            local_max_indices=TritonWarmupTensor(torch.int64, shape=(1,)),
            out_pair=TritonWarmupTensor(torch.int32, shape=(1, 2)),
            rows=1,
            vocab_start=0,
            nan_as_neg_inf=compile_key.nan_as_neg_inf,
            BLOCK_M=_ARGMAX_PAIR_BLOCK_M,
        )

    @kernel_launcher
    def __call__(
        self,
        logits: torch.Tensor,
        local_max_indices: torch.Tensor,
        out_pair: torch.Tensor,
        *,
        rows: int,
        vocab_start: int,
        nan_as_neg_inf: bool = False,
        BLOCK_M: int,
    ) -> LaunchSpec:
        return (cdiv(rows, BLOCK_M),), dict(
            logits_ptr=logits,
            indices_ptr=local_max_indices,
            out_pair_ptr=out_pair,
            logits_stride_0=logits.stride(0),
            logits_stride_1=logits.stride(1),
            rows=rows,
            vocab_start=vocab_start,
            NAN_KEY=_NEG_INF_ORDERED_KEY if nan_as_neg_inf else _NAN_ORDERED_KEY,
            BLOCK_M=BLOCK_M,
            num_warps=1,
        )


class ReduceTpArgmaxPairsKernel(AscendTritonJitKernel["ReduceTpArgmaxPairsKernel.CompileKey"]):
    """Compile-only warmup owner for ``_reduce_tp_argmax_pairs_kernel``."""

    kernel = _reduce_tp_argmax_pairs_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        tp_size: int

    def dispatch(self, *, tp_size: int) -> CompileKey:
        return self.CompileKey(tp_size=tp_size)

    def get_warmup_keys(self, tp_size: int) -> list[CompileKey]:
        return [self.dispatch(tp_size=int(tp_size))]

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            gathered_pair=TritonWarmupTensor(torch.int32, shape=(compile_key.tp_size, 2)),
            out_ids=TritonWarmupTensor(torch.int64, shape=(1,)),
            rows=1,
            TP_SIZE=compile_key.tp_size,
            BLOCK_M=_ARGMAX_PAIR_BLOCK_M,
        )

    @kernel_launcher
    def __call__(
        self,
        gathered_pair: torch.Tensor,
        out_ids: torch.Tensor,
        *,
        rows: int,
        TP_SIZE: int,
        BLOCK_M: int,
    ) -> LaunchSpec:
        return (cdiv(rows, BLOCK_M),), dict(
            gathered_pair_ptr=gathered_pair,
            out_ids_ptr=out_ids,
            rows=rows,
            TP_SIZE=TP_SIZE,
            BLOCK_M=BLOCK_M,
            num_warps=1,
        )


_PACK_LOCAL_ARGMAX_PAIR_KERNEL = PackLocalArgmaxPairKernel()
_REDUCE_TP_ARGMAX_PAIRS_KERNEL = ReduceTpArgmaxPairsKernel()


def register_argmax_pair_warmup(*, tp_size: int, logits_dtypes: Iterable[torch.dtype]) -> int:
    """Register packed TP argmax pair kernels with the active warmup registry.

    ``AscendLogitsProcessor.get_top_tokens`` and the MTP draft sampling path
    share both kernels for TP > 1, so pack variants cover each runtime logits
    dtype, both NaN ordering policies (target argmax and greedy_argmax draft),
    and one reduce variant covers the configured TP size. No-op outside an
    active ``JitWarmupRegistry`` window.
    """
    tp_size = int(tp_size)
    if not HAS_TRITON or envs.VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR or tp_size <= 1:
        return 0
    registered = 0
    for dtype in sorted(set(logits_dtypes), key=str):
        _PACK_LOCAL_ARGMAX_PAIR_KERNEL.register_warmup(dtype)
        registered += len(_PACK_LOCAL_ARGMAX_PAIR_KERNEL.get_warmup_keys(dtype))
    _REDUCE_TP_ARGMAX_PAIRS_KERNEL.register_warmup(tp_size)
    registered += len(_REDUCE_TP_ARGMAX_PAIRS_KERNEL.get_warmup_keys(tp_size))
    return registered


def pack_local_argmax_pair(
    logits: torch.Tensor,
    local_max_indices: torch.Tensor,
    vocab_start: int,
    nan_as_neg_inf: bool = False,
) -> torch.Tensor:
    """Pack per-row (ordered_logit_key_i32, global_token_id_i32) into [rows, 2] int32.

    ``nan_as_neg_inf=False`` (default) ranks NaN local argmax values above all
    numbers to match ``logits.max``/``argmax``. Pass ``True`` when the caller
    selects through ``greedy_argmax`` (which masks NaN to -inf): a shard whose
    selected value is still NaN then ranks as -inf and loses to finite shards.
    """
    rows = logits.shape[0]
    out_pair = torch.empty((rows, 2), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return out_pair
    nan_as_neg_inf = bool(nan_as_neg_inf)
    if logits.device.type == "npu" and HAS_TRITON:
        _PACK_LOCAL_ARGMAX_PAIR_KERNEL(
            logits,
            local_max_indices,
            out_pair,
            rows=rows,
            vocab_start=int(vocab_start),
            nan_as_neg_inf=nan_as_neg_inf,
            BLOCK_M=_ARGMAX_PAIR_BLOCK_M,
        )
        return out_pair

    idx_i64 = local_max_indices.to(torch.int64)
    row_offsets = torch.arange(rows, device=logits.device, dtype=torch.int64) * logits.shape[-1]
    vals = logits.contiguous().reshape(-1).index_select(0, row_offsets + idx_i64).float()
    keys = _float32_to_ordered_int32_torch(vals, _NEG_INF_ORDERED_KEY if nan_as_neg_inf else _NAN_ORDERED_KEY)
    global_ids = idx_i64.to(torch.int32) + int(vocab_start)
    out_pair[:, 0] = keys
    out_pair[:, 1] = global_ids
    return out_pair


def _pack_local_argmax_pair_fake(
    logits: torch.Tensor,
    local_max_indices: torch.Tensor,
    vocab_start: int,
    nan_as_neg_inf: bool = False,
) -> torch.Tensor:
    del local_max_indices, vocab_start, nan_as_neg_inf
    return torch.empty((logits.shape[0], 2), dtype=torch.int32, device=logits.device)


def reduce_tp_argmax_pairs(gathered_pair: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Reduce dim=0 gathered [tp_size * rows, 2] int32 pairs to [rows] int64 token IDs."""
    total_rows = gathered_pair.shape[0]
    rows = total_rows // int(tp_size)
    out_ids = torch.empty((rows,), dtype=torch.int64, device=gathered_pair.device)
    if rows == 0:
        return out_ids
    if gathered_pair.device.type == "npu" and HAS_TRITON and gathered_pair.is_contiguous():
        _REDUCE_TP_ARGMAX_PAIRS_KERNEL(
            gathered_pair,
            out_ids,
            rows=rows,
            TP_SIZE=int(tp_size),
            BLOCK_M=_ARGMAX_PAIR_BLOCK_M,
        )
        return out_ids

    reshaped = gathered_pair.reshape(int(tp_size), rows, 2)
    keys = reshaped[:, :, 0]
    ids = reshaped[:, :, 1].to(torch.int64)
    if int(tp_size) == 2:
        return torch.where(keys[0] >= keys[1], ids[0], ids[1])
    best_rank = torch.argmax(keys, dim=0).to(torch.int64)
    col_offsets = torch.arange(rows, device=gathered_pair.device, dtype=torch.int64)
    return ids.reshape(-1).index_select(0, best_rank * rows + col_offsets)


def _reduce_tp_argmax_pairs_fake(gathered_pair: torch.Tensor, tp_size: int) -> torch.Tensor:
    rows = gathered_pair.shape[0] // int(tp_size)
    return torch.empty((rows,), dtype=torch.int64, device=gathered_pair.device)


direct_register_custom_op(
    op_name="ascend_pack_local_argmax_pair",
    op_func=pack_local_argmax_pair,
    fake_impl=_pack_local_argmax_pair_fake,
    mutates_args=[],
)

direct_register_custom_op(
    op_name="ascend_reduce_tp_argmax_pairs",
    op_func=reduce_tp_argmax_pairs,
    fake_impl=_reduce_tp_argmax_pairs_fake,
    mutates_args=[],
)
