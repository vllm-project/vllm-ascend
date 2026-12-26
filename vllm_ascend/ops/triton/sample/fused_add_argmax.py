# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused add and greedy argmax with persistent Ascend reduction buffers."""

import torch
from vllm.triton_utils import tl, triton

# Matches upstream greedy_argmax's tile. This is a conservative default, not
# an NPU limit; compare 2048/4096/8192 at the deployment's actual shapes.
BLOCK_SIZE = 4096
# Host-side capacity validation only. JIT functions use literal constants.
SENTINEL = 2147483647


@triton.jit
def _reduce_first_argmax(values, indices, NAN_AS_NEG_INF: tl.constexpr):
    # Standard reductions avoid the custom multi-result tl.reduce lowering.
    sentinel = 2147483647
    is_nan = values != values
    clean_values = tl.where(is_nan, -float("inf"), values)
    maximum = tl.max(clean_values, axis=0)
    if NAN_AS_NEG_INF:
        # Include sanitized NaNs in -inf ties, including an all-NaN row.
        index = tl.min(tl.where(clean_values == maximum, indices, sentinel), axis=0)
        return maximum, index
    else:
        # vLLM 0.33.0 uses torch.argmax: the first NaN wins.
        first_nan = tl.min(tl.where(is_nan, indices, sentinel), axis=0)
        first_max = tl.min(tl.where((~is_nan) & (values == maximum), indices, sentinel), axis=0)
        has_nan = first_nan != sentinel
        return tl.where(has_nan, float("nan"), maximum), tl.where(has_nan, first_nan, first_max)


@triton.jit
def _load_sum(a_ptr, b_ptr, row, cols, a_row_stride, b_row_stride, VOCAB: tl.constexpr):
    valid = cols < VOCAB
    a = tl.load(a_ptr + row.to(tl.int64) * a_row_stride + cols, valid, other=0)
    b = tl.load(b_ptr + row.to(tl.int64) * b_row_stride + cols, valid, other=0)
    # Reproduce materialized torch.add with matching source dtypes.
    z = (a.to(tl.float32) + b.to(tl.float32)).to(a_ptr.dtype.element_ty).to(tl.float32)
    return tl.where(valid, z, -float("inf")), tl.where(valid, cols, 2147483647)


@triton.jit(do_not_specialize=["a_row_stride", "b_row_stride"])
def _partial(
    a_ptr,
    b_ptr,
    values_ptr,
    indices_ptr,
    a_row_stride,
    b_row_stride,
    VOCAB: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    NAN_AS_NEG_INF: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    values, indices = _load_sum(a_ptr, b_ptr, row, cols, a_row_stride, b_row_stride, VOCAB)
    value, index = _reduce_first_argmax(values, indices, NAN_AS_NEG_INF)
    offset = row.to(tl.int64) * PARTS + part
    tl.store(values_ptr + offset, value)
    tl.store(indices_ptr + offset, index)


@triton.jit(do_not_specialize=["out_stride"], do_not_specialize_on_alignment=["out_ptr"])
def _finish(
    values_ptr,
    indices_ptr,
    out_ptr,
    out_stride,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    NAN_AS_NEG_INF: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    valid = part < PARTS
    value = tl.load(values_ptr + row.to(tl.int64) * PARTS + part, valid, other=-float("inf"))
    index = tl.load(indices_ptr + row.to(tl.int64) * PARTS + part, valid, other=2147483647)
    _, winner = _reduce_first_argmax(value, index, NAN_AS_NEG_INF)
    tl.store(out_ptr + row.to(tl.int64) * out_stride, winner.to(out_ptr.dtype.element_ty))


class TwoStageAddArgmax:
    """Allocate before graph capture; share only on one ordered stream.

    output must not alias either input or scratch. Concurrent graph executions
    require separate workspaces. No allocation or host read occurs in run().
    """

    def __init__(self, max_rows, max_vocab, device, block=BLOCK_SIZE, *, nan_as_neg_inf=True):
        if max_rows < 1 or not 0 < max_vocab < SENTINEL:
            raise ValueError("Invalid workspace capacity")
        if block < 1 or block & (block - 1):
            raise ValueError("block must be a positive power of two")
        self.max_rows = max_rows
        self.max_vocab = max_vocab
        self.block = block
        self.nan_as_neg_inf = nan_as_neg_inf
        capacity = max_rows * triton.cdiv(max_vocab, block)
        self.values = torch.empty(capacity, dtype=torch.float32, device=device)
        self.indices = torch.empty(capacity, dtype=torch.int32, device=device)

    def supports(self, a, b, out):
        return (
            a.ndim == b.ndim == 2
            and a.shape == b.shape
            and a.device.type in ("npu", "privateuseone")
            and a.dtype == b.dtype
            and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and a.stride(1) == b.stride(1) == 1
            and a.shape[0] <= self.max_rows
            and 0 < a.shape[1] <= self.max_vocab
            and out.ndim == 1
            and out.shape[0] == a.shape[0]
            and out.dtype in (torch.int32, torch.int64)
            and out.stride(0) > 0
            and a.device == b.device == out.device == self.values.device
        )

    def try_run(self, a, b, out):
        """Validate once; let the caller fall back without checking twice."""
        if not self.supports(a, b, out):
            return False
        self._run_supported(a, b, out)
        return True

    def run(self, a, b, out):
        if not self.try_run(a, b, out):
            raise ValueError("Unsupported inputs; caller must use original path")
        return out

    def _run_supported(self, a, b, out):
        rows, vocab = a.shape
        if rows == 0:
            return out
        parts = triton.cdiv(vocab, self.block)
        _partial[(rows, parts)](
            a,
            b,
            self.values,
            self.indices,
            a.stride(0),
            b.stride(0),
            vocab,
            parts,
            self.block,
            self.nan_as_neg_inf,
        )
        _finish[(rows,)](
            self.values,
            self.indices,
            out,
            out.stride(0),
            parts,
            max(16, triton.next_power_of_2(parts)),
            self.nan_as_neg_inf,
        )
        return out
