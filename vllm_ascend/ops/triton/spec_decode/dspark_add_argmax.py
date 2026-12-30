# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""MiniMax DSpark greedy reduction, adapted from vllm-ascend PR #20797.

The final reduction produces both a strided output column and dense next-step IDs.
"""

import torch
from vllm.triton_utils import tl, triton

BLOCK_SIZE = 8192


@triton.jit
def _reduce_first_argmax(values, indices):
    # Standard reductions avoid the custom multi-result tl.reduce lowering.
    sentinel = 2147483647
    is_nan = values != values
    clean_values = tl.where(is_nan, -float("inf"), values)
    maximum = tl.max(clean_values, axis=0)
    # Include sanitized NaNs in -inf ties, including an all-NaN row.
    index = tl.min(tl.where(clean_values == maximum, indices, sentinel), axis=0)
    return maximum, index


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
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    values, indices = _load_sum(a_ptr, b_ptr, row, cols, a_row_stride, b_row_stride, VOCAB)
    value, index = _reduce_first_argmax(values, indices)
    offset = row.to(tl.int64) * PARTS + part
    tl.store(values_ptr + offset, value)
    tl.store(indices_ptr + offset, index)


@triton.jit(do_not_specialize=["out_stride"], do_not_specialize_on_alignment=["out_ptr"])
def _finish(
    values_ptr,
    indices_ptr,
    out_ptr,
    prev_ptr,
    out_stride,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    valid = part < PARTS
    value = tl.load(values_ptr + row.to(tl.int64) * PARTS + part, valid, other=-float("inf"))
    index = tl.load(indices_ptr + row.to(tl.int64) * PARTS + part, valid, other=2147483647)
    _, winner = _reduce_first_argmax(value, index)
    # MiniMax: also publish packed IDs for the next embedding. This avoids
    # a hidden Slice on the non-contiguous out_tokens[:, i] view.
    tl.store(prev_ptr + row, winner.to(tl.int64))
    tl.store(out_ptr + row.to(tl.int64) * out_stride, winner.to(out_ptr.dtype.element_ty))


class DSparkGreedyWorkspace:
    """Private scratch for one chain of ordered Markov steps on the current stream."""

    def __init__(self, base: torch.Tensor):
        self.rows, _, self.vocab = base.shape
        self.parts = triton.cdiv(self.vocab, BLOCK_SIZE)
        self.prev = base.new_empty((self.rows,), dtype=torch.int64)
        self.values = base.new_empty((self.rows, self.parts), dtype=torch.float32)
        self.indices = base.new_empty((self.rows, self.parts), dtype=torch.int32)

    def try_run(self, base: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> bool:
        """Write a single draft column. Decline before modifying either output."""
        if not (
            base.shape == bias.shape == (self.rows, self.vocab)
            and base.dtype == bias.dtype == torch.bfloat16
            and base.stride(1) == bias.stride(1) == 1
            and out.shape == (self.rows,)
            and out.dtype == torch.int64
            and out.stride(0) > 0
            and base.device.type == "npu"
            and base.device == bias.device == out.device == self.prev.device
        ):
            return False
        _partial[(self.rows, self.parts)](
            base,
            bias,
            self.values,
            self.indices,
            base.stride(0),
            bias.stride(0),
            self.vocab,
            self.parts,
            BLOCK_SIZE,
        )
        _finish[(self.rows,)](
            self.values,
            self.indices,
            out,
            self.prev,
            out.stride(0),
            self.parts,
            max(16, triton.next_power_of_2(self.parts)),
        )
        return True
