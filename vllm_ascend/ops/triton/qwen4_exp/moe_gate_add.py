# SPDX-License-Identifier: Apache-2.0
"""Shared-expert output gate and routed-output addition."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num  # noqa: F401

# One bounded vector geometry for the strided expert outputs. Eight
# rows preserve vector gate rounding and avoid the old small/large-batch split;
# persistent cores loop over row blocks while reusing the per-row sigmoid gate
# across all feature chunks.
_GATE_ADD_ROWS_PER_TILE = 8
_GATE_ADD_FEATURES_PER_TILE = 2048


def shared_expert_gate_add(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None = None,
) -> torch.Tensor:
    """Fuse gating and addition of an already-reduced routed output.

    Omit the offset for matching local matrices. An explicit nonnegative offset
    selects a contiguous token shard; routed rows past its end are padding and
    must be discarded by the caller after gathering. TP-partial outputs are
    never valid inputs.
    """
    routed_row_offset = _validate_inputs(shared, gate, routed, routed_row_offset)
    output = torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)
    rows, width = shared.shape
    # Empty inputs have no output elements to initialize; no kernel is needed.
    if output.numel() == 0:
        return output
    # Keep gate arithmetic vector-valued even for small Decode shards.
    # The scalar lowering can discard BF16 intermediate rounding despite
    # enable_fp_fusion=False; the row kernel preserves both casts.
    block_m = _GATE_ADD_ROWS_PER_TILE
    block_n = min(_GATE_ADD_FEATURES_PER_TILE, triton.next_power_of_2(width))
    row_blocks = triton.cdiv(rows, block_m)
    vcn_fn = globals().get("get_vectorcore_num")
    if callable(vcn_fn):
        try:
            vcn = vcn_fn()
        except AssertionError:
            vcn = 64
        num_progs = min(vcn, row_blocks)
    else:
        num_progs = row_blocks
    _shared_expert_gate_add_kernel[(num_progs,)](
        shared,
        gate,
        routed,
        output,
        rows,
        width,
        shared.stride(0),
        gate.stride(0),
        routed.stride(0),
        shared.stride(1),
        routed.stride(1),
        routed.shape[0],
        routed_row_offset,
        block_m,
        block_n,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["rows", "routed_rows", "routed_row_offset"])
def _shared_expert_gate_add_kernel(
    shared_ptr,
    gate_ptr,
    routed_ptr,
    output_ptr,
    rows,
    WIDTH: tl.constexpr,
    SHARED_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    ROUTED_STRIDE: tl.constexpr,
    SHARED_COL_STRIDE: tl.constexpr,
    ROUTED_COL_STRIDE: tl.constexpr,
    routed_rows,
    routed_row_offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    row_blocks = (rows + BLOCK_M - 1) // BLOCK_M
    col_blocks: tl.constexpr = (WIDTH + BLOCK_N - 1) // BLOCK_N
    per = row_blocks // num_progs
    rem = row_blocks % num_progs
    start_rb = pid * per + tl.minimum(pid, rem)
    end_rb = start_rb + per + (pid < rem)
    rm = tl.arange(0, BLOCK_M).to(tl.int64)
    cn = tl.arange(0, BLOCK_N).to(tl.int64)
    for rb in tl.range(start_rb, end_rb):
        row = rb.to(tl.int64) * BLOCK_M + rm
        row_mask = row < rows
        g = tl.load(gate_ptr + row * GATE_STRIDE, row_mask, 0).to(tl.float32)
        scale = tl.sigmoid(g).to(gate_ptr.dtype.element_ty).to(tl.float32)
        routed_row = row + routed_row_offset
        r_valid = row_mask & (routed_row < routed_rows)
        for cb in tl.static_range(col_blocks):
            col = cb * BLOCK_N + cn
            cm = col < WIDTH
            mask = row_mask[:, None] & cm[None, :]
            s = tl.load(shared_ptr + row[:, None] * SHARED_STRIDE + col[None, :] * SHARED_COL_STRIDE, mask, 0).to(
                tl.float32
            )
            r = tl.load(
                routed_ptr + routed_row[:, None] * ROUTED_STRIDE + col[None, :] * ROUTED_COL_STRIDE,
                r_valid[:, None] & cm[None, :],
                0,
            ).to(tl.float32)
            gated = (s * scale[:, None]).to(shared_ptr.dtype.element_ty).to(tl.float32)
            tl.store(output_ptr + row[:, None] * WIDTH + col[None, :], gated + r, mask)


def _validate_inputs(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None,
) -> int:
    if routed_row_offset is None:
        if routed.shape != shared.shape:
            raise ValueError("Expected matching shared/routed matrices without a shard offset")
        routed_row_offset = 0
    elif routed_row_offset < 0:
        raise ValueError("Routed row offset must be nonnegative")
    if (
        shared.ndim != 2
        or routed.ndim != 2
        or routed.shape[1] != shared.shape[1]
        or gate.shape not in ((shared.shape[0],), (shared.shape[0], 1))
    ):
        raise ValueError("Expected matching shared/routed matrices and a [tokens] or [tokens, 1] gate")
    if shared.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Shared-expert fusion requires floating-point inputs")
    if any(t.dtype != shared.dtype or t.device != shared.device for t in (gate, routed)):
        raise ValueError("Shared-expert inputs must have matching dtypes and devices")
    return routed_row_offset
