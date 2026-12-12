# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Additional target embedding and eager-prefill RoPE launches."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.rope import has_prefill_rope_row, prefill_rope_position


@triton.jit
def _target_embedding_prepare_kernel(
    ids,
    weight,
    output,
    ID_STRIDE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    OUTPUT_ROW: tl.constexpr,
    OUTPUT_COL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids + row * ID_STRIDE).to(tl.int64)
    token = tl.maximum(token, 0)
    values = tl.load(weight + token * WEIGHT_ROW + col * WEIGHT_COL, col < HIDDEN, other=0)
    tl.store(output + row * OUTPUT_ROW + col * OUTPUT_COL, values, col < HIDDEN)


@triton.jit
def _prepare_hy4_rope_positions(
    positions,
    table,
    deltas,
    linear,
    mapping,
    starts,
    prefill_lens,
    input_positions,
    DIMS: tl.constexpr,
    STRIDE: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    req = tl.load(mapping + batch)
    first = tl.load(starts + batch)
    end = tl.load(starts + batch + 1)
    first_position = tl.load(input_positions + first, mask=first < end, other=0)
    delta = tl.load(deltas + req)
    use_table = has_prefill_rope_row(linear, req, first_position < tl.load(prefill_lens + req))
    row = table + req.to(tl.int64) * DIMS * ROW
    for offset in range(0, end - first, BLOCK):
        lane = offset + tl.arange(0, BLOCK)
        mask = first + lane < end
        absolute = tl.load(input_positions + first + lane, mask=mask, other=0)
        for dim in tl.static_range(DIMS):
            pos = prefill_rope_position(row + dim * ROW, absolute, delta, mask, use_table)
            tl.store(positions + dim * STRIDE + first + lane, pos, mask)


def prepare_target_embeddings(ids: torch.Tensor, weight: torch.Tensor, output: torch.Tensor) -> None:
    """Fill active output rows; strides and output padding belong to the caller."""
    if ids.numel():
        _target_embedding_prepare_kernel[(ids.numel(), triton.cdiv(output.shape[1], 256))](
            ids,
            weight,
            output,
            ids.stride(0),
            *weight.stride(),
            *output.stride(),
            output.shape[1],
            256,
        )


def prepare_prefill_positions(
    positions: torch.Tensor,
    table: torch.Tensor,
    deltas: torch.Tensor,
    linear: torch.Tensor,
    mapping: torch.Tensor,
    starts: torch.Tensor,
    prefill_lens: torch.Tensor,
    input_positions: torch.Tensor,
    row_size: int,
) -> None:
    """Write only scheduled three-axis positions, retaining executor-owned buffers."""
    _prepare_hy4_rope_positions[(mapping.shape[0],)](
        positions,
        table,
        deltas,
        linear,
        mapping,
        starts,
        prefill_lens,
        input_positions,
        DIMS=positions.shape[0],
        STRIDE=positions.stride(0),
        ROW=row_size,
        BLOCK=1024,
    )
