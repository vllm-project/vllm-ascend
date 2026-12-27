# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Triton fused dequant-on-load / quant-on-write for the GDN ssm_state pool.

Collapses the torch-level decode wrapper's per-step elementwise chain (many
small kernels) into one fused kernel per direction:

- ``_dequant_gather_ssm_states_kernel``: read int8 pool rows + fp32 scales,
  store dequantized fp32 rows (decode begin / prefill initial state).
- ``_quant_scatter_ssm_states_kernel``: quantize fp32 rows per
  ``(state row, head, Dv)`` group along Dk (amax reduction inside the
  program), store int8 rows + fresh scales (decode commit / prefill write
  back).

Quantization math matches :mod:`vllm_ascend.ops.gdn_state_quant` (torch
reference): symmetric, ``scale = amax / qmax`` with zero-amax groups kept at
scale 1.0, round half away from zero, clamp to ``[-qmax, qmax]``.

Layout contract per state row: ``[Nv, Dv, Dk]`` with Dk innermost and
contiguous; the matching scale row is ``[Nv, Dv, 1]`` flattened head-major.
``null_block_id`` semantics follow the caller: the pool-scatter wrapper
passes ``-1`` so nothing is skipped and padding rows keep writing the
reserved null slot 0, mirroring how the stock recurrent kernel tolerates
``NULL_BLOCK_ID`` entries in state indices.
"""

import math

import torch
from vllm.triton_utils import tl, triton

# Guard against absurd inner widths so a layout mismatch fails loudly in the
# wrapper instead of compiling an unbounded kernel tile.
_MAX_KERNEL_DK = 4096


def validate_quant_state_layout(state: torch.Tensor, scale: torch.Tensor) -> None:
    """Check the int8 pool / scale pool pairing described in the module doc."""
    if state.dtype != torch.int8:
        raise ValueError(f"quantized GDN state pool must be int8, got {state.dtype}")
    if scale.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"GDN state scale pool must be fp32/bf16/fp16, got {scale.dtype}")
    if scale.device != state.device:
        raise ValueError("GDN state and scale pools must share a device")
    if scale.ndim < 2 or scale.shape[0] != state.shape[0]:
        raise ValueError(f"GDN scale pool rows ({scale.shape[0]}) must match state rows ({state.shape[0]})")
    dk = state.shape[-1]
    if dk < 1 or dk > _MAX_KERNEL_DK:
        raise ValueError(f"GDN state innermost Dk={dk} outside the supported kernel range")
    groups = math.prod(state.shape[1:]) // dk
    if math.prod(scale.shape[1:]) != groups:
        raise ValueError(
            f"GDN scale pool holds {math.prod(scale.shape[1:])} scalars per row, "
            f"expected one per (head, Dv) group: {groups}"
        )
    if scale.stride(0) < groups:
        raise ValueError("GDN scale pool stride(0) must cover the flattened group count")
    if not scale[0].is_contiguous():
        raise ValueError("each GDN scale pool row must be contiguous")


@triton.jit
def _quant_scatter_ssm_states_kernel(
    state_ptr,
    scale_ptr,
    indices_ptr,
    source_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_source_batch: tl.int64,
    stride_scale_batch: tl.int64,
    num_groups,
    groups_per_program: tl.constexpr,
    DK: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    QMAX: tl.constexpr,
    null_block_id,
):
    """Quantize fp source rows and write int8 rows + scales into the pool.

    One program covers ``groups_per_program`` consecutive (head, Dv) groups
    of one batch row; the amax reduction runs along Dk inside the program.
    Rows whose slot id is <= ``null_block_id`` are skipped without touching
    the pool.
    """
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    if state_idx <= null_block_id:
        return
    group_base = block_idx * groups_per_program
    group_offs = group_base + tl.arange(0, groups_per_program)
    group_mask = group_offs < num_groups
    dk_offs = tl.arange(0, BLOCK_DK)
    dk_mask = dk_offs < DK
    tile_mask = group_mask[:, None] & dk_mask[None, :]
    values = tl.load(
        source_ptr + batch_idx * stride_source_batch + group_offs[:, None] * DK + dk_offs[None, :],
        mask=tile_mask,
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(values), axis=1)
    scale = tl.where(amax > 0.0, amax / QMAX, 1.0)
    divided = values / scale[:, None]
    rounded = tl.where(divided >= 0.0, tl.floor(divided + 0.5), tl.ceil(divided - 0.5))
    q = tl.minimum(tl.maximum(rounded, -QMAX * 1.0), QMAX * 1.0)
    tl.store(
        state_ptr + state_idx * stride_state_batch + group_offs[:, None] * DK + dk_offs[None, :],
        q.to(tl.int8),
        mask=tile_mask,
    )
    tl.store(scale_ptr + state_idx * stride_scale_batch + group_offs, scale, mask=group_mask)


@triton.jit
def _dequant_gather_ssm_states_kernel(
    state_ptr,
    scale_ptr,
    indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_has_initial_state,
    stride_scale_batch: tl.int64,
    row_size: tl.constexpr,
    num_groups,
    groups_per_program: tl.constexpr,
    DK: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    HAS_INIT: tl.constexpr,
):
    """Read int8 pool rows + scales and store dequantized fp32 rows.

    With ``HAS_INIT`` set, rows whose ``has_initial_state`` flag is false are
    stored as zeros without dereferencing their (possibly garbage sentinel)
    slot id — same contract as the stock ``_gather_ssm_states_kernel``. With
    ``HAS_INIT`` unset (decode scratch, all indices valid) the gate compiles
    out entirely.
    """
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    if HAS_INIT:
        has_state = tl.load(has_initial_state_ptr + batch_idx * stride_has_initial_state).to(tl.int1)
    else:
        has_state = (batch_idx >= 0).to(tl.int1)
    state_idx = tl.load(
        indices_ptr + batch_idx * stride_indices,
        mask=has_state,
        other=0,
    ).to(tl.int64)
    group_base = block_idx * groups_per_program
    group_offs = group_base + tl.arange(0, groups_per_program)
    group_mask = group_offs < num_groups
    dk_offs = tl.arange(0, BLOCK_DK)
    dk_mask = dk_offs < DK
    tile_mask = group_mask[:, None] & dk_mask[None, :]
    values = tl.load(
        state_ptr + state_idx * stride_state_batch + group_offs[:, None] * DK + dk_offs[None, :],
        mask=tile_mask & has_state,
        other=0.0,
    ).to(tl.float32)
    scale = tl.load(
        scale_ptr + state_idx * stride_scale_batch + group_offs,
        mask=group_mask & has_state,
        other=0.0,
    ).to(tl.float32)
    out = values * scale[:, None]
    tl.store(
        output_ptr + batch_idx * row_size + group_offs[:, None] * DK + dk_offs[None, :],
        out,
        mask=tile_mask,
    )


def _quant_tile_shape(dk: int) -> tuple[int, int]:
    """Pick (groups_per_program, block_dk) so a program covers ~1024 elems.

    Mirrors the stock kernels' STATE_IO_BLOCK_SIZE geometry: with Dk=128 one
    program quantizes/dequantizes 8 consecutive groups (1024 elements).
    """
    if dk <= 1:
        return 1, max(1, triton.next_power_of_2(dk))
    block_dk = triton.next_power_of_2(dk)
    if dk <= triton.next_power_of_2(1024) and (1024 % dk == 0) and (dk & (dk - 1)) == 0:
        groups = 1024 // dk
    else:
        groups = 1
    return groups, block_dk


def triton_dequant_gather_rows(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Fused gather + dequantize: returns fp32 rows ``[len(indices), Nv, Dv, Dk]``."""
    validate_quant_state_layout(ssm_pool, scale_pool)
    row_size = math.prod(ssm_pool.shape[1:])
    dk = ssm_pool.shape[-1]
    num_groups = row_size // dk
    groups_per_program, block_dk = _quant_tile_shape(dk)
    output = torch.empty(
        (indices.numel(), *ssm_pool.shape[1:]),
        dtype=torch.float32,
        device=ssm_pool.device,
    )
    if indices.numel() == 0:
        return output
    grid = (triton.cdiv(num_groups, groups_per_program), indices.numel())
    _dequant_gather_ssm_states_kernel[grid](
        ssm_pool,
        scale_pool,
        indices,
        # HAS_INIT=False: the has_initial_state gate compiles out and this
        # pointer is never dereferenced (decode indices are always valid).
        indices,
        output,
        ssm_pool.stride(0),
        indices.stride(0),
        indices.stride(0),
        scale_pool.stride(0),
        row_size=row_size,
        num_groups=num_groups,
        groups_per_program=groups_per_program,
        DK=dk,
        BLOCK_DK=block_dk,
        HAS_INIT=False,
        num_warps=8,
    )
    return output


def triton_quant_scatter_rows_(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    indices: torch.Tensor,
    src: torch.Tensor,
    qmax: int,
) -> None:
    """Fused quantize + scatter: writes int8 rows and fresh scales into the pools."""
    validate_quant_state_layout(ssm_pool, scale_pool)
    row_size = math.prod(ssm_pool.shape[1:])
    dk = ssm_pool.shape[-1]
    num_groups = row_size // dk
    groups_per_program, block_dk = _quant_tile_shape(dk)
    if indices.numel() == 0:
        return
    grid = (triton.cdiv(num_groups, groups_per_program), indices.numel())
    _quant_scatter_ssm_states_kernel[grid](
        ssm_pool,
        scale_pool,
        indices,
        src,
        ssm_pool.stride(0),
        indices.stride(0),
        src.stride(0),
        scale_pool.stride(0),
        num_groups,
        groups_per_program=groups_per_program,
        DK=dk,
        BLOCK_DK=block_dk,
        QMAX=qmax,
        null_block_id=-1,
        num_warps=8,
    )
