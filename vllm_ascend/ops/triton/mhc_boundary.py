# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused manifold hyper-connection (mHC) sub-layer boundary for Atlas A3.

Models with manifold hyper-connections keep ``hc_mult`` residual streams per
token. Every sub-layer boundary runs three operators over the ``[T, m, H]``
residual state: the post-layer recombination, the delayed stream collapse that
builds the next sub-layer input, and the RMSNorm of that input. The collapse
output only exists to be normalized, so the unfused sequence writes it to HBM
and reads it straight back.

This kernel keeps the collapse accumulator resident in UB for one token row and
emits the updated BF16 residual state plus the normalized BF16 sub-layer input
in a single launch. The arithmetic reproduces the unfused sequence operation by
operation, including every BF16 rounding boundary, so the fused and unfused
paths stay interchangeable.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# One program owns a whole token row so the collapse accumulator never spills,
# which bounds the hidden size this kernel accepts.
MHC_MAX_HIDDEN_SIZE = 8192
# Column tile width. Four BF16 residual streams plus the FP32 working tiles of
# one part stay well inside the 192 KB A3 unified buffer at this width.
MHC_PREFERRED_PART_SIZE = 2048
# Full parts emitted before the masked tail part; the kernel unrolls them.
MHC_MAX_FULL_PARTS = 3
# The kernel loads the residual streams individually to keep the recombination
# in the same order as the unfused operator.
MHC_STREAMS = 4


@triton.jit
def _collapse_part(
    sublayer_out_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    pre_mix_ptr,
    updated_ptr,
    columns,
    HIDDEN_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Recombine one column slice of every stream and collapse it."""
    if MASKED:
        mask = columns < HIDDEN_SIZE
        y = tl.load(sublayer_out_ptr + columns, mask=mask, other=0.0).to(tl.float32)
        r0 = tl.load(residual_ptr + columns, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(residual_ptr + HIDDEN_SIZE + columns, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(residual_ptr + 2 * HIDDEN_SIZE + columns, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(residual_ptr + 3 * HIDDEN_SIZE + columns, mask=mask, other=0.0).to(tl.float32)
    else:
        y = tl.load(sublayer_out_ptr + columns).to(tl.float32)
        r0 = tl.load(residual_ptr + columns).to(tl.float32)
        r1 = tl.load(residual_ptr + HIDDEN_SIZE + columns).to(tl.float32)
        r2 = tl.load(residual_ptr + 2 * HIDDEN_SIZE + columns).to(tl.float32)
        r3 = tl.load(residual_ptr + 3 * HIDDEN_SIZE + columns).to(tl.float32)
    merged = tl.full(columns.shape, 0.0, tl.float32)
    for stream in tl.static_range(HC_MULT):
        # The post-layer operator starts from the injected sub-layer output and
        # adds the incoming streams in index order.
        value = y * tl.load(post_ptr + stream)
        value += r0 * tl.load(comb_ptr + stream)
        value += r1 * tl.load(comb_ptr + HC_MULT + stream)
        value += r2 * tl.load(comb_ptr + 2 * HC_MULT + stream)
        value += r3 * tl.load(comb_ptr + 3 * HC_MULT + stream)
        rounded = value.to(tl.bfloat16)
        if MASKED:
            tl.store(updated_ptr + stream * HIDDEN_SIZE + columns, rounded, mask=columns < HIDDEN_SIZE)
        else:
            tl.store(updated_ptr + stream * HIDDEN_SIZE + columns, rounded)
        # The collapse reads the materialized BF16 residual state, so round
        # before reusing the value.
        merged += rounded.to(tl.float32) * tl.load(pre_mix_ptr + stream)
    # RMSNorm consumes the BF16 collapse output the unfused operator writes.
    return merged.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _normalize_part(
    collapsed,
    weight_ptr,
    normalized_ptr,
    columns,
    reciprocal_rms,
    HIDDEN_SIZE: tl.constexpr,
    MASKED: tl.constexpr,
):
    if MASKED:
        mask = columns < HIDDEN_SIZE
        gamma = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
        tl.store(normalized_ptr + columns, ((collapsed * reciprocal_rms) * gamma).to(tl.bfloat16), mask=mask)
    else:
        gamma = tl.load(weight_ptr + columns).to(tl.float32)
        tl.store(normalized_ptr + columns, ((collapsed * reciprocal_rms) * gamma).to(tl.bfloat16))


@triton.jit
def _mhc_boundary_norm_kernel(
    sublayer_out_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    pre_mix_ptr,
    weight_ptr,
    updated_ptr,
    normalized_ptr,
    epsilon,
    HIDDEN_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    PART_SIZE: tl.constexpr,
    NUM_FULL_PARTS: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    sublayer_out_ptr += token * HIDDEN_SIZE
    residual_ptr += token * HC_MULT * HIDDEN_SIZE
    updated_ptr += token * HC_MULT * HIDDEN_SIZE
    normalized_ptr += token * HIDDEN_SIZE
    post_ptr += token * HC_MULT
    comb_ptr += token * HC_MULT * HC_MULT
    pre_mix_ptr += token * HC_MULT

    columns = tl.arange(0, PART_SIZE)
    part0 = _collapse_part(
        sublayer_out_ptr,
        residual_ptr,
        post_ptr,
        comb_ptr,
        pre_mix_ptr,
        updated_ptr,
        columns,
        HIDDEN_SIZE,
        HC_MULT,
        False,
    )
    sum_of_squares = tl.sum(part0 * part0, axis=0)
    if NUM_FULL_PARTS > 1:
        columns1 = PART_SIZE + columns
        part1 = _collapse_part(
            sublayer_out_ptr,
            residual_ptr,
            post_ptr,
            comb_ptr,
            pre_mix_ptr,
            updated_ptr,
            columns1,
            HIDDEN_SIZE,
            HC_MULT,
            False,
        )
        sum_of_squares += tl.sum(part1 * part1, axis=0)
    if NUM_FULL_PARTS > 2:
        columns2 = 2 * PART_SIZE + columns
        part2 = _collapse_part(
            sublayer_out_ptr,
            residual_ptr,
            post_ptr,
            comb_ptr,
            pre_mix_ptr,
            updated_ptr,
            columns2,
            HIDDEN_SIZE,
            HC_MULT,
            False,
        )
        sum_of_squares += tl.sum(part2 * part2, axis=0)
    if TAIL_BLOCK > 0:
        tail_columns = NUM_FULL_PARTS * PART_SIZE + tl.arange(0, TAIL_BLOCK)
        tail = _collapse_part(
            sublayer_out_ptr,
            residual_ptr,
            post_ptr,
            comb_ptr,
            pre_mix_ptr,
            updated_ptr,
            tail_columns,
            HIDDEN_SIZE,
            HC_MULT,
            True,
        )
        sum_of_squares += tl.sum(tail * tail, axis=0)

    reciprocal_rms = tl.rsqrt(sum_of_squares / HIDDEN_SIZE + epsilon)
    _normalize_part(part0, weight_ptr, normalized_ptr, columns, reciprocal_rms, HIDDEN_SIZE, False)
    if NUM_FULL_PARTS > 1:
        _normalize_part(part1, weight_ptr, normalized_ptr, columns1, reciprocal_rms, HIDDEN_SIZE, False)
    if NUM_FULL_PARTS > 2:
        _normalize_part(part2, weight_ptr, normalized_ptr, columns2, reciprocal_rms, HIDDEN_SIZE, False)
    if TAIL_BLOCK > 0:
        _normalize_part(tail, weight_ptr, normalized_ptr, tail_columns, reciprocal_rms, HIDDEN_SIZE, True)


def plan_mhc_boundary_parts(hidden_size: int) -> tuple[int, int, int] | None:
    """Split a token row into power-of-two column parts, or report no plan."""
    if not 0 < hidden_size <= MHC_MAX_HIDDEN_SIZE:
        return None
    part_size = min(MHC_PREFERRED_PART_SIZE, 1 << (hidden_size.bit_length() - 1))
    while hidden_size // part_size > MHC_MAX_FULL_PARTS:
        part_size *= 2
    num_full_parts = hidden_size // part_size
    tail = hidden_size - num_full_parts * part_size
    return part_size, num_full_parts, triton.next_power_of_2(tail) if tail else 0


def mhc_boundary_fusion_applies(hidden_size: int, hc_mult: int, dtype: torch.dtype) -> bool:
    """Return whether this kernel covers the given boundary geometry."""
    return hc_mult == MHC_STREAMS and dtype == torch.bfloat16 and plan_mhc_boundary_parts(hidden_size) is not None


def _validate(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[int, int, int]:
    if residual.ndim != 3:
        raise ValueError("the mHC residual state must be [tokens, streams, hidden_size]")
    rows, hc_mult, hidden_size = (int(size) for size in residual.shape)
    if hc_mult != MHC_STREAMS:
        raise ValueError(f"the fused mHC boundary covers {MHC_STREAMS} streams, got {hc_mult}")
    if sublayer_out.shape != (rows, hidden_size):
        raise ValueError(f"the sub-layer output must have shape {(rows, hidden_size)}")
    if post.shape != (rows, hc_mult) or pre_mix.shape != (rows, hc_mult):
        raise ValueError(f"the injection and collapse weights must have shape {(rows, hc_mult)}")
    if comb.shape != (rows, hc_mult, hc_mult):
        raise ValueError(f"the inter-stream weights must have shape {(rows, hc_mult, hc_mult)}")
    if weight.shape != (hidden_size,):
        raise ValueError(f"the norm weight must have shape {(hidden_size,)}")
    for name, tensor in (
        ("sub-layer output", sublayer_out),
        ("residual state", residual),
        ("injection weights", post),
        ("inter-stream weights", comb),
        ("collapse weights", pre_mix),
        ("norm weight", weight),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"the fused mHC boundary requires a contiguous {name}")
    return rows, hc_mult, hidden_size


def _mhc_boundary_norm(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hc_mult, hidden_size = _validate(sublayer_out, residual, post, comb, pre_mix, weight)
    parts = plan_mhc_boundary_parts(hidden_size)
    if parts is None:
        raise ValueError(f"the fused mHC boundary does not cover hidden size {hidden_size}")
    part_size, num_full_parts, tail_block = parts
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(sublayer_out)
    if rows:
        _mhc_boundary_norm_kernel[(rows,)](
            sublayer_out,
            residual,
            post,
            comb,
            pre_mix,
            weight,
            updated,
            normalized,
            float(epsilon),
            HIDDEN_SIZE=hidden_size,
            HC_MULT=hc_mult,
            PART_SIZE=part_size,
            NUM_FULL_PARTS=num_full_parts,
            TAIL_BLOCK=tail_block,
            # Triton compiler option, consumed by the launcher rather than the
            # kernel. It keeps the multiply and the add separate, matching the
            # unfused operators.
            enable_fp_fusion=False,
        )
    return updated, normalized


def _mhc_boundary_norm_fake(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del post, comb, pre_mix, weight, epsilon
    return torch.empty_like(residual), torch.empty_like(sublayer_out)


direct_register_custom_op(
    op_name="ascend_mhc_boundary_norm",
    op_func=_mhc_boundary_norm,
    fake_impl=_mhc_boundary_norm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _fallback_mhc_boundary_norm(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate(sublayer_out, residual, post, comb, pre_mix, weight)
    hc_mult = residual.shape[-2]
    updated = sublayer_out.float().unsqueeze(-2) * post.float().unsqueeze(-1)
    for stream in range(hc_mult):
        updated.add_(residual[:, stream, :].float().unsqueeze(-2) * comb[:, stream, :].float().unsqueeze(-1))
    updated = updated.to(residual.dtype)
    collapsed = torch.zeros_like(sublayer_out, dtype=torch.float32)
    for stream in range(hc_mult):
        collapsed.add_(updated[:, stream, :].float() * pre_mix[:, stream].unsqueeze(-1))
    collapsed = collapsed.to(sublayer_out.dtype).float()
    reciprocal_rms = torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + epsilon)
    normalized = (collapsed * reciprocal_rms * weight.float()).to(sublayer_out.dtype)
    return updated, normalized


def mhc_boundary_norm(
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recombine, collapse and normalize one mHC sub-layer boundary.

    Returns the updated BF16 residual state and the normalized BF16 input of
    the next sub-layer.
    """
    if residual.device.type != "npu":
        return _fallback_mhc_boundary_norm(sublayer_out, residual, post, comb, pre_mix, weight, epsilon)
    return torch.ops.vllm.ascend_mhc_boundary_norm(
        sublayer_out,
        residual,
        post,
        comb,
        pre_mix,
        weight,
        epsilon,
    )


__all__ = [
    "MHC_MAX_HIDDEN_SIZE",
    "MHC_STREAMS",
    "mhc_boundary_fusion_applies",
    "mhc_boundary_norm",
    "plan_mhc_boundary_parts",
]
