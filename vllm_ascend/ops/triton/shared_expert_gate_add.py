# SPDX-License-Identifier: Apache-2.0
"""Fused local-DP shard combine: routed + sigmoid(gate) * shared."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _shared_expert_gate_add_shard_kernel(
        routed_ptr,
        shared_ptr,
        gate_ptr,
        out_ptr,
        stride_r_row,
        stride_s_row,
        stride_g_row,
        stride_o_row,
        hidden_size,
        HAS_GATE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        if HAS_GATE:
            g = tl.load(gate_ptr + row * stride_g_row).to(tl.float32)
            scale = tl.sigmoid(g)
        else:
            scale = 1.0

        for col_start in range(0, hidden_size, BLOCK_H):
            offs = col_start + tl.arange(0, BLOCK_H)
            mask = offs < hidden_size
            r = tl.load(routed_ptr + row * stride_r_row + offs, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(shared_ptr + row * stride_s_row + offs, mask=mask, other=0.0).to(tl.float32)
            res = r + scale * s
            tl.store(out_ptr + row * stride_o_row + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


def shared_expert_gate_add_shard(
    routed_shard: torch.Tensor,
    shared_shard: torch.Tensor,
    gate_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``routed_shard + sigmoid(gate_logits) * shared_shard`` on the local shard."""
    if routed_shard.ndim != 2 or shared_shard.shape != routed_shard.shape:
        raise ValueError(
            f"Expected matching 2D shards, got routed={tuple(routed_shard.shape)}, shared={tuple(shared_shard.shape)}"
        )
    rows, hidden_size = routed_shard.shape
    if rows == 0 or hidden_size == 0:
        return torch.empty_like(routed_shard)

    has_gate = gate_logits is not None
    if has_gate:
        assert gate_logits is not None
        if gate_logits.shape[0] != rows or gate_logits.numel() != rows:
            raise ValueError(f"Expected gate_logits shape ({rows}, 1) or ({rows},), got {tuple(gate_logits.shape)}")

    if not HAS_TRITON or routed_shard.device.type != "npu":
        if has_gate:
            assert gate_logits is not None
            g = torch.sigmoid(gate_logits.reshape(rows, 1).float())
            return (routed_shard.float() + g * shared_shard.float()).to(routed_shard.dtype)
        return routed_shard + shared_shard

    r_in = routed_shard if routed_shard.stride(-1) == 1 else routed_shard.contiguous()
    s_in = shared_shard if shared_shard.stride(-1) == 1 else shared_shard.contiguous()
    if has_gate:
        assert gate_logits is not None
        g_flat = gate_logits.reshape(rows)
        g_in = g_flat if g_flat.is_contiguous() else g_flat.contiguous()
        stride_g_row = g_in.stride(0)
    else:
        g_in = r_in
        stride_g_row = 0

    out = torch.empty((rows, hidden_size), dtype=r_in.dtype, device=r_in.device)
    block_h = min(triton.next_power_of_2(hidden_size), 2048)
    _shared_expert_gate_add_shard_kernel[(rows,)](
        r_in,
        s_in,
        g_in,
        out,
        r_in.stride(0),
        s_in.stride(0),
        stride_g_row,
        out.stride(0),
        hidden_size,
        HAS_GATE=has_gate,
        BLOCK_H=block_h,
    )
    return out
