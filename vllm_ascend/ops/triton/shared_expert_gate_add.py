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
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.load(gate_ptr + row * stride_g_row).to(tl.float32)
        # Match the two BF16 intermediates in _apply_output_gate. On A3 a
        # scalar BF16 cast followed by widening can be folded away. Round the
        # sigmoid to nearest even explicitly, once per row.
        bits = tl.sigmoid(g).to(tl.int32, bitcast=True)
        lsb = (bits >> 16) & 1
        scale = ((bits + 0x7FFF + lsb) & -65536).to(tl.float32, bitcast=True)

        for col_start in range(0, hidden_size, BLOCK_H):
            offs = col_start + tl.arange(0, BLOCK_H)
            mask = offs < hidden_size
            r = tl.load(routed_ptr + row * stride_r_row + offs, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(shared_ptr + row * stride_s_row + offs, mask=mask, other=0.0).to(tl.float32)
            gated = (scale * s).to(tl.bfloat16).to(tl.float32)
            res = r + gated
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
    if gate_logits is None:
        return routed_shard + shared_shard
    if gate_logits.shape not in ((rows,), (rows, 1)):
        raise ValueError(f"Expected gate_logits shape ({rows}, 1) or ({rows},), got {tuple(gate_logits.shape)}")
    if (
        not HAS_TRITON
        or routed_shard.device.type != "npu"
        or not (routed_shard.dtype == shared_shard.dtype == gate_logits.dtype == torch.bfloat16)
        or rows == 0
        or hidden_size == 0
    ):
        return routed_shard + torch.sigmoid(gate_logits.reshape(rows, 1)) * shared_shard

    r_in = routed_shard if routed_shard.stride(-1) == 1 else routed_shard.contiguous()
    s_in = shared_shard if shared_shard.stride(-1) == 1 else shared_shard.contiguous()
    g_in = gate_logits.reshape(rows)

    out = torch.empty((rows, hidden_size), dtype=r_in.dtype, device=r_in.device)
    block_h = min(triton.next_power_of_2(hidden_size), 2048)
    _shared_expert_gate_add_shard_kernel[(rows,)](
        r_in,
        s_in,
        g_in,
        out,
        r_in.stride(0),
        s_in.stride(0),
        g_in.stride(0),
        out.stride(0),
        hidden_size,
        BLOCK_H=block_h,
    )
    return out
