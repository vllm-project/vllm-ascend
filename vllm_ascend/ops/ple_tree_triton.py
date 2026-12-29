# SPDX-License-Identifier: Apache-2.0
"""Experimental true-tree PLE fusion; no production caller is changed.

BF16 inputs/history/weights, integer topologically ordered parents. The caller
owns history gathering and accepted-path transactions; this op mutates none.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.bf16_rounding import round_bf16_rne_fp32


@triton.jit
def _ple_tree_kernel(
    x_ptr,
    parents_ptr,
    prefix_ptr,
    weight_ptr,
    residual_ptr,
    outer_ptr,
    out_ptr,
    XB: tl.constexpr,
    XN: tl.constexpr,
    XC: tl.constexpr,
    PB: tl.constexpr,
    PN: tl.constexpr,
    HB: tl.constexpr,
    HT: tl.constexpr,
    HC: tl.constexpr,
    WC: tl.constexpr,
    WK: tl.constexpr,
    RB: tl.constexpr,
    RN: tl.constexpr,
    RC: tl.constexpr,
    OB: tl.constexpr,
    ON: tl.constexpr,
    OC: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    DILATION: tl.constexpr,
    HISTORY: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    channels = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    node = tl.program_id(1)
    batch = tl.program_id(2)
    channel_ok = channels < C
    acc = tl.zeros((BLOCK_C,), tl.float32)
    # Same oldest-to-current tap order and FP32 acc += weight*tap form as
    # native ple_conv_spec. Parent walks retain real branches and shared roots.
    for tap in tl.static_range(0, K):
        ancestor = node
        for _distance in tl.static_range(0, (K - 1 - tap) * DILATION):
            parent = tl.load(parents_ptr + batch * PB + ancestor * PN, mask=(ancestor >= 0) & (ancestor < N), other=-1)
            ancestor = tl.where(ancestor >= 0, parent, ancestor - 1)
        from_input = (ancestor >= 0) & (ancestor < N)
        history_index = HISTORY + ancestor
        source_x = tl.load(x_ptr + batch * XB + ancestor * XN + channels * XC, mask=channel_ok & from_input, other=0.0)
        source_history = tl.load(
            prefix_ptr + batch * HB + history_index * HT + channels * HC,
            mask=channel_ok & (~from_input) & (history_index >= 0) & (history_index < HISTORY),
            other=0.0,
        )
        value = tl.where(from_input, source_x, source_history).to(tl.float32)
        weight = tl.load(weight_ptr + channels * WC + tap * WK, mask=channel_ok, other=0.0).to(tl.float32)
        acc += weight * value
    # Match native _store_ple_conv_output boundaries; do not fold BF16 rounds.
    conv = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    activated = (conv * tl.sigmoid(conv)).to(out_ptr.dtype.element_ty)
    output = activated
    if FUSE_RESIDUAL:
        residual = tl.load(residual_ptr + batch * RB + node * RN + channels * RC, mask=channel_ok, other=0.0)
        if out_ptr.dtype.element_ty == tl.bfloat16:
            output = round_bf16_rne_fp32(residual.to(tl.float32) + activated.to(tl.float32))
        else:
            output = (residual + activated).to(out_ptr.dtype.element_ty)
        outer = tl.load(outer_ptr + batch * OB + node * ON + channels * OC, mask=channel_ok, other=0.0)
        output = outer.to(tl.float32) + output.to(tl.float32)
    tl.store(out_ptr + (batch * N + node) * C + channels, output, mask=channel_ok)


def tree_ple_fused(inputs, parents, prefix, weights, dilation, residual=None, outer_residual=None):
    """Return fresh [B,N,C] output; never alter state, parents or residual.

    Topology precondition: parents[b,0]=-1 and -1<=parents[b,n]<n. This is
    provided by the real proposal owner, not inspected through forward D2H.
    Dilation1..3/kernel2..4 are intentionally bounded for this first candidate.
    Noncontiguous nonnegative-stride input/history/weight/residual views are
    addressed directly; no implicit contiguous conversion or Torch fallback.
    ``outer_residual`` enables native two-add semantics and requires residual.
    Without it the result is activated convolution, as in the existing helper.
    """
    if type(dilation) is not int or not 1 <= dilation <= 3:
        raise ValueError("dilation must be an integer in1..3")
    if inputs.ndim != 3 or weights.ndim != 2 or parents.ndim != 2 or prefix.ndim != 3:
        raise ValueError("Expected inputs/prefix BNC, parents BN and weights CK")
    batch, nodes, channels = inputs.shape
    taps = weights.shape[1]
    history = (taps - 1) * dilation
    if batch < 1 or nodes < 1 or channels < 1 or not 2 <= taps <= 4:
        raise ValueError("Nonempty BNC and kernel2..4 required")
    if parents.shape != (batch, nodes) or weights.shape[0] != channels or prefix.shape != (batch, history, channels):
        raise ValueError("Mismatched PLE tree shapes or history")
    if parents.dtype not in (torch.int32, torch.int64):
        raise ValueError("Tree parents must be int32 or int64")
    values = (inputs, prefix, weights)
    if any(value.dtype != torch.bfloat16 or value.device != inputs.device for value in values):
        raise ValueError("BF16 inputs/history/weights on one device required")
    if parents.device != inputs.device:
        raise ValueError("Parents must share the input device")
    if outer_residual is not None:
        if residual is None:
            raise ValueError("Fused outer residual requires residual")
        for value in (residual, outer_residual):
            if value.shape != inputs.shape or value.dtype != inputs.dtype or value.device != inputs.device:
                raise ValueError("Residual shape/dtype/device must match inputs")
    out = torch.empty(inputs.shape, dtype=inputs.dtype, device=inputs.device)
    old = residual if outer_residual is not None else inputs
    outer = outer_residual if outer_residual is not None else inputs
    _ple_tree_kernel[(triton.cdiv(channels, 512), nodes, batch)](
        inputs,
        parents,
        prefix,
        weights,
        old,
        outer,
        out,
        *inputs.stride(),
        *parents.stride(),
        *prefix.stride(),
        *weights.stride(),
        *old.stride(),
        *outer.stride(),
        nodes,
        channels,
        taps,
        dilation,
        history,
        outer_residual is not None,
        512,
        num_warps=8,
    )
    return out


class ModelNew(torch.nn.Module):
    """Validation adapter only; production transactions keep their reference."""

    def __init__(self, dilation=3):
        super().__init__()
        self.dilation = dilation

    def forward(self, inputs, parents, prefix, weights, residual=None, outer_residual=None):
        return tree_ple_fused(inputs, parents, prefix, weights, self.dilation, residual, outer_residual)
