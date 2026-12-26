# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compute Qwen4Exp expert projections in token-major, top-k order."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _indexed_expert_mv_kernel(
    x_ptr,
    weight_ptr,
    ids_ptr,
    out_ptr,
    K: tl.constexpr,
    N: tl.constexpr,
    FAN_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    route = pid // (N // BLOCK_N)
    cols = (pid % (N // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(ids_ptr + route)
    # Graph padding can carry sentinel ids. Check before narrowing to int32.
    valid = (expert >= 0) & (expert < 256)
    expert = tl.where(valid, expert, 0).to(tl.int32)
    # The matrix unit needs 16 rows. Only lane zero reads or writes a token.
    lanes = tl.arange(0, 16)
    acc = tl.zeros((16, BLOCK_N), tl.float32)
    for i in range(K // BLOCK_K):
        k = i * BLOCK_K + tl.arange(0, BLOCK_K)
        offsets = (route // FAN_OUT + lanes[:, None]) * K + k[None, :]
        a = tl.load(x_ptr + offsets, mask=lanes[:, None] == 0, other=0.0)
        b = tl.load(weight_ptr + (expert * K + k[:, None]) * N + cols[None, :])
        acc = tl.dot(a, b, acc)
    dest = out_ptr + (route + lanes[:, None]) * N + cols[None, :]
    tl.store(dest, tl.where(valid, acc, 0.0), mask=lanes[:, None] == 0)


def indexed_expert_mv(x: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Project one to four top-8 tokens with contiguous BF16 ND weights.

    Gate/up reads one input per token. Down reads one input per route.
    Returns a fresh BF16 matrix in flattened route order. No inputs are mutated.
    The caller selects the A3 backend and guarantees ND weight storage.
    """
    if ids.ndim != 2 or not 1 <= ids.shape[0] <= 4 or ids.shape[1] != 8 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a [1..4, 8] integer routing table")
    if x.device.type != "npu" or weight.device != x.device or ids.device != x.device:
        raise ValueError("All inputs must be on the same NPU")
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or not all(t.is_contiguous() for t in (x, weight, ids)):
        raise ValueError("Expected contiguous BF16 activations and weights and contiguous route ids")
    tokens = ids.shape[0]
    if weight.shape == (256, 2048, 256) and x.shape == (tokens, 2048):
        fan_out = 8
        block_k, block_n = (512, 128) if tokens == 1 else (256, 256)
    elif weight.shape == (256, 128, 2048) and x.shape == (ids.numel(), 128):
        fan_out = 1
        block_k, block_n = 128, 512 if tokens == 2 else 1024
    else:
        raise ValueError("Unsupported Qwen4Exp expert projection dimensions")
    _, k, n = weight.shape
    out = x.new_empty((ids.numel(), n))
    _indexed_expert_mv_kernel[(ids.numel() * (n // block_n),)](x, weight, ids, out, k, n, fan_out, block_k, block_n)
    return out
