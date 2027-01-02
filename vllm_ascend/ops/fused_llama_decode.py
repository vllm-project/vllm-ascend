#
# Copyright (c) 2026 youlituao. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
"""AscendC fused operators for BF16 Llama-style single-token decode."""

import torch

_HEAD_DIM = 128
_MAX_HIDDEN = 4096


def can_use_qkv_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
) -> bool:
    """Return whether the fused QKV+RoPE AscendC kernel supports these inputs."""
    if num_q_heads <= 0 or num_kv_heads <= 0:
        return False
    if x.dim() != 2 or x.size(0) != 1:
        return False
    hidden = x.size(1)
    if hidden <= 0 or hidden > _MAX_HIDDEN or hidden % 16 != 0:
        return False
    total_out = (num_q_heads + 2 * num_kv_heads) * _HEAD_DIM
    if weight.dim() != 2 or weight.shape != (total_out, hidden):
        return False
    device = x.device
    for tensor in (x, weight, cos, sin):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            return False
        if tensor.device != device:
            return False
    return cos.numel() >= _HEAD_DIM and sin.numel() >= _HEAD_DIM


def qkv_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused QKV projection + RoPE for a single decode token."""
    return torch.ops._C_ascend.npu_qkv_rope(x, weight, cos, sin, num_q_heads, num_kv_heads)
