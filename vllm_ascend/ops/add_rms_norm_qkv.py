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
"""AscendC fused AddRMSNorm + QKV projection for BF16 single-token decode."""

import torch

_MAX_HIDDEN = 2048
_MAX_ROWS_PER_BLOCK = 512
_VECTOR_CORES = 40


def can_use_add_rms_norm_qkv(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    """Return whether the fused AddRMSNorm+QKV kernel supports these inputs."""
    if x.dim() != 2 or x.size(0) != 1:
        return False
    hidden = x.size(1)
    if hidden <= 0 or hidden > _MAX_HIDDEN or hidden % 16 != 0:
        return False
    if residual.numel() != hidden or gamma.numel() != hidden:
        return False
    if weight.dim() != 2 or weight.size(1) != hidden:
        return False
    total_out = weight.size(0)
    if total_out <= 0 or total_out % 16 != 0:
        return False
    block_dim = min(total_out // 16, _VECTOR_CORES)
    rows_per_block = (total_out + block_dim - 1) // block_dim
    rows_per_block = (rows_per_block + 15) & ~15
    if rows_per_block > _MAX_ROWS_PER_BLOCK:
        return False
    if not (isinstance(eps, float) and eps >= 0.0):
        return False
    device = x.device
    for tensor in (x, residual, gamma, weight):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            return False
        if tensor.device != device:
            return False
    return True


def add_rms_norm_qkv(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused AddRMSNorm + QKV projection for a single decode token."""
    return torch.ops._C_ascend.npu_add_rms_norm_qkv(x, residual, gamma, weight, eps)
