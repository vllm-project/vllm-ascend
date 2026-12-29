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
"""AscendC fused gate_up projection + SwiGLU for BF16 single-token decode."""

import torch

_MAX_HIDDEN = 2048
_MAX_PAIRS_PER_BLOCK = 192
_VECTOR_CORES = 40
_BLOCK_BYTES = 32


def can_use_gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return whether the fused gate_up+SwiGLU kernel supports these inputs."""
    if x.dim() != 2 or x.size(0) != 1:
        return False
    hidden = x.size(1)
    align_elems = _BLOCK_BYTES // x.element_size()
    if hidden <= 0 or hidden > _MAX_HIDDEN or hidden % align_elems != 0:
        return False
    if weight.dim() != 2 or weight.size(1) != hidden or weight.size(0) <= 0:
        return False
    if weight.size(0) % 2 != 0:
        return False
    intermediate = weight.size(0) // 2
    block_dim = min(intermediate, _VECTOR_CORES)
    pairs_per_block = (intermediate + block_dim - 1) // block_dim
    pairs_per_block = (pairs_per_block + align_elems - 1) // align_elems * align_elems
    if pairs_per_block > _MAX_PAIRS_PER_BLOCK:
        return False
    device = x.device
    return all(
        tensor.dtype == torch.bfloat16 and tensor.is_contiguous() and tensor.device == device for tensor in (x, weight)
    )


def gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Run fused gate_up projection + SwiGLU for a single decode token."""
    return torch.ops._C_ascend.npu_gate_up_swiglu(x, weight)
