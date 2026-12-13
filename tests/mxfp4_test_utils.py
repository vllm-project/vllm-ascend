# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Signed Hadamard fixtures and FP32 rotation reference for MXFP4 tests."""

import math

import numpy as np
import torch

HADAMARD_SEED = 0


def signed_hadamard(head_size: int) -> torch.Tensor:
    if head_size <= 0 or head_size & (head_size - 1):
        raise ValueError("Hadamard head size must be a positive power of two")
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < head_size:
        h = np.block([[h, h], [h, -h]])
    signs = np.random.default_rng(HADAMARD_SEED).choice([-1.0, 1.0], head_size).astype(np.float32)
    return torch.from_numpy(signs[:, None] * h / math.sqrt(head_size))


def rotate_heads(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """FP32 matmul and cast, matching TurboQuant; supports flattened head axes."""
    return (tensor.float().reshape(-1, matrix.shape[0]) @ matrix).to(tensor.dtype).reshape(tensor.shape)
