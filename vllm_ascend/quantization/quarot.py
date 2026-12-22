# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Block rotations shared by QuaRot weight loading and activation processing."""

import torch


def rotate_blocks(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Right-multiply each block of the last dimension by the same rotation.

    Callers choose the compute dtype and device. Flatten the blocks into rows
    so draft activations need only one matmul, even for many small blocks.
    """
    if rotation.ndim != 2 or rotation.shape[0] != rotation.shape[1] or rotation.shape[0] == 0:
        raise ValueError("Expected a non-empty square rotation matrix")
    block_size = rotation.shape[0]
    if x.shape[-1] % block_size:
        raise ValueError(f"Input width {x.shape[-1]} must be a multiple of the rotation block size {block_size}")
    return (x.reshape(-1, block_size) @ rotation).reshape(x.shape)
