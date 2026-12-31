# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Byte bounds of KV tensors. A strided range can include unoccupied gaps."""

from typing import NamedTuple

import torch


def byte_span(tensor: torch.Tensor, *, first_block: bool = False) -> int:
    """Extent from data_ptr, which already includes the storage offset."""
    if tensor.numel() == 0:
        return 0
    if not first_block and tensor.is_contiguous():
        return tensor.nbytes
    axis = int(first_block)
    elements = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape[axis:], tensor.stride()[axis:]))
    return elements * tensor.element_size()


class CacheRegion(NamedTuple):
    device: torch.device
    start: int
    end: int

    @classmethod
    def of(cls, tensor: torch.Tensor) -> "CacheRegion":
        start = tensor.data_ptr()
        return cls(tensor.device, start, start + byte_span(tensor))
