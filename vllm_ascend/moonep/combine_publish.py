# SPDX-License-Identifier: Apache-2.0
"""One local BF16 copy/zero kernel; communication ordering stays in Buffer."""

from __future__ import annotations

import torch

MAX_GROUPS = 4096
LINEAR_NPU_FORMATS = (0, 2)  # Unblocked NCHW / ND storage.


def publish_geometry(source, destination, row_counts=None):
    """Validate metadata without reading device values or synchronizing."""
    if source.dtype != torch.bfloat16 or destination.dtype != torch.bfloat16:
        raise ValueError("Publish requires BF16 source and destination")
    if source.ndim != 2 or destination.ndim != 2:
        raise ValueError("Publish requires two-dimensional tensors")
    if not source.is_contiguous() or not destination.is_contiguous():
        raise ValueError("Publish requires contiguous tensors")
    if source.shape[1] != destination.shape[1] or source.shape[1] <= 0:
        raise ValueError("Publish hidden dimensions must match and be positive")
    if source.shape[0] > destination.shape[0]:
        raise ValueError("Publish source exceeds destination capacity")
    if source.device != destination.device:
        raise ValueError("Publish tensors must be on the same device")
    source_start = source.data_ptr()
    destination_start = destination.data_ptr()
    source_end = source_start + source.numel() * source.element_size()
    destination_end = destination_start + destination.numel() * destination.element_size()
    if source_start != destination_start and source_start < destination_end and destination_start < source_end:
        raise ValueError("Publish source and destination partially overlap")
    groups = 0
    if row_counts is not None:
        if row_counts.dtype != torch.int64 or row_counts.ndim != 1 or not row_counts.is_contiguous():
            raise ValueError("Publish row counts must be contiguous one-dimensional int64")
        if row_counts.device != source.device:
            raise ValueError("Publish counts must be on the source device")
        groups = row_counts.numel()
        if groups > MAX_GROUPS:
            raise ValueError(f"Publish supports at most {MAX_GROUPS} groups")
        counts_start = row_counts.data_ptr()
        counts_end = counts_start + row_counts.numel() * row_counts.element_size()
        if counts_start < destination_end and destination_start < counts_end:
            raise ValueError("Publish counts overlap the destination")
    return source.shape[0], destination.shape[0], source.shape[1], groups


def require_linear_storage(get_format, *tensors):
    """Raw DMA must not interpret an NZ/blocked storage as a dense matrix."""
    if any(
        get_format(tensor) not in LINEAR_NPU_FORMATS for tensor in tensors if tensor is not None and tensor.numel() != 0
    ):
        raise ValueError("Fused publish requires linear NPU storage; blocked formats are unsupported")


def publish_expert_rows(source, destination, row_counts, *, clear_tail):
    """Publish valid rows to the symmetric destination on the current stream."""
    import torch_npu

    source_rows, destination_rows, _, groups = publish_geometry(source, destination, row_counts)
    if source.device.type not in ("npu", "privateuseone"):
        raise ValueError("Fused publish requires NPU tensors")
    require_linear_storage(torch_npu.get_npu_format, source, destination, row_counts)
    if destination_rows == 0:
        return
    if source_rows == 0 or (row_counts is not None and groups == 0):
        if clear_tail:
            destination.zero_()
        return
    torch.ops._C_ascend.moonep_combine_publish(source, row_counts, clear_tail, destination)
