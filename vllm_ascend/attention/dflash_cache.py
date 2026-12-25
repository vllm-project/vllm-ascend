# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch


def draft_kv_read_views(key: torch.Tensor, value: torch.Tensor, block_table: torch.Tensor):
    """Map packed or padded K/V storage to two contiguous read views.

    K starts at the original base and V starts one page later. A logical
    page i is a read from pitch*i in each view. Never change write-slot IDs,
    the physical cache, or the connector's original K/V addresses.
    """
    page = key[0].numel()
    pitch = key.stride(0) // page
    if (
        key.shape != value.shape
        or key.stride() != value.stride()
        or pitch not in (2, 3)
        or key.stride(0) != pitch * page
        or not key[0].is_contiguous()
        or value.storage_offset() - key.storage_offset() != page
        or key.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    ):
        raise RuntimeError(f"Unexpected DFlash K/V layout {key.shape} {key.stride()} {value.stride()}")
    shape = (pitch * (key.size(0) - 1) + 1, *key.shape[1:])
    strides = (page, *key.stride()[1:])
    return key.as_strided(shape, strides), value.as_strided(shape, strides), block_table * pitch
