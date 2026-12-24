"""SHMEM transport flags and tensor views over caller-owned device storage."""

from __future__ import annotations

import math

import torch

ACLSHMEM_DATA_OP_MTE = 0x01
ACLSHMEM_DATA_OP_UDMA = 0x08


def _contiguous_strides(shape):
    if len(shape) == 0:
        return ()
    strides = [1]
    for d in reversed(shape[1:]):
        strides.insert(0, strides[0] * d)
    return tuple(strides)


def create_sym_tensor_from_ptr(
    ptr, shape, dtype: torch.dtype, device, stride=None, storage_offset=None, *, nbytes=None, npu_format=None
) -> torch.Tensor:
    """Wrap a device allocation whose lifetime is managed by the caller.

    Supply the physical byte extent and NPU format for packed or strided weights.
    Dense buffers use their logical size and the default format.
    """
    import torch_npu

    if not isinstance(ptr, int):
        raise TypeError(f"ptr must be an int address, got {type(ptr).__name__}")
    if ptr <= 0:
        raise ValueError(f"ptr must be positive, got {ptr}")
    shape = tuple(int(d) for d in shape)
    if any(d < 0 for d in shape):
        raise ValueError(f"shape dims must be non-negative, got {shape}")
    if stride is None:
        stride = _contiguous_strides(shape)
    if storage_offset is None:
        storage_offset = 0
    if nbytes is None:
        nbytes = math.prod(shape) * dtype.itemsize
    if not isinstance(device, torch.device):
        device = torch.device(device)
    metadata = {
        "data_ptr": int(ptr),
        "device": device,
        "nbytes": int(nbytes),
        "dtype": dtype,
        "size": list(shape),
        "stride": [int(s) for s in stride],
        "storage_offset": int(storage_offset),
    }
    if npu_format is not None:
        metadata["npu_format"] = int(npu_format)
    storage = torch_npu._C._construct_storage_from_data_pointer(
        metadata["data_ptr"], metadata["device"], metadata["nbytes"]
    )
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage)
