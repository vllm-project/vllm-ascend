# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Aligned, registered code and scale planes for the node's SSD cache."""

from __future__ import annotations

import ctypes
import mmap
from functools import cache
from multiprocessing import shared_memory

import torch

from vllm_ascend.models.deepseek_v41.engram.npu import SharedUvaBuffer

from .engine import load_native

ALIGN_64K = 64 * 1024


@cache
def _mapping_library():
    lib = load_native()
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.am_map_shared_aligned.restype = ptr
    lib.am_map_shared_aligned.argtypes = [ctypes.c_int, size, size, ctypes.c_char_p, ctypes.c_int]
    for fn in (lib.am_unmap, lib.am_madvise_hugepage):
        fn.restype, fn.argtypes = ctypes.c_int, [ptr, size]
    return lib


def map_shared_aligned(shm: shared_memory.SharedMemory, size: int, align: int = ALIGN_64K) -> int:
    """Map file offset zero at an aligned address private to this process."""
    lib = _mapping_library()
    error = ctypes.create_string_buffer(256)
    mapped_size = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    fd = shm.fd if hasattr(shm, "fd") else shm._fd
    address = lib.am_map_shared_aligned(fd, mapped_size, align, error, len(error))
    if not address:
        raise RuntimeError(f"aligned shared mapping failed: {error.value.decode()}")
    lib.am_madvise_hugepage(address, mapped_size)  # THP is optional.
    return address


def unmap_shared_aligned(addr: int, size: int) -> None:
    rc = _mapping_library().am_unmap(addr, size)
    if rc:
        raise OSError(rc, "aligned Engram mapping could not be released")


class AlignedSharedUvaPlane(SharedUvaBuffer):
    """Use an aligned alias of the shared file for CANN registration and CPU scatter."""

    def __init__(self, rows, row_bytes, dtype, device, group):
        self.rows = rows
        self.addr = 0
        self.size = rows * row_bytes
        width = row_bytes // torch.empty((), dtype=dtype).element_size()
        super().__init__((rows, width), dtype, device, group)

    def _map(self, size):
        self.addr = map_shared_aligned(self.shm, size)
        return (ctypes.c_char * size).from_address(self.addr)

    def _close_mapping(self):
        if self.addr:
            unmap_shared_aligned(self.addr, self.size)
            self.addr = 0
        super()._close_mapping()


class SSDPlanes:
    """Shared code and scale payloads for one node-local TP position."""

    def __init__(self, capacity: int, device, group=None, *, codes_dtype=torch.int8):
        if codes_dtype not in (torch.int8, torch.float8_e4m3fn):
            raise ValueError(f"Unsupported SSD codes dtype: {codes_dtype}")
        scale_bytes = 8 if codes_dtype == torch.float8_e4m3fn else 32
        scale_dtype = torch.uint8 if scale_bytes == 8 else torch.float32
        self.capacity = capacity
        self.codes = AlignedSharedUvaPlane(capacity, 256, codes_dtype, device, group)
        try:
            self.scales = AlignedSharedUvaPlane(capacity, scale_bytes, scale_dtype, device, group)
        except BaseException:
            self.codes.close()
            raise

    def numpy_views(self):
        """(codes, scales) as writable numpy planes [cap,256]/[cap,scale_bytes]."""
        return self.codes.tensor.view(torch.uint8).numpy(), self.scales.tensor.view(torch.uint8).numpy()

    def close(self) -> None:
        for p in (self.scales, self.codes):
            if p is not None:
                p.close()
