# SPDX-License-Identifier: Apache-2.0
"""Allocate expert-copy sources from the reserved Linux 2 MiB HugeTLB pool."""

import ctypes as C
import mmap
from functools import cache

import torch

from .expert_offload_utils import registered_view

PAGE_BYTES = 2 << 20
MAP_HUGETLB = 0x40000
MAP_HUGE_2MB = 21 << 26
MPOL_BIND = 2
# Retain failed registrations for the process lifetime. Unmapping live DMA memory is unsafe.
_failed_unregistrations: list[mmap.mmap] = []


@cache
def _mbind():
    bind = C.CDLL("libnuma.so.1", use_errno=True).mbind
    bind.argtypes = [C.c_void_p, C.c_ulong, C.c_int, C.POINTER(C.c_ulong), C.c_ulong, C.c_uint]
    bind.restype = C.c_long
    return bind


def allocate_buffer(size: int, node: int) -> torch.Tensor:
    """Bind before first touch and register the entire rounded mapping with CANN."""
    if size <= 0 or not 0 <= node < 64:
        raise ValueError("invalid HugeTLB buffer size or NUMA node")
    allocated = (size + PAGE_BYTES - 1) // PAGE_BYTES * PAGE_BYTES
    mapping = mmap.mmap(
        -1,
        allocated,
        flags=mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE | MAP_HUGETLB | MAP_HUGE_2MB,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        address = C.addressof(C.c_char.from_buffer(mapping))
        mask = C.c_ulong(1 << node)
        if _mbind()(address, allocated, MPOL_BIND, C.byref(mask), 64, 0):
            raise OSError(C.get_errno(), f"mbind HugeTLB source on NUMA {node}")
        for offset in range(0, allocated, PAGE_BYTES):
            mapping[offset] = 0
        region = torch.frombuffer((C.c_uint8 * allocated).from_address(address), dtype=torch.uint8)
        torch.ops._C_ascend.register_pinned_host_mmap(region)
    except BaseException:
        mapping.close()
        raise

    def release():
        try:
            torch.ops._C_ascend.unregister_pinned_host_mmap(region)
        except Exception:
            _failed_unregistrations.append(mapping)
            raise
        mapping.close()

    return registered_view(address, size, release)
