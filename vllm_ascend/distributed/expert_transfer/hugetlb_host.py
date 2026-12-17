# SPDX-License-Identifier: Apache-2.0
"""Allocate expert-copy sources from the reserved Linux 2 MiB HugeTLB pool."""

import ctypes as C
import mmap
import os
from functools import cache

import torch

from .va0_pinned import record

PAGE_BYTES = 2 << 20
MAP_HUGETLB = 0x40000
MAP_HUGE_2MB = 21 << 26
MPOL_BIND = 2
ACL_HOST_REG_PINNED = 0x10000000
_failed_unregistrations = []


@cache
def api():
    numa = C.CDLL("libnuma.so.1", use_errno=True)
    bind = numa.mbind
    bind.argtypes = [
        C.c_void_p,
        C.c_ulong,
        C.c_int,
        C.POINTER(C.c_ulong),
        C.c_ulong,
        C.c_uint,
    ]
    bind.restype = C.c_long
    library = C.CDLL("libascendcl.so")
    register = library.aclrtHostRegisterV2
    register.argtypes = [C.c_void_p, C.c_uint64, C.c_uint32]
    register.restype = C.c_int
    unregister = library.aclrtHostUnregister
    unregister.argtypes = [C.c_void_p]
    unregister.restype = C.c_int
    return bind, register, unregister


def unmap_registered(mapping, address, page_bytes, node, unregister):
    rc = unregister(address)
    if rc:
        _failed_unregistrations.append(mapping)
        record("cleanup_error", requested_numa=node, rc=rc)
        return
    mapping.close()
    record("free_physical", allocated=page_bytes, requested_numa=node)


class RegisteredBuffer:
    def __init__(self, mapping, address, allocated, node, unregister):
        self.mapping = mapping
        self.address = address
        self.allocated = allocated
        self.node = node
        self.unregister = unregister
        self.pid = os.getpid()

    def __del__(self):
        # A fork may inherit a mapping, but never owns the parent runtime registration.
        if os.getpid() == self.pid:
            unmap_registered(self.mapping, self.address, self.allocated, self.node, self.unregister)


def allocate_buffer(size: int, node: int) -> torch.Tensor:
    """Place before first touch and pin the complete mapping, exposing only payload bytes."""
    if size <= 0 or not 0 <= node < 64:
        raise ValueError("invalid HugeTLB buffer size or NUMA node")
    allocated = (size + PAGE_BYTES - 1) // PAGE_BYTES * PAGE_BYTES
    bind, register, unregister = api()
    mapping = mmap.mmap(
        -1,
        allocated,
        flags=mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE | MAP_HUGETLB | MAP_HUGE_2MB,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    address = C.addressof(C.c_char.from_buffer(mapping))
    registered = False
    try:
        mask = C.c_ulong(1 << node)
        if bind(address, allocated, MPOL_BIND, C.byref(mask), 64, 0):
            raise OSError(C.get_errno(), f"mbind HugeTLB source on NUMA {node}")
        for offset in range(0, allocated, PAGE_BYTES):
            C.c_uint8.from_address(address + offset).value = 0
        rc = register(address, allocated, ACL_HOST_REG_PINNED)
        if rc:
            raise RuntimeError(f"aclrtHostRegisterV2 HugeTLB source on NUMA {node} returned {rc} for {allocated} bytes")
        registered = True
        buffer = (C.c_uint8 * size).from_address(address)
        tensor = torch.frombuffer(buffer, dtype=torch.uint8)
        record(
            "allocate_physical",
            size=size,
            allocated=allocated,
            page_bytes=PAGE_BYTES,
            requested_numa=node,
            pool="linux_hugetlb",
            register_rc=0,
        )
        # Keep the registered mapping alive for every view of the tensor storage.
        buffer.owner = RegisteredBuffer(mapping, address, allocated, node, unregister)  # type: ignore[attr-defined]
        return tensor
    except BaseException:
        if registered:
            if unregister(address):
                _failed_unregistrations.append(mapping)
            else:
                mapping.close()
        else:
            mapping.close()
        raise
