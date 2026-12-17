# SPDX-License-Identifier: Apache-2.0
"""Private CANN VA_FLAG=0 allocator; retain owner for the complete torch storage lifetime."""

import ctypes as C
import os
import time
from contextlib import suppress

import torch
from vllm.logger import logger


class Value(C.Union):
    _fields_ = [("moduleId", C.c_uint16), ("deviceId", C.c_uint32), ("vaFlag", C.c_uint32), ("rsv", C.c_uint8 * 8)]


class Attr(C.Structure):
    _fields_ = [("attr", C.c_int), ("value", Value)]


class Config(C.Structure):
    _fields_ = [("attrs", C.POINTER(Attr)), ("numAttrs", C.c_size_t)]


class Location(C.Structure):
    _fields_ = [("id", C.c_uint32), ("type", C.c_int)]


class Attributes(C.Structure):
    _fields_ = [("location", Location), ("pageSize", C.c_uint32), ("reserved", C.c_uint32 * 4)]


assert C.sizeof(Attr) == 12 and C.sizeof(Config) == 16
_lib = None


def api():
    global _lib
    if _lib is None:
        _lib = C.CDLL("libascendcl.so")
        for name, args in {
            "aclrtMallocHostWithCfg": [C.POINTER(C.c_void_p), C.c_uint64, C.POINTER(Config)],
            "aclrtFreeHost": [C.c_void_p],
            "aclrtPointerGetAttributes": [C.c_void_p, C.POINTER(Attributes)],
        }.items():
            fn = getattr(_lib, name)
            fn.argtypes = args
            fn.restype = C.c_int
    return _lib


def record(event, **kwargs):
    logger.debug("Expert host memory %s %s", event, kwargs)


class Owner:
    def __init__(self, lib, address, size):
        self.lib, self.address, self.size = lib, address, size
        self.pid = os.getpid()

    def close(self):
        address = self.address
        if address is None:
            return
        self.address = None
        if os.getpid() != self.pid:
            return
        rc = self.lib.aclrtFreeHost(C.c_void_p(address))
        record("free", bytes=self.size, allocated=self.size, rc=rc, va_flag=0)
        if rc:
            raise RuntimeError(("VA0 free failed", rc, address))

    def __del__(self):
        # close() already recorded any error; the tensor owner is no longer alive.
        with suppress(Exception):
            self.close()


def empty_registered(n):
    if not isinstance(n, int) or n <= 0:
        raise ValueError(n)
    lib = api()
    pointer = C.c_void_p()
    attr = Attr(3, Value(vaFlag=0))
    cfg = Config(C.pointer(attr), 1)
    start = time.monotonic()
    rc = lib.aclrtMallocHostWithCfg(C.byref(pointer), n, C.byref(cfg))
    if rc:
        record("error", bytes=n, rc=rc, va_flag=0, seconds=time.monotonic() - start)
        raise RuntimeError(("VA0 host allocation failed", n, rc))
    address = pointer.value
    if not address:
        raise RuntimeError("VA0 host allocation returned a null pointer")
    owner = Owner(lib, address, n)
    try:
        attrs = Attributes()
        arc = lib.aclrtPointerGetAttributes(pointer, C.byref(attrs))
        if arc:
            raise RuntimeError(("VA0 pointer attributes failed", arc))
        buffer = (C.c_uint8 * n).from_address(address)
        # torch.frombuffer retains the ctypes array until the last tensor view dies.
        buffer.owner = owner  # type: ignore[attr-defined]
        tensor = torch.frombuffer(buffer, dtype=torch.uint8)
        record(
            "allocate",
            bytes=n,
            allocated=n,
            rc=0,
            va_flag=0,
            page_size=attrs.pageSize,
            location_id=attrs.location.id,
            location_type=attrs.location.type,
            seconds=time.monotonic() - start,
        )
        return tensor
    except BaseException:
        owner.close()
        raise
