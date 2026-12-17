# SPDX-License-Identifier: Apache-2.0
"""Private CANN VA_FLAG=0 allocator; retain owner for the complete torch storage lifetime."""

import ctypes as C
from functools import cache

import torch
from vllm.logger import logger

from .expert_offload_utils import registered_view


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


@cache
def api():
    lib = C.CDLL("libascendcl.so")
    lib.aclrtMallocHostWithCfg.argtypes = [C.POINTER(C.c_void_p), C.c_uint64, C.POINTER(Config)]
    lib.aclrtMallocHostWithCfg.restype = C.c_int
    lib.aclrtFreeHost.argtypes = [C.c_void_p]
    lib.aclrtFreeHost.restype = C.c_int
    lib.aclrtPointerGetAttributes.argtypes = [C.c_void_p, C.POINTER(Attributes)]
    lib.aclrtPointerGetAttributes.restype = C.c_int
    return lib


def record(event, **kwargs):
    logger.debug("Expert host memory %s %s", event, kwargs)


def empty_registered(n: int) -> torch.Tensor:
    if n <= 0:
        raise ValueError(n)
    lib = api()
    pointer = C.c_void_p()
    cfg = Config(C.pointer(Attr(3, Value(vaFlag=0))), 1)
    rc = lib.aclrtMallocHostWithCfg(C.byref(pointer), n, C.byref(cfg))
    if rc or not pointer.value:
        raise RuntimeError(f"VA0 allocation of {n} bytes failed, ACL error {rc}")

    def release():
        if error := lib.aclrtFreeHost(pointer):
            raise RuntimeError(f"VA0 free failed, ACL error {error}")

    tensor = registered_view(pointer.value, n, release)
    attrs = Attributes()
    if error := lib.aclrtPointerGetAttributes(pointer, C.byref(attrs)):
        raise RuntimeError(f"VA0 pointer attributes failed, ACL error {error}")
    record("allocate", bytes=n, va_flag=0, page_size=attrs.pageSize, location_id=attrs.location.id)
    return tensor
