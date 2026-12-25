# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""CANN virtual memory bindings for vLLM's ExtensibleTensor."""

import ctypes as ct
from contextlib import ExitStack
from functools import cache

import torch
from vllm.triton_utils import HAS_TRITON
from vllm.utils.vmm_driver import VmmDriver

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

ACL_MEM_HANDLE_TYPE_NONE = 0
ACL_MEM_ALLOCATION_TYPE_PINNED = 0
ACL_HBM_MEM_HUGE = 4
ACL_MEM_LOCATION_TYPE_DEVICE = 1
ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM = 0


class AclrtMemLocation(ct.Structure):
    _fields_ = [("id", ct.c_uint32), ("type", ct.c_int32)]


class AclrtPhysicalMemProp(ct.Structure):
    _fields_ = [
        ("handleType", ct.c_int32),
        ("allocationType", ct.c_int32),
        ("memAttr", ct.c_int32),
        ("location", AclrtMemLocation),
        ("reserve", ct.c_uint64),
    ]


def _physical_properties(device_index: int, export_handle_types: int) -> AclrtPhysicalMemProp:
    if export_handle_types:
        raise ValueError("Ascend extensible KV cache does not support exporting physical handles.")
    return AclrtPhysicalMemProp(
        ACL_MEM_HANDLE_TYPE_NONE,
        ACL_MEM_ALLOCATION_TYPE_PINNED,
        ACL_HBM_MEM_HUGE,
        AclrtMemLocation(device_index, ACL_MEM_LOCATION_TYPE_DEVICE),
        0,
    )


class AscendVmmDriver(VmmDriver):
    """Reserve a stable NPU address range and map owner-local HBM on demand."""

    dlpack_device_type = 12  # kDLExtDev
    _lib_search_name = "libascendcl"
    _lib_candidates = ("libascendcl.so",)
    _symbols = {
        "get_granularity": "aclrtMemGetAllocationGranularity",
        "address_reserve": "aclrtReserveMemAddress",
        "address_free": "aclrtReleaseMemAddress",
        "create": "aclrtMallocPhysical",
        "map": "aclrtMapMem",
        "unmap": "aclrtUnmapMem",
        "release": "aclrtFreePhysical",
        "recent_error": "aclGetRecentErrMsg",
    }

    def _configure_signatures(self) -> None:
        prop = ct.POINTER(AclrtPhysicalMemProp)
        ptr, size, flags = ct.c_void_p, ct.c_size_t, ct.c_uint64
        fns = self._fns
        fns["get_granularity"].argtypes = [prop, ct.c_int32, ct.POINTER(size)]
        fns["address_reserve"].argtypes = [ct.POINTER(ptr), size, size, ptr, flags]
        fns["create"].argtypes = [ct.POINTER(ptr), size, prop, flags]
        fns["map"].argtypes = [ptr, size, size, ptr, flags]
        for name in ("address_free", "unmap", "release"):
            fns[name].argtypes = [ptr]
        for fn in fns.values():
            fn.restype = ct.c_int32
        fns["recent_error"].argtypes = []
        fns["recent_error"].restype = ct.c_char_p

    def error_string(self, code: int) -> str:
        message = self._fns["recent_error"]()
        return message.decode(errors="replace") if message else f"ACL runtime error {code}"

    def ensure_context(self, device_index: int) -> None:
        torch.npu.set_device(device_index)

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int:
        prop = _physical_properties(device_index, export_handle_types)
        size = ct.c_size_t()
        self._check(self._fns["get_granularity"](ct.byref(prop), ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, ct.byref(size)))
        if not size.value:
            raise RuntimeError("ACL reported zero allocation granularity.")
        return size.value

    def reserve(self, size: int) -> int:
        # Single-reservation limits vary by device. Ascend950DT accepts more than 128 GiB.
        ptr = ct.c_void_p()
        result = self._fns["address_reserve"](ct.byref(ptr), size, 0, None, 0)
        if result:
            raise RuntimeError(
                f"aclrtReserveMemAddress failed for {size} bytes ({size / (1 << 30):.2f} GiB). "
                "Check the device's single-reservation limit and available virtual address space. "
                f"ACL error {result}: {self.error_string(result)}"
            )
        assert ptr.value is not None
        return ptr.value

    def free_reserved(self, ptr: int, size: int) -> None:
        self._check(self._fns["address_free"](ptr))

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        prop = _physical_properties(device_index, export_handle_types)
        handle = ct.c_void_p()
        self._check(self._fns["create"](ct.byref(handle), size, ct.byref(prop), 0))
        assert handle.value is not None
        return handle.value

    def map(self, ptr: int, size: int, handle: int) -> None:
        self._check(self._fns["map"](ptr, size, 0, handle, 0))

    def set_access(self, ptr: int, size: int, device_index: int) -> None:
        # aclrtMapMem grants the owning device read/write access.
        pass

    def unmap(self, ptr: int, size: int) -> None:
        self._check(self._fns["unmap"](ptr))

    def release(self, handle: int) -> None:
        self._check(self._fns["release"](handle))

    def unusable_runtime_reason(self, device_index: int) -> str | None:
        if not HAS_TRITON or not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
            return "Ascend extensible KV cache requires a standard worker with Triton."
        # Growth maps a second physical allocation inside the same reservation.
        try:
            with ExitStack() as cleanup:
                granule = self.granularity(device_index)
                ptr = self.reserve(3 * granule)
                cleanup.callback(self.free_reserved, ptr, 3 * granule)
                for size in (granule, 2 * granule):
                    handle = self.create(size, device_index)
                    cleanup.callback(self.release, handle)
                    self.map(ptr, size, handle)
                    cleanup.callback(self.unmap, ptr, size)
                    ptr += size
        except RuntimeError as exc:
            return f"Ascend VMM multi-chunk probe failed: {exc}"
        return None


@cache
def get_ascend_vmm_driver() -> AscendVmmDriver:
    return AscendVmmDriver()
