# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Rank-local MemFabric backing for Qwen MX HiSparse pages."""

import ctypes
import mmap
import platform

import regex as re
import torch
from vllm.logger import logger
from vllm.triton_utils import triton
from vllm.v1.hisparse.runtime import HiSparseHostPool, check_hisparse_host_memory

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.transfer import uses_memfabric_pd

from .c8_formats import QSAKVCacheFormat

_ACL_HOST_REG_MAPPED = 0x2
_ACL_HOST_REG_PINNED = 0x10000000
# CANN requires pre-pinned Host memory through this Linux kernel version.
_LAST_PREPINNED_KERNEL = (5, 10)
_MEMFABRIC_ALIGNMENT = 2 * 1024 * 1024


def try_allocate_qsa_host(pool: HiSparseHostPool, size: int) -> torch.Tensor | None:
    """Use the standard MemFabric allocator when native MX mapping is unavailable."""
    if not _uses_qsa_mx_urma(pool):
        return None
    owner = _allocate_rank_local_urma_host(size)
    if owner is None:
        logger.info("Native Host pinning and AIV mapping unavailable, using the MemFabric Offload pool")
    return owner


def _uses_qsa_mx_urma(pool: HiSparseHostPool) -> bool:
    config = pool.vllm_config
    if not uses_memfabric_pd(config.kv_transfer_config, protocol="device_urma"):
        return False

    for group in pool.kv_cache_config.kv_cache_groups:
        if not group.host_resident:
            continue
        for name in group.layer_names:
            layer = config.compilation_config.static_forward_context.get(name)
            fmt = getattr(layer, "qsa_kv_format", None)
            if fmt is QSAKVCacheFormat.MXFP4_C4:
                return get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4)
            if fmt is QSAKVCacheFormat.MXFP8_C8:
                return get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8)
    return False


def _allocate_rank_local_urma_host(size: int) -> torch.Tensor | None:
    """Pin and map the same anonymous pages used by DEVICE_URMA and AIV."""
    # Unknown kernels also use the standard pre-pinned MemFabric allocation.
    version = re.match(r"([0-9]+)\.([0-9]+)", platform.release())
    if version is None or tuple(map(int, version.groups())) <= _LAST_PREPINNED_KERNEL:
        return None
    try:
        lib = ctypes.CDLL("libascendcl.so")
        register = lib.aclrtHostRegisterV2
        get_pointer = lib.aclrtHostGetDevicePointer
        unregister = lib.aclrtHostUnregister
        status, capability = host_pool.aiv_mapping_capability(lib, torch.npu.current_device())
    except (OSError, AttributeError):
        return None
    if status or not capability:
        return None
    register.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    register.restype = ctypes.c_int
    get_pointer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    get_pointer.restype = ctypes.c_int
    unregister.argtypes = [ctypes.c_void_p]
    unregister.restype = ctypes.c_int

    length = triton.cdiv(size, _MEMFABRIC_ALIGNMENT) * _MEMFABRIC_ALIGNMENT
    check_hisparse_host_memory(length)
    memory = mmap.mmap(-1, length + _MEMFABRIC_ALIGNMENT)
    base = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    offset = -base % _MEMFABRIC_ALIGNMENT
    # frombuffer establishes the aligned address as the storage base. All layer
    # views therefore advertise exactly these pages when registering the owner MR.
    raw = torch.frombuffer(memory, dtype=torch.int8, count=length, offset=offset)
    address = raw.data_ptr()
    status = register(address, length, _ACL_HOST_REG_PINNED | _ACL_HOST_REG_MAPPED)
    if status:
        raise RuntimeError(f"aclrtHostRegisterV2 for the HiSparse URMA Host pool failed: {status}")
    device_ptr = ctypes.c_void_p()
    try:
        status = get_pointer(address, ctypes.byref(device_ptr), 0)
        if status or not device_ptr.value:
            raise RuntimeError(f"aclrtHostGetDevicePointer for the HiSparse URMA Host pool failed: {status}")
        raw._hisparse_registration = host_pool.MappedHostTensor(raw, memfabric_device_ptr=device_ptr.value)
        # GlobalMemfabricTE keeps its MRs until worker exit, even after unbinding a model.
        # Keep both the mmap and the ACL pin alive for exactly this transport lifetime.
        host_pool._shared_owners.append(raw)
    except BaseException:
        status = unregister(address)
        if status:
            host_pool._shared_owners.append(raw)
            raise RuntimeError(f"aclrtHostUnregister for the HiSparse URMA Host pool failed: {status}")
        raise
    logger.info("HiSparse registered %d bytes of rank-local Host memory for DEVICE_URMA and AIV", length)
    return raw
