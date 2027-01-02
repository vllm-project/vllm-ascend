# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU-side Engram storage, routing and lookup.

Tables are BF16, INT8/FP32 or native MXFP8/E8M0, sharded into contiguous hash
head buckets.  With ``EngramConfig.cpu_offload`` the shard stays in host memory:
``aclrtHostRegisterV2`` pins it and ``aclrtHostGetDevicePointer`` publishes the
address the NPU gather kernel reads, so an offloaded table needs neither an H2D
copy nor a host-side gather.
"""

import contextlib
import ctypes
import errno
import logging
import mmap
import os
import platform
import shutil
from functools import cache
from multiprocessing import shared_memory
from time import monotonic
from typing import cast
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.math_utils import round_up
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

from vllm_ascend.device.device_op import DeviceOperator

SCALE_GROUP = 32
# A 384M row table overflows the 32 bit offset arithmetic a single Triton tile
# can express, so the device address of every group of rows is published
# separately.
CHUNK_ROWS = 1 << 22

_HUGE_1G = 1 << 30
_HUGE_2M = 2 << 20
_MAP_FIXED = 0x10
_MAP_POPULATE = 0x08000
_MADV_DONTFORK = getattr(mmap, "MADV_DONTFORK", 10)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_COLLAPSE = 25
_MFD_CLOEXEC = getattr(os, "MFD_CLOEXEC", 0x0001)
_MFD_HUGETLB = getattr(os, "MFD_HUGETLB", 0x0004)
_MFD_HUGE_2MB = getattr(os, "MFD_HUGE_2MB", 21 << 26)
_MFD_HUGE_1GB = getattr(os, "MFD_HUGE_1GB", 30 << 26)
_MPOL_DEFAULT = 0
_MPOL_INTERLEAVE = 3
_MPOL_F_MEMS_ALLOWED = 1 << 2
_MAX_NUMA_NODES = 1024
_NUMA_MASK_TYPE = ctypes.c_ulong * (_MAX_NUMA_NODES // (ctypes.sizeof(ctypes.c_ulong) * 8))
# (SYS_get_mempolicy, SYS_set_mempolicy)
_SYS_MEMPOLICY_BY_ARCH = {
    "x86_64": (239, 238),
    "AMD64": (239, 238),
    "aarch64": (236, 237),
    "arm64": (236, 237),
}
_MEMFD_PREFIX = "memfd:"


_SHM_HUGE_OPTS = frozenset({"huge=advise", "huge=always", "huge=within_size"})


def _hugetlb_sizes(size: int) -> tuple[int, ...]:
    if size >= _HUGE_1G:
        return (_HUGE_1G, _HUGE_2M)
    return (_HUGE_2M,)


@cache
def _thp_alignment() -> int:
    """Return host THP PMD size (e.g. 2 MiB on 4 KiB kernels, 512 MiB on 64 KiB arm64)."""
    try:
        with open("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", encoding="utf-8") as f:
            value = int(f.read().strip())
        if value > 0:
            return value
    except (OSError, ValueError):
        pass
    return _HUGE_2M


@cache
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    lib.mmap.restype = ctypes.c_void_p
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.madvise.restype = ctypes.c_int
    lib.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    lib.fallocate.restype = ctypes.c_int
    lib.syscall.restype = ctypes.c_long
    return lib


@cache
def _supports_madv_collapse() -> bool:
    """Probe Linux MADV_COLLAPSE support via a zero-length madvise(NULL, 0, MADV_COLLAPSE)."""
    return _libc().madvise(None, 0, _MADV_COLLAPSE) == 0


def _prefer_shm_thp(size: int) -> bool:
    """Prefer /dev/shm when memfd THP is disabled and /dev/shm is a THP-enabled tmpfs."""
    try:
        with open("/sys/kernel/mm/transparent_hugepage/shmem_enabled", encoding="utf-8") as f:
            if "[never]" not in f.read():
                return False
        if _supports_madv_collapse():
            return False
        with open("/proc/self/mounts", encoding="utf-8") as f:
            shm_thp = False
            for line in f:
                fields = line.split()
                if len(fields) >= 4 and fields[1] == "/dev/shm" and fields[2] == "tmpfs":
                    if _SHM_HUGE_OPTS.intersection(fields[3].split(",")):
                        shm_thp = True
                        break
        if not shm_thp:
            return False
        return shutil.disk_usage("/dev/shm").free >= size
    except OSError:
        return False


@contextlib.contextmanager
def _interleave_mempolicy():
    """Temporarily interleave NUMA allocation across MPOL_F_MEMS_ALLOWED nodes."""
    syscalls = _SYS_MEMPOLICY_BY_ARCH.get(platform.machine())
    if syscalls is None:
        yield
        return
    sys_get, sys_set = syscalls
    c_int, c_long, c_ulong, c_void_p, byref = (
        ctypes.c_int,
        ctypes.c_long,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.byref,
    )
    syscall = _libc().syscall
    orig_mode, orig_mask, allowed = c_int(0), _NUMA_MASK_TYPE(), _NUMA_MASK_TYPE()
    max_nodes = c_ulong(_MAX_NUMA_NODES)
    switched = (
        syscall(c_long(sys_get), byref(orig_mode), byref(orig_mask), max_nodes, c_void_p(0), c_ulong(0)) == 0
        and syscall(c_long(sys_get), c_void_p(0), byref(allowed), max_nodes, c_void_p(0), c_ulong(_MPOL_F_MEMS_ALLOWED))
        == 0
        and any(allowed)
        and syscall(c_long(sys_set), c_int(_MPOL_INTERLEAVE), byref(allowed), max_nodes) == 0
    )
    try:
        yield
    finally:
        if switched:
            if orig_mode.value == _MPOL_DEFAULT:
                rc = syscall(c_long(sys_set), c_int(_MPOL_DEFAULT), c_void_p(0), c_ulong(0))
            else:
                rc = syscall(c_long(sys_set), c_int(orig_mode.value), byref(orig_mask), max_nodes)
            if rc != 0:
                logger.warning(
                    "Failed to restore NUMA mempolicy mode=%d (errno=%d)", orig_mode.value, ctypes.get_errno()
                )


def _protect_mmap(mm: mmap.mmap) -> None:
    """Keep pinned host mappings out of fork() COW and core dumps."""
    with contextlib.suppress(OSError):
        mm.madvise(_MADV_DONTFORK)
    exclude_from_core_dump(mm)


def _populate_thp(mm: mmap.mmap, offset: int, size: int) -> None:
    """Pre-fault ``[offset, offset + size)``; propagate resource errors instead of touching."""
    try:
        mm.madvise(_MADV_POPULATE_WRITE, offset, size)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
        # Kernel < 5.14: touch one byte per base page without copying.
        torch.frombuffer(mm, dtype=torch.uint8, count=size, offset=offset)[:: mmap.PAGESIZE].zero_()


def _collapse_thp(mm: mmap.mmap, offset: int, size: int) -> None:
    """Best-effort synchronous 2 MiB THP collapse before CANN pins the range (Linux 6.1+)."""
    with contextlib.suppress(OSError):
        mm.madvise(_MADV_COLLAPSE, offset, size)


def _map_aligned_thp(size: int, fd: int = -1, *, populate: bool = True) -> tuple[mmap.mmap, int, int]:
    """Map ``size`` bytes aligned to host THP PMD size (or 2 MiB if smaller than PMD)."""
    pmd_size = _thp_alignment()
    alignment = pmd_size if size >= pmd_size else _HUGE_2M
    mm = mmap.mmap(-1, size + alignment, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        aligned = round_up(base, alignment)
        offset = aligned - base
        if fd >= 0:
            ptr = _libc().mmap(
                ctypes.c_void_p(aligned),
                size,
                mmap.PROT_READ | mmap.PROT_WRITE,
                mmap.MAP_SHARED | _MAP_FIXED,
                fd,
                0,
            )
            if ptr != aligned:
                err = ctypes.get_errno()
                raise OSError(err, f"MAP_FIXED mmap failed size={size}: {os.strerror(err)}")
        _protect_mmap(mm)
        with contextlib.suppress(OSError):
            mm.madvise(_MADV_HUGEPAGE, offset, size)
        if populate:
            _populate_thp(mm, offset, size)
            _collapse_thp(mm, offset, size)
    except BaseException:
        with contextlib.suppress(BufferError):
            mm.close()
        raise
    return mm, offset, aligned


def _check_thp_coverage(ptr: int, size: int, *, shared: bool) -> None:
    """Warn if a THP-backed mapping (>= one PMD) achieved less than 90% hugepage coverage."""
    if size < _thp_alignment():
        return
    end = ptr + size
    field = "ShmemPmdMapped:" if shared else "AnonHugePages:"
    huge_bytes = 0
    try:
        mine = False
        with open("/proc/self/smaps", encoding="utf-8") as f:
            for line in f:
                parts = line.split(maxsplit=1)
                if not parts:
                    continue
                head = parts[0]
                if "-" in head and not head.endswith(":"):
                    try:
                        vma_start, vma_end = (int(x, 16) for x in head.split("-", 1))
                    except ValueError:
                        mine = False
                        continue
                    if vma_start >= end:
                        break
                    mine = vma_end > ptr
                elif mine and line.startswith(field):
                    huge_bytes += int(line.split()[1]) << 10
    except (OSError, ValueError):
        return
    ratio = min(1.0, huge_bytes / size)
    if ratio < 0.90:
        kind = "Shared" if shared else "Private"
        logger.warning(
            "%s Engram THP host buffer only got %.1f%% hugepages (%.2f GiB). "
            "Base pages slow aclrtHostRegisterV2; check transparent_hugepage "
            "settings or provision 2 MiB/1 GiB HugeTLB pages.",
            kind,
            ratio * 100.0,
            size / _HUGE_1G,
        )


class _MemfdSharedBacking:
    """SharedMemory-compatible wrapper around a memfd-backed mmap."""

    def __init__(self, *, name: str, mm: mmap.mmap, offset: int, size: int, fd: int = -1) -> None:
        self.name = name
        self.buf: memoryview | None = memoryview(mm)[offset : offset + size]
        self.size = size
        self._mm: mmap.mmap | None = mm
        self._fd = fd

    def unlink(self) -> None:
        if self._fd >= 0:
            fd, self._fd = self._fd, -1
            os.close(fd)

    def close(self) -> None:
        # Callers keep parameter aliases alive until close() returns so failed
        # unregisters stay retryable; drop our references and let CPython unmap
        # once the final tensor storage alias drops (avoids BufferError and
        # prevents unmapping while a live tensor still references the range).
        self.buf = None
        self._mm = None
        if self._fd >= 0:
            with contextlib.suppress(OSError):
                self.unlink()


def _memfd_spec(backing: str, mapped_size: int, fd: int) -> str:
    st = os.fstat(fd)
    return f"{_MEMFD_PREFIX}{backing}:{mapped_size}:{st.st_dev}:{st.st_ino}:/proc/{os.getpid()}/fd/{fd}"


def _try_create_hugetlb_memfd(page_size: int, size: int) -> _MemfdSharedBacking | None:
    """Create, fallocate-check, and map a HugeTLB memfd (avoids SIGBUS on shortfall)."""
    huge_flag = _MFD_HUGE_1GB if page_size == _HUGE_1G else _MFD_HUGE_2MB
    aligned_size = round_up(size, page_size)
    fd = -1
    mm: mmap.mmap | None = None
    transferred = False
    try:
        fd = os.memfd_create("engram-huge-", _MFD_CLOEXEC | _MFD_HUGETLB | huge_flag)
        if _libc().fallocate(fd, 0, 0, aligned_size) != 0:
            raise OSError(ctypes.get_errno(), "hugetlb fallocate failed")
        mm = mmap.mmap(fd, aligned_size, flags=mmap.MAP_SHARED | _MAP_POPULATE)
        _protect_mmap(mm)
        backing = "huge1g" if page_size == _HUGE_1G else "huge2m"
        res = _MemfdSharedBacking(name=_memfd_spec(backing, len(mm), fd), mm=mm, offset=0, size=len(mm), fd=fd)
        transferred = True
        return res
    except OSError:
        return None
    finally:
        if not transferred:
            if mm is not None:
                with contextlib.suppress(BufferError):
                    mm.close()
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)


def _create_shared_memfd_backing(size: int) -> _MemfdSharedBacking | None:
    """Create leader-owned memfd backing: 1 GiB HugeTLB -> 2 MiB HugeTLB -> THP."""
    if not hasattr(os, "memfd_create"):
        return None
    with _interleave_mempolicy():
        for page_size in _hugetlb_sizes(size):
            res = _try_create_hugetlb_memfd(page_size, size)
            if res is not None:
                return res

        if _prefer_shm_thp(size):
            return None

        sz_thp = round_up(size, _HUGE_2M)
        fd = -1
        mm: mmap.mmap | None = None
        transferred = False
        try:
            fd = os.memfd_create("engram-thp-", _MFD_CLOEXEC)
            os.ftruncate(fd, sz_thp)
            mm, offset, aligned = _map_aligned_thp(sz_thp, fd=fd, populate=True)
            _check_thp_coverage(aligned, sz_thp, shared=True)
            res = _MemfdSharedBacking(name=_memfd_spec("thp2m", sz_thp, fd), mm=mm, offset=offset, size=sz_thp, fd=fd)
            transferred = True
            return res
        except OSError:
            return None
        finally:
            if not transferred:
                if mm is not None:
                    with contextlib.suppress(BufferError):
                        mm.close()
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)


def _attach_shared_memfd_backing(spec: str) -> _MemfdSharedBacking:
    """Attach a follower rank to the leader's pre-populated memfd."""
    backing, mapped_size_str, dev_str, ino_str, path = spec.removeprefix(_MEMFD_PREFIX).split(":", 4)
    mapped_size, expected_dev, expected_ino = int(mapped_size_str), int(dev_str), int(ino_str)
    fd = os.open(path, os.O_RDWR)
    try:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) != (expected_dev, expected_ino):
            raise PermissionError(f"memfd identity mismatch for {path}")
        if backing == "thp2m":
            mm, offset, _ = _map_aligned_thp(mapped_size, fd=fd, populate=False)
        else:
            mm = mmap.mmap(fd, mapped_size, flags=mmap.MAP_SHARED)
            _protect_mmap(mm)
            offset = 0
    finally:
        os.close(fd)
    return _MemfdSharedBacking(name=spec, mm=mm, offset=offset, size=mapped_size)


def _madvise_hugepage(shm: shared_memory.SharedMemory, size: int) -> None:
    """Ask the kernel to back a shared Engram mapping with shmem THPs."""
    try:
        mapping = cast(mmap.mmap, shm.buf.obj)
        _protect_mmap(mapping)
        mapping.madvise(mmap.MADV_HUGEPAGE, 0, size)
    except (AttributeError, OSError) as exc:
        logger.warning("madvise(MADV_HUGEPAGE) failed for shared Engram: %s", exc)


def engram_cpu_offload(vllm_config) -> bool:
    """Whether the Engram table is offloaded to host memory (UVA lookup).

    ``--engram-config`` turns on host offload. Without it, the tables stay on
    the device, exactly like upstream.
    """

    engram_config = getattr(vllm_config, "engram_config", None)
    return bool(engram_config is not None and engram_config.cpu_offload)


def quantize_engram_rows(rows):
    """Group32 symmetric INT8 with FP32 power-of-two scales and ties-to-even."""
    grouped = rows.float().unflatten(-1, (-1, SCALE_GROUP))
    maximum = grouped.abs().amax(-1, keepdim=True)
    scale = torch.where(maximum == 0, torch.ones_like(maximum), maximum / 127)
    # NPU exp2 can return one ULP below an exact power of two, changing
    # ties-to-even codes. ldexp constructs the binary scale exactly.
    exponent = torch.ceil(torch.log2(scale))
    scale = torch.where(torch.isfinite(exponent), torch.ldexp(torch.ones_like(scale), exponent.int()), scale)
    codes = torch.round(grouped / scale).clamp(-127, 127).to(torch.int8).flatten(-2)
    return codes, scale.squeeze(-1)


def dequantize_engram_rows(codes, scale):
    # Keep one FP32 work buffer: in-place scaling avoids the extra FP32 result
    # allocation created by the broadcast multiply expression.
    decoded = codes.float().unflatten(-1, (-1, SCALE_GROUP))
    decoded.mul_(scale.unsqueeze(-1))
    return decoded.flatten(-2).bfloat16()


def gather_dequantize_engram_int8(
    weight: torch.Tensor,
    scales: torch.Tensor | None,
    ids: torch.Tensor,
    width: int,
    *,
    head_start: int = 0,
    local_heads: int = 1,
    pad_heads: int | None = None,
    output: torch.Tensor | None = None,
    vocab_start: int = 0,
    vocab_end: int | None = None,
) -> torch.Tensor:
    """Gather device rows, dequantizing INT8 or MXFP8 when scales are supplied.

    Returns ``[tokens * pad_heads, width]``; the head path views it as
    ``[tokens, pad_heads, width]``.
    """

    # Importing the ops package initializes the active Triton backend, so keep
    # it out of CPU-only routing and test workers.
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    pad_heads = local_heads if pad_heads is None else pad_heads
    vocab_end = weight.shape[0] if vocab_end is None else vocab_end
    tokens = ids.shape[0]
    rows = tokens * local_heads
    if output is None:
        output = torch.empty((tokens * pad_heads, width), dtype=torch.bfloat16, device=weight.device)
    if rows == 0:
        return output
    init_device_properties_triton()
    from vllm_ascend.ops.triton.engram_lookup import _engram_int8_gather_dequant_kernel

    _engram_int8_gather_dequant_kernel[(rows,)](
        weight,
        scales,
        ids,
        output,
        rows,
        vocab_start,
        vocab_end,
        ids.stride(0),
        WIDTH=width,
        GROUP=SCALE_GROUP,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        PAD_HEADS=pad_heads,
        QUANTIZED=scales is not None,
        MXFP8=weight.dtype == torch.float8_e4m3fn,
        num_warps=4,
    )
    return output


def dequantize_fetched_engram_mxfp8(
    values: torch.Tensor,
    scales: torch.Tensor,
    indices: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Decode MXFP8 rows returned by an EDP peer fetch into BF16.

    ``EngramBuffer.fetch`` returns packed E8M0 scale bytes as int16 pairs.
    Invalid hashes are fetched through a safe row and masked to zero here.
    """
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    if values.ndim != 2 or indices.ndim != 2:
        raise ValueError("fetched Engram values and indices must be rank two")
    tokens, heads = indices.shape
    if values.shape != (tokens, heads * width):
        raise ValueError("fetched Engram values do not match the hash layout")
    scale_packs = width // 64
    if width % 64 or scales.shape != (tokens, heads * scale_packs):
        raise ValueError("fetched MXFP8 scales do not match the Engram row layout")
    output = torch.empty((tokens, heads, width), dtype=torch.bfloat16, device=values.device)
    if tokens == 0:
        return output

    init_device_properties_triton()
    from vllm.triton_utils import triton

    from vllm_ascend.ops.triton.engram_lookup import _engram_fetched_mxfp8_dequant_kernel

    _engram_fetched_mxfp8_dequant_kernel[(tokens * heads,)](
        values,
        scales,
        indices,
        output,
        tokens,
        values.stride(0),
        scales.stride(0),
        indices.stride(0),
        WIDTH=width,
        BLOCK_DIM=triton.next_power_of_2(width),
        HEADS=heads,
        SF_PACKS=scale_packs,
        GROUP=SCALE_GROUP,
        num_warps=4,
    )
    return output


@cache
def _host_library() -> ctypes.CDLL:
    """The CANN runtime entry points that publish host memory to the device."""

    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]
    lib.aclrtMallocHost.restype = ctypes.c_int
    lib.aclrtFreeHost.argtypes = [ctypes.c_void_p]
    lib.aclrtFreeHost.restype = ctypes.c_int
    lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.aclrtHostRegisterV2.restype = ctypes.c_int
    lib.aclrtHostGetDevicePointer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
    lib.aclrtHostGetDevicePointer.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int
    return lib


class HostUvaBufferCleanupError(RuntimeError):
    """Keep a partially constructed host buffer available for cleanup retry."""

    def __init__(self, host_buffer, initialization_error, cleanup_error):
        super().__init__(
            f"Host buffer initialization failed: {initialization_error}; "
            f"cleanup failed: {cleanup_error}. Retry host_buffer.close()."
        )
        self.host_buffer = host_buffer


class HostUvaBuffer:
    """Host memory the device gathers from directly.

    Tables at or above 2 MiB prefer 1 GiB HugeTLB -> 2 MiB HugeTLB (via
    upstream ``alloc_host_buffer``) -> 2 MiB THP anonymous mmap so CANN host
    registration avoids 4 KiB page-table / IOMMU storms, falling back to
    ``aclrtMallocHost`` when hugepage mappings are unavailable or for small
    buffers.
    """

    def __init__(self, shape, dtype, device, buffer_name, module):
        self.lib = _host_library()
        self._registered = False
        self.ptrs = None
        self.tensor = None
        self.buffer = None
        self._mmap: mmap.mmap | None = None
        self._allocation_pointer = ctypes.c_void_p()
        self.pointer = ctypes.c_void_p()
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        registered_size = self._allocate_hugepage_backing(shape, dtype, size) if size >= _HUGE_2M else None

        if registered_size is None:
            # Align the payload to avoid incorrect device reads observed on A3/CANN 9.2;
            # retain the original allocation for free.
            alignment = 64 * 1024
            rc = self.lib.aclrtMallocHost(ctypes.byref(self._allocation_pointer), size + alignment - 1, 0)
            if rc:
                raise RuntimeError(f"aclrtMallocHost failed: rc={rc} size={size}")
            allocation_address = self._allocation_pointer.value
            if allocation_address is None:
                raise RuntimeError("aclrtMallocHost returned a NULL pointer")
            self.pointer = ctypes.c_void_p((allocation_address + alignment - 1) // alignment * alignment)
            registered_size = size
        try:
            if self.tensor is None:
                self.buffer = (ctypes.c_char * size).from_address(self.pointer.value)
                self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
            rc = self.lib.aclrtHostRegisterV2(self.pointer, registered_size, DeviceOperator.host_register_flags())
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={registered_size}")
            self._registered = True
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            self.ptrs = torch.tensor(
                [address.value + start * self.row_bytes for start in range(0, rows, CHUNK_ROWS)],
                dtype=torch.int64,
                device=device,
            )
            # Own the address table on the owning module: it is a device tensor
            # built while the sleep-mode weights mem-pool is active, and
            # level-2 sleep backs up nothing while restoring only
            # ``named_buffers()``, so an unregistered table comes back empty and
            # the gather kernel then dereferences garbage.  Registering here
            # rather than at the call site keeps every construction covered.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as initialization_error:
            try:
                self.close()
            except Exception as cleanup_error:
                # Assignment to the caller's owner has not completed. Retain
                # this allocation on the exception rather than lose the only
                # handle capable of retrying unregister/free.
                raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error
            raise

    def _allocate_hugepage_backing(self, shape, dtype, size: int) -> int | None:
        """Try 1 GiB HugeTLB -> 2 MiB HugeTLB -> 2 MiB THP anonymous mmap."""
        with _interleave_mempolicy():
            for page_size in _hugetlb_sizes(size):
                try:
                    backing = alloc_host_buffer(size, hugepage_size=page_size)
                except (RuntimeError, OSError):
                    continue
                self.pointer = ctypes.c_void_p(backing.data_ptr())
                self.tensor = backing[:size].view(dtype).reshape(shape)
                return backing.nbytes

            sz_thp = round_up(size, _HUGE_2M)
            try:
                mm, offset, aligned = _map_aligned_thp(sz_thp)
            except OSError:
                return None
        _check_thp_coverage(aligned, sz_thp, shared=False)
        try:
            self.tensor = torch.frombuffer(
                mm, dtype=dtype, count=int(torch.Size(shape).numel()), offset=offset
            ).reshape(shape)
        except BaseException:
            mm.close()
            raise
        self._mmap = mm
        self.pointer = ctypes.c_void_p(aligned)
        return sz_thp

    def close(self):
        """Unregister and release the host range; safe to call more than once.

        The NPU gathers out of this range through the device address the
        registration published, so the mapping must not go away while work that
        reads it is still in flight.
        """
        if self.pointer is None or not self.pointer.value:
            return
        if self.ptrs is not None and self.ptrs.device.type == "npu":
            torch.npu.synchronize()
        if self._registered:
            rc = self.lib.aclrtHostUnregister(self.pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed: rc={rc}")
            self._registered = False
        # A failed free must remain retryable without unregistering twice.
        allocation_pointer = getattr(self, "_allocation_pointer", None)
        if allocation_pointer is not None and allocation_pointer.value:
            rc = self.lib.aclrtFreeHost(allocation_pointer)
            if rc:
                raise RuntimeError(f"aclrtFreeHost failed: rc={rc}")
            self._allocation_pointer = ctypes.c_void_p()
        self.tensor = None
        self.buffer = None
        self._mmap = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()


def gather_dequantize_host_uva(
    codes: HostUvaBuffer,
    scales: HostUvaBuffer | None,
    ids: torch.Tensor,
    *,
    head_start: int = 0,
    local_heads: int = 1,
    pad_heads: int | None = None,
    output: torch.Tensor | None = None,
    vocab_start: int = 0,
    vocab_end: int | None = None,
) -> torch.Tensor:
    """Gather registered host rows, preserving BF16 when scales are absent.

    Returns ``[tokens * pad_heads, width]``; the head path views it as
    ``[tokens, pad_heads, width]``.
    """

    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    pad_heads = local_heads if pad_heads is None else pad_heads
    assert codes.tensor is not None
    width = codes.tensor.shape[-1]
    vocab_end = codes.tensor.shape[0] if vocab_end is None else vocab_end
    tokens = ids.shape[0]
    rows = tokens * local_heads
    if output is None:
        output = torch.empty((tokens * pad_heads, width), dtype=torch.bfloat16, device=ids.device)
    if rows == 0:
        return output
    init_device_properties_triton()
    # The kernel widens loaded IDs to int64; no extra cast/copy is needed here.
    from vllm_ascend.ops.triton.engram_lookup import _engram_host_uva_gather_dequant_kernel

    _engram_host_uva_gather_dequant_kernel[(rows,)](
        codes.ptrs,
        scales.ptrs if scales is not None else None,
        ids,
        output,
        rows,
        vocab_start,
        vocab_end,
        ids.stride(0),
        CHUNK=CHUNK_ROWS,
        ROW_OFFSET=getattr(codes, "row_offset", 0),
        WIDTH=width,
        GROUP=SCALE_GROUP,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        PAD_HEADS=pad_heads,
        QUANTIZED=scales is not None,
        MXFP8=codes.tensor.dtype == torch.float8_e4m3fn,
        num_warps=4,
    )
    return output


class SharedUvaBuffer:
    """One host range mapped and registered by every rank of a local group.

    Tables at or above 2 MiB prefer a leader-populated ``memfd`` with
    ``1 GiB HugeTLB -> 2 MiB HugeTLB -> 2 MiB THP`` fallback before falling
    back to Python ``SharedMemory``.  Only the leader reserves and populates
    backing pages; every rank attaches and registers its own mapping with CANN,
    and the leader unlinks (or closes its creator fd) once all ranks finish.
    """

    def __init__(self, shape, dtype, device, group, buffer_name, module, *, checkpoint_layer_id: int | None = None):
        self.lib = _host_library()
        self.group = group
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        self.shm: shared_memory.SharedMemory | _MemfdSharedBacking | None = None
        self.tensor = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        name = self._publish_shared_backing(
            lambda: (
                (_create_shared_memfd_backing(size) if size >= _HUGE_2M else None)
                or shared_memory.SharedMemory(create=True, size=size)
            ),
            leader,
            cpu_group,
        )

        # Attach memfd before CANN registration so cross-PID-namespace or
        # restricted /proc/<pid>/fd failures fall back cleanly as a group.
        if name.startswith(_MEMFD_PREFIX):
            attach_error: str | None = None
            if self.shm is None:
                try:
                    self.shm = _attach_shared_memfd_backing(name)
                except Exception as exc:  # noqa: BLE001 - aggregated across ranks below
                    attach_error = f"{type(exc).__name__}: {exc}"
            try:
                attach_errors: list[str | None] = [None] * group.world_size
                dist.all_gather_object(attach_errors, attach_error, group=cpu_group)
            except BaseException as initialization_error:
                self._rollback_initialization(initialization_error)
                raise
            if any(attach_errors):
                if group.rank_in_group == 0:
                    logger.warning(
                        "Shared Engram memfd attach failed on a peer; falling back to SharedMemory: %s",
                        next(err for err in attach_errors if err is not None),
                    )
                    self._unlink()
                if self.shm is not None:
                    self.shm.close()
                    self.shm = None
                name = self._publish_shared_backing(
                    lambda: shared_memory.SharedMemory(create=True, size=size), leader, cpu_group
                )

        error = None
        try:
            if self.shm is None:
                # Python 3.12 tracks attachments as owners. Match vLLM's
                # SharedMemory attach path so only the creator unlinks it.
                with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                    self.shm = shared_memory.SharedMemory(name=name)
            assert self.shm.size >= size and self.shm.buf is not None
            is_memfd = isinstance(self.shm, _MemfdSharedBacking)
            address_of_mapping = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf)))
            registered_size = self.shm.size if is_memfd else size
            if not is_memfd:
                _madvise_hugepage(cast(shared_memory.SharedMemory, self.shm), size)
            flags = DeviceOperator.host_register_flags()
            reporting_error = ""
            log_registration = checkpoint_layer_id is not None and logger.isEnabledFor(logging.INFO)
            if log_registration:
                rank = dist.get_global_rank(cpu_group, group.rank_in_group)
                table = buffer_name.removeprefix("_").removesuffix("_uva")
                registration = (
                    f"rank={rank} layer={checkpoint_layer_id} table={table} bytes={registered_size} shm={name}"
                )
                logger.info("Shared Engram registration start %s", registration)
                started = monotonic()
            rc = self.lib.aclrtHostRegisterV2(address_of_mapping, registered_size, flags)
            if not rc:
                # Let close() unregister the range even if the end clock or logger raises.
                self.pointer = address_of_mapping
            if log_registration:
                try:
                    elapsed = monotonic() - started
                    logger.info("Shared Engram registration end %s elapsed=%.6fs rc=%d", registration, elapsed, rc)
                except Exception as exc:
                    if not rc:
                        raise
                    reporting_error = f"; completion reporting failed: {type(exc).__name__}: {exc}"
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={registered_size}{reporting_error}")
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            self.tensor = torch.frombuffer(self.shm.buf, dtype=dtype, count=rows * row_elements).reshape(shape)
            self.ptrs = torch.tensor(
                [address.value + start * self.row_bytes for start in range(0, rows, CHUNK_ROWS)],
                dtype=torch.int64,
                device=device,
            )
            # Registered here for the same reason as in HostUvaBuffer.__init__:
            # a level-2 wake restores ``named_buffers()`` only.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as exc:  # noqa: BLE001 - aggregated below
            error = f"{type(exc).__name__}: {exc}"

        try:
            errors: list[str | None] = [None] * group.world_size
            dist.all_gather_object(errors, error, group=cpu_group)
            failures = "; ".join(
                f"rank {dist.get_global_rank(cpu_group, index)}: {failure}"
                for index, failure in enumerate(errors)
                if failure is not None
            )
            # Fence every mapping (or every failure) before the leader unlinks.
            dist.barrier(group=cpu_group)
            if failures:
                raise RuntimeError(f"Engram shared-memory initialization failed: {failures}")
        except BaseException as initialization_error:
            ptrs_name = f"{buffer_name}_ptrs"
            if self.ptrs is not None and getattr(module, ptrs_name, None) is self.ptrs:
                delattr(module, ptrs_name)
            self._rollback_initialization(initialization_error)
            raise
        if group.rank_in_group == 0:
            self._unlink()

    def _publish_shared_backing(self, create_backing, leader: int, cpu_group) -> str:
        payload: list[str | None] = [None]
        if self.group.rank_in_group == 0:
            try:
                backing = create_backing()
                self.shm = backing
                payload = [backing.name]
            except Exception as exc:  # noqa: BLE001 - reported to the group
                if self.shm is not None:
                    self.shm.unlink()
                    self.shm.close()
                    self.shm = None
                payload = [f"ERROR: {type(exc).__name__}: {exc}"]
        try:
            dist.broadcast_object_list(payload, src=leader, group=cpu_group)
            name = payload[0]
            if name is None or name.startswith("ERROR:"):
                raise RuntimeError(f"Engram shared backing creation failed: {name}")
        except BaseException as initialization_error:
            self._rollback_initialization(initialization_error)
            raise
        return name

    def _rollback_initialization(self, initialization_error: BaseException) -> None:
        # Unlink before close() clears the leader's handle. When a collective
        # fails, there is no working group to coordinate further cleanup.
        if self.group.rank_in_group == 0:
            self._unlink()
        try:
            self.close()
        except Exception as cleanup_error:
            # Construction never returned the owner. Preserve it for retry.
            raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error

    def _unlink(self) -> None:
        try:
            shm = self.shm
            if shm is not None:
                shm.unlink()
        except OSError as exc:
            logger.warning("Engram shared backing unlink failed: %s", exc)

    def close(self) -> None:
        """Unregister and close the mapping; shared memory is never aclrtFreeHost.

        Safe to call more than once.  A failed unregister raises and keeps the
        pointer, the CPU views and the device address table, so the caller can
        retry: the backing stays owned until CANN has really let go of it, the
        same contract as the private ``HostUvaBuffer``.  The
        mapping is only closed after the unregister succeeded -- or when
        there is nothing registered to begin with, e.g. after a failed
        ``aclrtHostRegisterV2``.
        """
        if self.pointer is not None and self.pointer.value:
            if self.ptrs is not None and self.ptrs.device.type == "npu":
                torch.npu.synchronize()
            rc = self.lib.aclrtHostUnregister(self.pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed for shared Engram: rc={rc}")
        self.pointer = ctypes.c_void_p()
        self.tensor = None
        self.ptrs = None
        if self.shm is not None:
            self.shm.close()
            self.shm = None
