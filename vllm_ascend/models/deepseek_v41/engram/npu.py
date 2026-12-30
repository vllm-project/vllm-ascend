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
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from multiprocessing import shared_memory
from time import monotonic
from typing import cast
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

from vllm_ascend.device.device_op import DeviceOperator

SCALE_GROUP = 32
# A 384M row table overflows the 32 bit offset arithmetic a single Triton tile
# can express, so the device address of every group of rows is published
# separately.
CHUNK_ROWS = 1 << 22

_HUGE_1G = 1 << 30
_HUGE_2M = 2 << 20
_HUGEPAGE_MIN_BYTES = _HUGE_2M
_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
_MAP_SHARED = mmap.MAP_SHARED
_MAP_PRIVATE = mmap.MAP_PRIVATE
_MAP_ANONYMOUS = mmap.MAP_ANONYMOUS
_MAP_FIXED = 0x10
_MAP_POPULATE = 0x08000
_MADV_DONTFORK = getattr(mmap, "MADV_DONTFORK", 10)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_DONTDUMP = getattr(mmap, "MADV_DONTDUMP", 16)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_COLLAPSE = 25
_POPULATE_CHUNK = 1 << 30
_POPULATE_MAX_WORKERS = 16
_MFD_CLOEXEC = getattr(os, "MFD_CLOEXEC", 0x0001)
_MFD_HUGETLB = getattr(os, "MFD_HUGETLB", 0x0004)
_MFD_HUGE_2MB = getattr(os, "MFD_HUGE_2MB", 21 << 26)
_MFD_HUGE_1GB = getattr(os, "MFD_HUGE_1GB", 30 << 26)
_MMAP_FAILED = ctypes.c_void_p(-1).value
_MPOL_DEFAULT = 0
_MPOL_INTERLEAVE = 3
_MPOL_F_MEMS_ALLOWED = 1 << 2
_MAX_NUMA_NODES = 1024
# (SYS_mbind, SYS_get_mempolicy, SYS_set_mempolicy)
_SYS_MEMPOLICY_BY_ARCH = {
    "x86_64": (237, 239, 238),
    "AMD64": (237, 239, 238),
    "aarch64": (235, 236, 237),
    "arm64": (235, 236, 237),
}
_MEMFD_PAYLOAD_PREFIX = "MEMFD:"


def _align_up(size: int, alignment: int) -> int:
    return (size + alignment - 1) & ~(alignment - 1)


def _allow_huge1g() -> bool:
    return os.environ.get("VLLM_ASCEND_ENGRAM_DISABLE_HUGE1G", "0") != "1"


@cache
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    lib.mmap.restype = ctypes.c_void_p
    lib.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.munmap.restype = ctypes.c_int
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.madvise.restype = ctypes.c_int
    lib.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    lib.fallocate.restype = ctypes.c_int
    lib.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.memset.restype = ctypes.c_void_p
    lib.syscall.restype = ctypes.c_long
    return lib


def _numa_mask_type():
    return ctypes.c_ulong * (_MAX_NUMA_NODES // (ctypes.sizeof(ctypes.c_ulong) * 8))


def _query_allowed_numa_mask(lib: ctypes.CDLL, sys_get: int):
    mask = _numa_mask_type()()
    rc = lib.syscall(
        ctypes.c_long(sys_get),
        ctypes.c_void_p(0),
        ctypes.byref(mask),
        ctypes.c_ulong(_MAX_NUMA_NODES),
        ctypes.c_void_p(0),
        ctypes.c_ulong(_MPOL_F_MEMS_ALLOWED),
    )
    return mask if rc == 0 and any(mask) else None


@contextlib.contextmanager
def _interleave_mempolicy():
    """Temporarily interleave NUMA allocation across MPOL_F_MEMS_ALLOWED nodes.

    Restores the caller's original mempolicy on exit so worker NUMA pinning is
    not perturbed while balanced 1 GiB / 2 MiB hugepage pools stay fully usable.
    """
    syscalls = _SYS_MEMPOLICY_BY_ARCH.get(platform.machine())
    if syscalls is None:
        yield
        return
    _, sys_get, sys_set = syscalls
    lib = _libc()
    orig_mode = ctypes.c_int(0)
    orig_mask = _numa_mask_type()()
    switched = False
    try:
        rc_orig = lib.syscall(
            ctypes.c_long(sys_get),
            ctypes.byref(orig_mode),
            ctypes.byref(orig_mask),
            ctypes.c_ulong(_MAX_NUMA_NODES),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
        allowed_mask = _query_allowed_numa_mask(lib, sys_get) if rc_orig == 0 else None
        if allowed_mask is not None:
            rc_set = lib.syscall(
                ctypes.c_long(sys_set),
                ctypes.c_int(_MPOL_INTERLEAVE),
                ctypes.byref(allowed_mask),
                ctypes.c_ulong(_MAX_NUMA_NODES),
            )
            switched = rc_set == 0
    except OSError:
        switched = False
    try:
        yield
    finally:
        if switched:
            if orig_mode.value == _MPOL_DEFAULT:
                lib.syscall(ctypes.c_long(sys_set), ctypes.c_int(_MPOL_DEFAULT), ctypes.c_void_p(0), ctypes.c_ulong(0))
            else:
                lib.syscall(
                    ctypes.c_long(sys_set),
                    ctypes.c_int(orig_mode.value),
                    ctypes.byref(orig_mask),
                    ctypes.c_ulong(_MAX_NUMA_NODES),
                )


def _protect_mapping(ptr: int, size: int) -> None:
    """Keep pinned host mappings out of fork() COW and core dumps."""
    lib = _libc()
    for advice in (_MADV_DONTFORK, _MADV_DONTDUMP):
        lib.madvise(ctypes.c_void_p(ptr), size, advice)


def _mbind_interleave(ptr: int, size: int) -> None:
    """Best-effort VMA-level MPOL_INTERLEAVE across allowed NUMA nodes."""
    syscalls = _SYS_MEMPOLICY_BY_ARCH.get(platform.machine())
    if syscalls is None:
        return
    sys_mbind, sys_get, _ = syscalls
    lib = _libc()
    try:
        allowed_mask = _query_allowed_numa_mask(lib, sys_get)
        if allowed_mask is not None:
            lib.syscall(
                ctypes.c_long(sys_mbind),
                ctypes.c_void_p(ptr),
                ctypes.c_ulong(size),
                ctypes.c_int(_MPOL_INTERLEAVE),
                ctypes.byref(allowed_mask),
                ctypes.c_ulong(_MAX_NUMA_NODES),
                ctypes.c_uint(0),
            )
    except OSError:
        pass


def _mmap_aligned(
    fd: int,
    size: int,
    alignment: int,
    *,
    shared: bool,
    hugepage_advise: bool = False,
) -> int:
    """Map ``fd`` (or anonymous memory if ``fd < 0``) aligned to ``alignment``."""
    lib = _libc()
    raw_size = size + alignment
    raw = lib.mmap(None, raw_size, 0, _MAP_PRIVATE | _MAP_ANONYMOUS, -1, 0)
    if raw in (None, _MMAP_FAILED):
        err = ctypes.get_errno()
        raise OSError(err, f"anonymous mmap reserve failed size={raw_size}: {os.strerror(err)}")
    aligned = _align_up(int(raw), alignment)
    flags = (_MAP_SHARED if shared else (_MAP_PRIVATE | _MAP_ANONYMOUS)) | _MAP_FIXED
    ptr = lib.mmap(ctypes.c_void_p(aligned), size, _PROT_RW, flags, fd, 0)
    if ptr != aligned:
        err = ctypes.get_errno()
        lib.munmap(ctypes.c_void_p(raw), raw_size)
        raise OSError(err, f"MAP_FIXED mmap failed size={size}: {os.strerror(err)}")
    if aligned > raw:
        lib.munmap(ctypes.c_void_p(raw), aligned - raw)
    tail = aligned + size
    raw_end = raw + raw_size
    if tail < raw_end:
        lib.munmap(ctypes.c_void_p(tail), raw_end - tail)
    _protect_mapping(aligned, size)
    if hugepage_advise:
        lib.madvise(ctypes.c_void_p(aligned), size, _MADV_HUGEPAGE)
    return aligned


def _populate_mapping(ptr: int, size: int) -> None:
    """Populate backing pages once on the owner using parallel 1 GiB chunks."""
    if size <= 0:
        return
    lib = _libc()
    use_madvise = lib.madvise(ctypes.c_void_p(ptr), min(size, mmap.PAGESIZE), _MADV_POPULATE_WRITE) == 0

    def _touch_chunk(span: tuple[int, int]) -> None:
        start, length = span
        if use_madvise and lib.madvise(ctypes.c_void_p(ptr + start), length, _MADV_POPULATE_WRITE) == 0:
            return
        lib.memset(ctypes.c_void_p(ptr + start), 0, length)

    chunks = [(off, min(_POPULATE_CHUNK, size - off)) for off in range(0, size, _POPULATE_CHUNK)]
    if len(chunks) <= 1:
        _touch_chunk(chunks[0])
        return
    workers = min(_POPULATE_MAX_WORKERS, len(chunks), max(1, os.cpu_count() or 8))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_touch_chunk, chunks))


def _collapse_thp(ptr: int, size: int) -> None:
    """Best-effort synchronous 2 MiB THP collapse before CANN pins the range (Linux 6.1+)."""
    if size < _HUGE_2M:
        return
    lib = _libc()
    for off in range(0, size, _POPULATE_CHUNK):
        length = min(_POPULATE_CHUNK, size - off)
        for _ in range(2):
            if lib.madvise(ctypes.c_void_p(ptr + off), length, _MADV_COLLAPSE) == 0:
                break
            err = ctypes.get_errno()
            if err in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                return
            if err != errno.EAGAIN:
                break


def _check_host_pages(ptr: int, mapped_size: int, requested_size: int, backing: str, *, shared: bool) -> None:
    """Inspect /proc/self/smaps and numa_maps and warn on low hugepage coverage."""
    end = ptr + mapped_size
    huge_bytes = 0
    numa_pages: dict[str, int] = {}
    try:
        mine = False
        vma_size = 0
        vma_hugetlb = False
        with open("/proc/self/smaps", encoding="utf-8") as f:
            for line in f:
                head = line.split(maxsplit=1)[0]
                if "-" in head:
                    try:
                        start = int(head.split("-", 1)[0], 16)
                    except ValueError:
                        mine = False
                        continue
                    mine = ptr <= start < end
                    vma_size = 0
                    vma_hugetlb = False
                elif mine:
                    if line.startswith("Size:"):
                        vma_size = int(line.split()[1]) << 10
                    elif line.startswith("KernelPageSize:"):
                        if (int(line.split()[1]) << 10) >= _HUGE_2M:
                            vma_hugetlb = True
                            huge_bytes += vma_size
                    elif not vma_hugetlb and line.startswith(
                        ("AnonHugePages:", "ShmemPmdMapped:", "Shared_Hugetlb:", "Private_Hugetlb:")
                    ):
                        huge_bytes += int(line.split()[1]) << 10
    except OSError:
        huge_bytes = -1
    try:
        with open("/proc/self/numa_maps", encoding="utf-8") as f:
            for line in f:
                try:
                    start = int(line.split(maxsplit=1)[0], 16)
                except ValueError:
                    continue
                if ptr <= start < end:
                    for node, count in re.findall(r" N(\d+)=(\d+)", line):
                        numa_pages[node] = numa_pages.get(node, 0) + int(count)
    except OSError:
        pass

    kind = "Shared" if shared else "Private"
    if huge_bytes >= 0 and mapped_size > 0:
        ratio = min(1.0, huge_bytes / mapped_size)
        logger.info(
            "%s Engram host buffer ready: backing=%s bytes=%d (requested=%d) hugepage_coverage=%.1f%% numa=%s",
            kind,
            backing,
            mapped_size,
            requested_size,
            ratio * 100.0,
            numa_pages or "unknown",
        )
        if mapped_size >= _HUGE_2M and ratio < 0.90:
            logger.warning(
                "%s Engram host buffer only got %.1f%% hugepages (backing=%s, %.2f GiB). "
                "Small 4 KiB pages severely slow aclrtHostRegisterV2 on x86_64; check "
                "transparent_hugepage settings or provision 2 MiB/1 GiB HugeTLB pages.",
                kind,
                ratio * 100.0,
                backing,
                mapped_size / (1 << 30),
            )
    else:
        logger.info(
            "%s Engram host buffer ready: backing=%s bytes=%d (requested=%d)",
            kind,
            backing,
            mapped_size,
            requested_size,
        )


def _try_create_hugetlb_memfd(name: str, huge_flag: int, aligned_size: int) -> tuple[int, int] | None:
    """Create, synchronously reserve via fallocate, and populate a HugeTLB memfd."""
    lib = _libc()
    fd = -1
    try:
        fd = os.memfd_create(name, _MFD_CLOEXEC | _MFD_HUGETLB | huge_flag)
        if lib.fallocate(fd, 0, 0, aligned_size) != 0:
            os.close(fd)
            return None
        ptr = lib.mmap(None, aligned_size, _PROT_RW, _MAP_SHARED | _MAP_POPULATE, fd, 0)
        if ptr in (None, _MMAP_FAILED):
            os.close(fd)
            return None
        _protect_mapping(int(ptr), aligned_size)
        return fd, int(ptr)
    except OSError:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        return None


class _MemfdSharedBacking:
    """SharedMemory-compatible handle for a memfd-backed mapping."""

    def __init__(self, *, name: str, ptr: int, mapped_size: int, backing: str, fd: int = -1) -> None:
        self.name = name
        self.ptr = ptr
        self.mapped_size = mapped_size
        self.size = mapped_size
        self.backing = backing
        self._fd = fd

    def unlink(self) -> None:
        if self._fd >= 0:
            fd = self._fd
            self._fd = -1
            os.close(fd)

    def close(self) -> None:
        if self.ptr:
            ptr = self.ptr
            mapped_size = self.mapped_size
            self.ptr = 0
            self.mapped_size = 0
            _libc().munmap(ctypes.c_void_p(ptr), mapped_size)
        if self._fd >= 0:
            with contextlib.suppress(OSError):
                self.unlink()


def _create_shared_memfd_backing(size: int) -> tuple[_MemfdSharedBacking, str] | None:
    """Create leader-owned memfd backing: 1 GiB HugeTLB -> 2 MiB HugeTLB -> 2 MiB THP."""
    if not hasattr(os, "memfd_create"):
        return None
    fd = -1
    ptr = 0
    mapped_size = 0
    backing = ""
    with _interleave_mempolicy():
        if _allow_huge1g() and size >= _HUGE_1G:
            sz_1g = _align_up(size, _HUGE_1G)
            res = _try_create_hugetlb_memfd("engram-1g-", _MFD_HUGE_1GB, sz_1g)
            if res is not None:
                fd, ptr = res
                mapped_size = sz_1g
                backing = "huge1g"
        if not backing:
            sz_2m = _align_up(size, _HUGE_2M)
            res = _try_create_hugetlb_memfd("engram-2m-", _MFD_HUGE_2MB, sz_2m)
            if res is not None:
                fd, ptr = res
                mapped_size = sz_2m
                backing = "huge2m"
        if not backing:
            sz_thp = _align_up(size, _HUGE_2M)
            try:
                fd = os.memfd_create("engram-thp-", _MFD_CLOEXEC)
                os.ftruncate(fd, sz_thp)
                ptr = _mmap_aligned(fd, sz_thp, _HUGE_2M, shared=True, hugepage_advise=True)
                _mbind_interleave(ptr, sz_thp)
                _populate_mapping(ptr, sz_thp)
                _collapse_thp(ptr, sz_thp)
                mapped_size = sz_thp
                backing = "thp2m"
            except OSError:
                if ptr:
                    _libc().munmap(ctypes.c_void_p(ptr), sz_thp)
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                return None
    path = f"/proc/{os.getpid()}/fd/{fd}"
    handle = _MemfdSharedBacking(
        name=f"memfd:{backing}:{path}",
        ptr=ptr,
        mapped_size=mapped_size,
        backing=backing,
        fd=fd,
    )
    return handle, f"{_MEMFD_PAYLOAD_PREFIX}{backing}:{mapped_size}:{path}"


def _attach_shared_memfd_backing(payload: str) -> _MemfdSharedBacking:
    """Attach a follower rank to the leader's pre-populated memfd."""
    spec = payload.removeprefix(_MEMFD_PAYLOAD_PREFIX)
    backing, mapped_size_str, path = spec.split(":", 2)
    mapped_size = int(mapped_size_str)
    fd = os.open(path, os.O_RDWR)
    try:
        if backing == "thp2m":
            ptr = _mmap_aligned(fd, mapped_size, _HUGE_2M, shared=True, hugepage_advise=True)
        else:
            raw = _libc().mmap(None, mapped_size, _PROT_RW, _MAP_SHARED, fd, 0)
            if raw in (None, _MMAP_FAILED):
                err = ctypes.get_errno()
                raise OSError(err, f"shared memfd mmap failed ({backing}, size={mapped_size}): {os.strerror(err)}")
            ptr = int(raw)
            _protect_mapping(ptr, mapped_size)
    finally:
        os.close(fd)
    return _MemfdSharedBacking(name=f"memfd:{backing}:{path}", ptr=ptr, mapped_size=mapped_size, backing=backing)


def _madvise_hugepage(shm: shared_memory.SharedMemory, size: int) -> None:
    """Ask the kernel to back a shared Engram mapping with shmem THPs."""
    try:
        mapping = cast(mmap.mmap, shm.buf.obj)
        with contextlib.suppress(OSError):
            mapping.madvise(_MADV_DONTFORK, 0, size)
        exclude_from_core_dump(mapping)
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
        self._backing_tensor = None
        self._mmap_ptr = 0
        self._mmap_size = 0
        self._allocation_pointer = ctypes.c_void_p()
        self.pointer = ctypes.c_void_p()
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        registered_size = size
        backing_kind = ""

        if size >= _HUGEPAGE_MIN_BYTES:
            registered_size, backing_kind = self._allocate_hugepage_backing(shape, dtype, size)

        if not backing_kind:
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
            if backing_kind:
                _check_host_pages(self.pointer.value, registered_size, size, backing_kind, shared=False)
        except Exception as initialization_error:
            try:
                self.close()
            except Exception as cleanup_error:
                # Assignment to the caller's owner has not completed. Retain
                # this allocation on the exception rather than lose the only
                # handle capable of retrying unregister/free.
                raise HostUvaBufferCleanupError(self, initialization_error, cleanup_error) from cleanup_error
            raise

    def _allocate_hugepage_backing(self, shape, dtype, size: int) -> tuple[int, str]:
        """Try 1 GiB HugeTLB -> 2 MiB HugeTLB -> 2 MiB THP anonymous mmap."""
        with _interleave_mempolicy():
            hugetlb_tiers: list[tuple[int, str]] = []
            if _allow_huge1g() and size >= _HUGE_1G:
                hugetlb_tiers.append((_HUGE_1G, "huge1g"))
            hugetlb_tiers.append((_HUGE_2M, "huge2m"))
            for page_size, kind in hugetlb_tiers:
                try:
                    backing = alloc_host_buffer(size, hugepage_size=page_size)
                except (RuntimeError, OSError):
                    continue
                self._backing_tensor = backing
                self.pointer = ctypes.c_void_p(backing.data_ptr())
                self.tensor = backing[:size].view(dtype).reshape(shape)
                return backing.nbytes, kind

            sz_thp = _align_up(size, _HUGE_2M)
            ptr = 0
            try:
                ptr = _mmap_aligned(-1, sz_thp, _HUGE_2M, shared=False, hugepage_advise=True)
                _mbind_interleave(ptr, sz_thp)
                _populate_mapping(ptr, sz_thp)
                _collapse_thp(ptr, sz_thp)
            except OSError:
                if ptr:
                    _libc().munmap(ctypes.c_void_p(ptr), sz_thp)
                return size, ""
            self._mmap_ptr = ptr
            self._mmap_size = sz_thp
            self.pointer = ctypes.c_void_p(ptr)
            return sz_thp, "thp2m"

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
        mmap_ptr = getattr(self, "_mmap_ptr", 0)
        self.tensor = None
        self.buffer = None
        self._backing_tensor = None
        if mmap_ptr:
            _libc().munmap(ctypes.c_void_p(mmap_ptr), self._mmap_size)
            self._mmap_ptr = 0
            self._mmap_size = 0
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
        self._buffer_view = None
        self.tensor = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
                created = _create_shared_memfd_backing(size) if size >= _HUGEPAGE_MIN_BYTES else None
                if created is not None:
                    self.shm, payload_spec = created
                    payload = [payload_spec]
                else:
                    self.shm = shared_memory.SharedMemory(create=True, size=size)
                    payload = [self.shm.name]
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

        error = None
        try:
            if self.shm is None:
                if name.startswith(_MEMFD_PAYLOAD_PREFIX):
                    self.shm = _attach_shared_memfd_backing(name)
                else:
                    # Python 3.12 tracks attachments as owners. Match vLLM's
                    # SharedMemory attach path so only the creator unlinks it.
                    with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                        self.shm = shared_memory.SharedMemory(name=name)
            assert self.shm.size >= size
            if isinstance(self.shm, _MemfdSharedBacking):
                address_of_mapping = ctypes.c_void_p(self.shm.ptr)
                registered_size = self.shm.mapped_size
                log_name = self.shm.name
            else:
                address_of_mapping = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf)))
                registered_size = size
                log_name = name
                _madvise_hugepage(self.shm, size)
            flags = DeviceOperator.host_register_flags()
            reporting_error = ""
            log_registration = checkpoint_layer_id is not None and logger.isEnabledFor(logging.INFO)
            if log_registration:
                rank = dist.get_global_rank(cpu_group, group.rank_in_group)
                table = buffer_name.removeprefix("_").removesuffix("_uva")
                registration = (
                    f"rank={rank} layer={checkpoint_layer_id} table={table} bytes={registered_size} shm={log_name}"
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
            if isinstance(self.shm, _MemfdSharedBacking):
                self._buffer_view = (ctypes.c_char * size).from_address(self.shm.ptr)
                self.tensor = torch.frombuffer(self._buffer_view, dtype=dtype, count=rows * row_elements).reshape(shape)
                if group.rank_in_group == 0:
                    _check_host_pages(self.shm.ptr, registered_size, size, self.shm.backing, shared=True)
            else:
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
        self._buffer_view = None
        self.ptrs = None
        if self.shm is not None:
            self.shm.close()
            self.shm = None
