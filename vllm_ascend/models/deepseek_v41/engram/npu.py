# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU-side Engram storage, routing and lookup.

Tables are BF16, INT8/FP32 or native MXFP8/E8M0, sharded into contiguous hash
head buckets.  With ``EngramConfig.cpu_offload`` the shard stays in host memory:
``aclrtHostRegisterV2`` pins it and ``aclrtHostGetDevicePointer`` publishes the
address the NPU gather kernel reads, so an offloaded table needs neither an H2D
copy nor a host-side gather.
"""

import array
import contextlib
import ctypes
import logging
import mmap
import os
import platform
import select
import socket
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from multiprocessing import shared_memory
from time import monotonic, perf_counter, sleep
from typing import cast
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend.device.device_op import DeviceOperator

SCALE_GROUP = 32
# A 384M row table overflows the 32 bit offset arithmetic a single Triton tile
# can express, so the device address of every group of rows is published
# separately.
CHUNK_ROWS = 1 << 22


def _madvise_hugepage(shm: shared_memory.SharedMemory, size: int) -> None:
    """Ask the kernel to back a shared Engram mapping with shmem THPs."""
    try:
        cast(mmap.mmap, shm.buf.obj).madvise(mmap.MADV_HUGEPAGE, 0, size)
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
    """Host memory the device gathers from directly."""

    def __init__(self, shape, dtype, device, buffer_name, module):
        self.lib = _host_library()
        self._registered = False
        self.ptrs = None
        self.tensor = None
        self.buffer = None
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        # Align the payload to avoid incorrect device reads observed on A3/CANN 9.2;
        # retain the original allocation for free.
        alignment = 64 * 1024
        self._allocation_pointer = ctypes.c_void_p()
        rc = self.lib.aclrtMallocHost(ctypes.byref(self._allocation_pointer), size + alignment - 1, 0)
        if rc:
            raise RuntimeError(f"aclrtMallocHost failed: rc={rc} size={size}")
        allocation_address = self._allocation_pointer.value
        if allocation_address is None:
            raise RuntimeError("aclrtMallocHost returned a NULL pointer")
        self.pointer = ctypes.c_void_p((allocation_address + alignment - 1) // alignment * alignment)
        try:
            self.buffer = (ctypes.c_char * size).from_address(self.pointer.value)
            self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
            rc = self.lib.aclrtHostRegisterV2(self.pointer, size, DeviceOperator.host_register_flags())
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}")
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
            raise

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
        rc = self.lib.aclrtFreeHost(self._allocation_pointer)
        if rc:
            raise RuntimeError(f"aclrtFreeHost failed: rc={rc}")
        self.tensor = None
        self.buffer = None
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


_THP_2M = 2 * (1 << 20)
_MAP_FIXED = 0x10
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MPOL_INTERLEAVE = 3
# Linux __NR_mbind differs between x86_64 and asm-generic (aarch64).
_SYS_MBIND_BY_ARCH: dict[str, int] = {
    "x86_64": 237,
    "AMD64": 237,
    "aarch64": 235,
    "arm64": 235,
}
_MEMFD_PAYLOAD_PREFIX = "memfd:"
_PREFAULT_MAX_WORKERS = 32
_FD_ACCEPT_TIMEOUT_S = 120.0
_FD_CONNECT_TIMEOUT_S = 30.0


@cache
def _libc_mmap() -> ctypes.CDLL:
    """Load libc mmap/munmap/madvise/memset/syscall entry points for 2 MiB-aligned memfd mapping."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    libc.memset.restype = ctypes.c_void_p
    libc.syscall.restype = ctypes.c_long
    return libc


def _numa_online_mask() -> int:
    """Return a bitmask of online NUMA nodes (capped to nodes 0..62 for 64-bit mbind)."""
    try:
        with open("/sys/devices/system/node/online", encoding="utf-8") as handle:
            raw = handle.read().strip()
        mask = 0
        for part in raw.split(","):
            part = part.strip()
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                for node in range(int(start_s), int(end_s) + 1):
                    if 0 <= node < 63:
                        mask |= 1 << node
            elif part.isdigit():
                node = int(part)
                if 0 <= node < 63:
                    mask |= 1 << node
        return mask or 1
    except (OSError, ValueError):
        return 1


def _mbind_interleave(addr: int, size: int) -> None:
    """Best-effort NUMA interleave across online nodes to avoid single-node THP exhaustion."""
    mask_val = _numa_online_mask()
    if mask_val == 0 or (mask_val & (mask_val - 1)) == 0:
        return
    sys_mbind = _SYS_MBIND_BY_ARCH.get(platform.machine())
    if sys_mbind is None:
        return
    try:
        nodemask = ctypes.c_ulong(mask_val)
        rc = _libc_mmap().syscall(
            ctypes.c_long(sys_mbind),
            ctypes.c_void_p(addr),
            ctypes.c_ulong(size),
            ctypes.c_int(_MPOL_INTERLEAVE),
            ctypes.byref(nodemask),
            ctypes.c_ulong(64),
            ctypes.c_uint(0),
        )
        if rc != 0:
            err = ctypes.get_errno()
            logger.debug("mbind(MPOL_INTERLEAVE, mask=0x%x) skipped: %s", mask_val, os.strerror(err))
    except OSError as exc:
        logger.debug("mbind(MPOL_INTERLEAVE) skipped: %s", exc)


def _map_memfd_2m_aligned(fd: int, map_size: int) -> tuple[int, int]:
    """Map ``fd`` at a 2 MiB-aligned virtual address with ``MADV_HUGEPAGE``.

    Reserves ``map_size + 2 MiB``, maps ``fd`` via ``MAP_FIXED`` at the aligned
    base, and unmaps any leading or trailing slack so only the aligned mapping
    remains in the process address space.
    """
    if map_size <= 0:
        raise ValueError(f"map_size must be positive, got {map_size}")
    page_size = mmap.PAGESIZE
    mapped_size = ((map_size + page_size - 1) // page_size) * page_size
    libc = _libc_mmap()
    raw_size = mapped_size + _THP_2M
    raw = libc.mmap(None, raw_size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    if raw is None or raw == ctypes.c_void_p(-1).value:
        err = ctypes.get_errno()
        raise OSError(err, f"anonymous mmap reserve failed size={raw_size}: {os.strerror(err)}")
    raw_addr = int(raw)
    aligned = (raw_addr + _THP_2M - 1) & ~(_THP_2M - 1)
    ptr = libc.mmap(
        ctypes.c_void_p(aligned),
        mapped_size,
        mmap.PROT_READ | mmap.PROT_WRITE,
        mmap.MAP_SHARED | _MAP_FIXED,
        fd,
        0,
    )
    if ptr != aligned:
        err = ctypes.get_errno()
        libc.munmap(ctypes.c_void_p(raw_addr), raw_size)
        raise OSError(err, f"MAP_FIXED memfd mmap failed size={mapped_size}: {os.strerror(err)}")
    head_slack = aligned - raw_addr
    if head_slack > 0:
        libc.munmap(ctypes.c_void_p(raw_addr), head_slack)
    tail_addr = aligned + mapped_size
    tail_slack = (raw_addr + raw_size) - tail_addr
    if tail_slack > 0:
        libc.munmap(ctypes.c_void_p(tail_addr), tail_slack)
    if libc.madvise(ctypes.c_void_p(aligned), mapped_size, _MADV_HUGEPAGE) != 0:
        err = ctypes.get_errno()
        logger.warning("madvise(MADV_HUGEPAGE) failed for memfd Engram: %s", os.strerror(err))
    return aligned, mapped_size


def _prefault_parallel(addr: int, size: int, workers: int | None = None) -> None:
    """Pre-fault one byte per 2 MiB page across worker threads before CANN registration."""
    if size <= 0:
        return
    num_pages = (size + _THP_2M - 1) // _THP_2M
    max_workers = workers if workers is not None else min(_PREFAULT_MAX_WORKERS, max(1, os.cpu_count() or 8))
    n_workers = max(1, min(max_workers, num_pages))
    libc_memset = _libc_mmap().memset

    def _touch_pages(page_range: tuple[int, int]) -> None:
        start_page, end_page = page_range
        for page_idx in range(start_page, end_page):
            # Call libc.memset via CDLL (instead of ctypes.memset) so worker
            # threads release the GIL and fault writable THP folios and local
            # PTEs concurrently while preserving the zero-initialized memfd.
            libc_memset(addr + page_idx * _THP_2M, 0, 1)

    if n_workers == 1:
        _touch_pages((0, num_pages))
        return

    base, extra = divmod(num_pages, n_workers)
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for idx in range(n_workers):
        count = base + (1 if idx < extra else 0)
        ranges.append((cursor, cursor + count))
        cursor += count
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        list(executor.map(_touch_pages, ranges))


def _send_fd(sock: socket.socket, fd: int) -> None:
    """Send a single file descriptor over a Unix domain socket via ``SCM_RIGHTS``."""
    sock.sendmsg([b"x"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])


def _recv_fd(sock: socket.socket) -> int:
    """Receive a single file descriptor over a Unix domain socket via ``SCM_RIGHTS``."""
    fds = array.array("i")
    _, ancdata, _, _ = sock.recvmsg(1, socket.CMSG_SPACE(fds.itemsize))
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])
    if not fds:
        raise RuntimeError("SCM_RIGHTS received no file descriptor")
    for extra_fd in fds[1:]:
        with contextlib.suppress(OSError):
            os.close(extra_fd)
    return int(fds[0])


def _memfd_socket_path(sock_id: str) -> str:
    """Resolve a short Unix domain socket path for ``sock_id`` within the ``sun_path`` limit."""
    candidate = os.path.join(tempfile.gettempdir(), f"{sock_id}.sock")
    if len(os.fsencode(candidate)) <= 100:
        return candidate
    return os.path.join("/tmp", f"{sock_id}.sock")


def _recv_fd_from_socket(sock_path: str, timeout_s: float = _FD_CONNECT_TIMEOUT_S) -> int:
    """Connect to the leader's Unix socket with bounded retries and receive the shared memfd."""
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(_FD_ACCEPT_TIMEOUT_S)
    try:
        deadline = perf_counter() + timeout_s
        while True:
            try:
                client.connect(sock_path)
                break
            except (BlockingIOError, ConnectionRefusedError, FileNotFoundError, OSError):
                if perf_counter() >= deadline:
                    raise
                sleep(0.01)
        return _recv_fd(client)
    finally:
        client.close()


class _MemfdServer:
    """Serve a leader's memfd over a local Unix socket until all peers finish attaching."""

    def __init__(self, fd: int, sock_path: str, backlog: int) -> None:
        self._fd = fd
        self._sock_path = sock_path
        self._closed = False
        self._srv: socket.socket | None = None
        self._wakeup_r: socket.socket | None = None
        self._wakeup_w: socket.socket | None = None
        self._thread: threading.Thread | None = None
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._srv.bind(sock_path)
            os.chmod(sock_path, 0o600)
            self._srv.listen(max(backlog, 16))
            self._wakeup_r, self._wakeup_w = socket.socketpair()
            self._thread = threading.Thread(target=self._serve, name="engram-memfd-server", daemon=True)
            self._thread.start()
        except Exception:
            self.close()
            raise

    def _serve(self) -> None:
        assert self._srv is not None and self._wakeup_r is not None
        while True:
            try:
                readable, _, _ = select.select([self._srv, self._wakeup_r], [], [])
            except (OSError, ValueError):
                break
            if self._wakeup_r in readable:
                break
            if self._srv in readable:
                try:
                    conn, _ = self._srv.accept()
                except OSError:
                    break
                try:
                    conn.settimeout(_FD_ACCEPT_TIMEOUT_S)
                    _send_fd(conn, self._fd)
                except OSError as exc:
                    logger.debug("Engram memfd FD send failed: %s", exc)
                finally:
                    conn.close()

    def close(self) -> None:
        """Stop accepting connections, close sockets, and remove the temp socket file."""
        if self._closed:
            return
        self._closed = True
        if self._wakeup_w is not None:
            with contextlib.suppress(OSError):
                self._wakeup_w.send(b"x")
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        for sock in (self._srv, self._wakeup_r, self._wakeup_w):
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()
        self._srv = None
        self._wakeup_r = None
        self._wakeup_w = None
        if os.path.exists(self._sock_path):
            try:
                os.unlink(self._sock_path)
            except OSError as exc:
                logger.warning("Engram memfd socket unlink failed: %s", exc)


def _can_use_memfd(size: int) -> bool:
    """Use memfd + 2 MiB THP mapping for buffers at least one huge page in size."""
    return (
        size >= _THP_2M and hasattr(os, "memfd_create") and hasattr(socket, "AF_UNIX") and hasattr(socket, "SCM_RIGHTS")
    )


def _memfd_map_size(size: int) -> int:
    """Round a memfd mapping size up to a 2 MiB multiple for full THP coverage."""
    return ((max(size, 1) + _THP_2M - 1) // _THP_2M) * _THP_2M


class SharedUvaBuffer:
    """One host range mapped and registered by every rank of a local group.

    For multi-MiB tables on Linux, the leader allocates an anonymous ``memfd``,
    maps it at a 2 MiB-aligned virtual address with ``MADV_HUGEPAGE``, and
    shares the file descriptor via ``SCM_RIGHTS`` over a local Unix socket;
    every rank then applies best-effort NUMA interleave and pre-faults its
    mapping in parallel before ``aclrtHostRegisterV2``.
    This avoids ``/dev/shm`` tmpfs quotas and accelerates ``aclrtHostRegisterV2``.
    Sub-2 MiB tables and environments where ``memfd_create`` or Unix FD passing
    is unavailable fall back to ``multiprocessing.shared_memory.SharedMemory``.
    """

    def __init__(self, shape, dtype, device, group, buffer_name, module, *, checkpoint_layer_id: int | None = None):
        """Allocate or attach the shared host buffer and register it with CANN."""
        self.lib = _host_library()
        self.group = group
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        self.shm = None
        self._memfd: int | None = None
        self._mmap_addr: int = 0
        self._mmap_size: int = 0
        self._mmap_buf = None
        self._fd_server: _MemfdServer | None = None
        self.tensor = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            payload = [self._create_leader_backing(size, buffer_name, checkpoint_layer_id, group.world_size)]
        try:
            dist.broadcast_object_list(payload, src=leader, group=cpu_group)
            name = payload[0]
            if name is None or name.startswith("ERROR:"):
                raise RuntimeError(f"Engram shared backing creation failed: {name}")
        except BaseException as initialization_error:
            self._rollback_initialization(initialization_error)
            raise

        error = None
        use_memfd = name.startswith(_MEMFD_PAYLOAD_PREFIX)
        try:
            if use_memfd:
                map_size = _memfd_map_size(size)
                if self._memfd is None:
                    sock_id = name.removeprefix(_MEMFD_PAYLOAD_PREFIX)
                    self._memfd = _recv_fd_from_socket(_memfd_socket_path(sock_id))
                    self._mmap_addr, self._mmap_size = _map_memfd_2m_aligned(self._memfd, map_size)
                # Apply NUMA interleave and pre-fault on every rank so physical
                # THP folios interleave regardless of which rank faults first
                # and follower PTEs are populated before aclrtHostRegisterV2.
                _mbind_interleave(self._mmap_addr, map_size)
                _prefault_parallel(self._mmap_addr, map_size)
                address_of_mapping = ctypes.c_void_p(self._mmap_addr)
                backing_desc = "backend=memfd"
            else:
                if self.shm is None:
                    # Python 3.12 tracks attachments as owners. Match vLLM's
                    # SharedMemory attach path so only the creator unlinks it.
                    with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                        self.shm = shared_memory.SharedMemory(name=name)
                assert self.shm.size >= size
                address_of_mapping = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf)))
                _madvise_hugepage(self.shm, size)
                backing_desc = f"shm={name}"

            flags = DeviceOperator.host_register_flags()
            reporting_error = ""
            log_registration = checkpoint_layer_id is not None and logger.isEnabledFor(logging.INFO)
            if log_registration:
                rank = dist.get_global_rank(cpu_group, group.rank_in_group)
                table = buffer_name.removeprefix("_").removesuffix("_uva")
                registration = f"rank={rank} layer={checkpoint_layer_id} table={table} bytes={size} {backing_desc}"
                logger.info("Shared Engram registration start %s", registration)
                started = monotonic()
            rc = self.lib.aclrtHostRegisterV2(address_of_mapping, size, flags)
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
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}{reporting_error}")
            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(self.pointer, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")
            if use_memfd:
                self._mmap_buf = (ctypes.c_char * size).from_address(self._mmap_addr)
                self.tensor = torch.frombuffer(self._mmap_buf, dtype=dtype, count=rows * row_elements).reshape(shape)
            else:
                assert self.shm is not None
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

    def _create_leader_backing(
        self, size: int, buffer_name: str, checkpoint_layer_id: int | None, world_size: int
    ) -> str:
        """Create the leader's shared backing, preferring memfd THP with SharedMemory fallback."""
        if _can_use_memfd(size):
            try:
                return self._create_memfd_backing(size, buffer_name, checkpoint_layer_id, world_size)
            except (OSError, AttributeError) as exc:
                logger.warning("Engram memfd THP backing unavailable (%s); falling back to SharedMemory", exc)
                self._release_memfd_resources()
        try:
            self.shm = shared_memory.SharedMemory(create=True, size=size)
            return self.shm.name
        except Exception as exc:  # noqa: BLE001 - reported to the group
            if self.shm is not None:
                self.shm.unlink()
                self.shm.close()
                self.shm = None
            return f"ERROR: {type(exc).__name__}: {exc}"

    def _create_memfd_backing(
        self, size: int, buffer_name: str, checkpoint_layer_id: int | None, world_size: int
    ) -> str:
        """Allocate, 2 MiB-align, and expose a memfd for local peers."""
        map_size = _memfd_map_size(size)
        table = buffer_name.removeprefix("_").removesuffix("_uva")
        fd = os.memfd_create(f"engram_l{checkpoint_layer_id}_{table}"[:64], 0)
        self._memfd = fd
        os.ftruncate(fd, map_size)
        self._mmap_addr, self._mmap_size = _map_memfd_2m_aligned(fd, map_size)
        sock_id = f"engram_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        self._fd_server = _MemfdServer(fd, _memfd_socket_path(sock_id), backlog=max(world_size * 4, 16))
        return f"{_MEMFD_PAYLOAD_PREFIX}{sock_id}"

    def _release_memfd_resources(self) -> None:
        """Release any memfd server, mapping, and file descriptor owned by this buffer."""
        if self._fd_server is not None:
            self._fd_server.close()
            self._fd_server = None
        self._mmap_buf = None
        if self._mmap_addr:
            _libc_mmap().munmap(ctypes.c_void_p(self._mmap_addr), self._mmap_size)
            self._mmap_addr = 0
            self._mmap_size = 0
        if self._memfd is not None:
            with contextlib.suppress(OSError):
                os.close(self._memfd)
            self._memfd = None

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
        if self._fd_server is not None:
            self._fd_server.close()
            self._fd_server = None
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
        self._release_memfd_resources()
        if self.shm is not None:
            self.shm.close()
            self.shm = None
