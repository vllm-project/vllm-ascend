# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU-side Engram storage, routing and lookup.

Tables are BF16, INT8/FP32 or native MXFP8/E8M0, sharded into contiguous hash
head buckets.  With ``EngramConfig.cpu_offload`` the shard stays in host memory:
``aclrtHostRegisterV2`` pins it and ``aclrtHostGetDevicePointer`` publishes the
address the NPU gather kernel reads, so an offloaded table needs neither an H2D
copy nor a host-side gather.
"""

import ctypes
import logging
import mmap
import os
from functools import cache
from multiprocessing import shared_memory
from time import monotonic
from typing import Protocol, cast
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
NODE_REGISTER_LOG_INTERVAL = 8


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


class _UvaLookupBuffer(Protocol):
    @property
    def tensor(self) -> torch.Tensor | None: ...

    @property
    def ptrs(self) -> torch.Tensor | None: ...


def gather_dequantize_host_uva(
    codes: _UvaLookupBuffer,
    scales: _UvaLookupBuffer | None,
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

    The leader creates the SharedMemory segment; every rank registers its own
    mapping with CANN. The leader unlinks it after all ranks have attached.
    """

    def __init__(self, shape, dtype, device, group, buffer_name, module, *, checkpoint_layer_id: int | None = None):
        self.lib = _host_library()
        self.group = group
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        self.shm = None
        self.tensor = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()

        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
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
                # Python 3.12 tracks attachments as owners. Match vLLM's
                # SharedMemory attach path so only the creator unlinks it.
                with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                    self.shm = shared_memory.SharedMemory(name=name)
            assert self.shm.size >= size
            address_of_mapping = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf)))
            _madvise_hugepage(self.shm, size)
            flags = DeviceOperator.host_register_flags()
            reporting_error = ""
            log_registration = checkpoint_layer_id is not None and logger.isEnabledFor(logging.INFO)
            if log_registration:
                rank = dist.get_global_rank(cpu_group, group.rank_in_group)
                table = buffer_name.removeprefix("_").removesuffix("_uva")
                registration = f"rank={rank} layer={checkpoint_layer_id} table={table} bytes={size} shm={name}"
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
        self.ptrs = None
        if self.shm is not None:
            self.shm.close()
            self.shm = None


class NodeUvaBuffer:
    """Register an owner memfd, then protect this worker's CPU mapping."""

    def __init__(self, fd, shape, dtype, device):
        import fcntl

        self.lib = _host_library()
        self.pointer = ctypes.c_void_p()
        self.tensor = None
        self.ptrs = None
        self.mapping = None
        self._registered_chunks = []
        self._chunk_mappings = []
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        seals = fcntl.fcntl(fd, fcntl.F_GET_SEALS)
        required = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
        if seals & required != required or os.fstat(fd).st_size != size:
            raise ValueError("Engram owner FD is not sealed or has the wrong size")
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            libc.mprotect.restype = ctypes.c_int
            addresses = []
            registration_start = monotonic()
            logger.info("Registering node Engram: %d bytes, %d bytes/row", size, self.row_bytes)
            for start in range(0, rows, CHUNK_ROWS):
                chunk_size = min(CHUNK_ROWS, rows - start) * self.row_bytes
                # Keep each CANN registration and its VMA bounded. Registering
                # a complete ~98 GB code range hides progress on this runtime.
                mapping = mmap.mmap(
                    fd,
                    chunk_size,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    offset=start * self.row_bytes,
                )
                self._chunk_mappings.append(mapping)
                mapping.madvise(mmap.MADV_HUGEPAGE)
                pointer = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mapping)))
                rc = self.lib.aclrtHostRegisterV2(pointer, chunk_size, DeviceOperator.host_register_flags())
                if rc:
                    raise RuntimeError(f"aclrtHostRegisterV2 failed for node Engram: rc={rc} size={chunk_size}")
                self._registered_chunks.append(pointer)
                address = ctypes.c_void_p()
                rc = self.lib.aclrtHostGetDevicePointer(pointer, ctypes.byref(address), 0)
                if rc:
                    raise RuntimeError(f"aclrtHostGetDevicePointer failed for node Engram: rc={rc}")
                if address.value is None:
                    raise RuntimeError("aclrtHostGetDevicePointer returned a NULL Engram device address")
                if libc.mprotect(pointer, chunk_size, mmap.PROT_READ):
                    raise OSError(ctypes.get_errno(), "Engram chunk mprotect(PROT_READ) failed")
                addresses.append(address.value)
                if (
                    len(addresses) == 1
                    or len(addresses) % NODE_REGISTER_LOG_INTERVAL == 0
                    or start + CHUNK_ROWS >= rows
                ):
                    logger.info(
                        "Node Engram registered %d/%d chunks (%d bytes/row) in %.1fs",
                        len(addresses),
                        (rows + CHUNK_ROWS - 1) // CHUNK_ROWS,
                        self.row_bytes,
                        monotonic() - registration_start,
                    )
            self.ptrs = torch.tensor(addresses, dtype=torch.int64, device=device)
            # The parameter aliases the same memfd; kernels use the registered
            # chunk mappings above, not this CPU-only shape/dtype view.
            self.mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            self.tensor = torch.frombuffer(self.mapping, dtype=dtype, count=rows * row_elements).reshape(shape)
            self.pointer = ctypes.c_void_p(self.tensor.data_ptr())
            if libc.mprotect(self.pointer, size, mmap.PROT_READ):
                raise OSError(ctypes.get_errno(), "Engram mprotect(PROT_READ) failed")
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                raise HostUvaBufferCleanupError(self, exc, cleanup_error) from cleanup_error
            raise

    def close(self):
        if self._registered_chunks:
            torch.npu.synchronize()
        while self._registered_chunks:
            rc = self.lib.aclrtHostUnregister(self._registered_chunks[-1])
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed for node Engram: rc={rc}")
            self._registered_chunks.pop()
        self.pointer = ctypes.c_void_p()
        self.tensor = None
        self.ptrs = None
        while self._chunk_mappings:
            self._chunk_mappings[-1].close()
            self._chunk_mappings.pop()
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
