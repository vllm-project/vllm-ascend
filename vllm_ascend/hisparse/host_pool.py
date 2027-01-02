# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Own pinned HiSparse Host storage and its device mapping.

Core registers an aligned pageable allocation through ``pin_tensor``. AIV
mapping alone does not make that storage a valid asynchronous DMA destination
on Ascend. Use pinned storage and Core's existing release ownership.
Remove the allocation adapter when Core exposes a backend Host-allocation hook.
"""

from __future__ import annotations

import ctypes
import math
import mmap
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.triton_utils import triton

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig

share_host_pool_for_planning: ContextVar[bool] = ContextVar("share_host_pool_for_planning", default=False)

_ACL_HOST_REGISTER_MAPPED = 0
_ACL_HAC_AIV = 3
_LEGACY_MEMFABRIC_POOL = Lock()


# shortcut: TransferEngine has process-lifetime MRs; retain shared owners until worker exit.
_shared_owners: list[torch.Tensor] = []
# TransferEngine keeps process-wide memory registrations even after cache unpin.
_pd_urma_owners: list[tuple[torch.Tensor, ExitStack]] = []


def validate_hisparse_pd_order(vllm_config) -> None:
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return
    extra = transfer.kv_connector_extra_config or {}
    children = (
        extra.get("connectors", [])
        if transfer.kv_connector == "MultiConnector"
        else [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra}]
    )
    names = [child.get("kv_connector") for child in children]
    for index, child in enumerate(children):
        if (
            names[index] == "MooncakeConnectorV2"
            and (child.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        ):
            if "HiSparseConnector" not in names:
                raise ValueError("MemFabric requires Ascend's HiSparseConnector")
            if names.index("HiSparseConnector") > index:
                raise ValueError("Ascend HiSparseConnector must precede MooncakeConnectorV2 in MultiConnector")


class MemFabricSharedHostRegion:
    """One Offload SHARED contribution, exposed through Core's region contract."""

    def __init__(self, tensor_sizes: list[int], *, group=None) -> None:
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port
        from vllm.v1.hisparse.runtime import check_hisparse_host_memory

        self._size = sum(tensor_sizes)
        if self._size <= 0 or any(size <= 0 for size in tensor_sizes):
            raise ValueError("Shared HiSparse Host tensors must be nonempty")
        rank = group.rank_in_group if group is not None else 0
        leader = rank == 0
        pool_size = triton.cdiv(self._size, 1024**3) * 1024**3
        port = error = None
        if leader:
            try:
                # Offload commits the physical pool in initialize(), before empty().
                check_hisparse_host_memory(pool_size)
                port = get_open_port()
            except Exception as exc:
                error = str(exc)
        if group is not None:
            port, error = group.broadcast_object((port, error), src=0)
        if error is not None:
            raise RuntimeError(f"MemFabric shared Host allocation failed: {error}")
        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = pool_size
        config.alloc_size = pool_size if leader else 0
        config.world_size = group.world_size if group is not None else 1
        config.rank_id = rank
        config.scene = offload.Scene.SHARED
        config.flags = offload.OFFLOAD_FLAG_HOST_SHM
        config.store_url = f"tcp://127.0.0.1:{port}"
        # The SDK owns both the shared storage and its per-device mappings.
        try:
            status = offload.initialize(config)
            init_error = f"status {status}" if status != 0 else None
        except Exception as exc:
            init_error = str(exc)
        if group is not None:
            failures = torch.tensor([init_error is not None], dtype=torch.int32)
            group.cpu_all_reduce_(failures)
            failed = bool(failures.item())
        else:
            failed = init_error is not None
        if failed:
            detail = f": {init_error}" if init_error is not None else " on another TP rank"
            raise RuntimeError(f"MemFabric shared HiSparse Host pool initialization failed{detail}")
        if group is not None:
            group.barrier()
        self._bind_host_pool(offload, pool_size, group, leader=leader)

    def _bind_host_pool(self, offload, pool_size: int, group, *, leader: bool) -> None:
        result: tuple[int | None, int | None, int, str | None] | None = None
        owner = None
        if leader:
            try:
                owner = offload.empty([pool_size], dtype=torch.int8, pin_memory=True)
                if owner.numel() != pool_size or not owner.is_contiguous():
                    raise RuntimeError("MemFabric returned an invalid shared Host allocation")
                device_ptr = offload.get_dva(owner.data_ptr())
                if not device_ptr:
                    raise RuntimeError("MemFabric did not expose a device address for HiSparse Host Source")
                mapping = MappedHostTensor(owner, memfabric_device_ptr=device_ptr)
                result = (owner.data_ptr(), mapping.device_ptr, pool_size, None)
            except Exception as exc:
                result = (None, None, pool_size, str(exc))
        if group is not None:
            result = group.broadcast_object(result, src=0)
        assert result is not None
        address, device_ptr, registered_size, error = result
        if error is not None:
            raise RuntimeError(f"MemFabric shared Host allocation failed: {error}")
        if not address or address % mmap.PAGESIZE:
            raise RuntimeError("MemFabric shared Host address is null or not page aligned")
        if registered_size != pool_size or not device_ptr:
            raise RuntimeError("MemFabric shared Host mapping differs from the initialized pool")
        if not leader:
            # Metadata-only view: SDK import supplies device access, not a follower CPU mapping.
            buffer = (ctypes.c_ubyte * pool_size).from_address(address)
            owner = torch.frombuffer(buffer, dtype=torch.int8)
            # Legacy VMM imports expose the common VA; mapped Host pools need a local DVA lookup.
            local_device_ptr = device_ptr if device_ptr == address else offload.get_dva(address)
            if not local_device_ptr:
                raise RuntimeError("MemFabric did not expose a device address for HiSparse Host Source")
            mapping = MappedHostTensor(owner, memfabric_device_ptr=local_device_ptr)
        if owner is None:
            raise RuntimeError("MemFabric shared HiSparse Host allocation is missing")
        self.base_tensor = owner
        self.base_tensor._hisparse_registration = mapping
        _shared_owners.append(owner)

    def cleanup(self) -> None:
        # TransferEngine MRs retain the backing until process exit.
        pass


@dataclass
class UrmaPool:
    arena: Any
    zero_address: int
    device: torch.device
    urma_resources: Any = None


def _is_uva_available() -> bool:
    # Newer vLLM Ascend revisions expose UVA availability from the worker patch
    # module instead of the platform class. Read the class rather than the
    # instance so vLLM's platform proxy does not warn about a missing attribute.
    # TODO: Remove the platform-class lookup once all supported revisions use
    # vllm_ascend.patch.worker.patch_uva.is_uva_available().
    check = getattr(type(current_platform), "is_uva_available", None)
    if check is not None:
        return bool(check())
    from vllm_ascend.patch.worker.patch_uva import is_uva_available

    return is_uva_available()


class MappedHostTensor:
    """Retain mapped CPU storage until explicit close.

    Close only after all streams and graphs using this mapping have completed
    and been destroyed. No destructor unmaps memory behind asynchronous work.
    """

    def __init__(self, tensor: torch.Tensor, *, memfabric_device_ptr: int | None = None) -> None:
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("HiSparse host mapping requires a contiguous CPU tensor")
        self.tensor = tensor
        self.host_address = tensor.data_ptr()
        self.nbytes = tensor.numel() * tensor.element_size()
        if not self.nbytes:
            raise ValueError("Cannot register an empty HiSparse host allocation")
        device_index = torch.npu.current_device()
        self.device = torch.device("npu", device_index)
        self.closed = False
        self.offload_manager: AscendHiSparseOffloadManager
        self._urma_pool: UrmaPool | None = None
        self._memfabric_cleanup: ExitStack | None = None
        self._lib: ctypes.CDLL | None = None
        self._device_view: torch.Tensor | None = None
        if memfabric_device_ptr is not None:
            # MemFabric provides AIV host-memory mapping on older HDK releases such as 25.5.1.
            # Reuse the device address from the MemFabric arena's existing mapping.
            # The arena releases the mapping during cleanup.
            self.device_ptr = memfabric_device_ptr
            return
        if tensor.is_pinned() and _is_uva_available():
            # pinned_mem_register:True makes torch_npu the registration owner.
            # Reuse its mapped view instead of registering the range again;
            # a second aclrtHostRegister fails with 507910 on affected drivers.
            self._device_view = current_platform.get_accelerator_view_from_cpu_tensor(tensor)
            if self._device_view is None:
                raise RuntimeError("NPU UVA returned a null device view for HiSparse")
            self.device_ptr = self._device_view.data_ptr()
            if not self.device_ptr:
                raise RuntimeError("NPU UVA returned a null device pointer for HiSparse")
            return
        # Native ACL AIV host-memory mapping requires HDK 26.1 or later.
        # Check support, then register the pinned host range. close() unregisters it.
        self._lib = ctypes.CDLL("libascendcl.so")
        self._lib.aclrtHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.aclrtHostRegister.restype = ctypes.c_int
        self._lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
        self._lib.aclrtHostUnregister.restype = ctypes.c_int
        self._lib.aclrtHostMemMapCapabilities.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self._lib.aclrtHostMemMapCapabilities.restype = ctypes.c_int
        capability = ctypes.c_int()
        status = self._lib.aclrtHostMemMapCapabilities(device_index, _ACL_HAC_AIV, ctypes.byref(capability))
        if status or not capability.value:
            raise RuntimeError(
                f"HiSparse requires AIV host-memory mapping: status={status}, capability={capability.value}"
            )
        # The upstream host-pool allocator supplies an aligned subview of a
        # larger backing allocation. Register that range, not its unaligned
        # storage base; retained tensor ownership still retains the backing.
        mapped = ctypes.c_void_p()
        status = self._lib.aclrtHostRegister(
            self.host_address, self.nbytes, _ACL_HOST_REGISTER_MAPPED, ctypes.byref(mapped)
        )
        if status:
            raise RuntimeError(f"aclrtHostRegister for HiSparse failed: {status}")
        device_ptr = mapped.value
        if device_ptr is None:
            self._lib.aclrtHostUnregister(self.host_address)
            raise RuntimeError("aclrtHostRegister returned a null device pointer for HiSparse")
        self.device_ptr = device_ptr

    def address_of(self, tensor: torch.Tensor) -> int:
        offset = tensor.data_ptr() - self.host_address
        size = tensor.numel() * tensor.element_size()
        if self.closed or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("HiSparse source must be a contiguous view of a live mapped allocation")
        if offset < 0 or offset + size > self.nbytes:
            raise ValueError("HiSparse source is outside its registered host allocation")
        return self.device_ptr + offset

    def close(self) -> None:
        if self.closed:
            return
        if self._urma_pool is not None and self._urma_pool.urma_resources is not None:
            self._urma_pool.urma_resources.close()
        if self._memfabric_cleanup is not None:
            self._memfabric_cleanup.close()
        elif self._lib is not None:
            status = self._lib.aclrtHostUnregister(self.host_address)
            if status:
                raise RuntimeError(f"aclrtHostUnregister for HiSparse failed: {status}")
        self._device_view = None
        self.closed = True
        self._urma_pool = None


def _checked_cleanup(fn, *args) -> None:
    try:
        status = fn(*args)
    except Exception as exc:
        name = getattr(fn, "__name__", repr(fn))
        raise RuntimeError(f"AICPU pool cleanup failed in {name}: {exc}") from exc
    # Offload.free returns an integer status, uninitialize returns None.
    if status is not None and status != 0:
        name = getattr(fn, "__name__", repr(fn))
        raise RuntimeError(f"AICPU pool cleanup failed in {name}: status={status}")


def allocate_urma_host(size: int) -> MappedHostTensor:
    """Allocate an AICPU arena with an alias for ordinary AIV gathers."""
    from vllm.v1.hisparse.runtime import check_hisparse_host_memory

    if size <= 0:
        raise ValueError("HiSparse Host KV size must be positive")
    try:
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port

        # Each private worker / pure-DP replica owns one independent SHARED arena.
        # The Offload communicator does not include other TP or DP ranks.
        arena = offload.Offload()
        config = offload.OffloadConfig()
        config.executor = offload.Executor.AICPU
        config.scene = offload.Scene.SHARED
        config.world_size = 1
        config.rank_id = 0
        config.store_url = f"tcp://127.0.0.1:{get_open_port()}"
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("HiSparse URMA prefetch requires a compatible MemFabric AICPU executor") from exc
    page = mmap.PAGESIZE
    # Reserve a separate zero row for misses with an out-of-range Host index.
    # The SDK's suballocation may start at an offset within a page.
    aligned_size = triton.cdiv(size, page) * page
    allocated = aligned_size + page + page - 1
    capacity = triton.cdiv(allocated, 1 << 30) * (1 << 30)
    check_hisparse_host_memory(capacity)
    config.device_id = torch.npu.current_device()
    config.reserve_size = config.alloc_size = capacity
    config.flags = 0
    with ExitStack() as cleanup:
        status = arena.initialize(config)
        if status:
            raise RuntimeError(f"Could not initialize the AICPU KV pool: {status}")
        cleanup.callback(_checked_cleanup, arena.uninitialize)
        block = arena.malloc(allocated)
        if not block:
            raise MemoryError(f"Could not allocate {allocated} bytes for the AICPU KV pool")
        cleanup.callback(_checked_cleanup, arena.free, block)
        host = triton.cdiv(block, page) * page
        zero = host + aligned_size
        # sparse_copy uses the original Host VA. AIV needs this worker's local DVA.
        alias = arena.get_dva(host)
        if not alias or not 0 < alias <= (1 << 64) - size or arena.get_dva(host + size - 1) != alias + size - 1:
            raise RuntimeError("MemFabric did not expose a contiguous AIV mapping for the Host KV pool")
        ctypes.memset(zero, 0, page)
        payload = torch.frombuffer((ctypes.c_int8 * size).from_address(host), dtype=torch.int8)
        mapping = MappedHostTensor(payload, memfabric_device_ptr=alias)
        mapping._urma_pool = UrmaPool(arena, zero, mapping.device)
        mapping._memfabric_cleanup = cleanup.pop_all()
        return mapping


def allocate_mapped_host(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    memfabric: bool = False,
    registration_alignment: int = 1,
) -> torch.Tensor:
    """Allocate page-locked, aligned storage for both DMA and AIV access.

    ``registration_alignment`` reserves a 2 MiB-aligned registration envelope
    for callers that register the Host Source directly. The returned tensor
    keeps its logical size while the owning storage includes the alignment
    tail needed by the Store. Leaving it at the default preserves the existing
    page-aligned allocation path.
    """
    count = math.prod(shape)
    nbytes = count * torch.empty((), dtype=dtype).element_size()
    if nbytes <= 0:
        raise ValueError("HiSparse host allocation must be nonempty")
    if registration_alignment <= 0 or registration_alignment & (registration_alignment - 1):
        raise ValueError("Host registration alignment must be a positive power of two")
    alignment = max(mmap.PAGESIZE, registration_alignment)
    allocated_bytes = triton.cdiv(nbytes, alignment) * alignment
    if memfabric:
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port

        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        # The arena allocates hugepages. Request an extra envelope only when
        # the caller needs a larger registration alignment than one page.
        arena_bytes = allocated_bytes + (alignment - 1 if alignment > mmap.PAGESIZE else 0)
        config.reserve_size = triton.cdiv(arena_bytes, 1024**3) * 1024**3
        config.alloc_size = config.reserve_size
        config.world_size = 1
        config.rank_id = 0
        config.scene = offload.Scene.SHARED
        config.flags = offload.OFFLOAD_FLAG_HOST_SHM
        config.store_url = f"tcp://127.0.0.1:{get_open_port()}"
        with ExitStack() as cleanup:
            # SDK 1.3.0 exposes only a process-wide allocator.
            if hasattr(offload, "Offload"):
                arena = offload.Offload()
            else:
                if not _LEGACY_MEMFABRIC_POOL.acquire(blocking=False):
                    raise RuntimeError("This MemFabric SDK supports one HiSparse Host pool per process")
                cleanup.callback(_LEGACY_MEMFABRIC_POOL.release)
                arena = offload
            status = arena.initialize(config)
            if status:
                raise RuntimeError(f"Failed to initialize the MemFabric HiSparse Host pool: {status}")
            cleanup.callback(arena.uninitialize)
            raw = arena.empty([arena_bytes], dtype=torch.uint8, pin_memory=True)
            if raw.data_ptr() % mmap.PAGESIZE:
                raise RuntimeError("MemFabric HiSparse Host allocation is not page aligned")
            if raw.numel() < arena_bytes:
                raise RuntimeError("MemFabric returned a short HiSparse Host allocation")
            offset = (-raw.data_ptr()) % alignment
            registered = raw[offset : offset + allocated_bytes]
            device_ptr = arena.get_dva(raw.data_ptr())
            if not device_ptr:
                raise RuntimeError("MemFabric did not provide a HiSparse device address")
            # The host registration range starts at the aligned view, so its
            # device mapping starts at the corresponding offset in the arena.
            mapping = MappedHostTensor(registered, memfabric_device_ptr=device_ptr + offset)
            mapping._memfabric_cleanup = cleanup.pop_all()
    else:
        # Align a view of PTA's pinned allocation without creating a second pool.
        owner = torch.empty(allocated_bytes + alignment - 1, dtype=torch.uint8, pin_memory=True)
        offset = (-owner.data_ptr()) % alignment
        registered = owner[offset : offset + allocated_bytes]
        mapping = MappedHostTensor(registered)
    tensor = registered[:nbytes].view(dtype).view(shape)
    # Both aliases retain the pinned allocation. Runtime owns the registration
    # through this base tensor until its explicit, drained shutdown.
    tensor._hisparse_registration = mapping
    return tensor


def _connector_children(transfer: KVTransferConfig | None) -> tuple[dict[str, Any], ...]:
    if transfer is None:
        return ()
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    if getattr(transfer, "kv_connector", None) == "MultiConnector":
        return tuple(extra.get("connectors", ()))
    return (
        {
            "kv_connector": getattr(transfer, "kv_connector", None),
            "kv_connector_extra_config": extra,
        },
    )


def _uses_memfabric(transfer: KVTransferConfig | None) -> bool:
    return any(
        connector.get("kv_connector") == "HiSparseConnector"
        and (connector.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        for connector in _connector_children(transfer)
    )


def uses_direct_store_registration(transfer: KVTransferConfig | None) -> bool:
    """Return whether AscendStore uses the Store-owned direct MemFabric backend."""
    for connector in _connector_children(transfer):
        if connector.get("kv_connector") != "AscendStoreConnector":
            continue
        extra = connector.get("kv_connector_extra_config") or {}
        if str(extra.get("backend", "mooncake")).strip().lower() == "mooncake_memfabric":
            return True
    return False


def uses_memfabric_pd(transfer: KVTransferConfig | None) -> bool:
    """Whether a Mooncake consumer needs a MemFabric-backed Decode pool."""
    if transfer is None or transfer.kv_connector != "MultiConnector":
        return False
    return any(
        child.get("kv_connector") == "MooncakeConnectorV2"
        and child.get("kv_role") in ("kv_consumer", "kv_both")
        and (child.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        for child in (transfer.kv_connector_extra_config or {}).get("connectors", [])
    )


def uses_shared_memfabric_host_pool(transfer: KVTransferConfig | None) -> bool:
    """Whether MemFabric should back one TP-shared HiSparse Host pool."""
    if transfer is None:
        return False
    if uses_memfabric_pd(transfer):
        return True
    return (
        transfer.kv_connector == "HiSparseConnector"
        and (transfer.kv_connector_extra_config or {}).get("transfer_backend") == "memfabric"
    )


@contextmanager
def plan_shared_host_pool(transfer: KVTransferConfig | None) -> Iterator[None]:
    """Select a TP-shared Host pool for MemFabric P/D or standalone MemFabric HiSparse."""
    token = share_host_pool_for_planning.set(uses_shared_memfabric_host_pool(transfer))
    try:
        yield
    finally:
        share_host_pool_for_planning.reset(token)


class AscendHiSparseOffloadManager:
    def __init__(self, size: int, *, shared: bool, singleton_urma: bool = False) -> None:
        from vllm.distributed import get_tp_group

        if size <= 0:
            raise ValueError("HiSparse Source must be nonempty")
        if shared and singleton_urma:
            raise ValueError("A SHARED singleton cannot back a TP-shared HiSparse layout")
        group = get_tp_group() if shared else None
        self.is_host_writer = group is None or group.rank_in_group == 0
        if singleton_urma:
            # TransferEngine retains its first MR until process exit. Never replace a live owner.
            if _pd_urma_owners:
                raise RuntimeError("Restart the D worker before replacing a registered SHARED AICPU pool")
            registration = allocate_urma_host(size)
            self.shared_region = None  # Core TP sharing is disabled for independent DP requests.
            assert registration._memfabric_cleanup is not None
            _pd_urma_owners.append((registration.tensor, registration._memfabric_cleanup))
            registration._memfabric_cleanup = None
            logger.info("HiSparse PD SHARED+AICPU pool ready (world_size=1, rank_id=0, payload=%d).", size)
        else:
            region = MemFabricSharedHostRegion([size], group=group)
            self.shared_region = region if group is not None else None
            registration = region.base_tensor._hisparse_registration
            logger.info("HiSparse SHARED+MTE pool ready (shared=%s, payload=%d).", shared, size)
        self.source = registration.tensor[:size]
        self.source._hisparse_registration = registration
        registration.offload_manager = self

    @classmethod
    def from_host_pool(cls, pool):
        registration = getattr(pool.registered, "_hisparse_registration", None)
        manager = getattr(registration, "offload_manager", None)
        if not isinstance(manager, cls):
            raise RuntimeError("Ascend HiSparse worker requires a manager-owned Source")
        return manager


def install() -> None:
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.hisparse import runtime
    from vllm.v1.hisparse.backend import get_hisparse_backend

    from vllm_ascend import ascend_config
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    original_pinned = runtime.allocate_pinned_host_pool
    if getattr(original_pinned, "_ascend_pinned_private_pool", False):
        return

    @wraps(original_pinned)
    def allocate_pinned(size):
        backend = get_hisparse_backend()
        if isinstance(backend, AscendHiSparseBackend):
            config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
            transfer = config.kv_transfer_config if config is not None else None
            memfabric = _uses_memfabric(transfer)
            if uses_direct_store_registration(transfer):
                # The Store registers the Host Source directly and requires a
                # complete registration envelope. Import lazily because this
                # helper is also reached from the HiSparse-only path.
                from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
                    REGISTRATION_ALIGNMENT,
                )

                payload = allocate_mapped_host(
                    (size,),
                    torch.int8,
                    memfabric=memfabric,
                    registration_alignment=REGISTRATION_ALIGNMENT,
                )
            else:
                payload = allocate_mapped_host((size,), torch.int8, memfabric=memfabric)
            registration = payload._hisparse_registration
            registered = registration.tensor.view(torch.int8)
            registered._hisparse_registration = registration
            return registered[:size], registered
        return original_pinned(size)

    allocate_pinned.__dict__["_ascend_pinned_private_pool"] = True
    runtime.allocate_pinned_host_pool = allocate_pinned

    original = runtime.HiSparseHostPool.allocate
    if getattr(original, "_ascend_memfabric_host_pool", False):
        return

    @wraps(original)
    def allocate(pool, size):
        shared = pool.kv_cache_config.hisparse_shared_host_pool
        if pool.backing is not None or not isinstance(get_hisparse_backend(), AscendHiSparseBackend):
            return original(pool, size)
        from vllm_ascend.hisparse.utils import is_urma_prefetch_enabled

        enabled = is_urma_prefetch_enabled(pool.vllm_config)
        pd = uses_memfabric_pd(getattr(pool.vllm_config, "kv_transfer_config", None))
        if enabled and shared:
            raise ValueError(
                "enable_hisparse_urma_prefetch=true cannot use a TP-shared HiSparse host pool. "
                "For colocated TP > 1, remove transfer_backend=memfabric from the standalone "
                "HiSparseConnector to use a private pool per rank, or disable URMA prefetch."
            )
        # MemFabric P/D needs a manager even with a private TP1 pool and URMA disabled.
        if shared or pd:
            manager = AscendHiSparseOffloadManager(size, shared=shared, singleton_urma=pd and enabled)
            registration = manager.source._hisparse_registration
            registered = registration.tensor.view(torch.int8)
            pool.shared_region = manager.shared_region
        elif enabled:
            registration = allocate_urma_host(size)
            registered = registration.tensor
        else:
            return original(pool, size)

        registered._hisparse_registration = registration
        pool.registered = registered
        pool.pinned = [registered]
        pool.backing = registered[:size]
        return pool.backing

    allocate.__dict__["_ascend_memfabric_host_pool"] = True
    runtime.HiSparseHostPool.allocate = allocate  # type: ignore[method-assign, assignment]
