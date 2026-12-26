"""SHMEM bootstrap, collective VMM registration, and non-owning views over NPU storage."""

from __future__ import annotations

import math
from contextlib import suppress

import torch

from ._C import (  # type: ignore[import-not-found, import-untyped]
    acl_shmem_finalize,
    acl_shmem_get_buffer_ptr,
    acl_shmem_init_with_buffers,
    acl_shmem_init_with_buffers_ip_port,
    acl_vmm_alloc_source,
    acl_vmm_free_source,
    acl_vmm_granularity,
    acl_vmm_map,
    acl_vmm_release,
    acl_vmm_reserve,
    acl_vmm_set_access,
    acl_vmm_unmap,
)
from ._common import ACLSHMEM_DATA_OP_MTE, ACLSHMEM_DATA_OP_UDMA, create_sym_tensor_from_ptr

# Caller-owned descriptor backing is pinned from successful buffer-backed init
# until successful collective finalize.  A failed finalize keeps this latch set
# so Python teardown cannot invalidate handles still referenced by ACLSHMEM.
_SHMEM_BACKING_LOCKED = False


def _align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment``."""
    return (value + alignment - 1) // alignment * alignment


def _chunk_nbytes(chunk_shape, dtype: torch.dtype) -> int:
    nbytes = math.prod(chunk_shape) * dtype.itemsize
    if nbytes <= 0:
        raise ValueError("chunk must have at least one element")
    return nbytes


def shmem_finalize() -> int:
    """Finalize the shmem symmetric heap and return the native status code.

    A non-zero return means native teardown did not complete.  Callers must
    retain every registered VMM allocation/handle and treat the process as
    still initialized; freeing caller-owned backing after such a failure is a
    use-after-free hazard for ACLSHMEM.
    """
    global _SHMEM_BACKING_LOCKED
    rc = int(acl_shmem_finalize())
    if rc == 0:
        _SHMEM_BACKING_LOCKED = False
        # Symmetric views are tied to the finalized communication domain.
        # Keep caller-owned physical allocations alive for their owners, but
        # drop views and stale destroyed registry entries before reinitializing.
        _SYM_TENSOR_CACHE.clear()
        _VMM_REGISTRY[:] = [item for item in _VMM_REGISTRY if not getattr(item, "_destroyed", False)]
    return rc


class VmmAllocation:
    """Keep a physical allocation and its Fabric V2 handle alive for SHMEM."""

    def __init__(self, source_va, mem_handle, size, fabric_handle_bytes):
        self.source_va = int(source_va)
        self.mem_handle = mem_handle
        self.fabric_handle_bytes = bytes(fabric_handle_bytes or b"")
        self.size = int(size)
        self._destroyed = False
        self._registered = False

    def destroy(self) -> None:
        if self._destroyed:
            return
        if self._registered and _SHMEM_BACKING_LOCKED:
            raise RuntimeError("cannot release VMM descriptor backing before a successful collective shmem finalize")
        try:
            acl_vmm_free_source(self.source_va, self.mem_handle)
        except Exception:
            # The native helper attempts every release step before raising.
            # Retrying could double-free a partially released handle, so make
            # this allocation terminal and remove it from future descriptors.
            self._destroyed = True
            if self in _VMM_REGISTRY:
                _VMM_REGISTRY.remove(self)
            raise
        self._destroyed = True
        if self in _VMM_REGISTRY:
            _VMM_REGISTRY.remove(self)


_VMM_REGISTRY: list[VmmAllocation] = []

# Keep the allocation with each view so a cache hit can reject released storage.
_SYM_TENSOR_CACHE: dict = {}


def register_symmetric_descriptor(allocation: VmmAllocation) -> None:
    """Register a VMM allocation before collective SHMEM initialization."""
    if _SHMEM_BACKING_LOCKED:
        raise RuntimeError(
            "cannot register a symmetric descriptor after buffer-backed "
            "shmem initialization; it would not belong to the active heap"
        )
    if allocation._destroyed:
        raise RuntimeError("cannot register a destroyed VMM allocation")
    if allocation in _VMM_REGISTRY:
        raise RuntimeError("VMM allocation is already registered")
    _VMM_REGISTRY.append(allocation)
    allocation._registered = True


def symmetric_descriptors():
    """Return (address, size, memory handle, Fabric V2 handle) for each live allocation."""
    return tuple(
        (a.source_va, a.size, int(a.mem_handle) if a.mem_handle else 0, a.fabric_handle_bytes)
        for a in _VMM_REGISTRY
        if not getattr(a, "_destroyed", False)
    )


def create_vmm_physical(shape, dtype: torch.dtype, device: int) -> torch.Tensor:
    """Register a granularity-aligned VMM allocation and view its requested shape."""
    if _SHMEM_BACKING_LOCKED:
        raise RuntimeError("cannot allocate a VMM descriptor after shmem initialization")
    nbytes = _chunk_nbytes(shape, dtype)
    device_id = int(device)
    gran = int(acl_vmm_granularity(device_id))
    alloc_size = _align_up(nbytes, gran)
    va, handle, _, size, fabric_bytes = acl_vmm_alloc_source(alloc_size, device_id)
    allocation = VmmAllocation(va, handle, size, fabric_bytes)
    try:
        tensor = create_sym_tensor_from_ptr(va, list(shape), dtype, torch.device(f"npu:{device_id}"))
        tensor._vmm_allocation = allocation
        register_symmetric_descriptor(allocation)
    except Exception:
        # Registration failed, so SHMEM has no reference to this allocation.
        allocation.destroy()
        raise
    return tensor


def map_to_sym_ptr(va, name: str) -> int:
    """Translate a registered virtual address to its local symmetric address."""
    sym = int(acl_shmem_get_buffer_ptr(int(va)))
    if sym == 0:
        raise RuntimeError(
            f"{name}: VA 0x{int(va):x} is not registered in the buffer-backed "
            f"shmem heap; call shmem_init_with_buffer with its descriptor first"
        )
    return sym


# Prefetch resolves the local Home and Slot source addresses through SHMEM.
_OWNER_SOURCE_VA_ATTR = "_moonep_owner_source_va"
_SLOT_SOURCE_VA_ATTR = "_moonep_slot_source_va"


def attach_local_source_addresses(tensor, owner_source_va, slot_source_va):
    """Attach both source addresses so prefetch can resolve their symmetric views."""
    setattr(tensor, _OWNER_SOURCE_VA_ATTR, int(owner_source_va))
    setattr(tensor, _SLOT_SOURCE_VA_ATTR, int(slot_source_va))
    return tensor


def create_sym_tensor_from_source(
    source_va, shape, dtype: torch.dtype, device, name: str, *, allow_logical_extent: bool = False
) -> torch.Tensor:
    """Return a cached non-owning view of a live, registered allocation.

    Only the Home prefetch view may span more rows than its backing. Its
    logical expert count E determines the partition size E/R, and the
    kernel accesses only the E/R rows owned by this rank.
    """
    key = (int(source_va), tuple(int(d) for d in shape), dtype, str(device), bool(allow_logical_extent))
    hit = _SYM_TENSOR_CACHE.get(key)
    if hit is not None:
        cached_alloc, cached_tensor = hit
        if not getattr(cached_alloc, "_destroyed", False):
            return cached_tensor
        del _SYM_TENSOR_CACHE[key]

    source_va = int(source_va)
    allocation = next(
        (item for item in _VMM_REGISTRY if not getattr(item, "_destroyed", False) and int(item.source_va) == source_va),
        None,
    )
    if allocation is None:
        raise RuntimeError(f"{name}: source VA 0x{source_va:x} does not identify an active registered VMM allocation")
    requested_bytes = _chunk_nbytes(shape, dtype)
    if requested_bytes > int(allocation.size) and not allow_logical_extent:
        raise RuntimeError(
            f"{name}: requested symmetric view requires {requested_bytes} bytes, "
            f"but source allocation 0x{source_va:x} owns only "
            f"{int(allocation.size)} bytes"
        )
    sym = map_to_sym_ptr(source_va, name)
    tensor = create_sym_tensor_from_ptr(sym, shape, dtype, device)
    _SYM_TENSOR_CACHE[key] = (allocation, tensor)
    return tensor


class VmmProjection:
    """Own the virtual mappings for Home and Slot weights, without owning their physical storage."""

    def __init__(self, base, segments):
        self.base = int(base)
        self._segments = list(segments)  # (va, size, handle)
        self._destroyed = False
        self.home_start: int = 0
        self.slot_start: int = 0

    def destroy(self) -> None:
        if self._destroyed:
            return
        errors = []
        for va, _, _ in self._segments:
            try:
                acl_vmm_unmap(va)
            except Exception as exc:
                errors.append(exc)
        if self.base:
            try:
                acl_vmm_release(self.base)
            except Exception as exc:
                errors.append(exc)
            self.base = 0
        self._destroyed = True
        if errors:
            raise RuntimeError(f"VMM projection cleanup failed for {len(errors)} operation(s)") from errors[0]


def create_full_projection_tensor(home, slot, E, B, rank, device):
    """Map Home and Slot storage into an [E+B, H, Hp] projection without copying.

    Only the two mapped ranges are accessible. The source allocations own
    the physical memory and are registered with SHMEM. The projection owns
    only its virtual mappings and cannot be translated by map_to_sym_ptr.
    """
    if home.ndim != 3 or slot.ndim != 3:
        raise ValueError("home and slot must be rank-3 tensors")
    if tuple(home.shape[1:]) != tuple(slot.shape[1:]):
        raise ValueError("home and slot row shapes must match")
    if home.dtype != slot.dtype:
        raise ValueError("home and slot dtypes must match")
    E, B, rank = int(E), int(B), int(rank)
    if E <= 0 or B <= 0 or rank < 0:
        raise ValueError(f"invalid projection dimensions E={E}, B={B}, rank={rank}")
    H, Hp = int(home.shape[1]), int(home.shape[2])
    row = H * Hp * int(home.element_size())
    gran = int(acl_vmm_granularity(int(device)))
    epn = int(home.shape[0])
    home_alloc = getattr(home, "_vmm_allocation", None)
    slot_alloc = getattr(slot, "_vmm_allocation", None)
    if home_alloc is None or slot_alloc is None:
        raise ValueError("home/slot must be VMM chunks (create_vmm_physical)")
    if getattr(home_alloc, "_destroyed", False) or getattr(slot_alloc, "_destroyed", False):
        raise RuntimeError("home/slot VMM allocation has already been destroyed")
    home_size = int(home_alloc.size)
    slot_size = int(slot_alloc.size)
    step = math.lcm(gran, row)
    if (epn * row) % gran == 0:
        # Aligned partitions can use their global expert indices directly.
        home_off = int(rank) * epn * row
        slot_off = _align_up(E * row, step)
    else:
        # Place Home at zero and align Slot to both a mapping boundary and
        # an expert row so slot_start names the exact start of the alias.
        home_off = 0
        slot_off = _align_up(epn * row, step)
    home_start = home_off // row
    slot_start = slot_off // row
    if slot_start > E:
        raise ValueError(
            f"config not representable as a [E+B] row-aligned projection: "
            f"lcm(gran,row)/row = {step // row} forces slot_start={slot_start} "
            f"> E={E}; choose H*Hp so that lcm(2MiB, H*Hp*elemsize) <= E*row"
        )
    if slot_start + int(slot.shape[0]) > E + B:
        raise ValueError("slot range exceeds the [E + B, H, Hp] projection")
    if home_off + home_size > slot_off:
        raise ValueError("home and slot VMM mappings overlap")
    # Account for independent padding on the two physical allocations.
    total = _align_up(max((E + B) * row, home_off + home_size, slot_off + slot_size), gran)
    base = int(acl_vmm_reserve(total))
    segments = []
    try:
        for alloc, off in ((home_alloc, home_off), (slot_alloc, slot_off)):
            va = base + off
            acl_vmm_map(va, int(alloc.size), alloc.mem_handle, 0)
            # Record the mapping before setting access.  The access call can
            # fail after the mapping succeeded and must then be rolled back.
            segments.append((va, int(alloc.size), alloc.mem_handle))
            acl_vmm_set_access(va, int(alloc.size), int(device))
        tensor = create_sym_tensor_from_ptr(base, [E + B, H, Hp], home.dtype, torch.device(f"npu:{int(device)}"))
        proj = VmmProjection(base, segments)
        proj.home_start = home_start
        proj.slot_start = slot_start
        tensor._projection = proj
        return tensor
    except Exception:
        for va, _, _ in segments:
            with suppress(Exception):
                acl_vmm_unmap(va)
        with suppress(Exception):
            acl_vmm_release(base)
        raise


def shmem_init_with_buffer(
    descriptors,
    my_pe: int,
    n_pes: int,
    *,
    uid_bytes: bytes | None = None,
    ip_port: str | None = None,
    tail_bytes: int = 0,
    data_op_engine_type: int = ACLSHMEM_DATA_OP_MTE,
    device_id: int | None = None,
    enable_udma: bool | None = None,
    qp_count: int = 0,
    prefetch_overlap: bool = False,
) -> None:
    """Register matching VMM descriptors on all ranks using a UID or a config store."""
    global _SHMEM_BACKING_LOCKED
    if (uid_bytes is None) == (ip_port is None):
        raise ValueError("Specify exactly one of uid_bytes and ip_port")
    requested_udma = bool(data_op_engine_type & ACLSHMEM_DATA_OP_UDMA)
    if enable_udma is None:
        enable_udma = requested_udma
    elif bool(enable_udma) != requested_udma:
        raise ValueError("enable_udma must match the UDMA data-op engine flag")
    init = acl_shmem_init_with_buffers if ip_port is None else acl_shmem_init_with_buffers_ip_port
    if device_id is None:
        device_id = int(torch.npu.current_device())
    # Pin the backing through native initialization and until successful finalization.
    was_locked = _SHMEM_BACKING_LOCKED
    _SHMEM_BACKING_LOCKED = True
    try:
        native_descriptors = [
            (int(addr), int(size), int(mh), fb if isinstance(fb, bytes) else bytes(fb or b""))
            for (addr, size, mh, fb) in descriptors
        ]
        rc = init(
            int(my_pe),
            int(n_pes),
            int(tail_bytes),
            int(data_op_engine_type),
            uid_bytes if ip_port is None else ip_port,
            native_descriptors,
            int(device_id),
            bool(enable_udma),
            int(qp_count),
            prefetch_overlap=prefetch_overlap,
        )
        if rc != 0:
            raise RuntimeError(f"{init.__name__} failed with {rc}")
    except Exception:
        _SHMEM_BACKING_LOCKED = was_locked
        raise
