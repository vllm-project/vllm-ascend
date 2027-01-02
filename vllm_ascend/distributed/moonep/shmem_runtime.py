"""Manage the bundled SHMEM runtime and its registered VMM allocations.

UID bootstrap broadcasts the identifier through the process group. IP/port
bootstrap connects all ranks to the same config store.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from ._C import acl_shmem_barrier_all, acl_shmem_get_unique_id  # type: ignore[import-not-found, import-untyped]
from ._common import ACLSHMEM_DATA_OP_MTE, ACLSHMEM_DATA_OP_UDMA
from .buffer_c import (
    shmem_finalize,
    shmem_init_with_buffer,
    symmetric_descriptors,
)


def default_shmem_ip_port(master_addr: str, master_port: int) -> str:
    """Use the port after the torchrun rendezvous port for the separate SHMEM config store."""
    port = int(master_port) + 1
    if not 1 <= port <= 65535:
        raise ValueError(f"SHMEM config-store port must be in [1, 65535], got {port}")
    if ":" in master_addr and not master_addr.startswith("["):
        return f"tcp6://[{master_addr}]:{port}"
    return f"tcp://{master_addr}:{port}"


def _multi_node_launch() -> bool:
    world = os.environ.get("WORLD_SIZE")
    local = os.environ.get("LOCAL_WORLD_SIZE")
    if not world or not local:
        return False
    return int(world) > int(local)


def _env_shmem_ip_port() -> str | None:
    """Infer a shared config store address for a multi-node torchrun job."""
    master_addr = os.environ.get("MASTER_ADDR")
    master_port = os.environ.get("MASTER_PORT")
    if not _multi_node_launch() or not master_addr or not master_port:
        return None
    return default_shmem_ip_port(master_addr, int(master_port))


class ShmemRuntime:
    """Thin facade over the shmem symmetric-memory runtime lifecycle."""

    _initialized = False
    _poisoned = False
    _rank: int | None = None
    _world_size: int | None = None

    @classmethod
    def _check_init_preconditions(cls, enable_udma: bool, qp_count: int, prefetch_overlap: bool) -> bool:
        """Validate the requested transport and report whether SHMEM is already initialized."""
        if cls._poisoned:
            raise RuntimeError("shmem runtime is poisoned by a prior finalize failure; reinitialization is forbidden")
        if prefetch_overlap:
            if not enable_udma:
                raise ValueError("prefetch_overlap requires enable_udma=True")
            cls.validate_udma_prefetch_overlap(qp_count)
        already_initialized = cls._initialized
        if already_initialized and prefetch_overlap:
            cls.require_udma_prefetch_overlap(qp_count)
        return already_initialized

    @classmethod
    def init_with_buffer(
        cls,
        group=None,
        descriptors=None,
        uid_bytes=None,
        tail_bytes: int = 0,
        ip_port: str | None = None,
        enable_udma: bool = False,
        qp_count: int = 0,
        prefetch_overlap: bool = False,
    ) -> None:
        """Collectively initialize SHMEM from registered VMM buffers.

        By default, rank zero broadcasts a binary UID within the EP group.
        Pass ip_port to use a shared config store instead. Construct every
        Buffer before this call so the registry includes all allocations.
        """
        if uid_bytes is not None and ip_port is not None:
            raise ValueError("Specify only one of uid_bytes and ip_port")
        if cls._check_init_preconditions(enable_udma, qp_count, prefetch_overlap):
            return
        if enable_udma and not qp_count:
            qp_count = 2
        if ip_port is not None:
            cls.init_with_ip_port(
                group=group,
                descriptors=descriptors,
                tail_bytes=tail_bytes,
                ip_port=ip_port,
                enable_udma=enable_udma,
                qp_count=qp_count,
                prefetch_overlap=prefetch_overlap,
            )
            return
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        if uid_bytes is None:
            uid = acl_shmem_get_unique_id() if rank == 0 else None
            # ``src`` is always a global rank even when ``group`` is an EP
            # subgroup.  EP rank 0 is not necessarily global rank 0.
            uid_root = 0 if group is None else dist.get_global_rank(group, 0)
            # HCCL process groups do not provide a CPU/object transport.  Send
            # the binary UID as NPU tensors, including its ABI-derived length,
            # so embedded NUL bytes are preserved without pickle or Gloo.
            device = torch.device("npu", torch.npu.current_device())
            uid_length = torch.tensor(
                [len(uid) if uid is not None else 0],
                dtype=torch.int64,
                device=device,
            )
            dist.broadcast(uid_length, src=uid_root, group=group)
            length = int(uid_length.item())
            if length <= 0:
                raise RuntimeError("aclshmem UID broadcast produced an invalid byte length")
            uid_tensor = (
                torch.tensor(list(uid), dtype=torch.uint8, device=device)
                if uid is not None
                else torch.empty(length, dtype=torch.uint8, device=device)
            )
            if int(uid_tensor.numel()) != length:
                raise RuntimeError("aclshmem UID length changed while preparing subgroup broadcast")
            dist.broadcast(uid_tensor, src=uid_root, group=group)
            uid_bytes = bytes(uid_tensor.cpu().tolist())
        if descriptors is None:
            descriptors = symmetric_descriptors()
        shmem_init_with_buffer(
            descriptors,
            int(rank),
            int(world_size),
            uid_bytes=uid_bytes,
            tail_bytes=int(tail_bytes),
            data_op_engine_type=(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_MTE if enable_udma else ACLSHMEM_DATA_OP_MTE),
            device_id=int(torch.npu.current_device()),
            enable_udma=enable_udma,
            qp_count=qp_count,
            prefetch_overlap=prefetch_overlap,
        )
        cls._rank = int(rank)
        cls._world_size = int(world_size)
        cls._initialized = True

    @classmethod
    def init_with_ip_port(
        cls,
        group=None,
        ip_port=None,
        descriptors=None,
        tail_bytes: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        enable_udma: bool = False,
        qp_count: int = 0,
        prefetch_overlap: bool = False,
    ) -> None:
        """Collectively initialize SHMEM through a shared config store.

        Rank zero hosts the store. All ranks must use the same TCP address.
        Multi-node torchrun jobs can infer it from MASTER_ADDR and MASTER_PORT.
        Supply both rank and world_size to initialize without a process group.
        """
        if cls._check_init_preconditions(enable_udma, qp_count, prefetch_overlap):
            return
        if ip_port is None:
            ip_port = _env_shmem_ip_port()
        if ip_port is None:
            raise RuntimeError(
                "ShmemRuntime.init_with_ip_port requires ip_port "
                "('tcp://<rank0_ip>:<port>' or 'tcp6://[ipv6]:<port>'); pass it "
                "explicitly, or set MASTER_ADDR/MASTER_PORT for a multi-node "
                "torchrun launch"
            )
        if rank is None and world_size is None:
            rank = dist.get_rank(group=group)
            world_size = dist.get_world_size(group=group)
        else:
            if rank is None or world_size is None:
                raise ValueError("rank and world_size must be provided together")
            if group is not None:
                raise ValueError("group must be None when rank is provided explicitly")
            if not isinstance(rank, int) or not isinstance(world_size, int):
                raise TypeError("rank and world_size must be integers")
            if world_size <= 0 or rank < 0 or rank >= world_size:
                raise ValueError(f"invalid rank/world_size: rank={rank}, world_size={world_size}")
        assert rank is not None and world_size is not None
        if descriptors is None:
            descriptors = symmetric_descriptors()
        if enable_udma and not qp_count:
            qp_count = 2
        shmem_init_with_buffer(
            descriptors,
            int(rank),
            int(world_size),
            ip_port=ip_port,
            tail_bytes=int(tail_bytes),
            data_op_engine_type=(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_MTE if enable_udma else ACLSHMEM_DATA_OP_MTE),
            device_id=int(torch.npu.current_device()),
            enable_udma=enable_udma,
            qp_count=qp_count,
            prefetch_overlap=prefetch_overlap,
        )
        cls._rank = int(rank)
        cls._world_size = int(world_size)
        cls._initialized = True

    @staticmethod
    def validate_udma_prefetch_overlap(qp_count: int = 0) -> tuple[int, int, int]:
        """Validate compiled capability and plan queues without device work."""
        from . import _C

        return tuple(_C.acl_shmem_plan_udma_qp_layout(True, qp_count, True))

    @classmethod
    def require_udma_prefetch_overlap(
        cls,
        qp_count: int | None = None,
    ) -> tuple[int, int, int]:
        """Verify that side-stream prefetch has its own queue before issuing work."""
        from . import _C

        if not cls._initialized:
            raise RuntimeError("Dedicated UDMA prefetch queues were not initialized")
        layout = tuple(_C.acl_shmem_udma_qp_layout())
        if layout not in ((3, 2, 2), (6, 4, 3)):
            raise RuntimeError(
                f"UDMA prefetch overlap requires dedicated queues; got {layout}. "
                "Restart with prefetch_overlap=True; do not reuse QP0."
            )
        if qp_count is not None:
            expected = cls.validate_udma_prefetch_overlap(qp_count)
            if layout != expected:
                raise RuntimeError(f"UDMA QP layout mismatch: initialized={layout}, requested={expected}")
        return layout

    @classmethod
    def finalize(cls) -> int:
        """Finalize collectively and return the native status code.

        On failure ``_initialized`` deliberately remains true, which prevents
        framework teardown from treating registered caller-owned VMM backing as
        releasable.  The process should be considered poisoned and terminated
        only after diagnostics are captured.
        """
        if cls._initialized:
            rc = int(shmem_finalize())
            if rc != 0:
                cls._poisoned = True
                raise RuntimeError(
                    f"aclshmem_finalize failed with {rc}; runtime state and caller-owned VMM backing remain live"
                )
            cls._initialized = False
            cls._poisoned = False
            cls._rank = None
            cls._world_size = None
            return rc
        return 0

    @classmethod
    def is_initialized(cls) -> bool:
        return cls._initialized

    @staticmethod
    def rank() -> int:
        if not ShmemRuntime._initialized:
            raise RuntimeError("ShmemRuntime is not initialized")
        rank = ShmemRuntime._rank
        if rank is None:
            raise RuntimeError("ShmemRuntime rank is unavailable")
        return rank

    @staticmethod
    def world_size() -> int:
        if not ShmemRuntime._initialized:
            raise RuntimeError("ShmemRuntime is not initialized")
        world_size = ShmemRuntime._world_size
        if world_size is None:
            raise RuntimeError("ShmemRuntime world size is unavailable")
        return world_size

    @staticmethod
    def barrier(group=None) -> None:
        """Wait for all SHMEM ranks, independent of the optional process group."""
        acl_shmem_barrier_all()
