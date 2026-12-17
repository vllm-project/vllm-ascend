# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU-accessible Mooncake shared Source with a separate per-rank NPU alias.

HiSparse performs real CPU copies (including copy-on-write and MLA unpacking),
so the legacy VMM segment's NPU-only view cannot stand in for Host storage.
Use Mooncake's memfd backend and its existing HostRegister mapping instead.
"""

from __future__ import annotations

import ctypes
import mmap

import torch

from vllm_ascend.hisparse.host_pool import MappedHostTensor, _shared_owners


class MooncakeSharedHostRegion:
    """Adapt the SDK's shared segment to Core's existing shared-pool contract."""

    def __init__(self, tensor_sizes: list[int], *, group=None) -> None:
        # Loading the optional SDK must not be required by native/MemFabric users.
        try:
            from mooncake.shared_segment import create_shared_segment, shared_segment_supported
        except ImportError as exc:
            raise RuntimeError("HiSparse Mooncake requires an SDK with mmap/HostRegister shared segments") from exc

        from vllm.v1.hisparse.runtime import check_hisparse_host_memory

        size = sum(tensor_sizes)
        if size <= 0 or any(part <= 0 for part in tensor_sizes):
            raise ValueError("Shared HiSparse Host tensors must be nonempty")
        if not shared_segment_supported(mmap=True, host_register=True):
            raise RuntimeError("Mooncake does not support CPU-accessible mapped shared segments on this runtime")
        pool_size = ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
        rank = group.rank_in_group if group is not None else 0
        error = None
        if rank == 0:
            try:
                check_hisparse_host_memory(pool_size)
            except Exception as exc:
                error = str(exc)
        if group is not None:
            error = group.broadcast_object(error, src=0)
        if error is not None:
            raise RuntimeError(f"Mooncake shared Host allocation failed: {error}")

        segment = create_shared_segment(
            "vllm_hisparse_source",
            blocks={"source": {"count": 1, "shape": (pool_size,), "dtype": torch.int8}},
            world_size=group.world_size if group is not None else 1,
            rank_id=rank,
            owner_rank=0,
            device_id=torch.npu.current_device(),
            comm_group=group,
            mmap=True,
            host_register=True,
        )
        # There is exactly one block at offset zero. base_addr() is the local
        # memfd CPU mapping; tensors() exposes its separately registered NPU VA.
        host_address = int(segment.base_addr())
        device_view = segment.tensors("source")[0]
        if (
            host_address <= 0
            or host_address % mmap.PAGESIZE
            or segment.total_size() < pool_size
            or device_view.device.type != "npu"
            or device_view.nbytes != pool_size
            or not device_view.is_contiguous()
        ):
            raise RuntimeError("Mooncake returned an invalid CPU/NPU shared Host mapping")
        buffer = (ctypes.c_ubyte * pool_size).from_address(host_address)
        owner = torch.frombuffer(buffer, dtype=torch.int8)
        # ctypes/frombuffer alone does not retain the SDK allocation. Keep the
        # segment on the CPU owner and retain it until process exit, as with the
        # existing shared Host arena. HiSparse reuses this ACL mapping; the PD
        # connector separately registers its device alias with TE (remotely
        # writable for Push, local for Pull).
        owner._mooncake_segment = segment
        owner._hisparse_registration = MappedHostTensor(owner, device_ptr=device_view.data_ptr())
        self.base_tensor = owner
        self.segment = segment
        _shared_owners.append(owner)

    def cleanup(self) -> None:
        # Do not unmap behind streams, graphs, or outstanding PD transfers.
        pass
