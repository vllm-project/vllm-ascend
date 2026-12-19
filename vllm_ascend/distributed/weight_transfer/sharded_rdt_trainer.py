# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend transport for vLLM's sharded RDT producer and trainer."""

import inspect
import os
import uuid
from functools import lru_cache
from typing import Any

import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.distributed.weight_transfer.packed_tensor import dtype_name
from vllm.distributed.weight_transfer.sharded_rdt_common import PIECE_ALIGNMENT, check_ray_rdt_version
from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
    _EXPORT_RING_MAX_BYTES,
    ShardedRDTTrainerWeightTransferEngine,
    _RDTProducerServer,
)
from vllm.utils.math_utils import round_up

from vllm_ascend.distributed.weight_transfer.hixl_session import HixlSession


@lru_cache(maxsize=1)
def _ipc_device_index(rebuild: Any) -> int:
    # The upstream publisher uses args[7:10] as its storage identity.
    fields = tuple(inspect.signature(rebuild).parameters)
    if fields[6:10] != ("storage_device", "storage_handle", "storage_size_bytes", "storage_offset_bytes"):
        raise RuntimeError("Incompatible torch_npu IPC storage layout")
    return fields.index("storage_device")


def _reduce_npu_storage(tensor: torch.Tensor) -> tuple:
    from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

    storage = tensor.untyped_storage()
    base = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    base.set_(storage, 0, (storage.nbytes(),))
    # torch_npu installs its reducer at runtime.
    rebuild, args = torch.multiprocessing.reductions.reduce_tensor(base)
    if rebuild is not rebuild_npu_tensor:
        raise RuntimeError("torch_npu NPU IPC reduction is not active")
    _ipc_device_index(rebuild)
    return args


class _HixlProducerServer(_RDTProducerServer):
    """Ray carries descriptors. Keep the upstream arena block until READ completes."""

    def __init__(self, *, device_index: int, **kwargs: Any) -> None:
        torch.npu.set_device(device_index)
        super().__init__(**kwargs)
        self._device_index = device_index
        self._hixl = HixlSession(torch.device("npu", device_index))
        self._consumers: dict[int, str] = {}
        self._reads: dict[tuple[int, int, int], torch.Tensor] = {}
        self._closing = False

    def warmup_hixl(self) -> None:
        torch.npu.set_device(self._device_index)
        self._arena = self._hixl.allocate(self._arena_bytes)

    def publish_unit(self, unit: int, entries: tuple) -> None:
        from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

        torch.npu.set_device(self._device_index)
        # Seed the IPC cache. The upstream path rebuilds views, validates the
        # metadata and drops temporary imports as soon as packing finishes.
        for args in entries[0].values():
            if args not in self._base_cache:
                local = list(args)
                local[_ipc_device_index(rebuild_npu_tensor)] = self._device_index
                self._base_cache[args] = rebuild_npu_tensor(*local)
        super().publish_unit(unit, entries)

    def _pack_bucket(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        flat = super()._pack_bucket(*args, **kwargs)
        # Finish before the parent exposes the shared block to other readers.
        torch.npu.current_stream(self._device_index).synchronize()
        return flat

    def attach(self, consumer_id: int, endpoint: str) -> None:
        with self._lock:
            if self._closing or self._consumers.setdefault(consumer_id, endpoint) != endpoint:
                raise RuntimeError("HIXL producer closing or consumer already attached")

    def bucket(self, consumer_id: int, seq: int, sync_idx: int) -> Any:
        torch.npu.set_device(self._device_index)
        with self._lock:
            endpoint = self._consumers[consumer_id]
        [flat] = super().bucket(consumer_id, seq, sync_idx)
        with self._lock:
            if self._consumers.get(consumer_id) != endpoint:
                raise RuntimeError("HIXL consumer disconnected while packing")
            self._reads[sync_idx, consumer_id, seq] = flat
        return self._hixl.endpoint, flat.data_ptr(), flat.numel()

    def release_bucket(self, sync_idx: int, consumer_id: int, seq: int) -> None:
        with self._lock:
            flat = self._reads.pop((sync_idx, consumer_id, seq), None)
        # The parent's finalizer re-acquires _lock and updates shared-block counts.
        del flat

    def detach(self, consumer_id: int, endpoint: str) -> None:
        # Only after disconnect. A failed sync may still have unclaimed descriptors.
        with self._lock:
            if self._consumers.get(consumer_id) != endpoint:
                return
            del self._consumers[consumer_id]
            abandoned = [self._reads.pop(k) for k in list(self._reads) if k[1] == consumer_id]
        del abandoned

    def shutdown(self) -> None:
        with self._lock:
            if self._consumers or self._reads:
                raise RuntimeError("Close inference HIXL sessions before the producer")
            self._closing = True
        self._hixl.close()
        # Drop IPC views before the actor exits. Ray termination skips destructors.
        self._sources.clear()
        self._published.clear()
        self._base_cache.clear()
        self._arena = None


class ShardedRDTHixlTrainerWeightTransferEngine(ShardedRDTTrainerWeightTransferEngine):
    """Keep the upstream routing, gather loop, backpressure and sync protocol."""

    def _spawn_server(self) -> None:
        check_ray_rdt_version()
        ii = self._init_info
        self._server_name = f"ascend_rdt_producer_{uuid.uuid4().hex[:12]}_rk{ii.rank}"
        keys = (
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "PATH",
            "PYTHONPATH",
            "ASCEND_HOME_PATH",
            "ASCEND_OPP_PATH",
            "ASCEND_RT_VISIBLE_DEVICES",
            "HCCL_IF_IP",
        )
        env = {key: os.environ[key] for key in keys if key in os.environ}
        env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
        actor = ray.remote(_HixlProducerServer).options(
            name=self._server_name,
            namespace=ii.trainer_actor_namespace,
            num_cpus=0,
            max_concurrency=len(self._pullers()) * ii.num_buffers + 8,
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            ),
            runtime_env={"env_vars": env},
        )
        owned = [(m, u) for m, u in zip(self._meta, self._units) if m.name in self._owned_names]
        self._server = actor.remote(
            device_index=torch.npu.current_device(),
            served={m.name: (dtype_name(m.dtype), tuple(m.shape)) for m, _ in owned},
            units={m.name: u for m, u in owned},
            arena_bytes=self._arena_bytes(),
            bucket_bytes=ii.buffer_bytes,
            stall_timeout_s=ii.stall_timeout_s,
            workers_per_replica=ii.workers_per_replica,
        )
        self._rpc("warmup_hixl")

    def _pack_for_export(self, held: list, slot_idx: int) -> tuple:
        # Preseed the slot's IPC handle so the upstream packer never opens CUDA IPC.
        size = max(PIECE_ALIGNMENT, sum(round_up(t.nbytes, PIECE_ALIGNMENT) for _, t in held))
        slot = self._export_ring[slot_idx]
        device = held[0][1].device
        if slot is None or slot.numel() < size or slot.device != device:
            slot = torch.empty(size, dtype=torch.uint8, device=device)
            self._export_ring[slot_idx] = slot
            self._export_ring_args[slot_idx] = None
        if self._export_ring_args[slot_idx] is None:
            self._export_ring_args[slot_idx] = _reduce_npu_storage(slot)
        return super()._pack_for_export(held, slot_idx)

    def _export(
        self, unit: int, names: list[str], tensors: list[torch.Tensor], handle_cache: dict[int, tuple]
    ) -> tuple[tuple, dict[str, torch.Tensor], Any]:
        storages: dict[int, tuple] = {}
        views: dict[str, tuple] = {}
        refs: dict[str, torch.Tensor] = {}
        small = []
        keep: list[int] = []
        for name, tensor in zip(names, tensors, strict=True):
            tensor = tensor.detach().to("npu")
            if tensor.untyped_storage().nbytes() <= _EXPORT_RING_MAX_BYTES:
                small.append((name, tensor))
                continue
            tensor = refs[name] = tensor.contiguous()
            storage = tensor.untyped_storage()
            sid = storage.data_ptr()
            cached = handle_cache.get(sid)
            if cached is None or cached[0].expired():
                cached = handle_cache[sid] = (StorageWeakRef(storage), _reduce_npu_storage(tensor))
            storages[sid] = cached[1]
            views[name] = (
                sid,
                dtype_name(tensor.dtype),
                list(tensor.shape),
                list(tensor.stride()),
                tensor.storage_offset(),
            )
        if small:
            size = len(self._export_ring)
            slot = self._unit_ordinal[unit] % size
            taken = self._slot_of_unit.values()
            if slot in taken:
                slot = next(i for i in range(size) if i not in taken)
            self._slot_of_unit[unit] = slot
            st, vw, rf = self._pack_for_export(small, slot)
            storages.update(st)
            views.update(vw)
            refs.update(rf)
            keep.extend(st)
        # Publish only completed writes. Temporary training allocations must
        # not be held by the sidecar across gathers.
        torch.npu.current_stream().synchronize()
        return (storages, views, None, tuple(keep)), refs, None

    def shutdown(self) -> None:
        if self._server is not None:
            # Preserve the actor and mappings if a consumer has not disconnected.
            self._rpc("shutdown")
            ray.kill(self._server)
            self._server = None
            self._inflight.clear()
            self._export_ring.clear()
            torch.npu.ipc_collect()
