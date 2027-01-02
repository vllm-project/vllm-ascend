# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend transport for vLLM's sharded RDT producer and trainer."""

import contextlib
import inspect
import os
import threading
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar

import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.distributed.weight_transfer.packed_tensor import dtype_name
from vllm.utils.math_utils import round_up

from vllm_ascend.distributed.weight_transfer.hixl_session import HixlSession
from vllm_ascend.distributed.weight_transfer.sharded_rdt_compat import SPLIT

if TYPE_CHECKING or SPLIT:
    # HIXL uses ordinary Ray RPCs. Do not import the NIXL-decorated actor
    # (or its Ray >= 2.56 tensor transport) on the descriptor-only path.
    from vllm.distributed.weight_transfer.base import TrainerInitInfo
    from vllm.distributed.weight_transfer.sharded_common import PIECE_ALIGNMENT
    from vllm.distributed.weight_transfer.sharded_rdt_engine import ShardedRDTWeightTransferInitInfo
    from vllm.distributed.weight_transfer.sharded_trainer import (
        _EXPORT_RING_MAX_BYTES,
        ShardedTrainerInitInfo,
    )
    from vllm.distributed.weight_transfer.sharded_trainer import (
        ShardedTrainerWeightTransferEngine as _Trainer,
    )
    from vllm.distributed.weight_transfer.sharded_trainer import (
        _TrainerServer as _Server,
    )

    @dataclass
    class ShardedRDTTrainerInitInfo(ShardedTrainerInitInfo, TrainerInitInfo):
        backend: ClassVar[str] = "sharded_rdt_hixl"
        trainer_actor_namespace: str | None = None
else:
    from vllm.distributed.weight_transfer.sharded_rdt_common import PIECE_ALIGNMENT, check_ray_rdt_version
    from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
        _EXPORT_RING_MAX_BYTES,
    )
    from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
        ShardedRDTTrainerInitInfo as ShardedRDTTrainerInitInfo,
    )
    from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
        ShardedRDTTrainerWeightTransferEngine as _Trainer,
    )
    from vllm.distributed.weight_transfer.sharded_rdt_trainer import (
        _RDTProducerServer as _Server,
    )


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


class _HixlProducerServer(_Server):
    """Ray carries descriptors. Keep the upstream arena block until READ completes."""

    backend_label = "Sharded RDT"
    backend_tag = "rdt"

    def __init__(self, *, device_index: int, **kwargs: Any) -> None:
        torch.npu.set_device(device_index)
        super().__init__(**kwargs)
        self._device_index = device_index
        self._hixl = HixlSession(torch.device("npu", device_index))
        self._consumers: dict[int, str] = {}
        self._reads: dict[tuple[int, int, int], torch.Tensor] = {}
        self._closing = False
        self._transition = threading.Lock()
        self._packing: set[tuple[int, int, int]] = set()

    def begin_sync(self, live_consumer_ids: list[int], sync_idx: int) -> None:
        # Upstream may recycle old blocks at begin_sync. An unacknowledged
        # one-sided READ must keep its source even across a failed sync.
        with self._transition:
            with self._lock:
                # A pull for the opening sync may already be waiting for
                # begin_sync: vLLM submits the worker RPC before its gather.
                if self._closing or self._reads or any(k[0] != sync_idx for k in self._packing):
                    raise RuntimeError("Outstanding HIXL reads; drain or recover consumers first")
            super().begin_sync(live_consumer_ids, sync_idx)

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

    def attach(self, consumer_id: int, generation: str) -> None:
        with self._lock:
            if self._closing or self._consumers.setdefault(consumer_id, generation) != generation:
                raise RuntimeError("HIXL producer closing or consumer already attached")

    def bucket(self, consumer_id: int, seq: int, sync_idx: int, generation: str) -> Any:
        torch.npu.set_device(self._device_index)
        key = sync_idx, consumer_id, seq
        with self._transition, self._lock:
            if self._consumers.get(consumer_id) != generation:
                raise RuntimeError("Stale HIXL consumer generation")
            if key in self._packing or key in self._reads:
                raise RuntimeError("Duplicate HIXL bucket")
            self._packing.add(key)
        try:
            [flat] = super().bucket(consumer_id, seq, sync_idx)
            with self._lock:
                self._reads[key] = flat
            return self._hixl.endpoint, flat.data_ptr(), flat.numel()
        finally:
            with self._lock:
                self._packing.remove(key)

    def _release_read(self, flat: torch.Tensor, sync_idx: int) -> None:
        if SPLIT:
            # The HIXL arena may be an aligned slice of a larger allocation.
            self.release(flat.storage_offset() - self._arena.storage_offset(), sync_idx)
        # Legacy vLLM finalizes flat on the last reference outside _lock.

    def release_bucket(self, sync_idx: int, consumer_id: int, seq: int, generation: str) -> None:
        with self._lock:
            if self._consumers.get(consumer_id) != generation:
                return
            flat = self._reads.pop((sync_idx, consumer_id, seq), None)
        if flat is not None:
            self._release_read(flat, sync_idx)

    def detach(self, consumer_id: int, generation: str) -> None:
        # Called only after disconnect or externally confirmed quiescence.
        with self._transition:
            with self._lock:
                if self._consumers.get(consumer_id) != generation:
                    return
                if any(k[1] == consumer_id for k in self._packing):
                    raise RuntimeError("HIXL producer still packing; retry after the failed sync drains")
                del self._consumers[consumer_id]
                abandoned = [(k[0], self._reads.pop(k)) for k in list(self._reads) if k[1] == consumer_id]
            for sync_idx, flat in abandoned:
                self._release_read(flat, sync_idx)

    def consumer_generation(self, consumer_id: int) -> str | None:
        with self._lock:
            return self._consumers.get(consumer_id)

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


class ShardedRDTHixlTrainerWeightTransferEngine(_Trainer):
    """Keep the upstream routing, gather loop, backpressure and sync protocol."""

    if SPLIT:
        init_info_cls = ShardedRDTTrainerInitInfo
        backend_label = "Sharded RDT"
        backend_tag = "rdt"
        worker_init_info_cls = ShardedRDTWeightTransferInitInfo

        def _remote(self, method: str, *args: Any) -> Any:
            return getattr(self._server, method).remote(*args)

        def _wait(self, handle: Any) -> Any:
            return ray.get(handle)

        def _reach(self) -> dict:
            return dict(
                trainer_actor_names=self._server_names, trainer_actor_namespace=self._init_info.trainer_actor_namespace
            )

        def _fail_producers(self, message: str) -> None:
            for name in self._server_names or []:
                with contextlib.suppress(ray.exceptions.RayError, ValueError):
                    actor = ray.get_actor(name, namespace=self._init_info.trainer_actor_namespace)
                    actor.set_gather_error.remote(message, self._sync_idx)

    def consumer_generation(self, consumer_id: int) -> str | None:
        """Snapshot this rank's lease BEFORE fencing a dead consumer."""
        return self._rpc("consumer_generation", consumer_id)

    def recover_consumer(self, consumer_id: int, generation: str, *, quiesced: bool) -> None:
        """Coordinator only. Pause updates, confirm process exit AND transport
        quiescence externally, then call on every rank with the saved lease.
        Re-init the replacement and reload all ranks before resuming generation.
        """
        if quiesced is not True or not generation:
            raise RuntimeError("Confirm worker exit and HIXL quiescence before recovery")
        self._rpc("detach", consumer_id, generation)

    def _spawn_server(self) -> None:
        if not TYPE_CHECKING and not SPLIT:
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
        if SPLIT:
            settings = self._server_settings()
        else:
            owned = [(m, u) for m, u in zip(self._meta, self._units) if m.name in self._owned_names]
            settings = dict(
                served={m.name: (dtype_name(m.dtype), tuple(m.shape)) for m, _ in owned},
                units={m.name: u for m, u in owned},
                arena_bytes=self._arena_bytes(),
                bucket_bytes=ii.buffer_bytes,
                stall_timeout_s=ii.stall_timeout_s,
                workers_per_replica=ii.workers_per_replica,
            )
        self._server = actor.remote(device_index=torch.npu.current_device(), **settings)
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
        self, unit: int, names: list[str], tensors: list[torch.Tensor], handle_cache: dict[int, tuple] | None = None
    ) -> tuple[tuple, dict[str, torch.Tensor], Any]:
        if handle_cache is None:
            handle_cache = {}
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
