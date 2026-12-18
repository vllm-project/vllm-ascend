# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host storage and device release for worker-restart sleep on Ascend."""

import ctypes
import hashlib
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
from vllm import envs
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_ascend.model_loader.weight_state import collect_transferable_tensors


class _HBMInfo(ctypes.Structure):
    # dcmi_interface_api.h: struct dcmi_hbm_info. Both counters are in MiB.
    _fields_ = [
        ("memory_size", ctypes.c_uint64),
        ("freq", ctypes.c_uint),
        ("memory_usage", ctypes.c_uint64),
        ("temp", ctypes.c_int),
        ("bandwidth", ctypes.c_uint),
    ]


def _local_device_ids(parallel_config) -> list[int]:
    # Match NPUWorker._init_device before the worker remaps visibility.
    size = parallel_config.world_size
    if parallel_config.assigned_physical_gpu_ids is not None:
        return parallel_config.assigned_physical_gpu_ids[:size]
    local_rank = parallel_config.data_parallel_rank_local
    if local_rank is None:
        local_rank = parallel_config.data_parallel_index
    return [current_platform.device_id_to_physical_device_id(local_rank * size + i) for i in range(size)]


class _HBMMonitor:
    """Read DCMI from the engine without opening an NPU runtime context."""

    def __init__(self, device_ids: list[int]):
        self.lib = ctypes.CDLL("libdcmi.so")
        if self.lib.dcmi_init():
            raise RuntimeError("Cannot initialize DCMI for NPU checkpoint")
        self.devices = []
        for logical in device_ids:
            card, chip = ctypes.c_int(), ctypes.c_int()
            if self.lib.dcmi_get_card_id_device_id_from_logicid(ctypes.byref(card), ctypes.byref(chip), logical):
                raise RuntimeError(f"Cannot resolve DCMI device {logical}")
            self.devices.append((card.value, chip.value))
        self.idle = self.read()
        logger.info("Pre-worker HBM usage (MiB) for devices %s: %s", device_ids, self.idle)

    def read(self):
        result = []
        for card, chip in self.devices:
            info = _HBMInfo()
            if self.lib.dcmi_get_device_hbm_info(card, chip, ctypes.byref(info)):
                raise RuntimeError(f"Cannot read HBM usage on card {card}, chip {chip}")
            result.append(info.memory_usage)
        return result

    def wait_for_release(self):
        # Budget 5 MiB per chip on dual-chip A3 cards. Require consecutive low readings:
        # the driver may briefly allocate several GiB during asynchronous teardown.
        deadline = time.monotonic() + 30
        limits = {card: 5 * count for card, count in Counter(card for card, _ in self.devices).items()}
        stable = 0
        while True:
            delta = [used - idle for used, idle in zip(self.read(), self.idle)]
            cards: Counter[int] = Counter()
            for (card, _), change in zip(self.devices, delta):
                cards[card] += max(change, 0)
            stable = stable + 1 if all(cards[card] <= limit for card, limit in limits.items()) else 0
            if stable >= 2:
                logger.info("HBM change after worker exit (MiB): %s", delta)
                return
            if time.monotonic() >= deadline:
                # Another process (e.g. the trainer) can already own this memory.
                logger.warning("Workers exited but HBM remains above baseline (MiB): %s", delta)
                return
            time.sleep(0.5)


def _index_weights(worker):
    # Hold live references for in-place updates. Walking the model again after
    # profiling would include KV views with gaps and graph workspaces.
    tensors = collect_transferable_tensors(worker.get_model(), processed_layout=True)
    worker._sleep_weights = sorted(tensors, key=lambda item: item[0])
    if not worker._sleep_weights:
        raise RuntimeError("No NPU weights found for process sleep")
    # Count each physical storage once, including padding for packed formats.
    storages = (t.untyped_storage() for _, t in worker._sleep_weights)
    return sum({s.data_ptr(): s.nbytes() for s in storages}.values())


def _storage_plan(tensors):
    """Deduplicate tied storage and check the physical layout across workers."""
    import torch_npu

    layout = []
    storage_ids = {}
    regions: list[tuple[int, int]] = []
    for name, tensor in tensors:
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in storage_ids:
            storage_ids[ptr] = len(regions)
            regions.append((ptr, storage.nbytes()))
        layout.append(
            (
                name,
                storage_ids[ptr],
                storage.nbytes(),
                tensor.storage_offset(),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                str(tensor.dtype),
                int(torch_npu.get_npu_format(tensor)),
            )
        )
    return regions, hashlib.sha256(repr(layout).encode()).hexdigest()


def _transfer(path: Path, tensors, restore: bool):
    """Copy physical storage, including packed NZ weights, without TransData."""
    from acl.rt import memcpy

    regions, digest = _storage_plan(tensors)
    manifest = path.with_suffix(".sha256")
    size = sum(length for _, length in regions)
    if restore:
        if manifest.read_text() != digest or path.stat().st_size != size:
            raise RuntimeError("Sleep checkpoint tensor layout mismatch")
    elif path.stat().st_size != size:
        raise RuntimeError("Weight storage changed since model loading")

    buf = torch.from_file(str(path), shared=not restore, size=size, dtype=torch.uint8, device="cpu")
    host = buf.data_ptr()
    for device, length in regions:
        if not length:
            continue
        # aclrtMemcpyKind: host to device = 1, device to host = 2.
        rc = memcpy(device, length, host, length, 1) if restore else memcpy(host, length, device, length, 2)
        if rc != 0:
            raise RuntimeError(f"Sleep checkpoint copy failed with ACL error {rc}")
        host += length
    if not restore:
        manifest.write_text(digest)
    return size


@torch.inference_mode()
def _checkpoint_weights(worker, directory: str, restore: bool):
    worker.synchronize_device()
    size = _transfer(Path(directory) / str(worker.rank), worker._sleep_weights, restore)
    worker.synchronize_device()
    logger.info("Rank %d %s %d bytes of model state", worker.rank, "restored" if restore else "saved", size)


def _release_resources(worker):
    from vllm_ascend.device_allocator.camem import CaMemAllocator

    # Unmap before exit. Otherwise the driver reclaims tens of GiB
    # asynchronously after the last worker has already disappeared.
    worker.synchronize_device()
    worker.sleep_wakeup_manager.sleep()
    worker.synchronize_device()
    CaMemAllocator.get_instance().sleep(offload_tags=())


class NPUProcessCheckpoint:
    """Keep live weight shards on the host while the local workers are gone.

    The executor owns process lifetime and DP rendezvous. This helper owns
    only the rank files and the worker-side checkpoint operations.
    """

    def __init__(self, parallel_config):
        self._monitor: _HBMMonitor | None
        self._snapshot: tempfile.TemporaryDirectory | None = None
        try:
            self._monitor = _HBMMonitor(_local_device_ids(parallel_config))
        except (OSError, AttributeError, RuntimeError) as exc:
            self._monitor = None
            logger.warning("Cannot monitor NPU memory release: %s", exc)

    @property
    def has_weights(self) -> bool:
        return self._snapshot is not None

    def on_workers_ready(self, pool: MultiprocExecutor) -> None:
        """Index the fresh model before KV allocation, restoring Level 1 if needed."""
        self._sizes = pool.collective_rpc(_index_weights, timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)
        if self._snapshot is not None:
            self._copy(pool, restore=True)
            self.close()

    def reserve(self) -> None:
        # Reserve all rank files before issuing any RPC. A sparse mmap on
        # a full tmpfs would otherwise SIGBUS in the middle of a copy.
        self._snapshot = tempfile.TemporaryDirectory(prefix="vllm-sleep-", dir="/dev/shm")
        try:
            for rank, size in enumerate(self._sizes):
                with (Path(self._snapshot.name) / str(rank)).open("xb") as f:
                    os.posix_fallocate(f.fileno(), 0, size)
        except Exception:
            self.close()
            raise

    def _copy(self, pool: MultiprocExecutor, restore: bool) -> None:
        assert self._snapshot is not None
        pool.collective_rpc(
            _checkpoint_weights, args=(self._snapshot.name, restore), timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        )

    def suspend(self, pool: MultiprocExecutor) -> None:
        if self.has_weights:
            self._copy(pool, restore=False)
        pool.collective_rpc(_release_resources, timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)

    def wait_for_release(self) -> None:
        if self._monitor is not None:
            try:
                self._monitor.wait_for_release()
            except (OSError, RuntimeError) as exc:
                logger.warning("Workers exited but NPU memory release could not be verified: %s", exc)

    def close(self) -> None:
        if self._snapshot is not None:
            self._snapshot.cleanup()
            self._snapshot = None
