# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint a local NPU worker group by retiring and recreating its processes."""

import ctypes
import hashlib
import os
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from datetime import timedelta
from pathlib import Path

import torch
from vllm import envs
from vllm.distributed.utils import create_tcp_store, get_cached_tcp_store_client
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_ascend.device import get_current_hardware_profile
from vllm_ascend.device_allocator.checkpoint_preload import PreloadedPool
from vllm_ascend.model_loader.weight_state import collect_transferable_tensors

_DCMI_ERR_CODE_NOT_SUPPORT = -8255
_RECLAIM_BYTES = 512 * 1024**2
_RECLAIM_MIN_FREE_BYTES = 1024**3


class _HBMInfo(ctypes.Structure):
    # dcmi_interface_api.h: struct dcmi_hbm_info. Both counters are in MiB.
    _fields_ = [
        ("memory_size", ctypes.c_uint64),
        ("freq", ctypes.c_uint),
        ("memory_usage", ctypes.c_uint64),
        ("temp", ctypes.c_int),
        ("bandwidth", ctypes.c_uint),
    ]


class _ProcessInfo(ctypes.Structure):
    # dcmi_interface_api.h: struct dcmi_proc_mem_info
    _fields_ = [("proc_id", ctypes.c_int), ("proc_mem_usage", ctypes.c_ulong)]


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
        lib = ctypes.CDLL("libdcmi.so")
        # Drivers may export both ABIs. Ascend 950 rejects dcmi_init even
        # when the symbol exists, while A3 needs the v1 card/chip mapping.
        init = getattr(lib, "dcmi_init", None)
        rc = init() if init is not None else _DCMI_ERR_CODE_NOT_SUPPORT
        # Store the address arguments for both queries. The first argument
        # also identifies the card whose HBM budget the reading counts toward.
        self.devices: list[tuple[int, int] | tuple[int]] = []
        self._limits: Counter[int] = Counter()
        use_v2 = rc == _DCMI_ERR_CODE_NOT_SUPPORT
        if use_v2:
            rc = lib.dcmiv2_init()
            if rc:
                raise RuntimeError(f"Cannot initialize DCMI v2 for NPU checkpoint (rc={rc})")
            self._get_hbm = lib.dcmiv2_get_device_hbm_info
            self._get_processes = getattr(lib, "dcmiv2_get_device_proc_mem_info", None)
            # Each A5 logical device has its own 10 MiB budget.
            for logical in device_ids:
                self.devices.append((logical,))
                self._limits[logical] = 10
        else:
            if rc:
                raise RuntimeError(f"Cannot initialize DCMI for NPU checkpoint (rc={rc})")
            self._get_hbm = lib.dcmi_get_device_hbm_info
            self._get_processes = getattr(lib, "dcmi_get_device_resource_info", None)
            for logical in device_ids:
                card, chip = ctypes.c_int(), ctypes.c_int()
                if lib.dcmi_get_card_id_device_id_from_logicid(ctypes.byref(card), ctypes.byref(chip), logical):
                    raise RuntimeError(f"Cannot resolve DCMI device {logical}")
                self.devices.append((card.value, chip.value))
                self._limits[card.value] += 5  # Per participating chip on dual-chip A3 cards.
        self.idle = self.read()
        logger.info(
            "Pre-worker HBM usage (MiB) for devices %s: %s (DCMI v%d)", device_ids, self.idle, 2 if use_v2 else 1
        )

    def read(self) -> list[int]:
        result = []
        for device in self.devices:
            info = _HBMInfo()
            rc = self._get_hbm(*device, ctypes.byref(info))
            if rc:
                raise RuntimeError(f"Cannot read HBM usage on DCMI device {device} (rc={rc})")
            result.append(info.memory_usage)
        return result

    def _devices_empty(self) -> bool:
        # Both APIs write up to MAX_PROC_NUM_IN_DEVICE entries. proc_num
        # is an output parameter, not the buffer length.
        if self._get_processes is None:
            return False
        processes = (_ProcessInfo * 64)()
        for device in self.devices:
            count = ctypes.c_int(-1)
            if self._get_processes(*device, processes, ctypes.byref(count)) or count.value != 0:
                return False
        return True

    def wait_for_release(self):
        # Require consecutive low readings: the driver may briefly allocate
        # several GiB during asynchronous teardown.
        deadline = time.monotonic() + 30
        stable = 0
        # Keep the strict target separate from the fallback for a small,
        # stationary device-wide offset after the last process has gone.
        recent: deque[list[int]] = deque(maxlen=5)
        while True:
            delta = [used - idle for used, idle in zip(self.read(), self.idle)]
            cards: Counter[int] = Counter()
            for device, change in zip(self.devices, delta):
                cards[device[0]] += max(change, 0)
            stable = stable + 1 if all(cards[card] <= limit for card, limit in self._limits.items()) else 0
            if stable >= 2:
                logger.info("HBM change after worker exit (MiB): %s", delta)
                return
            # PID disappearance alone is too early: asynchronous teardown
            # can still temporarily consume GiBs. Require two seconds near
            # idle on every chip and an empty DCMI process table. Never
            # change the baseline or report this path as meeting the target.
            if all(abs(change) <= 16 for change in delta):
                recent.append(delta)
            else:
                recent.clear()
            if (
                len(recent) == recent.maxlen
                and all(max(values) - min(values) <= 2 for values in zip(*recent))
                and self._devices_empty()
            ):
                logger.warning("No NPU processes, but HBM stabilized above target (MiB): %s", delta)
                return
            if time.monotonic() >= deadline:
                # Another process (e.g. the trainer) can already own this memory.
                logger.warning("Workers exited but HBM remains above baseline (MiB): %s", delta)
                return
            time.sleep(0.5)


class _CheckpointTrace(set[Path]):
    """Keep the generated filenames used for the first backend cache key."""

    generated: tuple[Path, ...] | None = None

    def clear(self) -> None:
        # vLLM consumes traced_files when it chooses the cache directory.
        # AOT reload reconstructs real modules but drops exec/frozen names.
        if self.generated is None:
            self.generated = tuple(path for path in self if str(path).startswith("<"))
        super().clear()


def _index_weights(worker, generated_paths=None):
    compilation = worker.vllm_config.compilation_config
    if envs.VLLM_USE_AOT_COMPILE and isinstance(getattr(compilation, "traced_files", None), set):
        compilation.traced_files = _CheckpointTrace(compilation.traced_files)
        # Use the previous rank's generated filenames for both levels.
        # vLLM validates real sources and computes the cache key as usual.
        if generated_paths:
            compilation.traced_files.update(generated_paths[worker.rank])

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

    # On A5, H2D copies from a private mapping are much slower. Each rank
    # owns its file and only reads the snapshot during synchronous restore.
    shared = not restore or get_current_hardware_profile().prefers_shared_checkpoint_restore
    buf = torch.from_file(str(path), shared=shared, size=size, dtype=torch.uint8, device="cpu")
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


def _generated_paths(worker) -> tuple[Path, ...]:
    trace = getattr(worker.vllm_config.compilation_config, "traced_files", None)
    return (trace.generated or ()) if isinstance(trace, _CheckpointTrace) else ()


def _trim_normal_pages() -> None:
    # A3 can retain several MiB per chip after worker exit, even when
    # all model mappings are gone. A short-lived normal-page allocation
    # triggers reclamation that a huge-page allocation does not. This is
    # best effort: the worker must still exit if memory is unavailable.
    if not get_current_hardware_profile().requires_checkpoint_page_reclaim:
        return

    from acl import rt

    try:
        free, _, rc = rt.get_mem_info(5)  # ACL_HBM_MEM_NORMAL
        if rc or free < _RECLAIM_BYTES + _RECLAIM_MIN_FREE_BYTES:
            logger.warning("Skipping checkpoint page reclaim (free bytes: %s, ACL status: %d)", free, rc)
            return
        ptr, rc = rt.malloc(_RECLAIM_BYTES, 2)  # ACL_MEM_MALLOC_NORMAL_ONLY
        if rc:
            logger.warning("Skipping checkpoint page reclaim after ACL allocation error %d", rc)
            return
        rc = rt.free(ptr)
        if rc:
            logger.warning("ACL free failed during checkpoint page reclaim: %d", rc)
    except (RuntimeError, MemoryError) as exc:
        logger.warning("Cannot reclaim checkpoint pages before worker exit: %s", exc)


def _release_resources(worker):
    from vllm_ascend.device_allocator.camem import CaMemAllocator

    # Unmap before exit. Otherwise the driver reclaims tens of GiB
    # asynchronously after the last worker has already disappeared.
    worker.synchronize_device()
    worker.sleep_wakeup_manager.sleep()
    worker.synchronize_device()
    CaMemAllocator.get_instance().sleep(offload_tags=())
    _trim_normal_pages()
    return _generated_paths(worker)


class CheckpointRejected(OSError):
    """Preflight failed before any worker state changed. The pool is usable."""


class NPUProcessCheckpoint:
    """Own the worker world across suspend, staged resume and close.

    EngineCore publishes the layout and per-rank KV configs once. Only the
    worker-restart implementation needs to replay them on a new generation.
    The caller serializes transitions and closes the whole group on failure.
    """

    def __init__(self, vllm_config):
        self._config = vllm_config
        self._snapshot: tempfile.TemporaryDirectory | None = None
        self._generated_paths: list[tuple[Path, ...]] = []
        self._preloaded: PreloadedPool | None = None
        self._pool: MultiprocExecutor | None = None
        self._monitor: _HBMMonitor | None
        self._closed = False
        self._failure_callback = None
        self._pending_kv = False
        self._layout: tuple[str, int] | None = None
        self._kv_configs = None
        try:
            self._monitor = _HBMMonitor(_local_device_ids(vllm_config.parallel_config))
        except (OSError, AttributeError, RuntimeError) as exc:
            self._monitor = None
            logger.warning("Cannot monitor NPU memory release: %s", exc)

        pc = self._config.parallel_config
        self._dp_store = None
        self._worker_store = None
        self._generation = 0
        if pc.data_parallel_size > 1 and pc._coord_store_port:
            # The launcher's coordination store only lives through startup.
            # Use it once to bootstrap an engine-owned store across DP ranks.
            host = pc.data_parallel_master_ip
            timeout = timedelta(seconds=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)
            startup = get_cached_tcp_store_client(host, pc._coord_store_port)
            if pc.data_parallel_rank == 0:
                self._dp_store = create_tcp_store(host, 0, is_master=True, wait_for_workers=False, timeout=timeout)
                startup.set("ascend_sleep_port", str(self._dp_store.port).encode())
            else:
                port = int(startup.get("ascend_sleep_port"))
                self._dp_store = create_tcp_store(host, port, is_master=False, wait_for_workers=False, timeout=timeout)

        self._start_pool()

    @property
    def pool(self) -> MultiprocExecutor:
        if self._pool is None:
            raise RuntimeError("Wake NPU workers before issuing RPCs")
        return self._pool

    def register_failure_callback(self, callback):
        self._failure_callback = callback
        self.pool.register_failure_callback(callback)

    @property
    def initialized(self) -> bool:
        return self._layout is not None and self._kv_configs is not None

    def set_kv_cache_layout(self, layout_name, cp_kv_cache_interleave_size):
        self.pool.set_kv_cache_layout(layout_name, cp_kv_cache_interleave_size)
        self._layout = (layout_name, cp_kv_cache_interleave_size)

    def initialize_from_config(self, kv_cache_configs):
        self.pool.initialize_from_config(kv_cache_configs)
        self._kv_configs = kv_cache_configs

    @property
    def active(self) -> bool:
        """A worker checkpoint still needs weight or KV restoration."""
        return self._pending_kv

    def _worker_config(self):
        config = self._config
        if self._dp_store is None:
            return config
        # Each worker world publishes its own world_pg_port. A fresh store
        # prevents a fast follower from reading the previous world's port.
        config = copy(config)
        pc = config.parallel_config = copy(config.parallel_config)
        self._generation += 1
        key = f"workers/{self._generation}"
        if pc.data_parallel_rank == 0:
            self._worker_store = create_tcp_store(pc.data_parallel_master_ip, 0, is_master=True, wait_for_workers=False)
            pc._coord_store_port = self._worker_store.port
            self._dp_store.set(key, str(pc._coord_store_port).encode())
        else:
            pc._coord_store_port = int(self._dp_store.get(key))
        logger.info("DP worker generation %d rendezvous on port %d", self._generation, pc._coord_store_port)
        return config

    def _pool_config(self):
        config = self._worker_config()
        if self._snapshot is not None:
            # Build the destination layout without rereading the checkpoint.
            # Keep the original loader for initial startup and level 2.
            config = copy(config)
            config.load_config = copy(config.load_config)
            config.load_config.load_format = "dummy"
            config.load_config.model_loader_extra_config = {}

        return config

    def _start_pool(self) -> None:
        if self._preloaded is not None:
            self._pool = self._preloaded.wake()
            self._preloaded = None
        else:
            self._pool = MultiprocExecutor(self._pool_config())
        try:
            self._sizes = self._rpc(_index_weights, self._generated_paths)
            self._generated_paths = []
            if self._snapshot is not None:
                self._rpc(_checkpoint_weights, self._snapshot.name, True)
            if self._failure_callback is not None:
                self.pool.register_failure_callback(self._failure_callback)
        except BaseException:
            self.close()
            raise

    def _rpc(self, method, *args):
        return self.pool.collective_rpc(method, args=args, timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)

    def _stop_pool(self):
        pool, self._pool = self._pool, None
        if pool is None:
            return
        try:
            pool.shutdown()
        finally:
            # MultiprocExecutor registers a bound shutdown method with weakref.
            # Release its queues and references before the next generation.
            finalizer = getattr(pool, "_finalizer", None)
            if finalizer is not None:
                finalizer.detach()
            # Upstream can return immediately after SIGKILL. Reap every child
            # under one deadline, including after a partial shutdown failure.
            deadline = time.monotonic() + 10
            for worker in pool.workers:
                if worker.proc.is_alive():
                    worker.proc.kill()
                worker.proc.join(timeout=max(0, deadline - time.monotonic()))
            if any(worker.proc.is_alive() for worker in pool.workers):
                raise RuntimeError("NPU worker did not exit during sleep")

    def _reserve(self) -> None:
        # Reserve all rank files before issuing any RPC. A sparse mmap on
        # a full tmpfs would otherwise SIGBUS in the middle of a copy.
        self._snapshot = tempfile.TemporaryDirectory(prefix="vllm-sleep-", dir="/dev/shm")
        directory = Path(self._snapshot.name)

        def reserve_rank(rank: int) -> None:
            with (directory / str(rank)).open("xb") as f:
                os.posix_fallocate(f.fileno(), 0, self._sizes[rank])

        try:
            # Join all reservations before copying weights or cleaning up
            # partially reserved files if a rank fails.
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(reserve_rank, range(len(self._sizes))))
        except Exception:
            self._discard_backup()
            raise

    def _discard_backup(self):
        if self._snapshot is not None:
            self._snapshot.cleanup()
            self._snapshot = None

    def suspend(self, level: int = 1) -> None:
        """Save live weights if requested and release the entire worker world."""
        if self._pool is None or self._pending_kv:
            raise RuntimeError("No active NPU workers to checkpoint")
        # Keep the outgoing DP rendezvous alive through its last collective.
        old_store = self._worker_store
        pc = self._config.parallel_config
        preload = (
            envs.VLLM_WORKER_MULTIPROC_METHOD == "spawn"
            and pc.worker_cls == "vllm_ascend.worker.worker.NPUWorker"
            and not pc.numa_bind
            and not self._config.model_config.trust_remote_code
            and get_current_hardware_profile().supports_checkpoint_preload
        )
        if level == 1:
            try:
                self._reserve()
            except OSError as exc:
                # DP peers may already have started a collective.
                if self._config.parallel_config.data_parallel_size == 1:
                    raise CheckpointRejected(str(exc)) from exc
                raise
            assert self._snapshot is not None
            # Eight simultaneous imports can compete with both DP replicas
            # for host bandwidth during the weight copy.
            if preload and pc.data_parallel_size == 1:
                self._preloaded = PreloadedPool(self._pool_config())
            self._rpc(_checkpoint_weights, self._snapshot.name, False)
            if preload and pc.data_parallel_size > 1:
                self._preloaded = PreloadedPool(self._pool_config())
        self._generated_paths = self._rpc(_release_resources)
        self._stop_pool()
        self._pending_kv = True
        if level == 2 and preload and self._config.load_config.load_format in ("auto", "safetensors"):
            # Avoid CPU contention with teardown. Read model files only on wake.
            self._preloaded = PreloadedPool(self._pool_config())
        if self._preloaded is None:
            self._worker_store = None
        del old_store
        if self._monitor is not None:
            try:
                self._monitor.wait_for_release()
            except (OSError, RuntimeError) as exc:
                logger.warning("Workers exited but NPU memory release could not be verified: %s", exc)

    def resume(self, tags: set[str] | None = None) -> None:
        """Restore the worker world, then provision KV only when requested."""
        if self._closed:
            raise RuntimeError("NPU process checkpoint is closed")
        if not self._pending_kv:
            return
        if self._pool is None:
            assert self._layout is not None
            self._start_pool()
            # Older vLLM called layer configs specs. Publish EngineCore's
            # original layout before profiling allocates a minimal KV cache.
            metadata = (
                "get_kv_cache_layer_configs"
                if hasattr(self.pool, "get_kv_cache_layer_configs")
                else "get_kv_cache_spec"
            )
            self._rpc(metadata)
            self._rpc("set_kv_cache_layout", *self._layout)
        if tags and "kv_cache" not in tags:
            self._discard_backup()
            return

        if self._snapshot is None:
            self._initialize_kv()
        else:
            # _start_pool synchronized all ranks after restoring weights.
            # Reclaiming a large tmpfs snapshot can take several seconds.
            # Join even on KV failure before the executor can close the pool.
            with ThreadPoolExecutor(max_workers=1) as pool:
                cleanup = pool.submit(self._discard_backup)
                self._initialize_kv()
                cleanup.result()
        self._pending_kv = False

    def _initialize_kv(self) -> None:
        self._rpc("determine_available_memory")
        self._rpc("initialize_from_config", self._kv_configs)
        self._rpc("compile_or_warm_up_model")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._preloaded is not None:
                self._preloaded.cancel()
                self._preloaded = None
            self._stop_pool()
        finally:
            self._worker_store = self._dp_store = None
            self._pending_kv = False
            self._kv_configs = None
            self._failure_callback = None
            self._discard_backup()
