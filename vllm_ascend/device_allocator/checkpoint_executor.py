# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node DP/TP sleep for drivers that cannot checkpoint a live NPU context."""

import ctypes
import hashlib
import os
import tempfile
import time
from concurrent.futures import Future
from copy import copy
from pathlib import Path

import torch
from vllm.distributed.utils import create_tcp_store, get_cached_tcp_store_client
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.v1.executor.abstract import SLEEP_TAGS, Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_ascend.ascend_config import init_ascend_config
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
        # A3 has two chips per card. Require two consecutive low readings:
        # the driver may briefly allocate several GiB during asynchronous teardown.
        deadline = time.monotonic() + 30
        stable = 0
        while True:
            delta = [used - idle for used, idle in zip(self.read(), self.idle)]
            stable = stable + 1 if max(delta) <= 5 else 0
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
    worker._sleep_weights = sorted(collect_transferable_tensors(worker.get_model(), processed_layout=True))
    if not worker._sleep_weights:
        raise RuntimeError("No NPU weights found for process sleep")


def _storage_plan(tensors):
    """Deduplicate tied storage and check the physical layout across workers."""
    import torch_npu

    layout = []
    storage_ids = {}
    regions = []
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
    else:
        # Reserve tmpfs space up front. An unbacked mmap can SIGBUS mid-copy.
        with path.open("xb") as f:
            os.posix_fallocate(f.fileno(), 0, size)

    buf = torch.from_file(str(path), shared=not restore, size=size, dtype=torch.uint8, device="cpu")
    host = buf.data_ptr()
    for device, length in regions:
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


class NPUCheckpointExecutor(Executor):
    """Keep the engine and scheduler alive while retiring all NPU workers."""

    def _init_executor(self):
        pc = self.parallel_config
        rl = init_ascend_config(self.vllm_config).rl_config
        if not (self.model_config.enable_sleep_mode and rl.enabled and rl.sleep_mode_extra_cleanup):
            raise ValueError("NPU checkpoint requires sleep mode, rl_config.enabled and sleep_mode_extra_cleanup")
        if (
            pc.nnodes != 1
            or pc.data_parallel_size_local != pc.data_parallel_size
            or pc.data_parallel_backend != "mp"
            or pc.data_parallel_external_lb
            or pc.data_parallel_hybrid_lb
            or pc.world_size != pc.tensor_parallel_size
            or pc.enable_eplb
            or (pc.data_parallel_size == 1 and pc.enable_expert_parallel)
        ):
            raise ValueError(
                "NPU checkpoint requires single-node TP or local multiprocessing DP with internal load balancing"
            )
        if pc.data_parallel_size > 1 and self.model_config.is_moe and not pc.enable_expert_parallel:
            raise ValueError("NPU checkpoint with MoE data parallelism requires --enable-expert-parallel")
        config = self.vllm_config
        if (
            self.lora_config
            or self.speculative_config
            or config.kv_transfer_config
            or config.ec_transfer_config
            or config.weight_transfer_config
            or self.cache_config.enable_extensible_kv_cache
        ):
            raise ValueError("NPU checkpoint does not support LoRA, draft models, external transfer or extensible KV")
        self._snapshot = None
        self._layout = None
        self._kv_configs = None
        self._callback = None
        self._rebuilding = False
        # Match NPUWorker.init_device. EngineCore receives the device shard
        # before the worker installs its process-local platform mapping.
        devices = pc.assigned_physical_gpu_ids
        if devices is None:
            local_dp = pc.data_parallel_rank_local
            if local_dp is None:
                local_dp = pc.data_parallel_index
            start = local_dp * pc.world_size
            devices = [current_platform.device_id_to_physical_device_id(start + i) for i in range(pc.world_size)]
        self._hbm = _HBMMonitor(devices)
        self._dp_store = None
        self._worker_store = None
        self._generation = 0
        if pc.data_parallel_size > 1 and pc._coord_store_port:
            # The launcher's coordination store only lives through startup.
            # Use it once to bootstrap an engine-owned store across DP ranks.
            host = pc.data_parallel_master_ip
            startup = get_cached_tcp_store_client(host, pc._coord_store_port)
            if pc.data_parallel_rank == 0:
                self._dp_store = create_tcp_store(host, 0, is_master=True, wait_for_workers=False)
                startup.set("ascend_sleep_port", str(self._dp_store.port).encode())
            else:
                port = int(startup.get("ascend_sleep_port"))
                self._dp_store = create_tcp_store(host, port, is_master=False, wait_for_workers=False)
        self._pool = self._start_pool()

    def _worker_config(self):
        config = self.vllm_config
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

    def _start_pool(self):
        config = self._worker_config()
        if self._snapshot is not None:
            # Build the destination layout without rereading the checkpoint.
            # Keep the original loader for initial startup and level 2.
            config = copy(config)
            config.load_config = copy(config.load_config)
            config.load_config.load_format = "dummy"
            config.load_config.model_loader_extra_config = {}
        pool = MultiprocExecutor(config)
        try:
            pool.collective_rpc(_index_weights)
            if self._callback is not None:
                pool.register_failure_callback(self._callback)
            return pool
        except BaseException:
            self._stop_pool(pool)
            raise

    @staticmethod
    def _stop_pool(pool):
        pool.shutdown()
        # MultiprocExecutor installs a finalizer with a bound shutdown method.
        # Retired pools must not retain queues and handles across sleep cycles.
        pool._finalizer.detach()
        for worker in pool.workers:
            worker.proc.join(timeout=10)
            if worker.proc.is_alive():
                raise RuntimeError("NPU worker did not exit during sleep")

    def register_failure_callback(self, callback):
        self._callback = callback
        self._pool.register_failure_callback(callback)

    def set_kv_cache_layout(self, layout_name, cp_kv_cache_interleave_size):
        self._layout = (layout_name, cp_kv_cache_interleave_size)
        super().set_kv_cache_layout(*self._layout)

    def initialize_from_config(self, kv_cache_configs):
        self._kv_configs = kv_cache_configs
        super().initialize_from_config(kv_cache_configs)

    def sleep(self, level=1):
        if "weights" in self.sleeping_tags:
            return
        if level not in (1, 2) or self._layout is None or self._kv_configs is None:
            raise ValueError("Process sleep requires initialized workers and level 1 or 2")
        start = time.monotonic()
        if level == 1:
            self._snapshot = tempfile.TemporaryDirectory(prefix="vllm-sleep-", dir="/dev/shm")
            try:
                self._pool.collective_rpc(_checkpoint_weights, args=(self._snapshot.name, False))
            except BaseException:
                self._clear_snapshot()
                raise
        self._pool.collective_rpc(_release_resources)
        self._stop_pool(self._pool)
        self._pool = None
        self._worker_store = None
        self.sleeping_tags.update(SLEEP_TAGS)
        self._hbm.wait_for_release()
        logger.info("Released NPU workers in %.3f seconds (level %d)", time.monotonic() - start, level)

    def wake_up(self, tags=None):
        if not self.is_sleeping:
            return
        wanted = set(tags or self.sleeping_tags)
        if not wanted <= self.sleeping_tags:
            raise ValueError("Requested tags are not asleep")
        if self._pool is not None and not self._rebuilding:
            # Ordinary KV-only discard does not retire the pool.
            return super().wake_up(tags)
        start = time.monotonic()
        if self._pool is None:
            if "weights" not in wanted:
                raise ValueError("Restore weights before KV cache")
            pool = self._start_pool()
            try:
                if self._snapshot is not None:
                    pool.collective_rpc(_checkpoint_weights, args=(self._snapshot.name, True))
                pool.get_kv_cache_specs()
                pool.set_kv_cache_layout(*self._layout)
            except BaseException:
                self._stop_pool(pool)
                raise
            self._pool = pool
            self._rebuilding = True
            self.sleeping_tags.remove("weights")
            self._clear_snapshot()
        if "kv_cache" in wanted:
            self._pool.determine_available_memory()
            self._pool.initialize_from_config(self._kv_configs)
            self._pool.compile_or_warm_up_model()
            self.sleeping_tags.remove("kv_cache")
            self._rebuilding = False
        logger.info("Restored NPU workers for %s in %.3f seconds", wanted, time.monotonic() - start)

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False):
        if self._pool is not None:
            return self._pool.collective_rpc(method, timeout, args, kwargs, non_block)
        if method in ("synchronize_device", "reset_mm_cache", "reset_encoder_cache") and not args and not kwargs:
            result = [None] * self.parallel_config.world_size
            if non_block:
                future = Future()
                future.set_result(result)
                return future
            return result
        raise RuntimeError("Wake NPU workers before issuing RPCs")

    def execute_model(self, scheduler_output, non_block=False):
        return self._pool.execute_model(scheduler_output, non_block=non_block)

    def sample_tokens(self, grammar_output, non_block=False):
        return self._pool.sample_tokens(grammar_output, non_block=non_block)

    @classmethod
    def supports_async_scheduling(cls):
        return True

    def check_health(self):
        if self._pool is not None:
            self._pool.check_health()

    def _clear_snapshot(self):
        if self._snapshot is not None:
            self._snapshot.cleanup()
            self._snapshot = None

    def shutdown(self):
        if self._pool is not None:
            self._stop_pool(self._pool)
            self._pool = None
        self._clear_snapshot()
        self._worker_store = None
        self._dp_store = None
