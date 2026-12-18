# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node DP/TP sleep for drivers that cannot checkpoint a live NPU context."""

import threading
import time
from concurrent.futures import Future
from copy import copy
from datetime import timedelta

from vllm import envs
from vllm.distributed.utils import create_tcp_store, get_cached_tcp_store_client
from vllm.logger import logger
from vllm.v1.executor.abstract import SLEEP_TAGS, Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.device_allocator.npu_process_checkpoint import NPUProcessCheckpoint


class NPUCheckpointExecutor(Executor):
    """Keep the engine and scheduler alive while retiring all NPU workers."""

    def _validate_config(self):
        if self.model_config.is_multimodal_model or self.model_config.runner_type != "generate":
            raise ValueError("NPU checkpoint requires a text generation model")
        if self.model_config.sleep_mode_backend != "camem":
            raise ValueError("NPU checkpoint requires the camem sleep backend")
        pc = self.parallel_config
        rl = init_ascend_config(self.vllm_config).rl_config
        if not (self.model_config.enable_sleep_mode and rl.enabled and rl.sleep_mode_extra_cleanup):
            raise ValueError("NPU checkpoint requires sleep mode, rl_config.enabled and sleep_mode_extra_cleanup")
        if (
            pc.nnodes != 1
            or pc.pipeline_parallel_size != 1
            or pc.prefill_context_parallel_size != 1
            or pc.decode_context_parallel_size != 1
            or pc.enable_elastic_ep
            or pc.enable_fault_tolerance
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

    def _init_executor(self):
        self._validate_config()
        self._lock = threading.RLock()
        self._checkpoint = NPUProcessCheckpoint(self.parallel_config)
        self._pool: MultiprocExecutor | None = None
        self._layout: tuple[str, int] | None = None
        self._kv_configs = None
        self._callback = None
        self._closed = False
        self._rebuilding = False
        pc = self.parallel_config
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

    def _start_pool(self) -> MultiprocExecutor:
        config = self._worker_config()
        if self._checkpoint.has_weights:
            # Build the destination layout without rereading the checkpoint.
            # Keep the original loader for initial startup and level 2.
            config = copy(config)
            config.load_config = copy(config.load_config)
            config.load_config.load_format = "dummy"
            config.load_config.model_loader_extra_config = {}

        pool = MultiprocExecutor(config)
        try:
            self._checkpoint.on_workers_ready(pool)
            pool.register_failure_callback(self._fail)
            self._ensure_open()
        except BaseException:
            self._stop_pool(pool)
            raise
        return pool

    @staticmethod
    def _stop_pool(pool):
        pool.shutdown()
        # MultiprocExecutor registers a bound shutdown method with weakref.
        # Release the retired pool's queues and references before the next wake.
        finalizer = getattr(pool, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        deadline = time.monotonic() + 10
        for worker in pool.workers:
            worker.proc.join(timeout=max(0, deadline - time.monotonic()))
            if worker.proc.is_alive():
                raise RuntimeError("NPU worker did not exit during sleep")

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("NPU checkpoint executor failed or was shut down")

    def register_failure_callback(self, callback):
        with self._lock:
            if self._closed:
                callback()
            else:
                self._callback = callback

    def _fail(self):
        # A failed collective can leave a subset of ranks unmapped. Never
        # resume a partial group, even if the other ranks replied successfully.
        with self._lock:
            if self._closed:
                return
            try:
                self.shutdown()
            except Exception:
                logger.exception("Failed to clean up NPU checkpoint")
            if self._callback is not None:
                self._callback()

    def set_kv_cache_layout(self, layout_name, cp_kv_cache_interleave_size):
        self._layout = (layout_name, cp_kv_cache_interleave_size)
        super().set_kv_cache_layout(*self._layout)

    def initialize_from_config(self, kv_cache_configs):
        self._kv_configs = kv_cache_configs
        super().initialize_from_config(kv_cache_configs)

    def sleep(self, level=1):
        with self._lock:
            self._ensure_open()
            if level not in (1, 2) or self._layout is None or self._kv_configs is None:
                raise ValueError("Process sleep requires initialized workers and level 1 or 2")
            if "weights" in self.sleeping_tags:
                return
            if self._rebuilding:
                raise RuntimeError("Finish waking the KV cache before sleeping again")
            if level == 2 and self.model_config.sleep_preserve_parameter_names:
                raise ValueError("Level 2 worker restart cannot preserve individual parameters")
            start = time.monotonic()
            if level == 1:
                try:
                    self._checkpoint.reserve()
                except OSError:
                    # A single pool has not seen an RPC yet. DP peers may
                    # already be tearing down their communication groups.
                    if self.parallel_config.data_parallel_size > 1:
                        self._fail()
                    raise
            try:
                self._checkpoint.suspend(self._pool)
                pool, self._pool = self._pool, None
                self._stop_pool(pool)
                self._worker_store = None
                self.sleeping_tags.update(SLEEP_TAGS)
            except Exception:
                self._fail()
                raise
            self._checkpoint.wait_for_release()
            logger.info("Released NPU workers in %.3f seconds (level %d)", time.monotonic() - start, level)

    def _resume(self, wanted):
        pool = self._pool
        if pool is None:
            assert self._layout is not None
            pool = self._pool = self._start_pool()
            # Recreate worker-side layer metadata before publishing the
            # layout selected by EngineCore. Older vLLM called these specs.
            if hasattr(pool, "get_kv_cache_layer_configs"):
                pool.get_kv_cache_layer_configs()
            else:
                pool.get_kv_cache_specs()
            pool.set_kv_cache_layout(*self._layout)
            self._rebuilding = True
            self.sleeping_tags.remove("weights")
        if "kv_cache" in wanted:
            pool.determine_available_memory()
            pool.initialize_from_config(self._kv_configs)
            pool.compile_or_warm_up_model()
            self.sleeping_tags.remove("kv_cache")
            self._rebuilding = False

    def wake_up(self, tags=None):
        with self._lock:
            self._ensure_open()
            if not self.is_sleeping:
                return
            wanted = set(tags or self.sleeping_tags)
            if not wanted <= self.sleeping_tags:
                raise ValueError("Invalid or already awake sleep tag")
            if self._pool is None and "weights" not in wanted:
                raise ValueError("Restore weights before KV cache")
            if self._pool is not None and not self._rebuilding:
                # Ordinary KV-only discard does not retire the pool.
                return super().wake_up(tags)
            start = time.monotonic()
            try:
                self._resume(wanted)
            except Exception:
                self._fail()
                raise
            logger.info("Restored NPU workers for %s in %.3f seconds", wanted, time.monotonic() - start)

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False):
        self._ensure_open()
        if self._pool is not None:
            return self._pool.collective_rpc(method, timeout, args, kwargs, non_block)
        # Repeated pause calls only acknowledge work done before retirement.
        if method in ("synchronize_device", "reset_mm_cache", "reset_encoder_cache") and not args and not kwargs:
            result = [None] * self.parallel_config.world_size
            if non_block:
                future: Future[list[None]] = Future()
                future.set_result(result)
                return future
            return result
        raise RuntimeError("Wake NPU workers before issuing RPCs")

    def _running_pool(self):
        self._ensure_open()
        if self.is_sleeping:
            raise RuntimeError("Fully wake NPU workers before scheduling")
        return self._pool

    def execute_model(self, scheduler_output, non_block=False):
        return self._running_pool().execute_model(scheduler_output, non_block=non_block)

    def sample_tokens(self, grammar_output, non_block=False):
        return self._running_pool().sample_tokens(grammar_output, non_block=non_block)

    def execute_dummy_batch(self):
        return self._running_pool().execute_dummy_batch()

    @classmethod
    def supports_async_scheduling(cls):
        return True

    def check_health(self):
        self._ensure_open()
        if self._pool is not None:
            self._pool.check_health()

    def shutdown(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._pool is not None:
                    self._stop_pool(self._pool)
            finally:
                self._pool = None
                self._worker_store = None
                self._dp_store = None
                self._checkpoint.close()
