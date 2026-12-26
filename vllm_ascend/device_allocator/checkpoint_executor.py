# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node DP/TP sleep for drivers that cannot checkpoint a live NPU context."""

import threading
import time
from concurrent.futures import Future
from functools import wraps

from vllm.logger import logger
from vllm.v1.executor.abstract import SLEEP_TAGS, Executor

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.device_allocator.npu_process_checkpoint import CheckpointRejected, NPUProcessCheckpoint


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return call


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
        self._closed = False
        self.is_failed = False
        self._callback = None
        self._checkpoint = NPUProcessCheckpoint(self.vllm_config)
        self._checkpoint.register_failure_callback(self._fail)
        self._ensure_open()

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("NPU checkpoint executor failed or was shut down")

    @_serialized
    def register_failure_callback(self, callback):
        if self.is_failed:
            callback()
        elif not self._closed:
            self._callback = callback

    @_serialized
    def _fail(self):
        # A partial group must never resume scheduling. Worker monitors and
        # transition failures may report the same failure concurrently.
        if self._closed:
            return
        self.is_failed = True
        callback, self._callback = self._callback, None
        try:
            self.shutdown()
        except Exception:
            logger.exception("Failed to clean up NPU checkpoint")
        if callback is not None:
            callback()

    @_serialized
    def set_kv_cache_layout(self, layout_name, cp_kv_cache_interleave_size):
        self._ensure_open()
        self._checkpoint.set_kv_cache_layout(layout_name, cp_kv_cache_interleave_size)

    @_serialized
    def initialize_from_config(self, kv_cache_configs):
        self._ensure_open()
        self._checkpoint.initialize_from_config(kv_cache_configs)

    @_serialized
    def sleep(self, level=1):
        self._ensure_open()
        if level not in (1, 2) or not self._checkpoint.initialized:
            raise ValueError("Process sleep requires initialized workers and level 1 or 2")
        if "weights" in self.sleeping_tags:
            return
        if self._checkpoint.active:
            raise RuntimeError("Finish waking the KV cache before sleeping again")
        if level == 2 and self.model_config.sleep_preserve_parameter_names:
            raise ValueError("Level 2 worker restart cannot preserve individual parameters")
        start = time.monotonic()
        try:
            self._checkpoint.suspend(level)
        except CheckpointRejected:
            raise
        except Exception:
            self._fail()
            raise
        self.sleeping_tags.update(SLEEP_TAGS)
        logger.info("Released NPU workers in %.3f seconds (level %d)", time.monotonic() - start, level)

    @_serialized
    def wake_up(self, tags=None):
        self._ensure_open()
        wanted = set(tags or self.sleeping_tags)
        if not wanted <= self.sleeping_tags:
            raise ValueError("Invalid or already awake sleep tag")
        if not wanted:
            return
        if "weights" in self.sleeping_tags and "weights" not in wanted:
            raise ValueError("Restore weights before KV cache")
        start = time.monotonic()
        try:
            if not self._checkpoint.active:
                # Ordinary KV-only discard retains the current workers.
                return super().wake_up(list(wanted))
            self._checkpoint.resume(wanted)
            self._ensure_open()
        except Exception:
            self._fail()
            raise
        self.sleeping_tags.difference_update(wanted)
        logger.info("Restored NPU workers for %s in %.3f seconds", wanted, time.monotonic() - start)

    @_serialized
    def discard(self, tags):
        self._ensure_open()
        if set(tags) - {"kv_cache"}:
            raise ValueError("Only KV cache discard is supported")
        try:
            super().discard(tags)
        except Exception:
            self._fail()
            raise

    @_serialized
    def collective_rpc(
        self,
        method,
        timeout=None,
        args=(),
        kwargs=None,
        non_block=False,
        unique_reply_rank=None,
        kv_output_aggregator=None,
        ec_output_aggregator=None,
    ):
        self._ensure_open()
        if self._checkpoint.active and "weights" in self.sleeping_tags:
            # EngineCore already synchronized and cleared caches on the first pause.
            if (
                method not in ("synchronize_device", "reset_mm_cache", "reset_encoder_cache")
                or args
                or kwargs
                or unique_reply_rank is not None
                or kv_output_aggregator is not None
                or ec_output_aggregator is not None
            ):
                raise RuntimeError("Wake NPU workers before issuing RPCs")
            result = [None] * self.parallel_config.world_size
            if non_block:
                future: Future[list[None]] = Future()
                future.set_result(result)
                return future
            return result
        if self.is_sleeping and method in ("execute_model", "sample_tokens", "execute_dummy_batch"):
            raise RuntimeError("Fully wake NPU workers before scheduling")
        if method in ("sleep", "wake_up", "discard") and timeout is None:
            timeout = 120
        return self._checkpoint.pool.collective_rpc(
            method,
            timeout=timeout,
            args=args,
            kwargs=kwargs,
            non_block=non_block,
            unique_reply_rank=unique_reply_rank,
            kv_output_aggregator=kv_output_aggregator,
            ec_output_aggregator=ec_output_aggregator,
        )

    def _running_pool(self):
        self._ensure_open()
        if self.is_sleeping:
            raise RuntimeError("Fully wake NPU workers before scheduling")
        return self._checkpoint.pool

    @_serialized
    def execute_model(self, scheduler_output, non_block=False):
        return self._running_pool().execute_model(scheduler_output, non_block=non_block)

    @_serialized
    def sample_tokens(self, grammar_output, non_block=False):
        return self._running_pool().sample_tokens(grammar_output, non_block=non_block)

    @_serialized
    def execute_dummy_batch(self):
        return self._running_pool().execute_dummy_batch()

    @classmethod
    def supports_async_scheduling(cls):
        return True

    @_serialized
    def check_health(self):
        self._ensure_open()
        if not (self._checkpoint.active and "weights" in self.sleeping_tags):
            self._checkpoint.pool.check_health()

    @_serialized
    def shutdown(self):
        if not self._closed:
            self._closed = True
            self._checkpoint.close()
