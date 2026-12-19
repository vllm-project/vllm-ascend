# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType

import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CreateForwardFn, CudaGraphManager

from vllm_ascend.ascend_config import AscendCompilationConfig, get_ascend_config
from vllm_ascend.compilation.static_kernel import static_kernel_compile_options
from vllm_ascend.compilation.static_kernel_batch import (
    StaticKernelCompileBatch,
    gather_static_kernel_objects,
    get_static_kernel_batch_backend,
    static_kernel_batch_step,
)


class StaticKernelBatchGraphManager(CudaGraphManager):
    """Batch the target model's warmup dumps before the first graph is recorded."""

    static_kernel_compile_group: torch.distributed.ProcessGroup | None
    static_kernel_batch_active = False

    def _batch_backend(self) -> tuple[ModuleType | None, str | None]:
        if self.vllm_config.compilation_config.mode != CompilationMode.NONE:
            return None, "model compilation must be disabled"
        if self.ubatch_runner is not None or any(
            desc.num_ubatches > 1 for descs in self._capture_descs.values() for desc in descs
        ):
            return None, "microbatch capture is not supported"
        backend, reason = get_static_kernel_batch_backend(self.vllm_config)
        multi_card = self.vllm_config.parallel_config.world_size_across_dp > 1
        if backend is not None and multi_card and self.static_kernel_compile_group is None:
            return None, "set static_kernel_compile_port to enable single-node multi-card batching"
        return backend, reason

    def _collection_rounds(self, descs: list[BatchExecutionDescriptor], config: AscendCompilationConfig) -> int:
        group = self.static_kernel_compile_group
        if group is None:
            return len(descs)
        with static_kernel_batch_step(group, "capture plan"):
            cwd = Path.cwd().resolve()
            stat = cwd.stat()
            workspace = (cwd, stat.st_dev, stat.st_ino, os.geteuid())
            expert_parallel = self.vllm_config.parallel_config.enable_expert_parallel
            ranks = () if expert_parallel else tuple(get_tp_group().ranks)
            settings = (
                static_kernel_compile_options(config),
                torch.are_deterministic_algorithms_enabled(),
                torch.npu._get_deterministic_level(),
                torch.npu.get_device_name(),
                expert_parallel,
            )
        plans = gather_static_kernel_objects(group, (ranks, descs, settings, workspace))
        # Check all TP groups on every worker. EP requires a single shared plan.
        by_group: dict[tuple[int, ...], list[BatchExecutionDescriptor]] = {}
        for peers, plan, options, directory in plans:
            if directory != workspace:
                raise RuntimeError("Static kernel batch requires a shared working directory and worker UID")
            if options != settings:
                raise RuntimeError("Static kernel batch compilation settings differ across workers")
            if by_group.setdefault(peers, plan) != plan:
                raise RuntimeError("Static kernel batch capture plans differ across communicating ranks")
        # Empty replicas never enter the input factory, so everyone must fall back.
        return max(map(len, by_group.values())) if all(by_group.values()) else 0

    def capture(
        self,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing CUDA graphs",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        config = get_ascend_config().ascend_compilation_config
        if not config.enable_static_kernel_batch or not config.enable_static_kernel or config.enable_npugraph_ex:
            return super().capture(create_forward_fn, progress_bar_desc, stream)

        group = self.static_kernel_compile_group
        backend, reason = self._batch_backend()
        reasons = gather_static_kernel_objects(group, reason)
        unavailable = next((reason for reason in reasons if reason), None)
        if unavailable:
            logger.warning_once("Using per-descriptor static kernel warmup: %s", unavailable)
            return super().capture(create_forward_fn, progress_bar_desc, stream)
        assert backend is not None

        # Match the upstream loop, including its FULL profiling limit.
        piecewise = self._capture_descs.get(CUDAGraphMode.PIECEWISE, [])
        full = self._capture_descs.get(CUDAGraphMode.FULL, [])
        descs = piecewise + full[: self._max_full_descs_to_capture]
        rounds = self._collection_rounds(descs, config)
        if not rounds:
            return super().capture(create_forward_fn, progress_bar_desc, stream)

        def prepare_batch(desc: BatchExecutionDescriptor) -> None:
            started = perf_counter()
            with ExitStack() as stack:
                with static_kernel_batch_step(group, "initialization"):
                    if desc != descs[0]:
                        raise RuntimeError(f"Unexpected static kernel capture order at descriptor {desc}")
                    directory = stack.enter_context(
                        TemporaryDirectory(prefix="ascend_static_kernel_batch_", dir=Path.cwd() if group else None)
                    )
                    batch = StaticKernelCompileBatch(backend, config, Path(directory), group)
                for i in range(rounds):
                    # Shorter DP plans must still join both checks in every round.
                    with static_kernel_batch_step(group, "input preparation"):
                        forward = create_forward_fn(descs[i]) if i < len(descs) else None
                    with static_kernel_batch_step(group, "collection"):
                        if forward is not None:
                            batch.collect(forward)
                with static_kernel_batch_step(group, "collection/synchronization"):
                    torch.npu.synchronize()
                collected = perf_counter()
                result = batch.flush()
            logger.info(
                "Static kernel warmup batch: descriptors=%d unique_jsons=%d dump_bytes=%d "
                "status=%s compiler_calls=%d cache_hits=%d collection_s=%.3f flush_s=%.3f",
                len(descs),
                result.unique_jsons,
                batch.dump_bytes,
                "ready" if result.unique_jsons else "no_candidates",
                result.compiler_calls,
                result.cache_hits,
                collected - started,
                perf_counter() - collected,
            )

        def prepared_forward(desc: BatchExecutionDescriptor) -> Callable[[CUDAGraphMode], None]:
            # The first factory call runs on the capture stream, outside the graph.
            if not self.static_kernel_batch_active:
                prepare_batch(desc)
                self.static_kernel_batch_active = True
            # Collection overwrites shared inputs. Restore the requested descriptor.
            return create_forward_fn(desc)

        try:
            return super().capture(prepared_forward, progress_bar_desc, stream)
        finally:
            self.static_kernel_batch_active = False
