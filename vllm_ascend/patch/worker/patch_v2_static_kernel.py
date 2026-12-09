# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import os
import sys
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType
from typing import Any, Concatenate, ParamSpec

import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CreateForwardFn, CudaGraphManager

from vllm_ascend.ascend_config import AscendCompilationConfig, get_ascend_config
from vllm_ascend.compilation.static_kernel import prepare_static_kernels, static_kernel_compile_options
from vllm_ascend.compilation.static_kernel_batch import (
    StaticKernelCompileBatch,
    check_static_kernel_batch_errors,
    get_static_kernel_batch_backend,
)
from vllm_ascend.worker.v2.aclgraph_utils import AscendGraphManagerMixin, ModelAclGraphManager

P = ParamSpec("P")


class CaptureStaticKernelCoordinator:
    """Pool all capture descriptors' dumps, then restore warmup inputs."""

    def __init__(
        self,
        manager: ModelAclGraphManager,
        create_forward_fn: CreateForwardFn,
        config: AscendCompilationConfig,
        backend: ModuleType,
        group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        self.create_forward_fn = create_forward_fn
        self.config = config
        self.backend = backend
        self.group = group
        self._factory_accepts_warmup = True
        self.completed_ops: set[str] = set()
        self.descriptors_to_collect: deque[BatchExecutionDescriptor] = deque()
        # Static kernels are ready; input restoration and ordinary warmup
        # are still required before formal capture.
        self.descriptors_ready_for_capture: deque[BatchExecutionDescriptor] = deque()
        for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL):
            descs = manager._capture_descs.get(mode, ())
            if mode == CUDAGraphMode.FULL:
                descs = descs[: manager._max_full_descs_to_capture]
            self.descriptors_to_collect.extend(descs)
        self.collection_rounds = len(self.descriptors_to_collect)

    def _prepare_static_kernel_batch(self, expected_first: BatchExecutionDescriptor) -> None:
        error = None
        if not self.descriptors_to_collect or self.descriptors_to_collect[0] != expected_first:
            error = f"Unexpected static kernel capture order at descriptor {expected_first}"
        check_static_kernel_batch_errors(self.group, error, "capture order")

        descriptors = []
        started = perf_counter()
        with ExitStack() as stack:
            batch = None
            error = None
            try:
                directory = stack.enter_context(
                    TemporaryDirectory(prefix="ascend_static_kernel_batch_", dir=Path.cwd() if self.group else None)
                )
                batch = StaticKernelCompileBatch(
                    self.backend, self.config, Path(directory), self.completed_ops, self.group
                )
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
            check_static_kernel_batch_errors(self.group, error, "initialization")
            assert batch is not None
            error = None
            try:
                for _ in range(self.collection_rounds):
                    # Independent DP replicas may finish sooner, but still report
                    # status on the same dedicated group for each remaining round.
                    desc = self.descriptors_to_collect.popleft() if self.descriptors_to_collect else None
                    self._collect_descriptor(batch, desc)
                    if desc is not None:
                        descriptors.append(desc)
                # Finish outstanding input/metadata work before installation/reselect.
                torch.npu.synchronize()
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
            check_static_kernel_batch_errors(self.group, error, "collection/synchronization")
            collected = perf_counter()
            result = batch.flush()
        self.descriptors_ready_for_capture.extend(descriptors)
        logger.info(
            "Static kernel warmup batch: descriptors=%d unique_jsons=%d dump_bytes=%d "
            "status=%s compiler_calls=%d cache_hits=%d collection_s=%.3f flush_s=%.3f",
            len(descriptors),
            result.unique_jsons,
            batch.dump_bytes,
            "ready" if result.unique_jsons else "no_candidates",
            result.compiler_calls,
            result.cache_hits,
            collected - started,
            perf_counter() - collected,
        )

    def _collect_descriptor(self, batch: StaticKernelCompileBatch, desc: BatchExecutionDescriptor | None) -> None:
        forward = None
        error = None
        try:
            if desc is not None:
                forward = self._create_forward(desc, warmup=True)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        check_static_kernel_batch_errors(self.group, error, "input preparation")

        previous_jsons = batch.unique_jsons
        try:
            if forward is not None:
                batch.collect(forward)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        check_static_kernel_batch_errors(self.group, error, "collection")
        if desc is not None:
            logger.debug(
                "Static kernel collection: descriptor=%s added_jsons=%d unique_jsons=%d",
                desc,
                batch.unique_jsons - previous_jsons,
                batch.unique_jsons,
            )

    def _create_forward(self, desc: BatchExecutionDescriptor, *, warmup: bool) -> Callable[[CUDAGraphMode], None]:
        if self._factory_accepts_warmup:
            return self.create_forward_fn(desc, warmup=warmup)
        return self.create_forward_fn(desc)

    def create_prepared_forward(
        self, desc: BatchExecutionDescriptor, warmup: bool | None = None
    ) -> Callable[[CUDAGraphMode], None]:
        self._factory_accepts_warmup = warmup is not None
        if warmup is False:
            # Release factories can use NONE even for formal FULL capture.
            return self._create_forward(desc, warmup=False)

        # Main omits the warmup argument and signals formal capture through
        # FULL/PIECEWISE. Prepare its inputs before entering the graph context.
        forward_fn = self._create_forward(desc, warmup=False) if warmup is None else None

        def forward(mode: CUDAGraphMode) -> None:
            nonlocal forward_fn
            if mode == CUDAGraphMode.NONE:
                if not self.descriptors_ready_for_capture:
                    self._prepare_static_kernel_batch(desc)
                if self.descriptors_ready_for_capture[0] != desc:
                    raise RuntimeError(f"Unexpected descriptor ready for capture: {desc}")
                # Lookahead overwrites shared buffers and metadata. Prepare fresh
                # inputs after flush and retain this closure for PIECEWISE capture.
                forward_fn = self._create_forward(desc, warmup=True)
            if forward_fn is None:
                raise RuntimeError(f"Static kernel capture began without warmup for descriptor {desc}")
            forward_fn(mode)
            if mode == CUDAGraphMode.NONE:
                # Retain descriptor readiness if ordinary warmup fails.
                self.descriptors_ready_for_capture.popleft()

        return forward


def _batch_unavailable(manager: CudaGraphManager) -> str | None:
    if not isinstance(manager, ModelAclGraphManager):
        return "only the target model graph manager is supported"
    if manager.vllm_config.compilation_config.mode != CompilationMode.NONE:
        return "model compilation must be disabled"
    if manager.ubatch_runner is not None or any(
        desc.num_ubatches > 1 for descs in manager._capture_descs.values() for desc in descs
    ):
        return "microbatch capture is not supported"
    return None


def _wrap_capture(
    capture: Callable[Concatenate[CudaGraphManager, CreateForwardFn, P], None],
) -> Callable[Concatenate[CudaGraphManager, CreateForwardFn, P], None]:
    @wraps(capture)
    def capture_with_static_kernels(
        self: CudaGraphManager, create_forward_fn: CreateForwardFn, *args: P.args, **kwargs: P.kwargs
    ) -> None:
        if not isinstance(self, AscendGraphManagerMixin):
            return capture(self, create_forward_fn, *args, **kwargs)
        config = get_ascend_config().ascend_compilation_config
        manager_name = type(self).__name__
        if not config.enable_static_kernel or config.enable_npugraph_ex:
            logger.debug(
                "Skipping static kernel warmup for %s: static_kernel=%s, npugraph_ex=%s",
                manager_name,
                config.enable_static_kernel,
                config.enable_npugraph_ex,
            )
            return capture(self, create_forward_fn, *args, **kwargs)

        group = getattr(self, "static_kernel_compile_group", None)
        unavailable = _batch_unavailable(self) if config.enable_static_kernel_batch else "disabled by configuration"
        backend = None
        if unavailable is None:
            backend, unavailable = get_static_kernel_batch_backend(self.vllm_config)
            parallel = self.vllm_config.parallel_config
            if backend is not None and group is None and parallel.world_size * parallel.data_parallel_size > 1:
                unavailable = "set static_kernel_compile_port to enable single-node multi-card batching"
        if group is not None:
            reasons: list[str | None] = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(reasons, unavailable, group=group)
            unavailable = next((reason for reason in reasons if reason is not None), None)
        if unavailable is None and backend is not None:
            assert isinstance(self, ModelAclGraphManager)
            coordinator = CaptureStaticKernelCoordinator(self, create_forward_fn, config, backend, group)
            if group is not None:
                tp_group = get_tp_group()
                expert_parallel = getattr(self.vllm_config.parallel_config, "enable_expert_parallel", False)
                plans: list[Any] = [None] * torch.distributed.get_world_size(group)
                plan = None
                error = None
                try:
                    cwd = Path.cwd().resolve()
                    stat = cwd.stat()
                    plan = (
                        tuple(tp_group.ranks),
                        list(coordinator.descriptors_to_collect),
                        static_kernel_compile_options(config),
                        torch.are_deterministic_algorithms_enabled(),
                        torch.npu._get_deterministic_level(),
                        torch.npu.get_device_name(),
                        expert_parallel,
                        (cwd, stat.st_dev, stat.st_ino, os.geteuid()),
                    )
                except Exception as failure:
                    error = f"{type(failure).__name__}: {failure}"
                check_static_kernel_batch_errors(group, error, "capture plan")
                assert plan is not None
                torch.distributed.all_gather_object(plans, plan, group=group)
                if any(peer[-1] != plan[-1] for peer in plans):
                    raise RuntimeError("Static kernel batch requires a shared working directory and worker UID")
                if any(peer[2:-1] != plan[2:-1] for peer in plans):
                    raise RuntimeError("Static kernel batch compilation settings differ across workers")
                if any(peer[1] != plan[1] for peer in plans if expert_parallel or peer[0] == plan[0]):
                    raise RuntimeError("Static kernel batch capture plans differ across communicating ranks")
                coordinator.collection_rounds = max(len(peer[1]) for peer in plans)
            return capture(self, coordinator.create_prepared_forward, *args, **kwargs)
        if config.enable_static_kernel_batch and _batch_unavailable(self) is None:
            logger.warning_once(
                "Static kernel batching is unavailable for %s; using per-descriptor warmup: %s",
                manager_name,
                unavailable,
            )
        logger.debug("Using per-descriptor static kernel warmup for %s: %s", manager_name, unavailable)

        def create_prepared_forward(
            desc: BatchExecutionDescriptor, warmup: bool | None = None
        ) -> Callable[[CUDAGraphMode], None]:
            if warmup is None:
                # Main prepares inputs without a flag and uses FULL/PIECEWISE
                # for formal capture; the release passes an explicit flag.
                forward_fn = create_forward_fn(desc)
            else:
                forward_fn = create_forward_fn(desc, warmup=warmup)
                if not warmup:
                    return forward_fn

            def forward(mode: CUDAGraphMode) -> None:
                if mode == CUDAGraphMode.NONE:
                    logger.debug("Static kernel warmup started: manager=%s, descriptor=%s", manager_name, desc)
                    prepare_static_kernels(forward_fn, config)
                    logger.debug(
                        "Static kernel warmup finished: manager=%s, descriptor=%s",
                        manager_name,
                        desc,
                    )
                else:
                    forward_fn(mode)

            return forward

        return capture(self, create_prepared_forward, *args, **kwargs)

    return capture_with_static_kernels


def _wrap_end_segment(
    end_segment: Callable[[BreakableCUDAGraphCapture], None],
) -> Callable[[BreakableCUDAGraphCapture], None]:
    @wraps(end_segment)
    def end_segment_with_super_kernel(self: BreakableCUDAGraphCapture) -> None:
        graph = self._current_graph if self._capturing else None
        end_segment(self)
        # TODO: Use sys.exception() once our minimum Python version matches upstream (3.11+).
        if graph is not None and sys.exc_info()[1] is None:
            if get_ascend_config().ascend_compilation_config.enable_super_kernel:
                graph.super_kernel_optimize(optimize_options={"dcci_after_kernel_end": [".*"]})
                logger.info_once("Super kernel optimization is enabled for Breakable ACL graph segments.")

    return end_segment_with_super_kernel


CudaGraphManager.capture = _wrap_capture(CudaGraphManager.capture)
BreakableCUDAGraphCapture._end_segment = _wrap_end_segment(BreakableCUDAGraphCapture._end_segment)
