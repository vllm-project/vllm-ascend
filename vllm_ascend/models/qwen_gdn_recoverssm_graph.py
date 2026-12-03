# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN recovery graphs: synchronous execution with startup memory accounting."""

from dataclasses import dataclass, replace
from typing import Any

import torch
from vllm.logger import logger
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState, _postprocess_recoverssm_align_kernel

from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMMetadata,
    AscendGDNRecoverSSMMetadataBuilder,
)
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext


@dataclass(frozen=True)
class GDNCommitJob:
    context: GDNRecoverSSMCommitContext
    indices: torch.Tensor
    offsets: torch.Tensor
    mapping: torch.Tensor | None
    table: torch.Tensor | None
    computed: torch.Tensor | None
    block_size: int | None

    def run(self, accepted: torch.Tensor) -> None:
        self.context.commit(
            accepted, self.indices, self.offsets, self.mapping, self.table, self.computed, self.block_size
        )


def commit_bucket(batch: int, capacity: int) -> int:
    if not 0 < batch <= capacity:
        raise ValueError("GDN commit batch must fit the configured sequence capacity")
    return min(1 << (batch - 1).bit_length(), capacity)


def commit_buckets(capacity: int) -> tuple[int, ...]:
    """Prepare every dispatch bucket, largest first, before serving requests."""
    return tuple(sorted({commit_bucket(n, capacity) for n in range(1, capacity + 1)}, reverse=True))


def startup_gdn_commit_jobs(runner) -> tuple[GDNCommitJob, ...]:
    """Bind the actual target groups, keeping each physical page table separate."""
    jobs = []
    capacity = runner.max_num_reqs
    align = runner.cache_config.mamba_cache_mode == "align"
    seen = set()
    for group_index, groups in enumerate(runner.attn_groups):
        for group in groups:
            builder = group.get_metadata_builder(0)
            if not isinstance(builder, AscendGDNRecoverSSMMetadataBuilder) or id(builder) in seen:
                continue
            seen.add(id(builder))
            reference = builder._checkpoint_indices
            indices = torch.empty_strided(
                (capacity,), reference.stride(), dtype=reference.dtype, device=runner.device
            ).zero_()
            table = runner.block_tables.block_tables[group_index].gpu
            jobs.append(
                GDNCommitJob(
                    builder._get_context(),
                    indices,
                    torch.zeros(capacity + 1, dtype=torch.int32, device=runner.device),
                    None,
                    torch.zeros_like(table[:capacity]) if align else None,
                    torch.zeros(capacity, dtype=torch.int32, device=runner.device) if align else None,
                    builder.kv_cache_spec.block_size if align else None,
                )
            )
    return tuple(jobs)


class GDNCommitGraph:
    """One replay launch for all groups, with graph-stable metadata buffers."""

    def __init__(self, jobs: tuple[GDNCommitJob, ...], accepted: torch.Tensor, bucket: int):
        self.capacity = min(job.context.commit_plan.capacity for job in jobs)
        self.accepted = torch.zeros(self.capacity, dtype=accepted.dtype, device=accepted.device)
        staged = []
        for job in jobs:

            def zeros(shape, reference):
                return torch.zeros(shape, dtype=reference.dtype, device=reference.device)

            staged.append(
                replace(
                    job,
                    indices=zeros((bucket,), job.indices),
                    offsets=zeros((bucket + 1,), job.offsets),
                    mapping=zeros((bucket,), job.indices),
                    table=(zeros((self.capacity, job.table.shape[1]), job.table) if job.table is not None else None),
                    computed=(zeros((self.capacity,), job.computed) if job.computed is not None else None),
                )
            )
        self.identity = torch.arange(bucket, dtype=jobs[0].indices.dtype, device=accepted.device)
        self.jobs = tuple(staged)
        self.graph: Any = None

    def run(self) -> None:
        for job in self.jobs:
            job.run(self.accepted)

    def capture(self, stream) -> None:
        # Warm/JIT and capture use NULL pages and zero query lengths. Running
        # either against real accepted records would apply the transition twice.
        self.run()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            self.run()

    def update(self, jobs: tuple[GDNCommitJob, ...], accepted: torch.Tensor) -> None:
        if accepted.ndim != 1 or accepted.numel() > self.capacity:
            raise ValueError("GDN sampled counts exceed graph capacity")
        self.accepted.zero_()
        self.accepted[: accepted.numel()].copy_(accepted)
        for source, target in zip(jobs, self.jobs):
            batch = source.indices.numel()
            if source.indices.ndim != 1 or source.offsets.shape != (batch + 1,):
                raise ValueError("GDN group indices and query offsets have incompatible shapes")
            if source.mapping is None and accepted.numel() < batch:
                raise ValueError("GDN sampled counts do not cover the group")
            if source.mapping is not None and (source.mapping.ndim != 1 or source.mapping.numel() < batch):
                raise ValueError("GDN sampler mapping does not cover the group")
            if source.indices.numel() > target.indices.numel():
                raise ValueError("GDN group exceeds graph bucket")
            if source.table is not None and (
                source.computed is None
                or source.table.shape[0] < accepted.numel()
                or source.computed.numel() < accepted.numel()
            ):
                raise ValueError("GDN align metadata does not cover the sampler rows")
            target.indices.zero_()
            target.indices[:batch].copy_(source.indices)
            target.offsets[: batch + 1].copy_(source.offsets)
            target.offsets[batch + 1 :].copy_(source.offsets[-1:].expand(target.offsets.numel() - batch - 1))
            target.mapping.zero_()
            target.mapping[:batch].copy_(
                source.mapping[:batch] if source.mapping is not None else self.identity[:batch]
            )
            if source.table is not None:
                target.table.zero_()
                target.computed.zero_()
                target.table[: accepted.numel()].copy_(source.table[: accepted.numel()])
                target.computed[: accepted.numel()].copy_(source.computed[: accepted.numel()])

    def replay(self) -> None:
        self.graph.replay()


class GDNCommitExecutor:
    """Startup-only capture and same-stream replay, owned by one worker."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.graphs: dict[tuple, GDNCommitGraph] = {}

    def submit(self, jobs: tuple[GDNCommitJob, ...], accepted: torch.Tensor) -> None:
        if not jobs:
            return
        graph = self.graphs.get(self._graph_key(jobs, accepted))
        if graph is None:
            # A different context/subset or metadata layout must never start a
            # device-wide synchronize/capture in a live request. Keep the same
            # provider and stream, and let startup diagnostics expose the miss.
            logger.warning_once("GDN recovery graph was not prepared at startup; using eager recovery")
            for job in jobs:
                job.run(accepted)
            return
        graph.update(jobs, accepted)
        graph.replay()

    def _graph_key(self, jobs: tuple[GDNCommitJob, ...], accepted: torch.Tensor, bucket: int | None = None):
        capacity = min(self.capacity, *(job.context.commit_plan.capacity for job in jobs))
        if bucket is None:
            bucket = commit_bucket(max(job.indices.numel() for job in jobs), capacity)
        # Contexts own immutable cache pointers. Values and source buffer
        # addresses vary per step, and are copied into stable graph inputs.
        return (
            tuple(id(job.context) for job in jobs),
            bucket,
            accepted.dtype,
            tuple(
                (
                    job.indices.dtype,
                    job.offsets.dtype,
                    None if job.table is None else job.table.shape[1],
                    None if job.table is None else job.table.dtype,
                    job.block_size,
                )
                for job in jobs
            ),
        )

    def prepare(self, jobs: tuple[GDNCommitJob, ...]) -> None:
        if not jobs:
            raise ValueError("Recovery capture needs at least one GDN group")
        self.close()
        capacity = min(self.capacity, *(job.context.commit_plan.capacity for job in jobs))
        accepted = torch.zeros(capacity, dtype=torch.int32, device=jobs[0].indices.device)
        for bucket in commit_buckets(capacity):
            graph = GDNCommitGraph(jobs, accepted, bucket)
            graph.capture(torch.npu.current_stream())
            self.graphs[self._graph_key(jobs, accepted, bucket)] = graph
        torch.npu.synchronize()

    def close(self) -> None:
        if self.graphs:
            # Startup/rebind/shutdown only, never the request-path fallback.
            torch.npu.synchronize()
            self.graphs.clear()


class QwenGDNRecoverSSMState(RecoverSSMState):
    """Keep upstream recording, but submit all GDN groups as one transition."""

    def __init__(self, executor: GDNCommitExecutor):
        super().__init__()
        self.executor = executor

    def commit_step(self, num_sampled, idx_mapping, *, state_indices, num_accepted_tokens):
        step = self._step
        if (
            isinstance(num_sampled, int)
            or not step
            or not all(isinstance(meta, AscendGDNRecoverSSMMetadata) for meta in step)
        ):
            return super().commit_step(
                num_sampled, idx_mapping, state_indices=state_indices, num_accepted_tokens=num_accepted_tokens
            )
        self._step = None
        jobs = []
        for meta in step:
            commit = meta.recoverssm_commit
            if commit is None or not meta.num_spec_decodes:
                continue
            assert meta.recoverssm_context is not None
            jobs.append(
                GDNCommitJob(
                    meta.recoverssm_context,
                    commit.state_indices[: meta.num_spec_decodes, 0],
                    commit.query_start_loc[: meta.num_spec_decodes + 1],
                    commit.request_indices,
                    commit.block_table,
                    commit.num_computed_tokens,
                    commit.block_size,
                )
            )
        self.executor.submit(tuple(jobs), num_sampled)
        # Same-stream commit precedes align bookkeeping and subsequent MTP.
        for meta in step:
            commit = meta.recoverssm_commit
            if commit is None or commit.block_table is None:
                continue
            assert state_indices is not None
            _postprocess_recoverssm_align_kernel[(meta.num_spec_decodes,)](
                idx_mapping,
                num_sampled,
                commit.request_indices,
                commit.num_computed_tokens,
                state_indices,
                num_accepted_tokens,
                MAMBA_BLOCK_SIZE=commit.block_size,
                BLOCK_TABLE_WIDTH=commit.block_table.shape[1],
            )


def _executor(runner):
    state = getattr(getattr(runner, "model_state", None), "recoverssm", None)
    return state.executor if isinstance(state, QwenGDNRecoverSSMState) else None


def reserve_gdn_recovery_memory(runner, available: int) -> int:
    reserve = profile_gdn_recovery_memory(runner)
    if reserve >= available:
        raise ValueError("Recovery graphs exceed the available cache budget")
    return available - reserve


@torch.inference_mode()
def profile_gdn_recovery_memory(runner) -> int:
    """Measure recovery's startup footprint before allocating the real KV pool."""
    if not runner.ascend_config.gdn_recoverssm_execution_config.capture_commit:
        return 0
    if hasattr(runner, "gdn_recovery_graph_memory_bytes"):
        return runner.gdn_recovery_graph_memory_bytes
    # Reuse upstream cache planning and teardown, but run ONLY recovery on
    # NULL pages. No target/draft forward or KV transfer is needed here.
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
    from vllm.v1.worker.gpu.cudagraph_utils import _teardown_profiling_state

    from vllm_ascend.compilation.acl_graph import temporary_graph_params

    builder = get_kv_cache_config_builder(runner.vllm_config)
    groups = get_kv_cache_groups_from_builder(builder, runner.vllm_config, runner.get_kv_cache_spec())
    minimal = builder.get_kv_cache_config_from_groups(runner.vllm_config, groups, num_blocks=1)
    torch.npu.synchronize()
    torch.npu.empty_cache()
    free_before = torch.npu.mem_get_info()[0]
    with temporary_graph_params():
        try:
            runner.initialize_kv_cache(minimal, is_profiling=True)
            runner.cache_config.num_gpu_blocks = minimal.num_blocks
            graph_bytes = capture_gdn_recovery_graphs(runner, profile_only=True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            # Includes temporary NULL-page/context metadata, conservatively,
            # as well as graph-private and non-Torch allocations.
            measured = max(graph_bytes, free_before - torch.npu.mem_get_info()[0], 0)
        finally:
            try:
                if (executor := _executor(runner)) is not None:
                    executor.close()
            finally:
                _teardown_profiling_state(runner)
    # Match the worker's existing non-Torch estimation safety allowance.
    # Deduct it BEFORE KV allocation; do not silently waive a later excess.
    # The second capture runs with a different allocator/ACL/HCCL state.
    recovery_graph_safety_margin = 150 * (1 << 20)
    reserve = measured + recovery_graph_safety_margin
    runner.gdn_recovery_graph_memory_bytes = reserve
    logger.info(
        "Reserved %d bytes for startup GDN recovery graphs before KV allocation (measured=%d, safety_margin=%d)",
        reserve,
        measured,
        recovery_graph_safety_margin,
    )
    return reserve


@torch.inference_mode()
def capture_gdn_recovery_graphs(runner, *, profile_only: bool = False) -> int:
    """Capture bound groups after target/draft warmup, before serving."""
    if not runner.ascend_config.gdn_recoverssm_execution_config.capture_commit:
        return 0
    reserve = getattr(runner, "gdn_recovery_graph_memory_bytes", None)
    if not profile_only and reserve is None:
        raise RuntimeError("GDN graph memory must be profiled before allocating the KV cache")
    executor = _executor(runner)
    if executor is None:
        raise RuntimeError("GDN graph capture requires a bound RecoverSSM executor")
    torch.npu.synchronize()
    torch.npu.empty_cache()
    free_before = torch.npu.mem_get_info()[0]
    allocated_before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    jobs = startup_gdn_commit_jobs(runner)
    if not jobs:
        raise RuntimeError("GDN graph capture requires target GDN cache groups")
    executor.prepare(jobs)
    torch.npu.synchronize()
    torch.npu.empty_cache()
    used = max(
        free_before - torch.npu.mem_get_info()[0],
        torch.npu.max_memory_allocated() - allocated_before,
        0,
    )
    if not profile_only and used > reserve:
        raise RuntimeError(f"GDN recovery graphs used {used} bytes, exceeding the profiled reserve of {reserve}")
    return used
