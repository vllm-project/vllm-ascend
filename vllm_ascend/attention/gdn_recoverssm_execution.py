# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned scheduling of the accepted GDN transition, after sampling.

Cache pages stay in their original pools. Only request metadata is staged for
graph replay; different groups keep their own page indices and destinations.
"""

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import torch
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.attention.backends.recoverssm_metadata import RecoverSSMMetadata
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

from vllm_ascend.attention.gdn_recoverssm_backend import uses_tilelang_gdn_recovery
from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMMetadata,
    AscendGDNRecoverSSMMetadataBuilder,
)
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.ops.tilelang.gdn_recoverssm.metadata import (
    postprocess_align,
    stage_commit_metadata,
    warmup_align_metadata,
)
from vllm_ascend.utils import get_mamba_cache_mode

RECOVERY_GRAPH_SAFETY_MARGIN = 150 * (1 << 20)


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
    if batch <= 32 or batch > 384:
        return min(1 << (batch - 1).bit_length(), capacity)
    step = 16 if batch <= 64 else 32
    return min(((batch + step - 1) // step) * step, capacity)


def commit_buckets(capacity: int) -> tuple[int, ...]:
    """Prepare every dispatch bucket, largest first, before serving requests."""
    return tuple(sorted({commit_bucket(n, capacity) for n in range(1, capacity + 1)}, reverse=True))


def startup_gdn_commit_jobs(runner) -> tuple[GDNCommitJob, ...]:
    """Bind the actual target groups, keeping each physical page table separate."""
    jobs = []
    capacity = runner.max_num_reqs
    align = get_mamba_cache_mode(runner.cache_config) == "align"
    seen = set()
    for group_index, groups in enumerate(runner.attn_groups):
        for group in groups:
            builder = group.get_metadata_builder(0)
            if not isinstance(builder, AscendGDNRecoverSSMMetadataBuilder) or id(builder) in seen:
                continue
            seen.add(id(builder))
            reference = getattr(builder, "_checkpoint_indices", builder.spec_state_indices_tensor[:, 0])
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
        self.jobs = tuple(staged)
        self.graph: Any = None

    def run(self) -> None:
        for job in self.jobs:
            job.run(self.accepted)

    def capture(self, stream) -> None:
        # Warm/JIT and capture use NULL pages and zero query lengths. Running
        # either against real accepted records would apply the transition twice.
        # torch-npu forbids capture on the default stream. This temporary
        # startup stream does not change synchronous caller-stream replay.
        capture_stream = torch.npu.Stream(device=self.accepted.device)
        capture_stream.wait_stream(stream)
        with torch.npu.stream(capture_stream):
            self.run()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=capture_stream):
                self.run()
        stream.wait_stream(capture_stream)

    def update(self, jobs: tuple[GDNCommitJob, ...], accepted: torch.Tensor) -> None:
        if accepted.ndim != 1 or accepted.numel() > self.capacity:
            raise ValueError("GDN sampled counts exceed graph capacity")
        for group_index, (source, target) in enumerate(zip(jobs, self.jobs)):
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
            assert target.mapping is not None
            stage_commit_metadata(
                accepted,
                source.indices,
                source.offsets,
                source.mapping,
                source.table,
                source.computed,
                self.accepted,
                target.indices,
                target.offsets,
                target.mapping,
                target.table,
                target.computed,
                copy_accepted=group_index == 0,
            )

    def replay(self) -> None:
        self.graph.replay()


class GDNCommitGraphRunner:
    """Synchronous recovery and startup-only capture on the caller stream."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.graphs: dict[tuple, GDNCommitGraph] = {}

    def run(self, jobs: tuple[GDNCommitJob, ...], accepted: torch.Tensor) -> None:
        if not jobs:
            return
        graph = self.graphs.get(self._graph_key(jobs, accepted))
        if graph is None:
            # A different context/subset or metadata layout must never start a
            # device-wide synchronize/capture in a live request. Keep the same
            # provider and stream, and let startup diagnostics expose the miss.
            if self.graphs:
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
        """Warm staging and capture every bucket on NULL pages at startup only."""
        if not jobs:
            return
        capacity = min(self.capacity, *(job.context.commit_plan.capacity for job in jobs))
        stream = torch.npu.current_stream()
        device = jobs[0].indices.device
        accepted = torch.zeros(capacity, dtype=torch.int32, device=device)

        def null_buffer(reference, shape):
            return torch.empty_strided(shape, reference.stride(), dtype=reference.dtype, device=device).zero_()

        for bucket in commit_buckets(capacity):
            key = self._graph_key(jobs, accepted, bucket)
            if key in self.graphs:
                continue
            graph = GDNCommitGraph(jobs, accepted, bucket)
            bound = tuple(
                replace(
                    target,
                    indices=null_buffer(source.indices, (bucket,)),
                    offsets=null_buffer(source.offsets, (bucket + 1,)),
                    mapping=None,
                    table=null_buffer(source.table, (capacity, source.table.shape[1]))
                    if source.table is not None
                    else None,
                    computed=null_buffer(source.computed, (capacity,)) if source.computed is not None else None,
                )
                for source, target in zip(jobs, graph.jobs)
            )
            graph.update(bound, accepted)
            graph.update(
                tuple(replace(job, mapping=torch.zeros_like(target.mapping)) for job, target in zip(bound, graph.jobs)),
                accepted,
            )
            graph.capture(stream)
            self.graphs[key] = graph
        logger.info("Prepared %d GDN recovery graphs before serving requests", len(self.graphs))

    def close(self) -> None:
        self.graphs.clear()


class AscendGDNRecoverSSMState(RecoverSSMState):
    """Keep upstream recording, but submit all GDN groups as one transition."""

    _step: tuple[RecoverSSMMetadata, ...] | None

    def __init__(self, runner: GDNCommitGraphRunner):
        super().__init__()
        self.runner = runner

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
        self.runner.run(tuple(jobs), num_sampled)
        # Recovery and running-column bookkeeping share the caller stream,
        # preserving the inherited boundary-copy ordering.
        for meta in step:
            commit = meta.recoverssm_commit
            if commit is None or commit.block_table is None:
                continue
            assert state_indices is not None
            assert commit.num_computed_tokens is not None and commit.block_size is not None
            postprocess_align(
                idx_mapping,
                num_sampled,
                commit.request_indices,
                commit.num_computed_tokens,
                state_indices,
                num_accepted_tokens,
                count=meta.num_spec_decodes,
                block_size=commit.block_size,
                width=commit.block_table.shape[1],
            )

    def close(self) -> None:
        self._step = None
        self.runner.close()
        super_close = getattr(super(), "close", None)
        if callable(super_close):
            super_close()


def should_capture_gdn_recovery_graphs(config) -> bool:
    if not uses_tilelang_gdn_recovery(config):
        return False
    if config.model_config.enforce_eager or config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
        return False
    parallel = config.parallel_config
    return all(
        getattr(parallel, name) == 1
        for name in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size")
    )


def _graph_runner(runner):
    state = getattr(getattr(runner, "model_state", None), "recoverssm", None)
    return state.runner if isinstance(state, AscendGDNRecoverSSMState) else None


def close_gdn_recovery_graphs(runner) -> None:
    graph_runner = _graph_runner(runner)
    if graph_runner is not None:
        graph_runner.close()


def _build_profiling_gdn_commit_jobs(runner) -> tuple[GDNCommitJob, ...]:
    """Build isolated 1-page commit jobs for all target GDN groups without initializing KV pools."""
    builder = get_kv_cache_config_builder(runner.vllm_config)
    groups = get_kv_cache_groups_from_builder(builder, runner.vllm_config, runner.get_kv_cache_layer_configs())
    forward_ctx = runner.vllm_config.compilation_config.static_forward_context
    spec_query_len = runner.vllm_config.speculative_config.num_speculative_tokens + 1
    capacity = runner.max_num_reqs
    align = get_mamba_cache_mode(runner.cache_config) == "align"
    max_model_len = runner.model_config.max_model_len

    jobs: list[GDNCommitJob] = []
    for group in groups:
        layer_entries = [
            (name, forward_ctx[name])
            for name in group.layer_names
            if name in forward_ctx and getattr(forward_ctx[name], "use_gdn_recoverssm", False)
        ]
        if not layer_entries:
            continue
        layers = [layer for _, layer in layer_entries]
        bind_commit = getattr(layers[0], "_gdn_recoverssm_bind_commit", None)
        specs_by_layer = getattr(group, "kv_cache_specs", None)
        first_spec = specs_by_layer[layer_entries[0][0]] if specs_by_layer is not None else group.kv_cache_spec
        if len(first_spec.shapes) != 3 or len(first_spec.dtypes) != 3:
            continue
        dummy_layers = [
            SimpleNamespace(
                kv_cache=tuple(
                    torch.zeros((1, *shape), dtype=dtype, device=runner.device)
                    for shape, dtype in zip(
                        (specs_by_layer[name] if specs_by_layer is not None else first_spec).shapes,
                        (specs_by_layer[name] if specs_by_layer is not None else first_spec).dtypes,
                    )
                ),
                num_k_heads=layer.num_k_heads,
                tp_size=layer.tp_size,
            )
            for name, layer in layer_entries
        ]
        ctx = GDNRecoverSSMCommitContext.create(
            dummy_layers,
            spec_query_len=spec_query_len,
            max_num_reqs=capacity,
            bind_commit=bind_commit,
        )
        block_size = getattr(group, "block_size", None) or first_spec.block_size
        width = math.ceil(max_model_len / block_size) if align else 0
        jobs.append(
            GDNCommitJob(
                ctx,
                torch.zeros(capacity, dtype=torch.int32, device=runner.device),
                torch.zeros(capacity + 1, dtype=torch.int32, device=runner.device),
                None,
                torch.zeros((capacity, width), dtype=torch.int32, device=runner.device) if align else None,
                torch.zeros(capacity, dtype=torch.int32, device=runner.device) if align else None,
                block_size if align else None,
            )
        )
    return tuple(jobs)


@torch.inference_mode()
def profile_gdn_recovery_memory(runner) -> int:
    """Measure recovery's startup footprint before allocating the real KV pool."""
    if not should_capture_gdn_recovery_graphs(runner.vllm_config):
        return 0
    if hasattr(runner, "gdn_recovery_graph_memory_bytes"):
        return runner.gdn_recovery_graph_memory_bytes

    torch.npu.synchronize()
    torch.npu.empty_cache()
    free_before = torch.npu.mem_get_info()[0]
    allocated_before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()

    jobs = _build_profiling_gdn_commit_jobs(runner)
    if not jobs:
        raise RuntimeError("GDN graph profiling requires target GDN cache groups")

    temp_executor = GDNCommitGraphRunner(runner.max_num_reqs)
    try:
        for job in jobs:
            if job.table is not None:
                assert job.computed is not None and job.block_size is not None
                temp_state_indices = torch.zeros(runner.max_num_reqs, dtype=torch.int32, device=runner.device)
                temp_num_accepted = torch.ones(runner.max_num_reqs, dtype=torch.int32, device=runner.device)
                warmup_align_metadata(
                    job.computed,
                    temp_state_indices,
                    temp_num_accepted,
                    block_size=job.block_size,
                    width=job.table.shape[1],
                )
        temp_executor.prepare(jobs)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        measured = max(
            free_before - torch.npu.mem_get_info()[0],
            torch.npu.max_memory_allocated() - allocated_before,
            0,
        )
    finally:
        temp_executor.close()
        del temp_executor
        del jobs
        torch.npu.synchronize()
        torch.npu.empty_cache()

    recovery_graph_safety_margin = RECOVERY_GRAPH_SAFETY_MARGIN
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
    if not should_capture_gdn_recovery_graphs(runner.vllm_config):
        return 0
    reserve = getattr(runner, "gdn_recovery_graph_memory_bytes", None)
    if not profile_only and reserve is None:
        raise RuntimeError("GDN graph memory must be profiled before allocating the KV cache")
    executor = _graph_runner(runner)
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
    for job in jobs:
        if job.table is not None:
            assert job.computed is not None and job.block_size is not None
            warmup_align_metadata(
                job.computed,
                runner.model_state._mamba_state_idx_gpu,
                runner.model_state.num_accepted_tokens_gpu,
                block_size=job.block_size,
                width=job.table.shape[1],
            )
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


def reserve_gdn_recovery_memory(worker, available_bytes: int) -> int:
    if not should_capture_gdn_recovery_graphs(worker.vllm_config):
        return available_bytes
    with set_current_vllm_config(worker.vllm_config):
        reserve = profile_gdn_recovery_memory(worker.model_runner)
    worker.gdn_recovery_graph_memory_bytes = reserve
    if reserve >= available_bytes:
        raise ValueError(f"GDN graph reserve ({reserve} bytes) leaves no KV cache budget ({available_bytes} bytes)")
    return available_bytes - reserve
