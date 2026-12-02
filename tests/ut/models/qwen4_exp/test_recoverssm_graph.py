# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real staging/lifecycle on CPU; only graph execution is mocked."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import recoverssm_graph as graph
from vllm_ascend.models.qwen4_exp.recoverssm_config import validate_execution_config


def job(capacity=8, batch=3, align=False):
    return graph.GDNCommitJob(
        NS(commit_plan=NS(capacity=capacity), commit=Mock()),
        torch.arange(1, batch + 1, dtype=torch.int32),
        torch.arange(batch + 1, dtype=torch.int32) * 4,
        None,
        torch.arange(capacity * 2, dtype=torch.int32).view(capacity, 2) if align else None,
        torch.arange(capacity, dtype=torch.int32) if align else None,
        1024 if align else None,
    )


@pytest.mark.parametrize("capacity", [1, 7, 8, 160, 192])
def test_buckets_cover_capacity_without_overrun(capacity):
    buckets = graph.commit_buckets(capacity)
    for n in range(1, capacity + 1):
        bucket = graph.commit_bucket(n, capacity)
        assert n <= bucket <= capacity and bucket in buckets


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_groups_keep_independent_pages_and_clear_padding(align, mapped):
    a, b = job(align=align), job(align=align)
    b = replace(b, indices=b.indices + 10)
    if mapped:
        a = replace(a, mapping=torch.tensor([2, 0, 1], dtype=torch.int32))
    counts = torch.tensor([1, 2, 3], dtype=torch.int32)
    replay = graph.GDNCommitGraph((a, b), counts, 4)
    replay.update((a, b), counts)
    torch.testing.assert_close(replay.accepted[:3], counts)
    assert replay.accepted[3:].count_nonzero() == 0
    for original, staged in zip((a, b), replay.jobs):
        torch.testing.assert_close(staged.indices[:3], original.indices)
        assert staged.indices[-1] == 0
        assert staged.mapping[-1] == 0
        assert staged.offsets[-1] == staged.offsets[-2]
        if align:
            torch.testing.assert_close(staged.table[:3], original.table[:3])
            assert staged.table[3:].count_nonzero() == 0
    # A smaller subsequent request must not inherit an accepted count/page.
    small = tuple(replace(x, indices=x.indices[:1], offsets=x.offsets[:2], mapping=None) for x in (a, b))
    replay.update(small, counts[:1])
    assert replay.accepted[1:].count_nonzero() == 0
    assert all(x.indices[1:].count_nonzero() == 0 for x in replay.jobs)


def test_cold_signature_falls_back_without_capture_or_sync(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("request-path NPU API"))
    monkeypatch.setattr(torch, "npu", forbidden, raising=False)
    jobs = (job(),)
    counts = torch.ones(3, dtype=torch.int32)
    executor = graph.GDNCommitGraphs(8)
    executor.submit(jobs, counts)
    jobs[0].context.commit.assert_called_once()
    assert not executor.graphs
    forbidden.assert_not_called()


def test_startup_capture_replay_and_rebinding(monkeypatch):
    captures = []

    def new_graph():
        handle = NS(replay=Mock())
        captures.append(handle)
        return handle

    npu = NS(
        synchronize=Mock(), current_stream=lambda: "current", NPUGraph=new_graph, graph=lambda *a, **k: nullcontext()
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    jobs = (job(), job())
    executor = graph.GDNCommitGraphs(8)
    executor.prepare(jobs)
    assert len(captures) == 4  # int32 only, buckets 8/4/2/1
    counts = torch.ones(3, dtype=torch.int32)
    executor.submit(jobs, counts)
    assert sum(x.replay.call_count for x in captures) == 1
    # The same shape with new page owners cannot replay stale pointers.
    new_jobs = (job(), job())
    executor.submit(new_jobs, counts)
    assert sum(x.replay.call_count for x in captures) == 1
    executor.prepare(new_jobs)
    assert len(executor.graphs) == 4
    assert all(key[0] == tuple(id(j.context) for j in new_jobs) for key in executor.graphs)
    executor.close()
    assert not executor.graphs


def test_real_capture_requires_budget_and_checks_measured_usage(monkeypatch):
    runner = NS(ascend_config=NS(gdn_recoverssm_execution_config=NS(capture_commit=True)))
    with pytest.raises(RuntimeError, match="profiled before"):
        graph.capture_gdn_recovery_graphs(runner)
    runner.gdn_recovery_graph_memory_bytes = 200
    executor = Mock()
    monkeypatch.setattr(graph, "_executor", lambda _: executor)
    monkeypatch.setattr(graph, "startup_gdn_commit_jobs", lambda _: (job(),))
    npu = NS(
        synchronize=Mock(),
        empty_cache=Mock(),
        mem_get_info=Mock(side_effect=[(1000, 2000), (700, 2000)]),
        memory_allocated=lambda: 100,
        max_memory_allocated=lambda: 200,
        reset_peak_memory_stats=Mock(),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    with pytest.raises(RuntimeError, match="exceeding"):
        graph.capture_gdn_recovery_graphs(runner)
    executor.prepare.assert_called_once()


def test_budget_is_deducted_before_cache_allocation(monkeypatch):
    monkeypatch.setattr(graph, "profile_gdn_recovery_memory", lambda _: 150)
    assert graph.reserve_gdn_recovery_memory(object(), 1000) == 850
    with pytest.raises(ValueError, match="budget"):
        graph.reserve_gdn_recovery_memory(object(), 150)


@pytest.mark.parametrize("backend,capture", [("tilelang", False), ("triton", True)])
def test_next_execution_rejects_other_models_or_disabled_recovery(backend, capture):
    config = NS(model_config=NS(hf_text_config=NS(model_type="qwen3_5_text")), cache_config=NS(use_replayssm=True))
    ascend = NS(gdn_recoverssm_backend=backend, gdn_recoverssm_execution_config=NS(capture_commit=capture))
    with pytest.raises(ValueError, match="Qwen4Exp"):
        validate_execution_config(config, ascend)
    config.model_config.hf_text_config.model_type = "qwen4_exp_text"
    validate_execution_config(config, ascend)
    config.cache_config.use_replayssm = False
    with pytest.raises(ValueError, match="use-replayssm"):
        validate_execution_config(config, ascend)


@pytest.mark.parametrize("fail_capture", [False, True])
def test_profiling_always_releases_null_cache_and_graphs(monkeypatch, fail_capture):
    from vllm.v1.core import kv_cache_config_builder, kv_cache_planning
    from vllm.v1.worker.gpu import cudagraph_utils

    from vllm_ascend.compilation import acl_graph

    minimal = NS(num_blocks=1)
    builder = NS(get_kv_cache_config_from_groups=Mock(return_value=minimal))
    monkeypatch.setattr(kv_cache_config_builder, "get_kv_cache_config_builder", lambda _: builder)
    monkeypatch.setattr(kv_cache_planning, "get_kv_cache_groups_from_builder", lambda *a: [])
    teardown = Mock()
    monkeypatch.setattr(cudagraph_utils, "_teardown_profiling_state", teardown)
    original_registries = (
        acl_graph._graph_params,
        acl_graph._draft_graph_params,
        acl_graph._draft_graph_prefill_params,
    )
    npu = NS(synchronize=Mock(), empty_cache=Mock(), mem_get_info=Mock(side_effect=[(1000, 2000), (800, 2000)]))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    executor = Mock()
    monkeypatch.setattr(graph, "_executor", lambda _: executor)
    capture = Mock(side_effect=RuntimeError("capture failed")) if fail_capture else Mock(return_value=100)
    monkeypatch.setattr(graph, "capture_gdn_recovery_graphs", capture)
    runner = NS(
        ascend_config=NS(gdn_recoverssm_execution_config=NS(capture_commit=True)),
        vllm_config=NS(),
        cache_config=NS(),
        get_kv_cache_spec=lambda: {},
        initialize_kv_cache=Mock(),
    )
    if fail_capture:
        with pytest.raises(RuntimeError, match="capture failed"):
            graph.profile_gdn_recovery_memory(runner)
        assert not hasattr(runner, "gdn_recovery_graph_memory_bytes")
    else:
        reserve = graph.profile_gdn_recovery_memory(runner)
        assert reserve == 200 + 150 * (1 << 20)
        assert graph.profile_gdn_recovery_memory(runner) == reserve
        capture.assert_called_once()
    runner.initialize_kv_cache.assert_called_once_with(minimal, is_profiling=True)
    executor.close.assert_called_once()
    teardown.assert_called_once_with(runner)
    assert (
        acl_graph._graph_params,
        acl_graph._draft_graph_params,
        acl_graph._draft_graph_prefill_params,
    ) == original_registries


def test_execution_config_rejects_removed_experiment_options():
    from pydantic import ValidationError

    from vllm_ascend.ascend_config import GDNRecoverSSMExecutionConfig

    assert not GDNRecoverSSMExecutionConfig().capture_commit
    assert GDNRecoverSSMExecutionConfig(capture_commit="true").capture_commit
    for key in ("async_commit", "merge_groups", "commit_core_limit"):
        with pytest.raises(ValidationError):
            GDNRecoverSSMExecutionConfig(**{key: True})


def test_upstream_receives_profiling_flag_only_for_null_cache(monkeypatch):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    initialize = Mock()
    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache", initialize)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    cache = object()
    runner._initialize_kv_cache_upstream(cache, None, is_profiling=True)
    initialize.assert_called_with(cache, kv_cache_allocation_context=None, is_profiling=True)
    runner._initialize_kv_cache_upstream(cache, None)
    initialize.assert_called_with(cache, kv_cache_allocation_context=None)


def test_same_stream_commit_precedes_align_bookkeeping(monkeypatch):
    events = []
    executor = NS(submit=lambda jobs, counts: events.append(("commit", jobs, counts)))
    state = graph.NextRecoverSSMState(executor)
    source = job(align=True)
    meta = graph.AscendGDNRecoverSSMMetadata.__new__(graph.AscendGDNRecoverSSMMetadata)
    meta.num_spec_decodes = 3
    meta.recoverssm_context = source.context
    meta.recoverssm_commit = NS(
        state_indices=source.indices[:, None],
        query_start_loc=source.offsets,
        request_indices=None,
        block_table=source.table,
        num_computed_tokens=source.computed,
        block_size=1024,
    )
    state._step = (meta,)

    class Postprocess:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: events.append(("postprocess", args, kwargs))

    monkeypatch.setattr(graph, "_postprocess_recoverssm_align_kernel", Postprocess())
    counts = torch.ones(3, dtype=torch.int32)
    state.commit_step(counts, source.indices, state_indices=source.indices, num_accepted_tokens=counts)
    assert [event[0] for event in events] == ["commit", "postprocess"]
    assert events[0][1][0].context is source.context
    assert events[0][2] is counts
    assert state._step is None
