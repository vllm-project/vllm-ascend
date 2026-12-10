# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduling, ownership and graph metadata contracts; no NPU execution."""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn_recoverssm_execution as execution
from vllm_ascend.attention import recoverssm_gdn as binding
from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMCommitMetadata, AscendGDNRecoverSSMMetadata
from vllm_ascend.compilation import acl_graph
from vllm_ascend.worker.v2 import model_runner as runner_module


def job(indices=None, *, align=False, context=None):
    return execution.GDNCommitJob(
        context=cast(binding.GDNRecoverSSMCommitContext, context or NS(commit=Mock(), commit_plan=NS(capacity=8))),
        indices=indices if indices is not None else torch.tensor([1, 2, 3], dtype=torch.int32),
        offsets=torch.tensor([0, 4, 8, 12], dtype=torch.int32),
        mapping=None,
        table=torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32) if align else None,
        computed=torch.tensor([7, 15, 23], dtype=torch.int32) if align else None,
        block_size=8 if align else None,
    )


@pytest.mark.parametrize(
    "batch,capacity,expected",
    [
        (1, 192, 1),
        (3, 192, 4),
        (40, 384, 48),
        (96, 384, 96),
        (125, 192, 128),
        (129, 384, 160),
        (160, 192, 160),
        (171, 192, 192),
    ],
)
def test_bounded_graph_buckets(batch, capacity, expected):
    assert execution.commit_bucket(batch, capacity) == expected
    buckets = execution.commit_buckets(capacity)
    assert buckets[0] == capacity and expected in buckets


def test_capture_warmup_uses_non_default_stream_and_zero_indices(monkeypatch):
    source = job()
    calls = []
    source.context.commit.side_effect = lambda accepted, indices, *args: calls.append(indices.clone())
    graph = execution.GDNCommitGraph((source,), torch.tensor([2, 1, 3], dtype=torch.int32), 4)

    @contextmanager
    def capture(*args, **kwargs):
        yield

    caller_stream, capture_stream = Mock(), Mock()
    monkeypatch.setattr(torch.npu, "Stream", Mock(return_value=capture_stream))
    monkeypatch.setattr(torch.npu, "stream", capture)
    monkeypatch.setattr(torch.npu, "NPUGraph", Mock)

    @contextmanager
    def non_default_capture(*args, stream):
        assert stream is capture_stream and stream is not caller_stream
        capture_stream.wait_stream.assert_called_once_with(caller_stream)
        assert len(calls) == 1
        yield

    monkeypatch.setattr(torch.npu, "graph", non_default_capture)
    graph.capture(caller_stream)
    caller_stream.wait_stream.assert_called_once_with(capture_stream)
    assert len(calls) == 2 and all(not indices.count_nonzero() for indices in calls)


def test_state_submits_all_groups_without_losing_their_page_indices():
    executor = NS(run=Mock())
    state = execution.AscendGDNRecoverSSMState(cast(execution.GDNCommitGraphRunner, executor))
    metas = []
    for first in (1, 11, 21):
        meta = AscendGDNRecoverSSMMetadata.__new__(AscendGDNRecoverSSMMetadata)
        meta.num_spec_decodes = 2
        meta.recoverssm_context = cast(binding.GDNRecoverSSMCommitContext, object())
        meta.recoverssm_commit = AscendGDNRecoverSSMCommitMetadata(
            state_indices=torch.tensor([[first], [first + 1]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
            request_indices=None,
            block_table=None,
            num_computed_tokens=None,
            block_size=None,
        )
        metas.append(meta)
    state._step = tuple(metas)
    sampled = torch.tensor([2, 3], dtype=torch.int32)
    state.commit_step(sampled, torch.arange(2), state_indices=None, num_accepted_tokens=torch.ones(2))
    jobs, actual = executor.run.call_args.args
    assert actual is sampled and [j.indices.tolist() for j in jobs] == [[1, 2], [11, 12], [21, 22]]
    assert state._step is None


@pytest.mark.parametrize("align", [False, True])
def test_startup_capture_then_replay_and_eager_fallback(monkeypatch, align):
    stream = object()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.npu, "Stream", Mock(side_effect=AssertionError("unexpected recovery stream")))
    monkeypatch.setattr(torch.npu, "Event", Mock(side_effect=AssertionError("unexpected recovery event")))
    monkeypatch.setattr(execution, "stage_commit_metadata", Mock())
    captures = []

    def fake_capture(graph, capture_stream):
        assert capture_stream is stream
        graph.graph = NS(replay=Mock())
        captures.append(graph)

    monkeypatch.setattr(execution.GDNCommitGraph, "capture", fake_capture)
    runner = execution.GDNCommitGraphRunner(8)
    source = job(align=align)
    runner.prepare((source,))
    assert len(captures) == len(execution.commit_buckets(8))

    runner.run((source,), torch.ones(3, dtype=torch.int32))
    assert sum(g.graph.replay.call_count for g in captures) == 1
    source.context.commit.assert_not_called()

    # Signature miss (int64) falls back to eager without online capture.
    runner.run((source,), torch.ones(3, dtype=torch.int64))
    assert len(captures) == len(execution.commit_buckets(8))
    source.context.commit.assert_called_once()
    runner.close()
    assert not runner.graphs


def test_worker_deducts_measured_reserve_and_rejects_exhausted_budget(monkeypatch):
    worker = NS(vllm_config=None, model_runner=object())
    monkeypatch.setattr(execution, "should_capture_gdn_recovery_graphs", lambda _: True)
    probe = Mock(return_value=30)
    monkeypatch.setattr(execution, "profile_gdn_recovery_memory", probe)
    assert execution.reserve_gdn_recovery_memory(worker, 100) == 70
    with pytest.raises(ValueError, match="leaves no KV cache"):
        execution.reserve_gdn_recovery_memory(worker, 30)
    monkeypatch.setattr(execution, "should_capture_gdn_recovery_graphs", lambda _: False)
    assert execution.reserve_gdn_recovery_memory(worker, 100) == 100


@pytest.mark.parametrize("fails", [False, True])
def test_memory_probe_cleans_temporary_context(monkeypatch, fails):
    runner = runner_module.NPUModelRunner.__new__(runner_module.NPUModelRunner)
    runner.vllm_config = NS(
        cache_config=NS(block_size=1024, mamba_cache_mode="none"),
        scheduler_config=NS(max_num_seqs=8),
    )
    runner.cache_config = runner.vllm_config.cache_config
    runner.max_num_reqs = 8
    runner.device = torch.device("cpu")
    runner.attn_groups = []
    runner.model_state = NS(recoverssm=None)
    monkeypatch.setattr(execution, "should_capture_gdn_recovery_graphs", lambda _: True)
    monkeypatch.setattr(torch.npu, "synchronize", Mock())
    monkeypatch.setattr(torch.npu, "empty_cache", Mock())
    monkeypatch.setattr(torch.npu, "reset_peak_memory_stats", Mock())
    free = [(500, 1000), (440, 1000)]
    monkeypatch.setattr(torch.npu, "mem_get_info", Mock(side_effect=free))
    monkeypatch.setattr(torch.npu, "memory_allocated", Mock(return_value=100))
    monkeypatch.setattr(torch.npu, "max_memory_allocated", Mock(return_value=130))
    executor = NS(
        prepare=Mock(side_effect=RuntimeError("capture failed") if fails else None),
        close=Mock(),
        graphs={"k": object()},
    )
    monkeypatch.setattr(execution, "GDNCommitGraphRunner", lambda capacity: executor)
    monkeypatch.setattr(execution, "_build_profiling_gdn_commit_jobs", lambda _: (job(),))

    before_params = acl_graph.get_graph_params()
    if fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            execution.profile_gdn_recovery_memory(runner)
    else:
        assert execution.profile_gdn_recovery_memory(runner) == 60 + execution.RECOVERY_GRAPH_SAFETY_MARGIN
    assert acl_graph.get_graph_params() is before_params
    executor.close.assert_called_once()


@pytest.mark.parametrize(
    "disabled",
    ["draft", "eager", "no_graph", "no_spec", "no_recovery", "pp", "pcp", "dcp", "hardware"],
)
def test_capture_policy_uses_existing_flags(monkeypatch, disabled):
    from vllm_ascend.attention import gdn_recoverssm_backend as backend
    from vllm_ascend.device.hardware_profile import HardwareCapability

    vc = NS(
        model_config=NS(enforce_eager=False),
        cache_config=NS(use_replayssm=True),
        speculative_config=NS(num_speculative_tokens=3),
        compilation_config=NS(cudagraph_mode=execution.CUDAGraphMode.FULL),
        parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    supported = {HardwareCapability.TILELANG_GDN_RECOVERSSM}
    profile = NS(supports=lambda cap: cap in supported)
    monkeypatch.setattr(backend, "get_current_hardware_profile", lambda: profile)
    assert execution.should_capture_gdn_recovery_graphs(vc)
    if disabled == "draft":
        vc.speculative_config.draft_model_config = vc.model_config
    elif disabled == "eager":
        vc.model_config.enforce_eager = True
    elif disabled == "no_graph":
        vc.compilation_config.cudagraph_mode = execution.CUDAGraphMode.NONE
    elif disabled == "no_spec":
        vc.speculative_config = None
    elif disabled == "hardware":
        supported.clear()
    elif disabled == "no_recovery":
        vc.cache_config.use_replayssm = False
    else:
        setattr(
            vc.parallel_config,
            {
                "pp": "pipeline_parallel_size",
                "pcp": "prefill_context_parallel_size",
                "dcp": "decode_context_parallel_size",
            }[disabled],
            2,
        )
    assert not execution.should_capture_gdn_recovery_graphs(vc)


def test_extra_graph_hooks_isolate_qwen4_model_state_from_mamba_hybrid(monkeypatch):
    from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

    from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    reserve_mock = Mock(return_value=1234)
    capture_mock = Mock(return_value=7)
    monkeypatch.setattr(execution, "reserve_gdn_recovery_memory", reserve_mock)
    monkeypatch.setattr(execution, "capture_gdn_recovery_graphs", capture_mock)

    qwen4_state = AscendQwen4ExpModelState.__new__(AscendQwen4ExpModelState)
    runner = NS(close=Mock())
    qwen4_state.recoverssm = execution.AscendGDNRecoverSSMState(cast(execution.GDNCommitGraphRunner, runner))
    assert qwen4_state.reserve_extra_graph_memory(object(), 4096) == 1234
    assert qwen4_state.capture_extra_graphs(object()) == 7
    qwen4_state.close_extra_graphs()
    runner.close.assert_called_once()

    hybrid_state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    hybrid_state.recoverssm = RecoverSSMState()
    assert hybrid_state.reserve_extra_graph_memory(object(), 4096) == 4096
    assert hybrid_state.capture_extra_graphs(object()) == 0
    assert hybrid_state.close_extra_graphs() is None


def test_plan_exposes_its_contiguous_storage():
    plan = binding.GDNRecoverSSMCommitPlan.allocate(8, torch.device("cpu"))
    assert plan.storage.shape == (6, 8) and plan.storage.is_contiguous()
    assert plan.commit_lens.data_ptr() == plan.storage.data_ptr()


@pytest.mark.parametrize("graph_enabled", [False, True])
def test_native_recovery_keeps_align_bookkeeping_after_commit(monkeypatch, graph_enabled):
    events = []
    source = job(align=True)
    source.context.commit.side_effect = lambda *args, **kwargs: events.append("commit")
    postprocess = Mock(side_effect=lambda *args, **kwargs: events.append("align"))
    monkeypatch.setattr(execution, "postprocess_align", postprocess)
    coordinator = execution.GDNCommitGraphRunner(8)
    if graph_enabled:
        graph = NS(update=lambda *args: None, replay=lambda: events.append("commit"))
        coordinator.graphs[coordinator._graph_key((source,), torch.ones(3, dtype=torch.int32))] = cast(
            execution.GDNCommitGraph, graph
        )
    state = execution.AscendGDNRecoverSSMState(coordinator)
    meta = AscendGDNRecoverSSMMetadata.__new__(AscendGDNRecoverSSMMetadata)
    meta.num_spec_decodes = 3
    meta.recoverssm_context = source.context
    meta.recoverssm_commit = AscendGDNRecoverSSMCommitMetadata(
        source.indices.view(-1, 1), source.offsets, source.mapping, source.table, source.computed, source.block_size
    )
    state._step = (meta,)
    accepted = torch.tensor([1, 2, 3], dtype=torch.int32)
    state.commit_step(
        accepted,
        torch.arange(3),
        state_indices=torch.zeros(3, dtype=torch.int32),
        num_accepted_tokens=torch.ones(3, dtype=torch.int32),
    )
    assert events == ["commit", "align"]
    assert postprocess.call_args.args[1] is accepted
    assert postprocess.call_args.kwargs == {"count": 3, "block_size": 8, "width": 2}


def test_build_profiling_jobs_covers_all_target_gdn_groups_and_align_width(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    def gdn_layer():
        return NS(use_gdn_recoverssm=True, num_k_heads=4, tp_size=2)

    forward_ctx = {
        "gdn.0": gdn_layer(),
        "gdn.1": gdn_layer(),
        "gdn.2": gdn_layer(),
        "ple.0": NS(use_gdn_recoverssm=False),
    }
    conv_shape = (1024, 6) if is_conv_state_dim_first() else (6, 1024)
    kv_spec = NS(
        shapes=(conv_shape, (4, 128, 128), (4, 4, 257)),
        dtypes=(torch.bfloat16, torch.bfloat16, torch.float32),
        block_size=1024,
    )
    groups = [
        NS(layer_names=["gdn.0", "gdn.1"], kv_cache_specs={"gdn.0": kv_spec, "gdn.1": kv_spec}, block_size=1024),
        NS(layer_names=["ple.0"], kv_cache_specs={"ple.0": kv_spec}, block_size=1024),
        NS(layer_names=["gdn.2"], kv_cache_specs={"gdn.2": kv_spec}, block_size=1024),
    ]
    runner = NS(
        vllm_config=NS(
            compilation_config=NS(static_forward_context=forward_ctx),
            speculative_config=NS(num_speculative_tokens=3),
            cache_config=NS(mamba_cache_mode="align"),
        ),
        cache_config=NS(mamba_cache_mode="align"),
        model_config=NS(max_model_len=143360),
        max_num_reqs=8,
        device=torch.device("cpu"),
        get_kv_cache_layer_configs=lambda: {},
    )
    monkeypatch.setattr(execution, "get_kv_cache_config_builder", lambda _: object())
    monkeypatch.setattr(execution, "get_kv_cache_groups_from_builder", lambda *_: groups)
    monkeypatch.setattr(execution, "get_mamba_cache_mode", lambda _: "align")

    jobs = execution._build_profiling_gdn_commit_jobs(runner)
    assert len(jobs) == 2
    assert len(jobs[0].context.layer_caches) == 2
    assert len(jobs[1].context.layer_caches) == 1
    assert jobs[0].table is not None and jobs[0].table.shape == (8, 140)
    assert jobs[0].block_size == 1024

    base_state = AscendModelState.__new__(AscendModelState)
    assert base_state.reserve_extra_graph_memory(None, 4096) == 4096
    assert base_state.capture_extra_graphs(None) == 0
    assert base_state.close_extra_graphs() is None


def test_extra_graph_dispatch_handles_non_ascend_model_states_and_mm_encoder_runner():
    from vllm_ascend.worker.v2.model_states import (
        capture_model_state_extra_graphs,
        close_model_state_extra_graphs,
        reserve_model_state_extra_graph_memory,
    )

    class _NonAscendState:
        """Mimics encoder-only / encoder-decoder / diffusion / 310P states without AscendModelState."""

    for runner in (NS(), NS(model_state=None), NS(model_state=_NonAscendState())):
        worker = NS(model_runner=runner)
        assert reserve_model_state_extra_graph_memory(worker, 8192) == 8192
        assert capture_model_state_extra_graphs(runner) == 0
        assert close_model_state_extra_graphs(runner) is None


def test_recoverssm_state_close_clears_step_and_closes_runner():
    closed = []
    runner = NS(close=lambda: closed.append("runner"))
    state = execution.AscendGDNRecoverSSMState(runner)
    state._step = (object(),)

    state.close()

    assert state._step is None
    assert closed == ["runner"]
