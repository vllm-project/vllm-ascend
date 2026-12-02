# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for opt-in decode-stage shared-expert auxiliary-stream overlap."""

from __future__ import annotations

import dataclasses
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend import ascend_forward_context as fc_module
from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.ascend_forward_context import (
    MoECommType,
    override_mrv2_is_decode_batch,
    resolve_is_decode_batch,
    set_mrv2_is_decode_batch,
)
from vllm_ascend.ops.fused_moe import fused_moe as fused_moe_module
from vllm_ascend.ops.fused_moe import shared_experts as shared_module
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.shared_experts import (
    AscendSharedExperts,
    SharedExpertParallelMode,
)


class _FakeNpuTensor:
    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.device = SimpleNamespace(type="npu")
        self.recorded_streams: list[str] = []

    def record_stream(self, stream):
        self.recorded_streams.append(stream.name)


class _TraceStream:
    def __init__(self, name: str, trace: list[tuple]):
        self.name = name
        self._trace = trace
        self._counter = 0

    def record_event(self):
        self._counter += 1
        evt = f"{self.name}:evt{self._counter}"
        self._trace.append((self.name, "record_event", evt))
        return evt

    def wait_event(self, evt):
        self._trace.append((self.name, "wait_event", evt))

    def wait_stream(self, other):
        self._trace.append((self.name, "wait_stream", other.name))


def _install_fake_npu_streams(monkeypatch, trace: list[tuple], *, capturing: bool = False):
    main = _TraceStream("main", trace)
    aux = _TraceStream("aux", trace)
    current = {"stream": main}

    class _StreamCtx:
        def __init__(self, target):
            self._target = target
            self._prev = None

        def __enter__(self):
            self._prev = current["stream"]
            current["stream"] = self._target
            trace.append((self._target.name, "enter_stream"))
            return self

        def __exit__(self, exc_type, exc, tb):
            trace.append((self._target.name, "exit_stream"))
            current["stream"] = self._prev
            return False

    fake_npu = SimpleNamespace(
        current_stream=lambda: current["stream"],
        stream=lambda target: _StreamCtx(target),
        is_current_stream_capturing=lambda: capturing,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(shared_module, "shared_experts_calculation_stream", lambda: aux)
    return main, aux, current


def _make_shared_experts(
    mode: SharedExpertParallelMode,
    *,
    multistream_overlap: bool = False,
    is_sequence_parallel: bool = False,
    gather_output: bool = False,
    reduce_results: bool = False,
    gate_gather_output: bool = False,
    has_lora_active: bool = False,
):
    experts = AscendSharedExperts.__new__(AscendSharedExperts)
    experts.multistream_overlap = multistream_overlap
    experts.is_sequence_parallel = is_sequence_parallel
    experts.lora_context = object() if has_lora_active else None
    experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(gather_output=gather_output, reduce_results=False),
        down_proj=SimpleNamespace(gather_output=False, reduce_results=reduce_results),
        expert_gate=SimpleNamespace(gather_output=gate_gather_output, reduce_results=False),
    )
    experts.parallel_mode = lambda: mode
    return experts


def test_ascend_config_flag_defaults_false_and_is_typed():
    fields = {f.name: f for f in dataclasses.fields(AscendConfig)}
    field = fields["enable_decode_shared_expert_overlap"]
    assert field.type in (bool, "bool")
    assert field.default is False
    cfg = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig())
    assert cfg.enable_decode_shared_expert_overlap is False
    cfg_on = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(),
        enable_decode_shared_expert_overlap=True,
    )
    assert cfg_on.enable_decode_shared_expert_overlap is True


def test_resolve_is_decode_batch_distinguishes_stages():
    # Pure decode and K=5 speculative verification both have is_prefilling all False.
    decode_meta = SimpleNamespace(is_prefilling=torch.tensor([False, False]), num_actual_reqs=2, num_reqs=4)
    assert resolve_is_decode_batch({"layer.0": decode_meta}) is True

    # 1-token extended prefill, small chunked prefill, and mixed batch all have True in active slice.
    prefill_meta = SimpleNamespace(is_prefilling=torch.tensor([True, False]), num_actual_reqs=1, num_reqs=4)
    assert resolve_is_decode_batch({"layer.0": prefill_meta}) is False

    mixed_meta = SimpleNamespace(is_prefilling=torch.tensor([False, True]), num_actual_reqs=2, num_reqs=4)
    assert resolve_is_decode_batch({"layer.0": mixed_meta}) is False

    # Missing stage info fails closed.
    assert resolve_is_decode_batch(None) is False
    assert resolve_is_decode_batch({"layer.0": SimpleNamespace()}) is False

    # MRv2 ContextVar takes precedence and restores cleanly.
    with override_mrv2_is_decode_batch(None):
        set_mrv2_is_decode_batch(True)
        assert resolve_is_decode_batch(None) is True
        set_mrv2_is_decode_batch(False)
        assert resolve_is_decode_batch({"layer.0": decode_meta}) is False
    assert fc_module.get_mrv2_is_decode_batch() is None


@pytest.mark.parametrize(
    ("mode", "expected_tokens"),
    [
        (SharedExpertParallelMode.TENSOR_PARALLEL, 8),
        (SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY, 8),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, 8),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP, 0),
        (SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL, 0),
    ],
)
def test_decode_overlap_tokens_all_five_parallel_modes(monkeypatch, mode, expected_tokens):
    monkeypatch.setattr(shared_module, "has_lora", lambda ctx: ctx is not None)
    monkeypatch.setattr(shared_module, "_EXTRA_CTX", SimpleNamespace(num_tokens=8))
    experts = _make_shared_experts(
        mode,
        is_sequence_parallel=mode
        in (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP),
    )
    hidden = _FakeNpuTensor((8, 64))
    assert (
        experts.decode_overlap_tokens(
            hidden,
            max_tokens=16,
            is_decode_batch=True,
            moe_comm_type=MoECommType.ALLGATHER,
        )
        == expected_tokens
    )


@pytest.mark.parametrize(
    ("comm_type", "expected"),
    [
        (MoECommType.ALLGATHER, 6),
        (MoECommType.ALLTOALL, 6),
        (MoECommType.MC2, 0),
        (MoECommType.FUSED_MC2, 0),
        (None, 0),
    ],
)
def test_decode_overlap_tokens_explicit_moe_comm_type_gate(monkeypatch, comm_type, expected):
    monkeypatch.setattr(shared_module, "has_lora", lambda ctx: ctx is not None)
    experts = _make_shared_experts(SharedExpertParallelMode.TENSOR_PARALLEL)
    hidden = _FakeNpuTensor((6, 64))
    assert (
        experts.decode_overlap_tokens(
            hidden,
            max_tokens=16,
            is_decode_batch=True,
            moe_comm_type=comm_type,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("kwargs", "hidden_device", "tokens", "max_tokens", "is_decode"),
    [
        # Prefill / mixed batch with matched token count must be rejected.
        ({}, "npu", 6, 16, False),
        # Exceeds decode token limit.
        ({}, "npu", 17, 16, True),
        # Zero tokens.
        ({}, "npu", 0, 16, True),
        # Host tensor.
        ({}, "cpu", 6, 16, True),
        # Global multistream overlap already enabled.
        ({"multistream_overlap": True}, "npu", 6, 16, True),
        # Active LoRA.
        ({"has_lora_active": True}, "npu", 6, 16, True),
        # Projections carrying internal collectives.
        ({"gather_output": True}, "npu", 6, 16, True),
        ({"reduce_results": True}, "npu", 6, 16, True),
        ({"gate_gather_output": True}, "npu", 6, 16, True),
    ],
)
def test_decode_overlap_tokens_rejects_ineligible_cases(
    monkeypatch, kwargs, hidden_device, tokens, max_tokens, is_decode
):
    monkeypatch.setattr(shared_module, "has_lora", lambda ctx: ctx is not None)
    experts = _make_shared_experts(SharedExpertParallelMode.TENSOR_PARALLEL, **kwargs)
    hidden = _FakeNpuTensor((tokens, 64))
    hidden.device = SimpleNamespace(type=hidden_device)
    assert (
        experts.decode_overlap_tokens(
            hidden,
            max_tokens=max_tokens,
            is_decode_batch=is_decode,
            moe_comm_type=MoECommType.ALLGATHER,
        )
        == 0
    )


@pytest.mark.parametrize(
    "mode",
    [
        SharedExpertParallelMode.TENSOR_PARALLEL,
        SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
        SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
    ],
)
@pytest.mark.parametrize("capturing", [False, True])
def test_three_stage_stream_ordering_and_collectives_stay_on_main(monkeypatch, mode, capturing):
    trace: list[tuple] = []
    _, _, current = _install_fake_npu_streams(monkeypatch, trace, capturing=capturing)
    monkeypatch.setattr(shared_module, "has_lora", lambda ctx: False)
    monkeypatch.setattr(
        shared_module,
        "_EXTRA_CTX",
        SimpleNamespace(num_tokens=4, is_decode_batch=True, moe_comm_type=MoECommType.ALLGATHER),
    )
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(num_tokens=4, is_decode_batch=True, moe_comm_type=MoECommType.ALLGATHER),
    )

    shared_out_tensor = _FakeNpuTensor((4, 64))
    prepared_hidden = _FakeNpuTensor((4, 64))
    experts = _make_shared_experts(
        mode,
        is_sequence_parallel=mode is SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
    )
    experts._prepare_execution_input = lambda inp, milestones, m: (
        trace.append((current["stream"].name, "prepare_execution_input", m)) or (prepared_hidden, "dp_meta")
    )
    experts._prepare_gate_up_input = lambda h: trace.append((current["stream"].name, "prepare_gate_up")) or "gu_in"
    experts.enqueue_gate_up_after_router = lambda prep, evt: (
        trace.append((current["stream"].name, "gate_up")) or "submitted"
    )
    experts._finish_shared_mlp = lambda sub, milestones: (
        trace.append((current["stream"].name, "finish_mlp")) or shared_out_tensor
    )
    experts._finalize_local_dp_output = lambda out, meta: (
        trace.append((current["stream"].name, "finalize_local_dp")) or out
    )
    experts._pad_and_reduce_scatter = lambda out: (
        trace.append((current["stream"].name, "pad_and_reduce_scatter")) or out
    )

    runner = AscendMoERunner.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    runner._sequence_parallel_context = lambda: nullcontext()
    runner.ascend_shared_experts = experts
    runner._enable_decode_shared_expert_overlap = True
    runner._decode_shared_expert_token_limit = 16
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.gate = None
    runner.routed_experts = SimpleNamespace(
        forward_impl=lambda **kwargs: trace.append((current["stream"].name, "routed_forward")) or ("routed_out", None)
    )

    hidden = _FakeNpuTensor((4, 64))
    shared_out, routed_out = runner._forward_impl(hidden, router_logits=None, shared_experts_input=None)

    assert shared_out is shared_out_tensor
    assert routed_out == "routed_out"
    # Stage 1 input prep & collectives run strictly on MAIN before aux starts.
    assert trace.index(("main", "prepare_execution_input", mode)) < trace.index(("main", "record_event", "main:evt1"))
    assert trace.index(("main", "record_event", "main:evt1")) < trace.index(("aux", "wait_event", "main:evt1"))
    # Stage 2 pure MLP runs strictly on AUX.
    assert ("aux", "prepare_gate_up") in trace
    assert ("aux", "gate_up") in trace
    assert ("aux", "finish_mlp") in trace
    # Routed runs on MAIN and joins done event before Stage 3 output collectives.
    assert trace.index(("main", "routed_forward")) < trace.index(("main", "wait_event", "aux:evt1"))
    if mode is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
        assert trace.index(("main", "wait_event", "aux:evt1")) < trace.index(("main", "finalize_local_dp"))
    elif mode is SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY:
        assert trace.index(("main", "wait_event", "aux:evt1")) < trace.index(("main", "pad_and_reduce_scatter"))
    else:
        assert ("main", "finalize_local_dp") not in trace
        assert ("main", "pad_and_reduce_scatter") not in trace
    # Capture mode skips record_stream; eager mode records cross-stream tensors.
    assert prepared_hidden.recorded_streams == ([] if capturing else ["aux"])
    assert shared_out_tensor.recorded_streams == ([] if capturing else ["main"])


def test_aux_exception_joins_main_stream_before_reraising(monkeypatch):
    trace: list[tuple] = []
    _install_fake_npu_streams(monkeypatch, trace, capturing=False)
    experts = _make_shared_experts(SharedExpertParallelMode.TENSOR_PARALLEL)
    prepared_hidden = _FakeNpuTensor((4, 64))
    experts._prepare_execution_input = lambda inp, milestones, m: (prepared_hidden, None)
    experts._prepare_gate_up_input = lambda h: (_ for _ in ()).throw(RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        experts.enqueue_decode_overlap(_FakeNpuTensor((4, 64)))

    assert ("main", "wait_stream", "aux") in trace


def test_routed_exception_still_waits_for_aux_done_event(monkeypatch):
    trace: list[tuple] = []
    _install_fake_npu_streams(monkeypatch, trace, capturing=False)
    monkeypatch.setattr(shared_module, "has_lora", lambda ctx: False)
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(num_tokens=4, is_decode_batch=True, moe_comm_type=MoECommType.ALLGATHER),
    )

    experts = _make_shared_experts(SharedExpertParallelMode.TENSOR_PARALLEL)
    experts._prepare_execution_input = lambda inp, milestones, m: (_FakeNpuTensor((4, 64)), None)
    experts._prepare_gate_up_input = lambda h: "gu_in"
    experts.enqueue_gate_up_after_router = lambda prep, evt: "submitted"
    experts._finish_shared_mlp = lambda sub, milestones: _FakeNpuTensor((4, 64))

    runner = AscendMoERunner.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    runner._sequence_parallel_context = lambda: nullcontext()
    runner.ascend_shared_experts = experts
    runner._enable_decode_shared_expert_overlap = True
    runner._decode_shared_expert_token_limit = 16
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.gate = None
    runner.routed_experts = SimpleNamespace(
        forward_impl=MagicMock(side_effect=RuntimeError("routed failed")),
    )

    with pytest.raises(RuntimeError, match="routed failed"):
        runner._forward_impl(_FakeNpuTensor((4, 64)), router_logits=None, shared_experts_input=None)

    assert ("main", "wait_event", "aux:evt1") in trace


def test_megamoe_fused_shared_expert_excluded_from_decode_overlap(monkeypatch):
    monkeypatch.setattr(shared_module, "has_lora", lambda ctx: False)
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(num_tokens=4, is_decode_batch=True, moe_comm_type=MoECommType.FUSED_MC2),
    )
    experts = _make_shared_experts(SharedExpertParallelMode.TENSOR_PARALLEL)
    experts.megamoe_shared_weights_ready = True
    experts._megamoe_shared_fusion_disabled = False
    experts.decode_overlap_tokens = MagicMock(side_effect=AssertionError("MegaMoE must short-circuit before gate"))
    experts.prepare_input_before_routed = lambda x: SimpleNamespace(is_gathered=False)

    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner._sequence_parallel_context = lambda: nullcontext()
    runner.ascend_shared_experts = experts
    runner._enable_decode_shared_expert_overlap = True
    runner._decode_shared_expert_token_limit = 16
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner._can_overlap_sp_shared_with = lambda t: False
    runner._prepare_router_and_milestones = lambda p, h, r: (r, None, None, None)
    runner.routed_experts = SimpleNamespace(
        forward_impl=lambda **kwargs: ("routed_out", fused_moe_module.RoutedMoEMilestones())
    )

    shared_out, routed_out = runner._forward_impl(
        _FakeNpuTensor((4, 64)), router_logits=None, shared_experts_input=None
    )
    assert shared_out is None
    assert routed_out == "routed_out"
