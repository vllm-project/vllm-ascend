# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_ascend._310p.fused_moe.fused_moe import AscendMoERunner310
from vllm_ascend._310p.fused_moe.shared_experts import (
    SubmittedSharedExpertWork310,
    configure_shared_experts_310,
)
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.shared_experts import (
    AscendSharedExperts,
    PreparedSharedExpertExecution,
    SharedExpertMLPPath,
    SharedExpertParallelMode,
)


def build_executor(with_gate=True, device="cpu", dtype=torch.float32):
    """Use tuple-returning linear wrappers, like registered vLLM layers."""
    torch.manual_seed(310)
    weights = [torch.randn(*shape, device=device, dtype=dtype) * 0.1 for shape in ((16, 8), (8, 8), (1, 8))]
    executor = AscendSharedExperts.__new__(AscendSharedExperts)
    executor.layer = SimpleNamespace(
        gate_up_proj=lambda x: (F.linear(x, weights[0]), None),
        down_proj=lambda x: (F.linear(x, weights[1]), None),
        expert_gate=(lambda x: (F.linear(x, weights[2]), None)) if with_gate else None,
        act_fn=lambda x: F.silu(x[..., :8]) * x[..., 8:],
    )
    executor.lora_context = None
    executor.multistream_overlap = True
    executor.parallel_mode = lambda: SharedExpertParallelMode.TENSOR_PARALLEL
    configure_shared_experts_310(executor)
    return executor


@pytest.mark.parametrize("batch", [1, 2, 16])
@pytest.mark.parametrize("with_gate", [False, True])
def test_early_work_matches_serial_and_preserves_join(batch, with_gate):
    executor = build_executor(with_gate)
    x = torch.randn(batch, 8)
    expected = executor.part2(x, executor.apply_activation(executor.part1(x)))
    prepared = PreparedSharedExpertExecution(x, x, None)
    router, combine = object(), object()
    milestones = RoutedMoEMilestones(routed_combine_start=combine)
    with ExitStack() as stack:
        for module in ("vllm_ascend.ops.fused_moe.shared_experts", "vllm_ascend._310p.fused_moe.shared_experts"):
            stack.enter_context(patch(module + ".npu_stream_switch", side_effect=lambda *a, **kw: nullcontext()))
            stack.enter_context(patch(module + ".shared_experts_calculation_stream", return_value=object()))
        wait = stack.enter_context(patch.object(executor, "_wait_for_milestone"))
        activation = stack.enter_context(patch.object(executor, "apply_activation", wraps=executor.apply_activation))
        gate = Mock(wraps=executor.layer.expert_gate) if with_gate else None
        executor.layer.expert_gate = gate
        submitted = executor.enqueue_gate_up_after_router(prepared, router)
        assert isinstance(submitted, SubmittedSharedExpertWork310)
        assert submitted.routed_output is None
        activation.assert_called_once()
        if gate is not None:
            gate.assert_called_once_with(x)
        wait.assert_called_once_with(router, "router_output_ready")
        actual = executor._finish_linear_wrapped_mlp(submitted, milestones)
        assert wait.call_args.args == (combine, "routed_combine_start")
        # Finishing must reuse activation/gate and must not evaluate them twice.
        activation.assert_called_once()
        if gate is not None:
            gate.assert_called_once()
        torch.testing.assert_close(actual, expected)
        other_x = x + 0.5
        other = executor.enqueue_gate_up_after_router(PreparedSharedExpertExecution(other_x, other_x, None), router)
        other_actual = executor._finish_linear_wrapped_mlp(other, milestones)
        other_expected = executor.part2(other_x, executor.apply_activation(executor.part1(other_x)))
        torch.testing.assert_close(other_actual, other_expected)


@pytest.mark.parametrize("fallback", ["disabled", "lora", "sp", "sedp"])
def test_unsupported_modes_keep_common_execution(fallback):
    executor = build_executor()
    if fallback == "disabled":
        executor.multistream_overlap = False
    if fallback == "sp":
        executor.parallel_mode = lambda: SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY
    if fallback == "sedp":
        executor.parallel_mode = lambda: SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
    prepared, submitted, milestones = object(), object(), object()
    with (
        patch("vllm_ascend._310p.fused_moe.shared_experts.has_lora", return_value=fallback == "lora"),
        patch.object(AscendSharedExperts, "enqueue_gate_up_after_router", return_value=submitted) as enqueue,
        patch.object(AscendSharedExperts, "_finish_linear_wrapped_mlp", return_value="common") as finish,
    ):
        result = executor.enqueue_gate_up_after_router(prepared, None)
        assert result is submitted
        assert executor._finish_linear_wrapped_mlp(result, milestones) == "common"
        enqueue.assert_called_once_with(executor, prepared, None)
        finish.assert_called_once_with(executor, submitted, milestones)


def test_configuration_preserves_executor_and_does_not_change_common_class():
    original_selector = AscendSharedExperts._select_mlp_path
    executor = build_executor()
    executor.layer.process_weights_after_loading = Mock()
    hook = executor.layer.process_weights_after_loading
    configure_shared_experts_310(executor)
    assert executor._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    assert executor.layer.process_weights_after_loading is hook
    assert AscendSharedExperts._select_mlp_path is original_selector


def test_runner_preserves_routed_output_with_310_shared_finish(monkeypatch):
    """The 310P finish hook gates shared output but never adds routed values."""
    executor = build_executor()
    executor._megamoe_shared_weights_disposed = False
    x = torch.ones(1, 8)
    executor.layer.down_proj = lambda value: (torch.full_like(value, 4.0), None)
    executor.layer.expert_gate = lambda value: (torch.zeros(value.shape[0], 1), None)
    executor.moe_config = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))
    routed = torch.full_like(x, 3.0)
    runner = AscendMoERunner310.__new__(AscendMoERunner310)
    nn.Module.__init__(runner)
    runner.ascend_shared_experts = executor
    runner.routed_input_transform = runner.routed_output_transform = None
    runner.routed_experts = SimpleNamespace(forward_impl=lambda **kwargs: (routed, RoutedMoEMilestones()))
    runner.moe_config = SimpleNamespace(
        hidden_dim=8, hidden_dim_unpadded=8, tp_group=SimpleNamespace(world_size=1), is_sequence_parallel=False
    )
    runner._plain_tail_add = True
    runner._explicit_muls_add = False
    runner.routed_scaling_factor = 1
    runner.divide_shared_output_in_fp16 = False
    runner._router_routed_scaling_factor = None
    runner._sequence_parallel_context = lambda: nullcontext()
    runner._can_overlap_sp_shared_with = lambda transform: False
    executor.prepare_input_before_routed = lambda hidden: PreparedSharedExpertInput(hidden)
    monkeypatch.setattr(AscendMoERunner, "_megamoe_shared_expert_fused", property(lambda self: False))
    stream = SimpleNamespace(record_event=lambda: object())
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    with ExitStack() as stack:
        for module in ("vllm_ascend.ops.fused_moe.shared_experts", "vllm_ascend._310p.fused_moe.shared_experts"):
            stack.enter_context(patch(module + ".npu_stream_switch", side_effect=lambda *args, **kwargs: nullcontext()))
            stack.enter_context(patch(module + ".shared_experts_calculation_stream", return_value=stream))
        stack.enter_context(patch.object(executor, "_wait_for_milestone"))
        stack.enter_context(patch.object(executor, "_wait_for_routed_stage"))
        stack.enter_context(patch.object(executor, "wait_for_output"))
        submitted = executor.enqueue_gate_up_after_router(PreparedSharedExpertExecution(x, x, None), None)
        runner._prepare_router_and_milestones = lambda *args: (args[-1], None, None, submitted)
        shared_out, routed_out = runner._forward_impl(x, torch.ones(1, 2), x)
        actual = runner._maybe_fused_muls_add(shared_out, routed_out)
    # sigmoid(0) * Down(4) + routed(3), including the real 310P finish hook.
    torch.testing.assert_close(actual, torch.full_like(x, 5.0), rtol=0, atol=0)


def test_fp16_shared_work_runs_on_aux_stream_and_joins_before_return(monkeypatch):
    executor = build_executor(dtype=torch.float16)
    executor._megamoe_shared_weights_disposed = False
    x = torch.randn(10, 8, dtype=torch.float16)
    expected = executor.part2(x, executor.apply_activation(executor.part1(x)))
    events = []
    aux = SimpleNamespace(wait_event=lambda event: events.append(("wait", event)))
    main = SimpleNamespace(wait_stream=lambda stream: events.append(("join", stream)))
    current = main

    @contextmanager
    def switch(stream, enabled):
        nonlocal current
        previous = current
        if enabled:
            current = stream
        try:
            yield
        finally:
            current = previous

    def record(name, op):
        def wrapped(value):
            events.append((name, current))
            return op(value)

        return wrapped

    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)
    for module in ("vllm_ascend.ops.fused_moe.shared_experts", "vllm_ascend._310p.fused_moe.shared_experts"):
        monkeypatch.setattr(module + ".npu_stream_switch", switch)
        monkeypatch.setattr(module + ".shared_experts_calculation_stream", lambda: aux)
    for name in ("gate_up_proj", "act_fn", "expert_gate", "down_proj"):
        setattr(executor.layer, name, record(name, getattr(executor.layer, name)))

    submitted = executor.enqueue_gate_up_after_router(PreparedSharedExpertExecution(x, x, None), "router")
    assert current is main
    events.append(("routed", current))
    actual = executor.forward(
        PreparedSharedExpertInput(x), RoutedMoEMilestones(routed_combine_start="combine"), submitted_gate_up=submitted
    )
    torch.testing.assert_close(actual, expected)
    assert events == [
        ("wait", "router"),
        ("gate_up_proj", aux),
        ("act_fn", aux),
        ("expert_gate", aux),
        ("routed", main),
        ("wait", "combine"),
        ("down_proj", aux),
        ("join", aux),
    ]
