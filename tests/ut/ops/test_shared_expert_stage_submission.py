# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe import moe_comm_method as comm_module
from vllm_ascend.ops.fused_moe import moe_mlp, shared_experts
from vllm_ascend.ops.fused_moe import routed_experts as routed_module
from vllm_ascend.ops.fused_moe.shared_experts import (
    AscendSharedExperts,
    SharedExpertMLPPath,
    SubmittedSharedExpertGateUp,
)
from vllm_ascend.quantization.quant_type import QuantType


def make_submission(monkeypatch):
    order = []
    stream = SimpleNamespace(wait_event=lambda e: order.append(e))
    monkeypatch.setattr(shared_experts, "npu_stream_switch", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(shared_experts, "shared_experts_calculation_stream", lambda: stream)
    monkeypatch.setattr(shared_experts.torch.npu, "current_stream", lambda: stream)
    executor = AscendSharedExperts.__new__(AscendSharedExperts)
    executor.multistream_overlap = True
    executor.lora_context = None
    executor.moe_config = SimpleNamespace(tp_size=1, dp_size=1, ep_size=1, is_sequence_parallel=False)

    def activation(x):
        order.append("shared_activation")
        return x * 2

    def down(x):
        order.append("shared_down")
        return x + 3, None

    def gate(x, out):
        order.append("output_gate")
        return out * x

    executor.apply_activation = activation
    executor.layer = SimpleNamespace(down_proj=down)
    executor._prepare_linear_input_for_overlap = lambda layer, x: x
    executor._apply_output_gate = gate
    submitted = SubmittedSharedExpertGateUp(
        hidden_states=torch.tensor([[2.0, 3.0]]),
        gate_up=torch.tensor([[4.0, 5.0]]),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )
    assert hasattr(shared_experts, "StagedSharedExpertSubmission"), "missing stage submission"
    state = shared_experts.StagedSharedExpertSubmission(executor, submitted)
    return state, order


def test_stages_preserve_values_and_defer_output_gate(monkeypatch):
    state, order = make_submission(monkeypatch)
    state.before_gmm2("gmm1_ready")
    order.append("routed_gmm2")
    state.before_combine("gmm2_ready")
    order.append("routed_combine")
    result = state.finish()
    assert torch.equal(result, torch.tensor([[22.0, 39.0]]))
    assert order == [
        "gmm1_ready",
        "shared_activation",
        "routed_gmm2",
        "gmm2_ready",
        "shared_down",
        "routed_combine",
        "output_gate",
    ]


@pytest.mark.parametrize(
    "operation", ["down_before_activation", "finish_before_down", "duplicate_activation", "duplicate_down"]
)
def test_incomplete_or_duplicate_submission_is_rejected(monkeypatch, operation):
    state, _ = make_submission(monkeypatch)
    if operation == "duplicate_activation":
        state.before_gmm2("ready")
    if operation == "duplicate_down":
        state.before_gmm2("ready")
        state.before_combine("ready")
    with pytest.raises(RuntimeError):
        if operation == "finish_before_down":
            state.finish()
        elif operation == "duplicate_activation":
            state.before_gmm2("ready")
        else:
            state.before_combine("ready")


def test_shared_activation_is_submitted_before_routed_gmm2(monkeypatch):
    calls = []

    def gmm1(_):
        calls.append("gmm1")
        return torch.tensor([2.0]), None

    def gmm2(_, x, scale):
        calls.append("gmm2")
        return x + 1

    quant = SimpleNamespace(
        supports_fused_activation=lambda _: True,
        apply_gmm1_act_quant=gmm1,
        apply_gmm2=gmm2,
    )
    inp = SimpleNamespace(quant=SimpleNamespace(is_quant=False), activation="silu")
    monkeypatch.setattr(moe_mlp, "maybe_record_event", lambda: "gmm1_ready")
    result, event = moe_mlp.apply_moe_mlp(inp, quant, before_gmm2=lambda e: calls.append(e))
    assert torch.equal(result, torch.tensor([3.0]))
    assert event == "gmm1_ready"
    assert calls == ["gmm1", "gmm1_ready", "gmm2"]


@pytest.mark.parametrize("event", [None])
def test_missing_recorded_event_is_rejected(monkeypatch, event):
    state, order = make_submission(monkeypatch)
    with pytest.raises(RuntimeError):
        state.before_gmm2(event)
    assert order == []


@pytest.mark.parametrize("unsupported", ["overlap_off", "lora", "fused", "fp16"])
def test_unsupported_shared_path_keeps_legacy_submission(monkeypatch, unsupported):
    state, _ = make_submission(monkeypatch)
    executor = state.executor
    executor.layer.down_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    submitted = replace(state.submitted_gate_up, gate_up=torch.ones(1, dtype=torch.bfloat16))
    monkeypatch.setattr(shared_experts, "has_lora", lambda _: unsupported == "lora")
    if unsupported == "overlap_off":
        executor.multistream_overlap = False
    elif unsupported == "fused":
        submitted = replace(submitted, path=SharedExpertMLPPath.A8_INT_FUSED)
    elif unsupported == "fp16":
        submitted = replace(submitted, gate_up=torch.ones(1, dtype=torch.float16))
    assert executor.prepare_staged_submission(submitted) is None


def test_bf16_shared_experts_under_mxfp_routing_enable_staging(monkeypatch):
    state, _ = make_submission(monkeypatch)
    executor = state.executor
    executor.quant_type = QuantType.W8A8MXFP
    executor.layer.gate_up_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    executor.layer.down_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    monkeypatch.setattr(shared_experts, "has_lora", lambda _: False)
    path = executor._select_mlp_path()
    assert path is SharedExpertMLPPath.W8A8_MXFP_LINEAR
    submitted = replace(state.submitted_gate_up, path=path, gate_up=torch.ones(1, dtype=torch.bfloat16))
    assert executor.prepare_staged_submission(submitted) is not None


@pytest.mark.parametrize("path", [SharedExpertMLPPath.LINEAR_WRAPPER, SharedExpertMLPPath.W8A8_MXFP_LINEAR])
@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
@pytest.mark.parametrize("weight_state", ["missing", "none"])
def test_unavailable_shared_weights_keep_legacy_submission(monkeypatch, path, projection, weight_state):
    state, _ = make_submission(monkeypatch)
    executor = state.executor
    executor.layer.gate_up_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    executor.layer.down_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    unavailable_projection = getattr(executor.layer, projection)
    if weight_state == "missing":
        del unavailable_projection.weight
    else:
        unavailable_projection.weight = None
    monkeypatch.setattr(shared_experts, "has_lora", lambda _: False)
    submitted = replace(state.submitted_gate_up, path=path, gate_up=torch.ones(1, dtype=torch.bfloat16))

    assert executor.prepare_staged_submission(submitted) is None


def test_mxfp_path_keeps_existing_activation_preparation(monkeypatch):
    state, order = make_submission(monkeypatch)
    state.submitted_gate_up = replace(state.submitted_gate_up, path=SharedExpertMLPPath.W8A8_MXFP_LINEAR)

    def prepare(x):
        order.append("mxfp_prepare")
        return x * 2

    state.executor._prepare_w8a8_mxfp_down_input = prepare
    state.before_gmm2("gmm1_ready")
    state.before_combine("gmm2_ready")
    assert torch.equal(state.finish(), torch.tensor([[22.0, 39.0]]))
    assert order == ["gmm1_ready", "mxfp_prepare", "gmm2_ready", "shared_down", "output_gate"]


@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
def test_quantized_shared_weights_keep_legacy_mxfp_path(monkeypatch, projection):
    state, _ = make_submission(monkeypatch)
    executor = state.executor
    executor.layer.gate_up_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    executor.layer.down_proj = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    getattr(executor.layer, projection).weight = torch.empty(1, dtype=torch.int8)
    monkeypatch.setattr(shared_experts, "has_lora", lambda _: False)
    submitted = replace(
        state.submitted_gate_up, path=SharedExpertMLPPath.W8A8_MXFP_LINEAR, gate_up=torch.ones(1, dtype=torch.bfloat16)
    )
    assert executor.prepare_staged_submission(submitted) is None


def test_communication_submits_down_before_combine(monkeypatch):
    state, order = make_submission(monkeypatch)
    inp = SimpleNamespace(quant=SimpleNamespace(is_quant=False), activation="silu")
    monkeypatch.setattr(comm_module, "build_token_dispatch_input", lambda **kw: None)
    monkeypatch.setattr(comm_module, "build_mlp_compute_input", lambda **kw: inp)
    monkeypatch.setattr(comm_module, "_EXTRA_CTX", SimpleNamespace(moe_comm_method=object()))
    monkeypatch.setattr(comm_module, "maybe_record_event", lambda: "gmm2_ready")
    monkeypatch.setattr(moe_mlp, "maybe_record_event", lambda: "gmm1_ready")
    dispatched = SimpleNamespace(combine_metadata=None, group_list_type=1, group_list=None)

    def gmm2(_, x, scale):
        order.append("routed_gmm2")
        return x + 1

    def combine(**kwargs):
        order.append("routed_combine")
        return kwargs["hidden_states"]

    comm = comm_module.AllGatherCommImpl.__new__(comm_module.AllGatherCommImpl)
    comm.moe_config = SimpleNamespace()
    comm.token_dispatcher = SimpleNamespace(token_dispatch=lambda **kw: dispatched, token_combine=combine)
    quant = SimpleNamespace(
        supports_fused_activation=lambda _: True,
        apply_gmm1_act_quant=lambda _: (torch.tensor([4.0]), None),
        apply_gmm2=gmm2,
    )
    result = comm.fused_experts(
        SimpleNamespace(hidden_states=torch.ones(1), layer=SimpleNamespace(ascend_moe_stage_callbacks=state)), quant
    )
    shared_result = state.finish()
    assert torch.equal(result.routed_out, torch.tensor([5.0]))
    assert torch.equal(shared_result, torch.tensor([[22.0, 39.0]]))
    assert order == [
        "gmm1_ready",
        "shared_activation",
        "routed_gmm2",
        "gmm2_ready",
        "shared_down",
        "routed_combine",
        "output_gate",
    ]


def test_routed_exception_restores_per_forward_callbacks(monkeypatch):
    prior = object()
    callbacks = object()
    x = torch.ones(1, 2)
    layer = SimpleNamespace(
        enable_npugraph_ex_static_kernel=False,
        quant_type=QuantType.NONE,
        moe_config=SimpleNamespace(is_sequence_parallel=False),
        router=object(),
        _select_experts=lambda **kw: (x, x),
        ascend_moe_stage_callbacks=prior,
    )

    def apply(**kwargs):
        assert layer.ascend_moe_stage_callbacks is callbacks
        raise ValueError("kernel failure")

    layer.quant_method = SimpleNamespace(apply=apply)
    comm = SimpleNamespace(
        prepare=lambda **kw: SimpleNamespace(
            hidden_states=x,
            router_logits=x,
            mc2_mask=None,
            padded_hidden_states_shape=None,
            pertoken_scale=None,
        )
    )
    monkeypatch.setattr(routed_module, "get_forward_context", lambda: SimpleNamespace())
    monkeypatch.setattr(routed_module, "get_moe_comm_method", lambda *args: comm)
    monkeypatch.setattr(routed_module, "_EXTRA_CTX", SimpleNamespace(in_profile_run=False, moe_comm_type=None))
    with pytest.raises(ValueError, match="kernel failure"):
        routed_module.AscendRoutedExperts.forward_impl(
            layer, hidden_states=x, router_logits=x, stage_callbacks=callbacks
        )
    assert layer.ascend_moe_stage_callbacks is prior
    assert layer.ascend_pertoken_scale is None
    assert layer.ascend_mc2_mask is None
