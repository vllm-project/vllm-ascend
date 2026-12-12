# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify FusedMC2 + shared-expert multistream overlap scheduling and config."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe import fused_moe as fused_moe_module
from vllm_ascend.ops.fused_moe import shared_experts as shared_experts_module
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.shared_experts import (
    AscendSharedExperts,
    SharedExpertMLPPath,
    SharedExpertParallelMode,
    SubmittedSharedExpertGateUp,
)
from vllm_ascend.quantization.quant_type import QuantType


def _make_shared_executor(
    *,
    multistream_overlap: bool = True,
    mode: SharedExpertParallelMode = SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
    down_reduce_results: bool = False,
    tp_world_size: int = 4,
):
    shared = AscendSharedExperts.__new__(AscendSharedExperts)
    shared.multistream_overlap = multistream_overlap
    shared.finegrained_tp_group = (
        SimpleNamespace(world_size=tp_world_size, rank_in_group=0)
        if mode is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL
        else None
    )
    shared.weights_replicated = mode in (
        SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
        SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP,
    )
    shared.moe_config = SimpleNamespace(
        is_sequence_parallel=mode
        in (
            SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
            SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP,
        ),
        tp_group=SimpleNamespace(
            world_size=1 if mode is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL else tp_world_size,
            rank_in_group=0,
        ),
    )
    shared.layer = SimpleNamespace(
        down_proj=SimpleNamespace(reduce_results=down_reduce_results),
    )
    shared.megamoe_shared_weights_ready = False
    shared._megamoe_shared_fusion_disabled = False
    return shared


def _derive_ascend_config(
    monkeypatch,
    *,
    fused_mc2_mode: int,
    has_cann_ops: bool,
    megamoe_config_supported: bool = True,
    device_name: str = "A3",
    kernel_config: object | None = None,
) -> AscendConfig:
    from vllm_ascend import ascend_config as ascend_config_module
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.utils import AscendDeviceType

    real_find_spec = ascend_config_module.importlib.util.find_spec
    monkeypatch.setattr(
        ascend_config_module.importlib.util,
        "find_spec",
        lambda name, *a: (
            (object() if has_cann_ops else None) if name == "cann_ops_transformer" else real_find_spec(name, *a)
        ),
    )
    monkeypatch.setattr(
        ascend_config_module,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType[device_name]),
    )
    cfg = AscendConfig(
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        enable_fused_mc2=fused_mc2_mode,
        multistream_overlap_shared_expert=True,
    )
    vc = SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_batch_sharded_sampling=False,
            enable_fault_tolerance=False,
            all2all_backend="allgather_reducescatter",
        ),
        kernel_config=kernel_config,
        model_config=SimpleNamespace(
            architectures=["DeepseekV41ForCausalLM"],
            enforce_eager=False,
            is_deepseek_mla=False,
            hf_text_config=SimpleNamespace(hidden_size=4096),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto"),
        kv_transfer_config=None,
        quant_config=None,
        speculative_config=None,
    )
    monkeypatch.setattr(cfg, "_check_mooncake_c8_kv_cache_quant", lambda _vc: None)
    monkeypatch.setattr(cfg, "_is_megamoe_supported_by_config", lambda _vc: megamoe_config_supported)
    monkeypatch.setattr(cfg, "_validate_mc2_comm_alg", lambda _vc: None)
    monkeypatch.setattr(cfg, "_validate_megamoe_shared_expert_fusion", lambda _vc: None)
    monkeypatch.setattr(cfg, "_validate_sparse_packed_kv_offload_compatibility", lambda _h: None)
    monkeypatch.setattr(cfg, "_parse_sparse_li_layers_from_quant_config", lambda *_a, **_kw: (set(), set()))
    monkeypatch.setattr(cfg, "_has_sparse_li_layer_config", lambda _q: False)
    import vllm.compilation.breakable_cudagraph as breakable_cudagraph

    monkeypatch.setattr("vllm_ascend.utils.is_hif8_c8_kv_quant", lambda _vc: False)
    monkeypatch.setattr(breakable_cudagraph, "is_breakable_cudagraph_enabled", lambda _cc: False)
    monkeypatch.setattr("vllm_ascend.utils.model_uses_sfa_sparse", lambda _m: False)
    monkeypatch.setattr("vllm_ascend.utils.model_uses_kpool_indexer", lambda _m: False)

    cfg.derive_and_validate(vc)
    return cfg


@pytest.mark.parametrize(
    ("fused_mc2_mode", "megamoe_shared_fusion", "expected_overlap"),
    [
        (1, False, True),
        (2, False, True),
        (3, True, False),
        (0, False, True),
    ],
)
def test_ascend_config_allows_multistream_overlap_with_fused_mc2_1_and_2(
    monkeypatch, fused_mc2_mode, megamoe_shared_fusion, expected_overlap
):
    cfg = _derive_ascend_config(
        monkeypatch,
        fused_mc2_mode=fused_mc2_mode,
        has_cann_ops=True,
    )
    assert cfg.megamoe_shared_expert_fusion is megamoe_shared_fusion
    assert cfg.multistream_overlap_shared_expert is expected_overlap


@pytest.mark.parametrize("device_name", ["A3", "A5"])
def test_ascend_config_fused_mc2_3_without_cann_ops_preserves_multistream_overlap(monkeypatch, device_name):
    cfg = _derive_ascend_config(
        monkeypatch,
        fused_mc2_mode=3,
        has_cann_ops=False,
        device_name=device_name,
    )
    assert cfg.enable_fused_mc2 == 1
    assert cfg._megamoe_supported is False
    assert cfg.megamoe_shared_expert_fusion is False
    assert cfg.multistream_overlap_shared_expert is True


def test_ascend_config_fused_mc2_3_unsupported_config_preserves_multistream_overlap(monkeypatch):
    cfg = _derive_ascend_config(
        monkeypatch,
        fused_mc2_mode=3,
        has_cann_ops=True,
        megamoe_config_supported=False,
        device_name="A5",
    )
    assert cfg.enable_fused_mc2 == 0
    assert cfg._megamoe_supported is False
    assert cfg.megamoe_shared_expert_fusion is False
    assert cfg.multistream_overlap_shared_expert is True


def test_ascend_config_deepgemm_mega_moe_disables_multistream_overlap(monkeypatch):
    cfg = _derive_ascend_config(
        monkeypatch,
        fused_mc2_mode=3,
        has_cann_ops=False,
        device_name="A5",
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
    )
    assert cfg.enable_fused_mc2 == 1
    assert cfg._megamoe_supported is False
    assert cfg.megamoe_shared_expert_fusion is True
    assert cfg.multistream_overlap_shared_expert is False


def test_fused_mc2_enqueues_full_shared_mlp_before_routed_experts(monkeypatch):
    order: list[str] = []
    aux_stream = object()
    current_stream = MagicMock()
    current_stream.record_event.side_effect = lambda: object()

    shared = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
    )
    hidden_states = torch.randn(8, 4)
    local_shared = torch.randn(2, 4)
    gathered_shared = torch.randn(8, 4)
    routed_out = torch.randn(8, 4)

    submitted = SubmittedSharedExpertGateUp(
        hidden_states=local_shared,
        gate_up=local_shared,
        gate_up_input_scale=torch.ones(2, 1),
        local_dp_metadata=(8, 0),
        path=SharedExpertMLPPath.A8_INT_FUSED,
    )

    def fake_finish_mlp(sub, milestones):
        assert sub is submitted
        assert milestones.has_fine_grained_stage_events is False
        order.append("shared_finish_mlp")
        return local_shared

    def fake_wait_output():
        order.append("wait_shared_stream")

    def fake_finalize_dp(tensor, meta):
        assert tensor is local_shared
        assert meta == (8, 0)
        order.append("shared_tp_allgather")
        return gathered_shared

    def fake_prepare_overlap(inp, evt):
        order.append("shared_prepare")
        return object()

    def fake_enqueue_gate_up(prep, evt):
        order.append("shared_gate_up")
        return submitted

    def fake_routed_forward(**kwargs):
        order.append("routed_fused_mc2")
        return routed_out, RoutedMoEMilestones()

    shared._finish_shared_mlp = fake_finish_mlp
    shared.wait_for_output = fake_wait_output
    shared._finalize_local_dp_output = fake_finalize_dp
    shared.prepare_input_before_routed = lambda x: PreparedSharedExpertInput(x)
    shared.prepare_for_router_overlap = fake_prepare_overlap
    shared.enqueue_gate_up_after_router = fake_enqueue_gate_up
    shared.forward = MagicMock(side_effect=AssertionError("early-submitted FusedMC2 path must not re-run forward()"))

    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.ascend_shared_experts = shared
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(side_effect=fake_routed_forward))

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(moe_comm_type=MoECommType.FUSED_MC2),
    )
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: aux_stream)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda stream, enabled=True: nullcontext())

    actual_shared, actual_routed = runner._forward_impl(hidden_states, torch.randn(8, 3), shared_experts_input=None)

    assert actual_shared is gathered_shared
    assert actual_routed is routed_out
    # Entire pure-compute shared MLP must be queued BEFORE routed FusedMC2,
    # while stream join and TP all-gather happen AFTER routed FusedMC2.
    assert order == [
        "shared_prepare",
        "shared_gate_up",
        "shared_finish_mlp",
        "routed_fused_mc2",
        "wait_shared_stream",
        "shared_tp_allgather",
    ]


@pytest.mark.parametrize(
    "mode",
    [
        SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
        SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
    ],
)
@pytest.mark.parametrize("early_reduce_scatter", [False, True])
def test_finalize_submitted_output_waits_for_routed_before_reduce_scatter(monkeypatch, mode, early_reduce_scatter):
    order: list[str] = []
    shared = _make_shared_executor(multistream_overlap=True, mode=mode, down_reduce_results=False, tp_world_size=4)

    def fake_wait_milestone(evt, name):
        order.append(f"wait_{name}")

    def fake_reduce_scatter(x):
        order.append("reduce_scatter")
        return x

    def fake_wait_output():
        order.append("wait_output")

    shared._wait_for_milestone = fake_wait_milestone
    shared._pad_and_reduce_scatter = fake_reduce_scatter
    shared.wait_for_output = fake_wait_output

    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: object())
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda stream, enabled=True: nullcontext())

    out = shared.finalize_submitted_output(
        torch.randn(8, 4),
        local_dp_metadata=None,
        milestones=RoutedMoEMilestones(routed_finalize_done=object()),
        defer_output_wait=False,
        early_reduce_scatter=early_reduce_scatter,
    )
    assert out.shape == (8, 4)
    expected = (
        ["reduce_scatter", "wait_output"]
        if early_reduce_scatter
        else [
            "wait_routed_finalize_done",
            "reduce_scatter",
            "wait_output",
        ]
    )
    assert order == expected


@pytest.mark.parametrize("comm_type", [MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.ALLGATHER])
def test_non_fused_mc2_keeps_staged_shared_forward(monkeypatch, comm_type):
    order: list[str] = []
    current_stream = MagicMock()
    current_stream.record_event.side_effect = lambda: object()

    shared = _make_shared_executor(multistream_overlap=True)
    submitted = SubmittedSharedExpertGateUp(
        hidden_states=torch.randn(2, 4),
        gate_up=torch.randn(2, 4),
        gate_up_input_scale=torch.ones(2, 1),
        local_dp_metadata=(8, 0),
        path=SharedExpertMLPPath.A8_INT_FUSED,
    )

    def fake_enqueue_gate_up(prep, evt):
        order.append("shared_gate_up")
        return submitted

    def fake_shared_forward(*args, **kwargs):
        order.append("staged_shared_forward")
        return "s_out"

    def fake_routed_staged(**kwargs):
        order.append("routed_staged")
        return "r_out", RoutedMoEMilestones()

    shared.prepare_input_before_routed = lambda x: PreparedSharedExpertInput(x)
    shared.prepare_for_router_overlap = lambda inp, evt: object()
    shared.enqueue_gate_up_after_router = fake_enqueue_gate_up
    shared.enqueue_finish_mlp_for_fused_routed = MagicMock(
        side_effect=AssertionError("staged backends must not early-finish shared MLP")
    )
    shared.forward = MagicMock(side_effect=fake_shared_forward)

    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.ascend_shared_experts = shared
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(side_effect=fake_routed_staged))

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(fused_moe_module, "_EXTRA_CTX", SimpleNamespace(moe_comm_type=comm_type))
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    actual_shared, actual_routed = runner._forward_impl(torch.randn(8, 4), torch.randn(8, 3), shared_experts_input=None)

    assert actual_shared == "s_out"
    assert actual_routed == "r_out"
    assert order == ["shared_gate_up", "routed_staged", "staged_shared_forward"]


def test_early_finish_guard_blocks_tp_collective_on_aux_stream():
    # LINEAR_WRAPPER with down_proj.reduce_results=True under TP>1 would launch
    # an HCCL all-reduce on the aux stream concurrently with routed EP comm.
    tp_reducing_shared = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.TENSOR_PARALLEL,
        down_reduce_results=True,
        tp_world_size=4,
    )
    assert tp_reducing_shared._can_enqueue_finish_before_fused_routed(SharedExpertMLPPath.LINEAR_WRAPPER) is False
    # A8_INT_FUSED calls npu_quant_matmul directly (no collective), so it is safe.
    assert tp_reducing_shared._can_enqueue_finish_before_fused_routed(SharedExpertMLPPath.A8_INT_FUSED) is True
    # SEDP / SP+SEDP have replicated weights with no TP collective in down_proj.
    sedp_shared = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
        down_reduce_results=True,
        tp_world_size=4,
    )
    assert sedp_shared._can_enqueue_finish_before_fused_routed(SharedExpertMLPPath.LINEAR_WRAPPER) is True
    # Fine-grained shared-expert TP runs with physical TP=1, so it must still
    # check down_proj.reduce_results rather than short-circuiting on tp_size<=1.
    fg_tp_reducing = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
        down_reduce_results=True,
        tp_world_size=4,
    )
    assert fg_tp_reducing._can_enqueue_finish_before_fused_routed(SharedExpertMLPPath.LINEAR_WRAPPER) is False
    fg_tp_deferred_rs = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
        down_reduce_results=False,
        tp_world_size=4,
    )
    assert fg_tp_deferred_rs._can_enqueue_finish_before_fused_routed(SharedExpertMLPPath.LINEAR_WRAPPER) is True


@pytest.mark.parametrize(
    "mode",
    [
        SharedExpertParallelMode.TENSOR_PARALLEL,
        SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
    ],
)
def test_fused_mc2_declined_early_finish_joins_aux_and_finishes_on_main_stream(monkeypatch, mode):
    events: list[tuple[str, str]] = []
    main_stream = MagicMock()
    aux_stream = MagicMock()
    stream_state = {"current": main_stream}

    def current_stream_name() -> str:
        return "main" if stream_state["current"] is main_stream else "aux"

    @contextmanager
    def switch_stream(stream, enabled=True):
        prev = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = prev

    def record_event() -> object:
        assert stream_state["current"] is main_stream
        return object()

    def wait_stream(stream) -> None:
        assert stream_state["current"] is main_stream
        assert stream is aux_stream
        events.append(("main_wait_aux_stream", "main"))

    main_stream.record_event.side_effect = record_event
    main_stream.wait_stream.side_effect = wait_stream

    shared = _make_shared_executor(
        multistream_overlap=True,
        mode=mode,
        down_reduce_results=True,
        tp_world_size=4,
    )
    shared.quant_type = QuantType.NONE
    shared.lora_context = None
    shared.situ_activation = None

    hidden_states = torch.randn(2, 4)
    gathered_hidden = torch.randn(8, 4)
    gate_up_out = torch.randn(8 if mode is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL else 2, 8)
    act_out = torch.randn(gate_up_out.shape[0], 4)
    down_out = torch.randn(gate_up_out.shape[0], 4)
    rs_out = torch.randn(2, 4)
    routed_out = torch.randn(2, 4)

    def gate_up_proj(x):
        assert stream_state["current"] is aux_stream
        events.append(("shared_gate_up", current_stream_name()))
        return gate_up_out, None

    def act_fn(x):
        assert stream_state["current"] is main_stream
        events.append(("shared_act", current_stream_name()))
        return act_out

    def down_proj_fn(x):
        assert stream_state["current"] is main_stream
        events.append(("shared_down_proj_allreduce", current_stream_name()))
        return down_out, None

    down_proj = MagicMock(side_effect=down_proj_fn)
    down_proj.reduce_results = True
    down_proj.quant_method = None
    shared.layer = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        act_fn=act_fn,
        down_proj=down_proj,
        expert_gate=None,
    )

    if shared.finegrained_tp_group is not None:

        def fg_all_gather(x, dim=0):
            assert stream_state["current"] is main_stream
            events.append(("shared_fg_all_gather", current_stream_name()))
            return gathered_hidden

        def fg_reduce_scatter(x, dim=0):
            assert stream_state["current"] is main_stream
            events.append(("shared_fg_reduce_scatter", current_stream_name()))
            return rs_out

        monkeypatch.setattr(shared.finegrained_tp_group, "all_gather", fg_all_gather, raising=False)
        monkeypatch.setattr(shared.finegrained_tp_group, "reduce_scatter", fg_reduce_scatter, raising=False)

    def routed_forward(**kwargs):
        assert stream_state["current"] is main_stream
        events.append(("routed_fused_mc2", current_stream_name()))
        return routed_out, RoutedMoEMilestones()

    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.ascend_shared_experts = shared
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(side_effect=routed_forward))

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: stream_state["current"])
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: aux_stream)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(moe_comm_type=MoECommType.FUSED_MC2),
    )
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    actual_shared, actual_routed = runner._forward_impl(
        hidden_states,
        torch.randn(2, 3),
        shared_experts_input=None,
    )

    expected_shared = rs_out if mode is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL else down_out
    assert actual_shared is expected_shared
    assert actual_routed is routed_out
    expected_events = [
        ("shared_gate_up", "aux"),
        ("routed_fused_mc2", "main"),
        ("main_wait_aux_stream", "main"),
        ("shared_act", "main"),
        ("shared_down_proj_allreduce", "main"),
    ]
    if mode is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL:
        expected_events = [
            ("shared_fg_all_gather", "main"),
            *expected_events,
            ("shared_fg_reduce_scatter", "main"),
        ]
    assert events == expected_events
    main_stream.wait_stream.assert_called_once_with(aux_stream)


def test_shared_forward_without_stage_events_joins_aux_when_down_reduces_results(monkeypatch):
    events: list[tuple[str, str]] = []
    main_stream = MagicMock()
    aux_stream = MagicMock()
    stream_state = {"current": main_stream}

    @contextmanager
    def switch_stream(stream, enabled=True):
        prev = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = prev

    def wait_stream(stream) -> None:
        assert stream_state["current"] is main_stream
        assert stream is aux_stream
        events.append(("main_wait_aux_stream", "main"))

    main_stream.wait_stream.side_effect = wait_stream

    shared = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.TENSOR_PARALLEL,
        down_reduce_results=True,
        tp_world_size=4,
    )
    shared.quant_type = QuantType.NONE
    shared.lora_context = None
    shared.situ_activation = None

    hidden_states = torch.randn(2, 4)
    gate_up_out = torch.randn(2, 8)
    act_out = torch.randn(2, 4)
    down_out = torch.randn(2, 4)

    def gate_up_proj(x):
        assert stream_state["current"] is aux_stream
        events.append(("shared_gate_up", "aux"))
        return gate_up_out, None

    def act_fn(x):
        assert stream_state["current"] is main_stream
        events.append(("shared_act", "main"))
        return act_out

    def down_proj_fn(x):
        assert stream_state["current"] is main_stream
        events.append(("shared_down_proj_allreduce", "main"))
        return down_out, None

    down_proj = MagicMock(side_effect=down_proj_fn)
    down_proj.reduce_results = True
    down_proj.quant_method = None
    shared.layer = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        act_fn=act_fn,
        down_proj=down_proj,
        expert_gate=None,
    )

    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: aux_stream)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)

    out = shared.forward(
        PreparedSharedExpertInput(hidden_states),
        RoutedMoEMilestones(shared_input_ready=MagicMock(), router_output_ready=MagicMock()),
    )

    assert out is down_out
    assert events == [
        ("shared_gate_up", "aux"),
        ("main_wait_aux_stream", "main"),
        ("shared_act", "main"),
        ("shared_down_proj_allreduce", "main"),
    ]
    main_stream.wait_stream.assert_called_once_with(aux_stream)


def test_shared_forward_without_stage_events_preserves_deferred_aux_reduce_scatter(monkeypatch):
    events: list[tuple[str, str]] = []
    main_stream = MagicMock()
    aux_stream = MagicMock()
    stream_state = {"current": main_stream}

    def current_stream_name() -> str:
        return "main" if stream_state["current"] is main_stream else "aux"

    @contextmanager
    def switch_stream(stream, enabled=True):
        prev = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = prev

    shared = _make_shared_executor(
        multistream_overlap=True,
        mode=SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
        down_reduce_results=False,
        tp_world_size=4,
    )
    shared.quant_type = QuantType.NONE
    shared.lora_context = None
    shared.situ_activation = None

    hidden_states = torch.randn(4, 4)
    gate_up_out = torch.randn(4, 8)
    act_out = torch.randn(4, 4)
    down_out = torch.randn(4, 4)
    rs_out = torch.randn(1, 4)
    routed_finalize_done = object()

    def gate_up_proj(x):
        events.append(("shared_gate_up", current_stream_name()))
        return gate_up_out, None

    def act_fn(x):
        events.append(("shared_act", current_stream_name()))
        return act_out

    def down_proj_fn(x):
        events.append(("shared_down_proj", current_stream_name()))
        return down_out, None

    def pad_and_rs(x):
        events.append(("shared_reduce_scatter", current_stream_name()))
        return rs_out

    def aux_wait_event(evt):
        if evt is routed_finalize_done:
            events.append(("wait_routed_finalize_done", current_stream_name()))

    aux_stream.wait_event.side_effect = aux_wait_event
    down_proj = MagicMock(side_effect=down_proj_fn)
    down_proj.reduce_results = False
    down_proj.quant_method = None
    shared.layer = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        act_fn=act_fn,
        down_proj=down_proj,
        expert_gate=None,
    )
    shared._pad_and_reduce_scatter = pad_and_rs

    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: aux_stream)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(shared_experts_module, "_EXTRA_CTX", SimpleNamespace(num_tokens=4))

    out = shared.forward(
        PreparedSharedExpertInput(hidden_states, is_gathered=True),
        RoutedMoEMilestones(
            shared_input_ready=MagicMock(),
            router_output_ready=MagicMock(),
            routed_finalize_done=routed_finalize_done,
        ),
        defer_output_wait=True,
    )

    assert out is rs_out
    assert events == [
        ("shared_gate_up", "aux"),
        ("shared_act", "aux"),
        ("shared_down_proj", "aux"),
        ("wait_routed_finalize_done", "aux"),
        ("shared_reduce_scatter", "aux"),
    ]
    main_stream.wait_stream.assert_not_called()


@pytest.mark.parametrize("has_early_finish_hook", [False, True])
def test_forward_impl_handles_unset_forward_context(monkeypatch, has_early_finish_hook):
    class _UnsetForwardContextProxy:
        def __init__(self) -> None:
            self.accessed = False

        @property
        def moe_comm_type(self):
            self.accessed = True
            raise AssertionError(
                "Forward context is not set. Please use set_forward_context to set the forward context."
            )

    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 3)
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    milestones = RoutedMoEMilestones()
    submitted_gate_up = SubmittedSharedExpertGateUp(
        hidden_states=hidden_states,
        gate_up=torch.randn(2, 8),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )

    shared_forward = MagicMock(return_value=shared_out)
    early_finish_mock = MagicMock()
    shared_stub = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=SharedExpertParallelMode.TENSOR_PARALLEL),
        prepare_input_before_routed=MagicMock(return_value=PreparedSharedExpertInput(hidden_states)),
        prepare_for_router_overlap=MagicMock(return_value=object()),
        enqueue_gate_up_after_router=MagicMock(return_value=submitted_gate_up),
        forward=shared_forward,
    )
    if has_early_finish_hook:
        shared_stub.enqueue_finish_mlp_for_fused_routed = early_finish_mock

    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.ascend_shared_experts = shared_stub
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed_out, milestones)))
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())

    unset_ctx = _UnsetForwardContextProxy()
    current_stream = MagicMock()
    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(fused_moe_module, "_EXTRA_CTX", unset_ctx)
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    result = runner._forward_impl(
        hidden_states,
        router_logits,
        shared_experts_input=None,
    )

    assert result == (shared_out, routed_out)
    assert unset_ctx.accessed is has_early_finish_hook
    early_finish_mock.assert_not_called()
    shared_forward.assert_called_once()
    assert shared_forward.call_args.kwargs == {
        "defer_output_wait": False,
        "submitted_gate_up": submitted_gate_up,
    }
