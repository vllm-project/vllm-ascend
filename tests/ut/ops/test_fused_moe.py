# SPDX-License-Identifier: Apache-2.0
import ast
import sys
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SituAndMul

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend import utils as ascend_utils
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops import register_custom_ops as custom_ops
from vllm_ascend.ops.fused_moe import fused_moe as fused_moe_module
from vllm_ascend.ops.fused_moe import routed_experts as routed_experts_module
from vllm_ascend.ops.fused_moe import shared_experts as shared_experts_module
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import (
    PreparedSharedExpertInput,
    RoutedMoEMilestones,
)
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendRoutedExperts,
    AscendUnquantizedFusedMoEMethod,
)
from vllm_ascend.ops.fused_moe.router import fused_topk_router as fused_topk_router_module
from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
    DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
    AscendFusedTopKRouter,
)
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.ops.fused_moe.shared_experts import (
    AscendSharedExperts,
    PreparedSharedExpertExecution,
    SharedExpertMLPPath,
    SharedExpertParallelMode,
    SubmittedSharedExpertGateUp,
)
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import super_kernel_scope


@pytest.mark.parametrize(
    ("parallel_mode", "multistream_overlap", "static_kernel", "expected"),
    [
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, False, True),
        (SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL, True, False, True),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, False, False, False),
        (SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL, True, True, False),
    ],
)
def test_latent_moe_uses_existing_shared_multistream_setting(
    monkeypatch, parallel_mode, multistream_overlap, static_kernel, expected
):
    class SplitProjection(nn.Module):
        def prepare_moe_overlap_input(self, hidden_states):
            return hidden_states

    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = SplitProjection()
    runner.routed_output_transform = nn.Identity()
    runner.gate = None
    runner.routed_experts = SimpleNamespace(enable_npugraph_ex_static_kernel=static_kernel)
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=multistream_overlap,
        parallel_mode=lambda: parallel_mode,
    )
    monkeypatch.setattr(
        fused_moe_module, "get_ascend_config", lambda: pytest.fail("The schedule should use existing runner state")
    )

    assert runner._use_latent_moe_overlap() is expected


@pytest.mark.parametrize(
    ("hidden_size", "num_experts", "has_capture_callback", "use_auxiliary"),
    [
        pytest.param(100, 64, False, True, id="valid-experts-indivisible-hidden"),
        pytest.param(256, 60, False, False, id="indivisible-experts"),
        pytest.param(256, 64, True, False, id="capture-on-main"),
    ],
)
def test_latent_moe_topk_stream_waits_for_down_quant(
    monkeypatch, hidden_size, num_experts, has_capture_callback, use_auxiliary
):
    routed = AscendRoutedExperts.__new__(AscendRoutedExperts)
    nn.Module.__init__(routed)
    router = AscendFusedTopKRouter(
        top_k=8, global_num_experts=num_experts, use_grouped_topk=True, num_expert_group=8, topk_group=4
    )
    if has_capture_callback:
        router.capture_fn = MagicMock()
    routed.router = router
    order = MagicMock()
    routed._select_experts = order.select
    main, auxiliary, logits = order.main, order.auxiliary, order.logits
    logits.shape = (3, num_experts)
    weights, ids = order.weights, order.ids
    latent, quant_done = torch.empty(3, hidden_size), object()
    stream_state = {"current": main}
    expected_stream = auxiliary if use_auxiliary else main

    @contextmanager
    def switch_stream(stream):
        previous_stream = stream_state["current"]
        stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = previous_stream

    def select_experts(*_args):
        assert torch.npu.current_stream() is expected_stream
        return weights, ids

    order.select.side_effect = select_experts
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream_state["current"])
    monkeypatch.setattr(routed_experts_module, "_latent_moe_routing_stream", lambda: auxiliary)
    monkeypatch.setattr(routed_experts_module, "npu_stream_switch", switch_stream)

    selected = routed._select_experts_with_overlap(latent, logits, False, quant_done)

    if not use_auxiliary:
        assert selected == (weights, ids, main.record_event.return_value)
        assert order.mock_calls == [call.select(latent, logits, False), call.main.record_event()]
    else:
        assert selected == (weights, ids, auxiliary.record_event.return_value)
        assert order.mock_calls == [
            call.auxiliary.wait_event(quant_done),
            call.logits.record_stream(auxiliary),
            call.select(latent, logits, False),
            call.auxiliary.record_event(),
            call.main.wait_event(auxiliary.record_event.return_value),
            call.weights.record_stream(main),
            call.ids.record_stream(main),
        ]


@pytest.mark.parametrize("separate_communicators", [False, True])
@pytest.mark.parametrize("local_tp", [False, True])
def test_latent_moe_sets_shared_expert_milestones(monkeypatch, separate_communicators, local_tp):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    order = MagicMock()
    x, logits = torch.empty(3, 8), torch.empty(3, 16)
    latent, shared = torch.empty(3, 4), torch.empty(24, 8)
    projection = SimpleNamespace(prepare_moe_overlap_input=order.quant, apply_projection=order.project)
    runner.routed_input_transform = projection
    tp_group = SimpleNamespace(world_size=1 if local_tp else 8, device_group=object())
    finegrained_tp_group = SimpleNamespace(world_size=8, device_group=object()) if local_tp else None
    shared_tp_group = finegrained_tp_group or tp_group
    runner.ascend_shared_experts = SimpleNamespace(
        prepare_input_async=order.gather, forward=order.shared, finegrained_tp_group=finegrained_tp_group
    )
    runner.routed_experts = SimpleNamespace(forward_impl=order.route)
    mc2_group = SimpleNamespace(device_group=object() if separate_communicators else shared_tp_group.device_group)
    runner.moe_config = SimpleNamespace(tp_group=tp_group, mc2_group=mc2_group, is_sequence_parallel=not local_tp)
    runner._maybe_pad_hidden_states = lambda _shared, routed: (routed, None, None)
    input_ready, ag_done, quant_done, topk_done, dispatch, final = (object() for _ in range(6))
    milestones = RoutedMoEMilestones(topk_done=topk_done, routed_dispatch_start=dispatch)
    gathered = PreparedSharedExpertInput(shared, is_gathered=True, ready_event=ag_done)
    order.gather.return_value = gathered
    order.project.return_value = latent
    order.main.record_event.side_effect = [input_ready, quant_done, final]
    order.route.return_value = (latent, milestones)
    order.shared.return_value = x
    monkeypatch.setattr(torch.npu, "current_stream", lambda: order.main)
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(moe_comm_type=MoECommType.MC2, padded_num_tokens=x.shape[0] * tp_group.world_size),
    )

    assert runner._try_forward_latent_moe_overlap(x, logits, None) == (x, latent)

    expected = [
        call.main.record_event(),
        call.quant(x),
        call.main.record_event(),
        call.gather(x, input_ready=input_ready),
        call.project(projection, order.quant.return_value),
        call.main.wait_event(ag_done),
        call.route(hidden_states=latent, router_logits=logits, topk_after=quant_done),
    ]
    if not separate_communicators:
        expected.append(call.main.record_event())
    expected.append(
        call.shared(gathered, milestones, defer_output_wait=True, early_reduce_scatter=separate_communicators)
    )
    assert order.mock_calls == expected
    assert milestones.shared_input_ready is topk_done
    assert milestones.router_output_ready is dispatch
    assert milestones.routed_finalize_done is (None if separate_communicators else final)


@pytest.mark.parametrize(
    ("comm_type", "draft_comm_type", "padded_rows", "tp_size", "is_sequence_parallel"),
    [
        (MoECommType.ALLTOALL, None, 24, 8, True),
        (MoECommType.MC2, MoECommType.FUSED_MC2, 24, 8, True),
        (MoECommType.MC2, None, 32, 8, True),
        (MoECommType.MC2, None, 4, 1, False),
        (MoECommType.MC2, None, 24, 8, False),
    ],
)
def test_latent_moe_uses_standard_schedule_when_prepare_changes_rows(
    monkeypatch, comm_type, draft_comm_type, padded_rows, tp_size, is_sequence_parallel
):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.layer_name = "latent"
    runner.routed_input_transform = MagicMock()
    runner.ascend_shared_experts = MagicMock()
    runner.routed_experts = SimpleNamespace()
    runner.moe_config = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=tp_size), is_sequence_parallel=is_sequence_parallel
    )
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=comm_type,
            padded_num_tokens=padded_rows,
            draft_moe_comm_types={runner.layer_name: draft_comm_type} if draft_comm_type is not None else None,
        ),
    )

    assert runner._try_forward_latent_moe_overlap(torch.empty(3, 8), torch.empty(3, 16), None) is None
    runner.ascend_shared_experts.prepare_input_async.assert_not_called()


def test_latent_moe_fallback_does_not_submit_a_second_tp_gather(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = SimpleNamespace(prepare_moe_overlap_input=MagicMock(return_value=None))
    runner.ascend_shared_experts = MagicMock()
    runner.routed_experts = SimpleNamespace()
    runner.moe_config = SimpleNamespace(tp_group=SimpleNamespace(world_size=8), is_sequence_parallel=True)
    main = MagicMock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(
        fused_moe_module, "_EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.MC2, padded_num_tokens=24)
    )
    x = torch.empty(3, 8)

    assert runner._try_forward_latent_moe_overlap(x, torch.empty(3, 16), None) is None
    runner.routed_input_transform.prepare_moe_overlap_input.assert_called_once_with(x)
    runner.ascend_shared_experts.prepare_input_async.assert_not_called()
    main.record_event.assert_called_once_with()


@pytest.mark.parametrize("has_draft_route", [False, True])
def test_latent_moe_preserves_topk_event_through_route_selection(monkeypatch, has_draft_route):
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    nn.Module.__init__(layer)
    layer.layer_name = "latent"
    default_comm = MoECommType.ALLGATHER if has_draft_route else MoECommType.MC2
    routes = {layer.layer_name: MoECommType.MC2} if has_draft_route else {}
    context = SimpleNamespace(additional_kwargs={"moe_comm_type": default_comm, "draft_moe_comm_types": routes})
    monkeypatch.setattr(afc, "get_forward_context", lambda: context)
    forward = MagicMock(side_effect=lambda *_, **__: afc._EXTRA_CTX.moe_comm_type)
    monkeypatch.setattr(layer, "_forward_with_preselected_comm", forward)
    hidden_states, router_logits = torch.empty(3, 8), torch.empty(3, 16)
    quant_done = object()

    result = layer.forward_impl(hidden_states=hidden_states, router_logits=router_logits, topk_after=quant_done)

    assert result is MoECommType.MC2
    forward.assert_called_once_with(
        hidden_states, router_logits, None, quant_done, mega_gate=None, prequantized_mx=None, image_token_mask=None
    )
    assert afc._EXTRA_CTX.moe_comm_type is default_comm


@pytest.mark.parametrize("order", [("bf16", "mxfp8"), ("mxfp8", "bf16")])
def test_mixed_draft_experts_and_reduction_use_the_preselected_layer_route(monkeypatch, order):
    routes = {"mxfp8": MoECommType.FUSED_MC2, "bf16": MoECommType.ALLGATHER}
    parallel = SimpleNamespace(is_sequence_parallel=False)
    context = SimpleNamespace(
        additional_kwargs={"moe_comm_type": MoECommType.MC2, "draft_moe_comm_types": routes},
        no_compile_layers={name: SimpleNamespace(moe_config=parallel) for name in routes},
    )
    monkeypatch.setattr(afc, "get_forward_context", lambda: context)
    monkeypatch.setattr(custom_ops, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        AscendRoutedExperts,
        "_forward_with_preselected_comm",
        lambda self, *_, **__: afc._EXTRA_CTX.moe_comm_type,
    )
    for name in order:
        route = routes[name]
        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.layer_name = name
        assert layer.forward_impl(hidden_states=torch.empty(0), router_logits=torch.empty(0)) is route
        assert afc._EXTRA_CTX.moe_comm_type is MoECommType.MC2
        runner = AscendMoERunner.__new__(AscendMoERunner)
        torch.nn.Module.__init__(runner)
        runner.layer_name = name
        runner.moe_config = parallel
        expected_reduced = name == "mxfp8"
        assert runner._fused_output_is_reduced is expected_reduced
        assert custom_ops._routed_output_is_reduced(name) is expected_reduced
    assert context.additional_kwargs["draft_moe_comm_types"] == routes


@pytest.mark.parametrize(
    ("num_experts", "num_groups", "topk_group", "top_k", "supported"),
    [
        pytest.param(128, None, None, 8, True, id="single-group-default"),
        pytest.param(16, 8, 1, 2, False, id="two-experts-per-group"),
        pytest.param(64, 8, 1, 8, True, id="exact-group-capacity"),
        pytest.param(64, 8, 1, 16, False, id="insufficient-group-capacity"),
    ],
)
def test_fused_topk_group_limits(num_experts, num_groups, topk_group, top_k, supported):
    router = AscendFusedTopKRouter(
        top_k=top_k, global_num_experts=num_experts, num_expert_group=num_groups, topk_group=topk_group
    )
    assert router.is_fused_supported(torch.empty(3, num_experts)) is supported


@pytest.mark.parametrize(
    ("hidden_size", "num_experts", "num_groups", "topk_group", "uses_fused_op"),
    [
        pytest.param(250, 64, 8, 4, True, id="hidden-size-not-divisible"),
        pytest.param(240, 64, 8, 4, True, id="top-k-fits-in-selected-groups"),
        pytest.param(1280, 1040, 80, 1, False, id="aligned-experts-exceed-kernel-limit"),
    ],
)
def test_fused_grouped_topk_checks_expert_groups(
    monkeypatch, hidden_size, num_experts, num_groups, topk_group, uses_fused_op
):
    hidden_states = torch.zeros(2, hidden_size)
    router_logits = torch.arange(num_experts, dtype=torch.float32).repeat(2, 1) / num_experts
    weights = torch.ones(2, 8, dtype=torch.float32)
    ids = torch.zeros(2, 8, dtype=torch.int32)
    gating_op = MagicMock(return_value=(weights, ids, None))
    monkeypatch.setattr(fused_topk_router_module.torch_npu, "npu_moe_gating_top_k", gating_op, raising=False)
    monkeypatch.setattr(fused_topk_router_module, "get_current_hardware_profile", lambda: None)
    router = AscendFusedTopKRouter(
        top_k=8,
        global_num_experts=num_experts,
        use_grouped_topk=True,
        num_expert_group=num_groups,
        topk_group=topk_group,
    )

    actual_weights, actual_ids = router._compute_routing(hidden_states, router_logits, torch.int32)

    if uses_fused_op:
        gating_op.assert_called_once()
        assert gating_op.call_args.args[0] is router_logits
        assert gating_op.call_args.kwargs["k_group"] == topk_group
        assert gating_op.call_args.kwargs["group_count"] == num_groups
        assert actual_weights is weights
        assert actual_ids is ids
    else:
        gating_op.assert_not_called()
        expected_weights, expected_ids = AscendGroupedTopKRouter._compute_routing(
            router, hidden_states, router_logits, torch.int32
        )
        torch.testing.assert_close(actual_weights, expected_weights)
        torch.testing.assert_close(actual_ids, expected_ids)


def test_prepared_linear_input_import_does_not_cycle_through_moe():
    """Both modules must use the leaf contract, even when imports are cached."""
    leaf_module = "vllm_ascend.quantization.prepared_linear_input"
    repository_root = Path(__file__).resolve().parents[3]
    for relative_path in (
        "vllm_ascend/quantization/methods/base.py",
        "vllm_ascend/ops/fused_moe/shared_experts.py",
    ):
        source = (repository_root / relative_path).read_text(encoding="utf-8")
        imports = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)]
        assert any(
            node.module == leaf_module and any(alias.name == "PreparedLinearInput" for alias in node.names)
            for node in imports
        ), relative_path
        if relative_path.endswith("shared_experts.py"):
            assert all(node.module != "vllm_ascend.quantization.methods.base" for node in imports)
    assert PreparedLinearInput in get_args(shared_experts_module.LinearInput)


@pytest.fixture
def runtime_moe_all_reduce(monkeypatch):
    context = SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER, no_compile_layers={})
    monkeypatch.setattr(fused_moe_module, "_EXTRA_CTX", context)
    monkeypatch.setattr(custom_ops, "_EXTRA_CTX", context)
    monkeypatch.setattr(custom_ops, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        custom_ops,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, device_communicator=None),
    )
    monkeypatch.setattr(
        custom_ops,
        "tensor_model_parallel_all_reduce",
        lambda states: fused_moe_module.tensor_model_parallel_all_reduce(states),
    )
    library = torch.library.Library("vllm", "IMPL", "CPU")
    library.impl("maybe_all_reduce_tensor_model_parallel", custom_ops._maybe_all_reduce_tensor_model_parallel_impl)
    library.impl("maybe_all_reduce_shared_expert", custom_ops._maybe_all_reduce_shared_expert_impl)
    try:
        yield context
    finally:
        library._destroy()


def _build_weight_layer():
    return SimpleNamespace(
        w13_weight=nn.Parameter(torch.randn(2, 3, 4)),
        w2_weight=nn.Parameter(torch.randn(2, 4, 3)),
    )


def _build_apply_layer():
    return SimpleNamespace(
        w13_weight=nn.Parameter(torch.randn(4, 3, 8)),
        w2_weight=nn.Parameter(torch.randn(4, 8, 3)),
        w13_bias=None,
        w2_bias=None,
        n_shared_experts=0,
        swiglu_limit=0.0,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        activation="gelu",
        apply_router_weight_on_input=True,
        ascend_expert_map=None,
        global_redundant_expert_num=0,
        ascend_pertoken_scale=None,
        ascend_mc2_mask=None,
    )


def _build_unquantized_method():
    method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
    method.moe = SimpleNamespace(has_bias=False)
    method._maybe_pad_weight = MagicMock(side_effect=lambda weight: weight)
    return method


def test_ascend_unquantized_skips_upstream_modular_kernel_init():
    method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)

    assert method.maybe_make_prepare_finalize() is None


def test_ascend_routed_experts_uses_upstream_quant_method_resolution(monkeypatch):
    """Ascend delegates quantization selection to vLLM before validation."""
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    moe_config = SimpleNamespace(is_act_and_mul=True)
    method = object()
    resolve = MagicMock(return_value=method)
    monkeypatch.setattr(routed_experts_module.RoutedExperts, "_get_quant_method", resolve)

    assert layer._get_quant_method("experts", None, moe_config) is method
    resolve.assert_called_once_with("experts", None, moe_config)


@pytest.mark.parametrize("quant_config", [None, object()])
def test_ascend_routed_experts_replaces_only_unquantized_method_after_parent_init(monkeypatch, quant_config):
    moe_config = MagicMock()
    parent_method = object()
    ascend_method = object()
    init_methods = []

    def parent_init(layer, *args, **kwargs):
        nn.Module.__init__(layer)
        layer.quant_config = quant_config
        layer.moe_config = moe_config
        layer.quant_method = parent_method
        layer.custom_routing_function = None
        layer.e_score_correction_bias = None
        init_methods.append(layer.quant_method)

    ascend_method_factory = MagicMock(return_value=ascend_method)
    monkeypatch.setattr(routed_experts_module.RoutedExperts, "__init__", parent_init)
    monkeypatch.setattr(
        routed_experts_module,
        "AscendUnquantizedFusedMoEMethod",
        ascend_method_factory,
    )
    monkeypatch.setattr(
        routed_experts_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(enable_static_kernel=False),
            enable_shared_expert_dp=False,
        ),
    )
    monkeypatch.setattr(
        routed_experts_module,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(is_deepseek_mla=False),
        ),
    )

    routed_experts = AscendRoutedExperts()

    assert init_methods == [parent_method]
    if quant_config is None:
        assert routed_experts.quant_method is ascend_method
        ascend_method_factory.assert_called_once_with(moe_config)
    else:
        assert routed_experts.quant_method is parent_method
        ascend_method_factory.assert_not_called()


def test_process_weights_after_loading_uses_version_specific_layout(
    monkeypatch,
):
    method = _build_unquantized_method()
    layer = _build_weight_layer()
    w13_loader = MagicMock()
    w2_loader = MagicMock()
    layer.w13_weight.weight_loader = w13_loader
    layer.w2_weight.weight_loader = w2_loader
    original_w13 = layer.w13_weight.detach().clone()
    original_w2 = layer.w2_weight.detach().clone()
    ascend_config = SimpleNamespace(enable_fused_mc2=False)

    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(routed_experts_module, "maybe_trans_nz", lambda weight: weight)
    upstream_method_base = AscendUnquantizedFusedMoEMethod.__mro__[2]
    monkeypatch.setattr(
        upstream_method_base,
        "process_weights_after_loading",
        lambda self, layer: None,
        raising=False,
    )

    method.process_weights_after_loading(layer)

    torch.testing.assert_close(layer.w13_weight, original_w13.transpose(1, 2))
    torch.testing.assert_close(layer.w2_weight, original_w2.transpose(1, 2))
    assert layer.w13_weight.is_contiguous() is True
    assert layer.w2_weight.is_contiguous() is True
    assert layer.w13_weight.weight_loader is w13_loader
    assert layer.w2_weight.weight_loader is w2_loader


def test_process_weights_after_loading_keeps_nd_storage_for_captured_graphs(
    monkeypatch,
):
    """A direct reload must not move ND weights to new storage.

    Captured ACLGraphs keep the addresses of the weights they read, so the
    transposed ND weights have to stay in the parameter's own storage.
    """
    method = _build_unquantized_method()
    layer = _build_weight_layer()
    ascend_config = SimpleNamespace(enable_fused_mc2=False)

    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(routed_experts_module, "maybe_trans_nz", lambda weight: weight)
    upstream_method_base = AscendUnquantizedFusedMoEMethod.__mro__[2]
    monkeypatch.setattr(
        upstream_method_base,
        "process_weights_after_loading",
        lambda self, layer: None,
        raising=False,
    )

    w13_ptr = layer.w13_weight.data_ptr()
    w2_ptr = layer.w2_weight.data_ptr()

    method.process_weights_after_loading(layer)

    assert layer.w13_weight.shape == (2, 4, 3)
    assert layer.w2_weight.shape == (2, 3, 4)
    assert layer.w13_weight.data_ptr() == w13_ptr
    assert layer.w2_weight.data_ptr() == w2_ptr


def test_process_weights_after_loading_uses_new_storage_before_non_fused_nz_cast(monkeypatch):
    method = _build_unquantized_method()
    layer = _build_weight_layer()
    layer.w13_weight.data = layer.w13_weight.data.to(torch.bfloat16)
    layer.w2_weight.data = layer.w2_weight.data.to(torch.bfloat16)
    checkpoint_weights = (layer.w13_weight.data, layer.w2_weight.data)
    ascend_config = SimpleNamespace(enable_fused_mc2=0, weight_nz_mode=2)

    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(ascend_utils, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(ascend_utils, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    format_cast = MagicMock(side_effect=lambda weight, _: weight)
    monkeypatch.setattr(ascend_utils.torch_npu, "npu_format_cast", format_cast)
    monkeypatch.setattr(
        AscendUnquantizedFusedMoEMethod.__mro__[2],
        "process_weights_after_loading",
        lambda self, layer: None,
        raising=False,
    )

    method.process_weights_after_loading(layer)

    assert format_cast.call_count == len(checkpoint_weights)
    for checkpoint_weight, cast_call in zip(checkpoint_weights, format_cast.call_args_list):
        weight, target_format = cast_call.args
        assert target_format == ascend_utils.ACL_FORMAT_FRACTAL_NZ
        assert weight.data_ptr() != checkpoint_weight.data_ptr()
        torch.testing.assert_close(weight, checkpoint_weight.transpose(1, 2))


@pytest.mark.parametrize("moe_comm_type", [MoECommType.ALLGATHER, MoECommType.FUSED_MC2])
def test_unquantized_apply_builds_current_fused_experts_input(monkeypatch, moe_comm_type):
    method = _build_unquantized_method()
    layer = _build_apply_layer()
    hidden_states = torch.randn(2, 3, dtype=torch.float16)
    topk_weights = torch.tensor([[0.25, 0.75], [0.6, 0.4]], dtype=torch.float32)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    routed_out = torch.ones_like(hidden_states)
    moe_comm_method = MagicMock()
    moe_comm_method.fused_experts.return_value = routed_out

    monkeypatch.setattr(
        routed_experts_module,
        "_EXTRA_CTX",
        SimpleNamespace(moe_comm_type=moe_comm_type, moe_comm_method=moe_comm_method, use_mega_moe=False),
    )

    result = method.apply(
        layer=layer,
        x=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    )

    assert result is routed_out
    fused_input = moe_comm_method.fused_experts.call_args.kwargs["fused_experts_input"]
    assert fused_input.hidden_states is hidden_states
    assert fused_input.topk_weights is topk_weights
    assert fused_input.topk_weights.dtype == torch.float32
    assert torch.equal(fused_input.topk_ids, topk_ids)
    assert fused_input.routing.apply_router_weight_on_input
    assert fused_input.activation == "gelu"
    assert fused_input.quant.quant_type == QuantType.NONE
    # Weights are carried by the routed-expert layer after the MLP refactor.
    assert fused_input.layer is layer


@pytest.mark.parametrize(
    "moe_comm_type, is_sequence_parallel, expected",
    [
        (MoECommType.ALLTOALL, False, True),
        (MoECommType.MC2, False, True),
        (MoECommType.FUSED_MC2, False, True),
        (MoECommType.ALLGATHER, False, False),
        (MoECommType.ALLGATHER, True, True),
    ],
)
def test_runner_reduction_contract(monkeypatch, moe_comm_type, is_sequence_parallel, expected):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner.moe_config = SimpleNamespace(
        is_sequence_parallel=is_sequence_parallel,
        tp_group=SimpleNamespace(world_size=2),
    )
    runner.ascend_shared_experts = SimpleNamespace(
        parallel_mode=MagicMock(return_value=SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP)
    )
    shared_output = object()
    monkeypatch.setattr(
        fused_moe_module,
        "_EXTRA_CTX",
        SimpleNamespace(moe_comm_type=moe_comm_type),
    )

    assert runner.use_dp_chunking is False
    assert runner._fused_output_is_reduced is expected
    assert runner._maybe_reduce_shared_expert_output(shared_output) is shared_output


def _make_scale_sync_runner(router_factor, runner_factor):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner.routed_scaling_factor = runner_factor
    runner._router_routed_scaling_factor = router_factor
    runner.router = SimpleNamespace(routed_scaling_factor=router_factor)
    runner.routed_experts = SimpleNamespace()
    return runner


@pytest.mark.parametrize(
    ("router_factor", "runner_factor", "shared_fused", "expected_router", "expected_fold"),
    [
        # apply_routed_scale_to_output=True: the router is built with 1.0 and
        # the runner owns the real factor, so the gating kernel must apply the
        # product while the comm-layer fold is switched off.
        (1.0, 2.5, True, 2.5, 1.0),
        (1.0, 2.5, False, 1.0, None),
        # RoutedScaleMode.ROUTER: the router already owns the factor, so the
        # product must stay 2.5 and no extra multiply may be emitted.
        (2.5, 1.0, True, 2.5, 1.0),
        (2.5, 1.0, False, 2.5, None),
        # A router without a gating-kernel factor keeps the comm-layer fold.
        (None, 2.5, True, None, 2.5),
        (None, 2.5, False, None, None),
    ],
)
def test_router_scale_sync_hands_factor_to_gating_kernel(
    router_factor,
    runner_factor,
    shared_fused,
    expected_router,
    expected_fold,
):
    runner = _make_scale_sync_runner(router_factor, runner_factor)

    runner._sync_router_routed_scaling_factor(shared_fused)

    if expected_router is not None:
        assert runner.router.routed_scaling_factor == expected_router
    assert getattr(runner.routed_experts, "ascend_megamoe_fold_scale", None) == expected_fold


def test_router_scale_sync_does_not_accumulate_across_steps():
    runner = _make_scale_sync_runner(router_factor=1.0, runner_factor=2.5)

    # The value is recomputed from the construction-time snapshot, so repeated
    # fused steps stay at 2.5 instead of compounding to 6.25 / 15.625.
    for _ in range(3):
        runner._sync_router_routed_scaling_factor(True)
        assert runner.router.routed_scaling_factor == 2.5

    # A runtime fallback out of shared fusion restores the router value and
    # lets the output-side scaling apply the factor exactly once.
    runner._sync_router_routed_scaling_factor(False)
    assert runner.router.routed_scaling_factor == 1.0
    runner._sync_router_routed_scaling_factor(True)
    assert runner.router.routed_scaling_factor == 2.5


def test_router_scale_sync_defaults_to_comm_fold_without_init():
    # ``__new__``-built runners (as used by these tests) keep the class-level
    # default, which routes the factor through the comm-layer fold.
    assert AscendMoERunner._router_routed_scaling_factor is None
    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner.routed_scaling_factor = 2.5
    runner.routed_experts = SimpleNamespace()

    runner._sync_router_routed_scaling_factor(True)

    assert runner.routed_experts.ascend_megamoe_fold_scale == 2.5


def test_forward_impl_hands_scale_to_router_before_routing(monkeypatch):
    """The scale hand-off must land before routing on the very same step.

    ``forward`` is traced by Dynamo, so a write there is applied only after
    the compiled graph has run, while the router reads the value inside the
    ``moe_forward`` custom op at runtime. The hand-off therefore lives in
    ``_forward_impl``: the first routing call after a fused-state flip must
    already see the new factor instead of the previous step's value.
    """
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.gate = None
    runner.routed_scaling_factor = 2.5
    runner._router_routed_scaling_factor = 1.0
    runner.router = SimpleNamespace(routed_scaling_factor=1.0)
    runner.routed_experts = SimpleNamespace()
    runner.ascend_shared_experts = None
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())

    seen_at_routing = []

    def forward_impl(**kwargs):
        seen_at_routing.append(runner.router.routed_scaling_factor)
        return torch.empty(2, 4)

    runner.routed_experts.forward_impl = MagicMock(side_effect=forward_impl)

    fused_states = iter([True, False])
    monkeypatch.setattr(
        AscendMoERunner,
        "_megamoe_shared_expert_fused",
        property(lambda _: next(fused_states)),
    )

    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 3)
    runner._forward_impl(hidden_states, router_logits, shared_experts_input=None)
    runner._forward_impl(hidden_states, router_logits, shared_experts_input=None)

    # Fused step: base * runner applied by the gating kernel. First unfused
    # step after the flip: restored in the same call, so the output-side
    # scaling applies the factor exactly once (no 2.5 * 2.5).
    assert seen_at_routing == [2.5, 1.0]


@pytest.mark.parametrize(
    ("is_sequence_parallel", "output_is_reduced", "skip_final_all_reduce", "should_reduce"),
    [
        (False, False, False, True),
        (False, True, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (False, False, True, False),
    ],
)
def test_final_output_reduction_policy(
    monkeypatch,
    runtime_moe_all_reduce,
    is_sequence_parallel,
    output_is_reduced,
    skip_final_all_reduce,
    should_reduce,
):
    runtime_moe_all_reduce.moe_comm_type = MoECommType.MC2 if output_is_reduced else MoECommType.ALLGATHER
    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner.layer_name = "test.reduction"
    runtime_moe_all_reduce.no_compile_layers[runner.layer_name] = runner
    # EP keeps routed experts local while the actual TP group still spans two ranks.
    runner.moe_config = SimpleNamespace(
        is_sequence_parallel=is_sequence_parallel,
        tp_size=1,
        ep_size=2,
        tp_group=SimpleNamespace(world_size=2),
        skip_final_all_reduce=skip_final_all_reduce,
    )
    runner.routed_output_transform = None
    runner.ascend_shared_experts = None
    states = torch.ones(2, 4)
    reduced_states = states + 1
    all_reduce = MagicMock(return_value=reduced_states)
    monkeypatch.setattr(
        fused_moe_module,
        "tensor_model_parallel_all_reduce",
        all_reduce,
    )

    result = runner._maybe_reduce_final_output(
        states,
        trunc_size=None,
        output_is_reduced=output_is_reduced,
    )

    if should_reduce:
        assert result is states
        torch.testing.assert_close(result, reduced_states)
        all_reduce.assert_called_once_with(states)
    else:
        assert result is states
        torch.testing.assert_close(result, torch.ones_like(states))
        all_reduce.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "fused_output_is_reduced", "reduce_shared"),
    [
        (SharedExpertParallelMode.TENSOR_PARALLEL, False, False),
        (SharedExpertParallelMode.TENSOR_PARALLEL, True, True),
        (SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY, True, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP, True, False),
    ],
)
def test_shared_output_reduction_depends_on_weight_layout(
    monkeypatch,
    runtime_moe_all_reduce,
    mode,
    fused_output_is_reduced,
    reduce_shared,
):
    runtime_moe_all_reduce.moe_comm_type = MoECommType.MC2 if fused_output_is_reduced else MoECommType.ALLGATHER
    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner.layer_name = "test.reduction"
    runtime_moe_all_reduce.no_compile_layers[runner.layer_name] = runner
    # EP keeps routed experts local while the actual TP group still spans two ranks.
    runner.moe_config = SimpleNamespace(
        is_sequence_parallel=False,
        tp_size=1,
        ep_size=2,
        tp_group=SimpleNamespace(world_size=2),
    )
    runner.routed_output_transform = None
    runner.ascend_shared_experts = SimpleNamespace(parallel_mode=MagicMock(return_value=mode))
    shared_output = torch.ones(2, 4)
    reduced_output = shared_output + 1
    all_reduce = MagicMock(return_value=reduced_output)
    monkeypatch.setattr(
        fused_moe_module,
        "tensor_model_parallel_all_reduce",
        all_reduce,
    )

    result = runner._maybe_reduce_shared_expert_output(
        shared_output,
        not fused_output_is_reduced,  # A stale tracing-time flag must not control runtime reduction.
    )

    if reduce_shared:
        assert result is shared_output
        torch.testing.assert_close(result, reduced_output)
        all_reduce.assert_called_once_with(shared_output)
    else:
        assert result is shared_output
        torch.testing.assert_close(result, torch.ones_like(shared_output))
        all_reduce.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "reduce_routed"),
    [
        (SharedExpertParallelMode.TENSOR_PARALLEL, False),
        (SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY, True),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP, False),
    ],
)
def test_local_shared_expert_dp_reduces_partial_routed_output(
    monkeypatch,
    runtime_moe_all_reduce,
    mode,
    reduce_routed,
):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    runner.layer_name = "test.reduction"
    runtime_moe_all_reduce.no_compile_layers[runner.layer_name] = runner
    runner.ascend_shared_experts = SimpleNamespace(parallel_mode=MagicMock(return_value=mode))
    runner.routed_output_transform = None
    # EP keeps routed experts local while the actual TP group still spans two ranks.
    runner.moe_config = SimpleNamespace(
        is_sequence_parallel=False,
        tp_size=1,
        ep_size=2,
        tp_group=SimpleNamespace(world_size=2),
    )
    routed_output = torch.ones(2, 4)
    reduced_output = routed_output + 1
    all_reduce = MagicMock(return_value=reduced_output)
    monkeypatch.setattr(
        fused_moe_module,
        "tensor_model_parallel_all_reduce",
        all_reduce,
    )

    result, result_is_reduced = runner._maybe_reduce_routed_output_before_transform(
        routed_output,
        False,
    )

    if reduce_routed:
        assert result is routed_output
        torch.testing.assert_close(result, reduced_output)
        assert result_is_reduced
        all_reduce.assert_called_once_with(routed_output)
    else:
        assert result is routed_output
        assert not result_is_reduced
        all_reduce.assert_not_called()


def _disable_force_eplb(monkeypatch):
    monkeypatch.setattr(
        routed_experts_module,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_force_eplb=False),
    )


def test_routed_experts_select_experts_validates_router_logits(monkeypatch):
    _disable_force_eplb(monkeypatch)
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    hidden_states = torch.randn(2, 4, dtype=torch.float16)
    router_logits = torch.randn(2, 3)
    input_ids = torch.tensor([11, 22])
    topk_weights = torch.randn(2, 2, dtype=torch.float32)
    topk_ids = torch.randint(0, 3, (2, 2), dtype=torch.int64)
    routed_experts.router = SimpleNamespace(_select_experts=MagicMock(return_value=(topk_weights, topk_ids)))
    routed_experts.moe_config = SimpleNamespace(num_experts=4)
    routed_experts.global_redundant_expert_num = 0
    routed_experts.n_shared_experts = 0
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace(input_ids=None))
    monkeypatch.setattr(routed_experts_module, "get_current_vllm_config", lambda: None)
    monkeypatch.setattr(routed_experts_module, "get_moe_num_logical_experts", lambda *args, **kwargs: 3)
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))

    result_weights, result_ids = routed_experts._select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        enable_force_load_balance=False,
        input_ids=input_ids,
    )

    assert result_weights is topk_weights
    assert result_weights.dtype == torch.float32
    assert torch.equal(result_ids, topk_ids)
    assert routed_experts.router._select_experts.call_args.kwargs["input_ids"] is input_ids


def test_grouped_topk_router_preserves_routing_weight_dtype():
    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=None,
        topk_group=None,
    )
    hidden_states = torch.randn(2, 4, dtype=torch.float16)
    router_logits = torch.randn(2, 4, dtype=torch.float32)

    topk_weights, topk_ids = router._compute_routing(
        hidden_states=hidden_states,
        router_logits=router_logits,
        indices_type=None,
    )

    assert topk_weights.dtype == router_logits.dtype
    assert topk_ids.dtype == torch.int32


def _build_routing_replay_experts(router):
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(routed_experts)
    routed_experts.router = router
    routed_experts.moe_config = SimpleNamespace(num_experts=4)
    routed_experts.global_redundant_expert_num = 0
    routed_experts.n_shared_experts = 0
    return routed_experts


def test_routing_replay_captures_selected_expert_ids(monkeypatch):
    _disable_force_eplb(monkeypatch)
    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=None,
        topk_group=None,
    )
    capturer = MagicMock()
    router.set_capture_fn(lambda topk_ids: capturer.capture(2, topk_ids))
    routed_experts = _build_routing_replay_experts(router)
    monkeypatch.setattr(
        routed_experts_module,
        "get_moe_num_logical_experts",
        lambda *args, **kwargs: 4,
    )
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    hidden_states = torch.randn(2, 4)
    router_logits = torch.tensor(
        [[0.1, 0.9, 0.2, 0.8], [0.7, 0.2, 0.6, 0.1]],
        dtype=torch.float32,
    )

    _, physical_ids = routed_experts._select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        enable_force_load_balance=False,
    )

    logical_ids = capturer.capture.call_args.args[1]
    capturer.capture.assert_called_once()
    torch.testing.assert_close(physical_ids, logical_ids)
    assert torch.all(logical_ids < 4)


def test_routing_replay_disabled_keeps_ascend_routing_unchanged(monkeypatch):
    _disable_force_eplb(monkeypatch)
    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=None,
        topk_group=None,
    )
    routed_experts = _build_routing_replay_experts(router)
    monkeypatch.setattr(
        routed_experts_module,
        "get_moe_num_logical_experts",
        lambda *args, **kwargs: 4,
    )
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    hidden_states = torch.randn(2, 4)
    router_logits = torch.tensor(
        [[0.1, 0.9, 0.2, 0.8], [0.7, 0.2, 0.6, 0.1]],
        dtype=torch.float32,
    )

    _, physical_ids = routed_experts._select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        enable_force_load_balance=False,
    )

    assert router.capture_fn is None
    expected_logical_ids = torch.tensor([[1, 3], [0, 2]], dtype=torch.int32)
    torch.testing.assert_close(physical_ids, expected_logical_ids)


@pytest.mark.parametrize("hidden_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
def test_hash_router_preserves_fp32_weights_and_explicit_input_ids(monkeypatch, hidden_dtype, input_dtype):
    input_ids = torch.tensor([-1, 22], dtype=input_dtype)
    gathered_input_ids = torch.tensor([22, -1], dtype=input_dtype)
    hidden_states = torch.randn(2, 4, dtype=hidden_dtype)
    router_logits = torch.randn(2, 4)
    topk_weights = torch.randn(2, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    prepare_finalize = SimpleNamespace(all_gather_input_ids=MagicMock(return_value=gathered_input_ids))
    monkeypatch.setattr(
        fused_topk_router_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=MoECommType.ALLGATHER,
            moe_comm_method=SimpleNamespace(prepare_finalize=prepare_finalize),
        ),
    )
    hash_op = MagicMock(return_value=(topk_weights, topk_ids, None))
    monkeypatch.setattr(
        fused_topk_router_module.torch.ops._C_ascend,
        "moe_gating_top_k_hash",
        hash_op,
        raising=False,
    )
    router = AscendFusedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        tid2eid=torch.ones(32, 4, dtype=torch.int32),
    )

    routed_experts = _build_routing_replay_experts(router)
    routed_experts.n_shared_experts = 0
    monkeypatch.setattr(routed_experts_module, "get_moe_num_logical_experts", lambda *args, **kwargs: 4)
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    weights, ids = routed_experts._select_experts(
        hidden_states,
        router_logits,
        enable_force_load_balance=False,
        input_ids=input_ids,
    )

    assert weights is topk_weights
    assert weights.dtype == torch.float32
    assert ids is topk_ids
    # The kernel handles padding without a per-layer cast or where kernel.
    assert hash_op.call_args.kwargs["input_ids"] is gathered_input_ids
    prepare_finalize.all_gather_input_ids.assert_called_once()
    actual_input_ids = prepare_finalize.all_gather_input_ids.call_args.args[0]
    assert actual_input_ids is input_ids

    with pytest.raises(ValueError, match="hash MoE routing requires input_ids"):
        router._compute_routing(hidden_states, router_logits, torch.int32)


@pytest.mark.parametrize("image_sentinel_lo", [129257, 129264])
@pytest.mark.parametrize("renormalize", [True, False])
def test_vision_router_preserves_reference_routing_without_native_vision(monkeypatch, image_sentinel_lo, renormalize):
    input_ids = torch.tensor([-1, image_sentinel_lo], dtype=torch.int32)
    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 4, dtype=torch.float32)
    text_bias = torch.randn(4, dtype=torch.float32)
    bias_vl = torch.randn(4, dtype=torch.bfloat16)
    prepare_finalize = SimpleNamespace(all_gather_input_ids=MagicMock(side_effect=lambda value: value))
    monkeypatch.setattr(
        fused_topk_router_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=MoECommType.ALLGATHER,
            moe_comm_method=SimpleNamespace(prepare_finalize=prepare_finalize),
        ),
    )
    profile = get_hardware_profile(AscendDeviceType.A5)
    profile = replace(profile, capabilities=profile.capabilities - {HardwareCapability.MOE_GATING_TOP_K_HASH_VISION})
    monkeypatch.setattr(
        fused_topk_router_module,
        "get_current_hardware_profile",
        lambda: profile,
    )
    hash_op = MagicMock(side_effect=AssertionError("Vision routing must not call the hash kernel"))
    monkeypatch.setattr(
        fused_topk_router_module.torch.ops._C_ascend,
        "moe_gating_top_k_hash",
        hash_op,
        raising=False,
    )
    router = AscendFusedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=text_bias,
        bias_vl=bias_vl,
        image_sentinel_lo=image_sentinel_lo,
        renormalize=renormalize,
        routed_scaling_factor=2.0,
    )

    weights, ids = router._compute_routing(
        hidden_states,
        router_logits,
        torch.int64,
        input_ids=input_ids,
    )

    scores = torch.nn.functional.softplus(router_logits).sqrt()
    row_bias = torch.stack((text_bias, bias_vl.float()))
    expected_ids = (scores + row_bias).topk(2, dim=-1).indices
    expected_weights = scores.gather(1, expected_ids)
    if renormalize:
        expected_weights /= expected_weights.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(weights, expected_weights * 2.0)
    assert weights.dtype == torch.float32
    hash_op.assert_not_called()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_vision_router_uses_fused_hash_kernel_on_a2_a3(monkeypatch, device_type):
    image_sentinel_lo = 129257
    input_ids = torch.tensor([11, image_sentinel_lo + 2], dtype=torch.int32)
    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 4, dtype=torch.float32)
    text_bias = torch.randn(4, dtype=torch.float32)
    bias_vl = torch.randn(4, dtype=torch.bfloat16)
    topk_weights = torch.randn(2, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    prepare_finalize = SimpleNamespace(all_gather_input_ids=MagicMock(side_effect=lambda value: value))
    monkeypatch.setattr(
        fused_topk_router_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=MoECommType.ALLGATHER,
            moe_comm_method=SimpleNamespace(prepare_finalize=prepare_finalize),
        ),
    )
    monkeypatch.setattr(
        fused_topk_router_module,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(device_type),
    )
    hash_op = MagicMock(return_value=(topk_weights, topk_ids, None))
    monkeypatch.setattr(
        fused_topk_router_module.torch.ops._C_ascend,
        "moe_gating_top_k_hash",
        hash_op,
        raising=False,
    )
    router = AscendFusedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=text_bias,
        bias_vl=bias_vl,
        image_sentinel_lo=image_sentinel_lo,
        routed_scaling_factor=2.0,
    )

    weights, ids = router._compute_routing(
        hidden_states,
        router_logits,
        torch.int64,
        input_ids=input_ids,
    )

    kwargs = hash_op.call_args.kwargs
    assert weights is topk_weights
    assert weights.dtype == torch.float32
    assert ids.dtype == torch.int64
    assert kwargs["bias"] is text_bias
    assert kwargs["bias_vl"].dtype == router_logits.dtype
    assert kwargs["input_ids"] is input_ids
    assert kwargs["image_sentinel_lo"] == image_sentinel_lo
    assert kwargs["image_sentinel_count"] == DEEPSEEK_V4_IMAGE_SENTINEL_COUNT


def test_hash_router_chunks_unaligned_input_ids_for_sequence_parallel(monkeypatch):
    input_ids = torch.tensor([11, 22, 33, 44], dtype=torch.int32)
    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 4)
    topk_weights = torch.randn(2, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    pad_and_split_input_ids = MagicMock(side_effect=lambda value: value)
    monkeypatch.setattr(
        fused_topk_router_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=MoECommType.MC2,
            moe_comm_method=SimpleNamespace(pad_and_split_input_ids=pad_and_split_input_ids),
        ),
    )
    sequence_parallel_chunk = MagicMock(side_effect=lambda value: value[:2].clone())
    monkeypatch.setattr(fused_topk_router_module, "sequence_parallel_chunk", sequence_parallel_chunk)
    hash_op = MagicMock(return_value=(topk_weights, topk_ids, None))
    monkeypatch.setattr(
        fused_topk_router_module.torch.ops._C_ascend,
        "moe_gating_top_k_hash",
        hash_op,
        raising=False,
    )
    router = AscendFusedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        tid2eid=torch.ones(32, 4, dtype=torch.int32),
    )

    weights, ids = router._compute_routing(
        hidden_states,
        router_logits,
        torch.int32,
        input_ids=input_ids,
    )

    assert weights is topk_weights
    assert ids is topk_ids
    torch.testing.assert_close(
        hash_op.call_args.kwargs["input_ids"],
        input_ids[:2],
    )
    pad_and_split_input_ids.assert_called_once()
    sequence_parallel_chunk.assert_called_once()


@pytest.mark.parametrize("return_with_event", [False, True])
@pytest.mark.parametrize("v2_eplb", [False, True])
@pytest.mark.parametrize("is_sequence_parallel", [False, True])
def test_routed_experts_forward_impl_runs_current_flow(monkeypatch, return_with_event, v2_eplb, is_sequence_parallel):
    """Verify routed-expert forward preserves the current dispatch flow."""
    _disable_force_eplb(monkeypatch)
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    hidden_states = torch.randn(2, 4)
    prepared_hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 3)
    prepared_router_logits = torch.randn(2, 3)
    input_ids = torch.tensor([11, 22])
    routed_out = torch.randn(2, 4)
    finalized = torch.randn(2, 4)
    expert_load = torch.zeros(4, dtype=torch.int32)
    quant_method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
    quant_method.apply = MagicMock(
        return_value=SimpleNamespace(
            routed_out=routed_out,
            expert_tokens=torch.tensor([3, 5]) if v2_eplb else None,
            group_list_type=1,
            before_dispatch_evt=None,
            before_gmm2_evt=None,
            before_combine_evt=None,
            shared_activation_overlap_start_evt=None,
            swiglu_limit=0.0,
        )
    )
    routed_experts.enable_npugraph_ex_static_kernel = False
    object.__setattr__(routed_experts, "quant_method", quant_method)
    topk_weights = torch.tensor([[0.25, 0.75], [0.6, 0.4]], dtype=torch.float32)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    state = AscendEplbLayerState() if v2_eplb else None
    if state is not None:
        state.expert_load_view = expert_load
        state.should_record_tensor = torch.tensor(False)
        state.local_expert_count = 2
        state.local_expert_start = 2
    routed_experts.router = SimpleNamespace(
        _select_experts=MagicMock(return_value=(topk_weights, topk_ids)),
        eplb_state=state,
    )
    routed_experts.top_k = 2
    routed_experts.renormalize = True
    routed_experts.use_grouped_topk = False
    routed_experts.moe_config = SimpleNamespace(
        num_experts=3,
        ep_rank=1,
        ep_size=2,
        is_sequence_parallel=is_sequence_parallel,
    )
    routed_experts.topk_group = None
    routed_experts.num_expert_group = None
    routed_experts.custom_routing_function = None
    routed_experts.scoring_func = "softmax"
    routed_experts.routed_scaling_factor = 1.0
    routed_experts.e_score_correction_bias = None
    routed_experts.activation = "gelu"
    routed_experts.apply_router_weight_on_input = True
    routed_experts.global_redundant_expert_num = 0
    routed_experts.n_shared_experts = 0
    routed_experts.return_with_event = return_with_event
    moe_comm_method = MagicMock()
    moe_comm_method.prepare.return_value = SimpleNamespace(
        hidden_states=prepared_hidden_states,
        router_logits=prepared_router_logits,
        mc2_mask=None,
        padded_hidden_states_shape=torch.Size([2, 4]),
        pertoken_scale=None,
    )
    moe_comm_method.finalize.return_value = finalized
    monkeypatch.setattr(
        routed_experts_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            in_profile_run=False,
            moe_comm_type=MoECommType.MC2,
            moe_comm_method=moe_comm_method,
        ),
    )
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace(all_moe_layers=None))
    monkeypatch.setattr(routed_experts_module, "get_moe_comm_method", lambda *_: moe_comm_method)
    monkeypatch.setattr(routed_experts_module, "get_current_vllm_config", lambda: None)
    monkeypatch.setattr(routed_experts_module, "get_moe_num_logical_experts", lambda *args, **kwargs: 3)
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    record_expert_tokens = MagicMock()
    monkeypatch.setattr(routed_experts_module, "use_allgather_eplb", lambda: False)
    monkeypatch.setattr(torch.ops.vllm, "ascend_eplb_record_expert_tokens", record_expert_tokens)

    result = routed_experts.forward_impl(
        hidden_states=hidden_states,
        router_logits=router_logits,
        input_ids=input_ids,
    )

    if return_with_event:
        assert isinstance(result, tuple)
        routed_output, fused_moe_events = result
        assert routed_output is finalized
        assert isinstance(fused_moe_events, RoutedMoEMilestones)
        assert fused_moe_events.shared_input_ready is None
        assert fused_moe_events.router_output_ready is None
        assert fused_moe_events.routed_dispatch_start is None
        assert fused_moe_events.shared_activation_overlap_start is None
        assert fused_moe_events.routed_combine_start is None
        assert not fused_moe_events.has_fine_grained_stage_events
    else:
        assert result is finalized
    moe_comm_method.prepare.assert_called_once_with(
        hidden_states=hidden_states,
        router_logits=router_logits,
        replace_allreduce=is_sequence_parallel,
        quant_type=QuantType.NONE,
    )
    quant_method.apply.assert_called_once()
    assert quant_method.apply.call_args.kwargs["layer"] is routed_experts
    assert quant_method.apply.call_args.kwargs["x"] is prepared_hidden_states
    torch.testing.assert_close(
        quant_method.apply.call_args.kwargs["topk_weights"],
        topk_weights,
    )
    assert torch.equal(quant_method.apply.call_args.kwargs["topk_ids"], topk_ids)
    routed_experts.router._select_experts.assert_called_once_with(
        hidden_states=prepared_hidden_states,
        router_logits=prepared_router_logits,
        input_ids=input_ids,
    )
    expected_load = torch.zeros_like(expert_load)
    torch.testing.assert_close(expert_load, expected_load)
    assert record_expert_tokens.call_count == int(v2_eplb)
    moe_comm_method.finalize.assert_called_once_with(
        hidden_states=routed_out,
        reduce_results=False,
        padded_hidden_states_shape=torch.Size([2, 4]),
    )


def test_routed_experts_forward_impl_keeps_publishing_when_a_peer_can_send_adapters(
    monkeypatch,
):
    """With AlltoAll EP an idle local batch must still take part in the LoRA-index exchange.

    The exchange is a collective over the EP group, so skipping it on a rank whose batch has
    no adapter would desynchronise the group, and rows arriving from a peer can carry an
    adapter that still needs the expert-side LoRA work."""
    _disable_force_eplb(monkeypatch)
    monkeypatch.setattr(routed_experts_module, "lora_batch_is_idle", lambda _context: False)
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    quant_method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
    quant_method.apply = MagicMock(
        return_value=SimpleNamespace(
            routed_out=torch.randn(2, 4),
            expert_tokens=None,
            group_list_type=1,
            before_dispatch_evt=None,
            before_gmm2_evt=None,
            before_combine_evt=None,
            shared_activation_overlap_start_evt=None,
            swiglu_limit=0.0,
        )
    )
    object.__setattr__(routed_experts, "quant_method", quant_method)
    routed_experts.enable_npugraph_ex_static_kernel = False
    routed_experts.router = SimpleNamespace(
        _select_experts=MagicMock(return_value=(torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int64))),
        eplb_state=None,
    )
    routed_experts.moe_config = SimpleNamespace(num_experts=3, ep_rank=0, ep_size=2, is_sequence_parallel=False)
    routed_experts._expert_map = None
    routed_experts.log2phy = None
    routed_experts.n_shared_experts = 0
    routed_experts.global_redundant_expert_num = 0
    routed_experts._use_v2_model_runner = False
    routed_experts.dynamic_eplb = False
    routed_experts.return_with_event = False
    lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=True))
    routed_experts._ascend_moe_lora_context = lora_context
    moe_comm_method = MagicMock()
    moe_comm_method.prepare.return_value = SimpleNamespace(
        hidden_states=torch.randn(2, 4),
        router_logits=torch.randn(2, 3),
        mc2_mask=None,
        padded_hidden_states_shape=torch.Size([2, 4]),
        pertoken_scale=None,
    )
    finalized = torch.randn(2, 4)
    moe_comm_method.finalize.return_value = finalized
    monkeypatch.setattr(
        routed_experts_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            in_profile_run=False,
            moe_comm_type=MoECommType.MC2,
            moe_comm_method=moe_comm_method,
            eplb_heat_collection_status=False,
        ),
    )
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace(all_moe_layers=None))
    monkeypatch.setattr(routed_experts_module, "get_moe_comm_method", lambda *_: moe_comm_method)
    monkeypatch.setattr(routed_experts_module, "get_moe_num_logical_experts", lambda *args, **kwargs: 3)
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    sync_lora_context = MagicMock()
    monkeypatch.setattr(routed_experts_module, "sync_lora_context", sync_lora_context)

    routed_experts.forward_impl(
        hidden_states=torch.randn(2, 4),
        router_logits=torch.randn(2, 3),
        input_ids=None,
    )

    published = [sync_call.args[1] for sync_call in sync_lora_context.call_args_list]
    assert published[:1] == [lora_context], "an idle batch in a multi-rank EP scope must still publish"
    assert published[-1] is None


@pytest.mark.parametrize(
    ("no_lora", "expected_publication"),
    [
        (None, "none"),
        (True, "clear_only"),
        (False, "publish_then_clear"),
    ],
)
def test_routed_experts_forward_impl_publishes_lora_context_only_for_active_batch(
    monkeypatch, no_lora, expected_publication
):
    """An idle (all -1) LoRA context must not reach the MoE comm singletons.

    Publishing it would make the token dispatcher exchange LoRA indices and the
    finalize stage split them, all for a delta that is zero by construction.
    """
    _disable_force_eplb(monkeypatch)
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    hidden_states = torch.randn(2, 4)
    prepared_hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 3)
    prepared_router_logits = torch.randn(2, 3)
    routed_out = torch.randn(2, 4)
    finalized = torch.randn(2, 4)
    quant_method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
    quant_method.apply = MagicMock(
        return_value=SimpleNamespace(
            routed_out=routed_out,
            expert_tokens=None,
            group_list_type=1,
            before_dispatch_evt=None,
            before_gmm2_evt=None,
            before_combine_evt=None,
            shared_activation_overlap_start_evt=None,
            swiglu_limit=0.0,
        )
    )
    object.__setattr__(routed_experts, "quant_method", quant_method)
    routed_experts.enable_npugraph_ex_static_kernel = False
    routed_experts.router = SimpleNamespace(
        _select_experts=MagicMock(return_value=(torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int64))),
        eplb_state=None,
    )
    routed_experts.moe_config = SimpleNamespace(num_experts=3, ep_rank=0, ep_size=1, is_sequence_parallel=False)
    routed_experts._expert_map = None
    routed_experts.log2phy = None
    routed_experts.n_shared_experts = 0
    routed_experts.global_redundant_expert_num = 0
    routed_experts._use_v2_model_runner = False
    routed_experts.dynamic_eplb = False
    routed_experts.return_with_event = False
    lora_context = None
    if no_lora is not None:
        lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=no_lora))
        routed_experts._ascend_moe_lora_context = lora_context
    moe_comm_method = MagicMock()
    moe_comm_method.prepare.return_value = SimpleNamespace(
        hidden_states=prepared_hidden_states,
        router_logits=prepared_router_logits,
        mc2_mask=None,
        padded_hidden_states_shape=torch.Size([2, 4]),
        pertoken_scale=None,
    )
    moe_comm_method.finalize.return_value = finalized
    monkeypatch.setattr(
        routed_experts_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            in_profile_run=False,
            moe_comm_type=MoECommType.MC2,
            moe_comm_method=moe_comm_method,
            eplb_heat_collection_status=False,
        ),
    )
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace(all_moe_layers=None))
    monkeypatch.setattr(routed_experts_module, "get_moe_comm_method", lambda *_: moe_comm_method)
    monkeypatch.setattr(routed_experts_module, "get_moe_num_logical_experts", lambda *args, **kwargs: 3)
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    sync_lora_context = MagicMock()
    monkeypatch.setattr(routed_experts_module, "sync_lora_context", sync_lora_context)

    result = routed_experts.forward_impl(
        hidden_states=hidden_states,
        router_logits=router_logits,
        input_ids=None,
    )

    assert result is finalized
    published = [sync_call.args[1] for sync_call in sync_lora_context.call_args_list]
    if expected_publication == "none":
        assert published == []
    elif expected_publication == "clear_only":
        assert published == [None]
    else:
        assert published == [lora_context, None]


def _make_unquant_method() -> AscendUnquantizedFusedMoEMethod:
    method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
    method.moe = SimpleNamespace(has_bias=False)
    method.lora_context = None
    method._lora_routing = None
    return method


def _make_unquant_mlp_input(lora_context, *, routing_kind: str):
    if routing_kind == "allgather":
        expanded_row_idx = torch.arange(2)
        topk_ids = torch.zeros((1, 2), dtype=torch.int64)
    else:
        expanded_row_idx = None
        topk_ids = None
    return SimpleNamespace(
        layer=SimpleNamespace(w13_weight=torch.zeros(4, 4), w2_weight=torch.zeros(4, 4)),
        hidden_states=torch.zeros(2, 4),
        need_trans=False,
        group_list=torch.tensor([2]),
        group_list_type=0,
        lora_context=lora_context,
        expanded_row_idx=expanded_row_idx,
        topk_ids=topk_ids,
    )


@pytest.mark.parametrize("lora_state", ["absent", "idle", "active"])
@pytest.mark.parametrize("routing_kind", ["allgather", "all2all", "missing"])
def test_unquant_apply_gmm1_applies_moe_lora_only_for_active_batch(monkeypatch, lora_state, routing_kind):
    """Idle contexts skip routing recovery instead of asserting on missing metadata."""
    method = _make_unquant_method()
    lora_context = None
    if lora_state != "absent":
        lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=lora_state == "idle"))
        if routing_kind == "all2all":
            lora_context.exchanged_lora_indices = torch.tensor([0, -1])
    mlp_compute_input = _make_unquant_mlp_input(lora_context, routing_kind=routing_kind)
    gate_up_out = torch.zeros(2, 4)
    routing = (torch.tensor([0, 0]), torch.tensor([0, -1]))
    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "npu_grouped_matmul",
        lambda **kwargs: [gate_up_out],
        raising=False,
    )

    with (
        patch("vllm_ascend.lora.fused_moe._recover_moe_lora_routing_allgather", return_value=routing) as allgather,
        patch("vllm_ascend.lora.fused_moe._recover_moe_lora_routing_all2all", return_value=routing) as all2all,
        patch("vllm_ascend.lora.fused_moe.moe_lora_apply_w13") as apply_w13,
    ):
        lora_active = lora_state == "active"
        if lora_active and routing_kind == "missing":
            with pytest.raises(AssertionError, match="MoE LoRA requires"):
                method.apply_gmm1(mlp_compute_input)
            return
        output = method.apply_gmm1(mlp_compute_input)

    assert output is gate_up_out
    if not lora_active:
        allgather.assert_not_called()
        all2all.assert_not_called()
        apply_w13.assert_not_called()
        assert method._lora_routing is None
        return
    if routing_kind == "allgather":
        allgather.assert_called_once_with(
            lora_context,
            mlp_compute_input.expanded_row_idx,
            mlp_compute_input.topk_ids,
        )
        all2all.assert_not_called()
    else:
        all2all.assert_called_once_with(lora_context, group_list=mlp_compute_input.group_list)
        allgather.assert_not_called()
    apply_w13.assert_called_once_with(
        lora_context,
        gate_up_out=gate_up_out,
        hidden_states=mlp_compute_input.hidden_states,
        lora_routing=routing,
    )


@pytest.mark.parametrize("has_routing", [False, True])
def test_unquant_apply_gmm2_applies_w2_delta_only_with_routing(monkeypatch, has_routing):
    method = _make_unquant_method()
    method.lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False))
    routing = (torch.tensor([0]), torch.tensor([0]))
    method._lora_routing = routing if has_routing else None
    mlp_compute_input = _make_unquant_mlp_input(method.lora_context, routing_kind="missing")
    down_out = torch.zeros(2, 4)
    silu_out = torch.zeros(2, 4)
    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "npu_grouped_matmul",
        lambda **kwargs: [down_out],
        raising=False,
    )

    with patch("vllm_ascend.lora.fused_moe.moe_lora_apply_w2") as apply_w2:
        output = method.apply_gmm2(mlp_compute_input, silu_out, None)

    assert output is down_out
    if not has_routing:
        apply_w2.assert_not_called()
        return
    apply_w2.assert_called_once_with(
        method.lora_context,
        down_out=down_out,
        silu_out=silu_out,
        lora_routing=routing,
    )
    assert method._lora_routing is None


class _Projection(nn.Module):
    def forward(self, hidden_states):
        return hidden_states * 2.0 + 1.0, None


class _Gate(nn.Module):
    def forward(self, hidden_states):
        return torch.zeros((*hidden_states.shape[:-1], 1), dtype=hidden_states.dtype), None


@pytest.mark.parametrize("with_gate", [False, True])
def test_shared_experts_part2_applies_optional_gate(with_gate):
    shared_experts_layer = SimpleNamespace(
        down_proj=_Projection(),
        expert_gate=_Gate() if with_gate else None,
    )
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.layer = shared_experts_layer
    hidden_states = torch.randn(3, 4)
    shared_act = torch.randn(3, 4)

    output = shared_experts.part2(hidden_states, shared_act)

    expected = shared_act * 2.0 + 1.0
    if with_gate:
        expected = expected * 0.5
    torch.testing.assert_close(output, expected)


def _make_quantized_situ_shared_experts(quant_type, gate_up_proj, down_proj):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        down_proj=down_proj,
    )
    shared_experts.multistream_overlap = False
    shared_experts.quant_type = quant_type
    with (
        patch("vllm_ascend.logger.configure_ascend_file_logging"),
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))),
    ):
        shared_experts.situ_activation = SituAndMul(beta=4.0, linear_beta=25.0)
    shared_experts.lora_context = None
    shared_experts.parallel_mode = MagicMock(
        return_value=SharedExpertParallelMode.TENSOR_PARALLEL,
    )
    return shared_experts


def _make_shared_expert_events():
    event = MagicMock()
    return RoutedMoEMilestones(
        shared_input_ready=event,
        router_output_ready=event,
        routed_dispatch_start=event,
        shared_activation_overlap_start=event,
        routed_combine_start=event,
    )


@pytest.mark.parametrize(
    ("quant_type", "has_scales", "has_active_lora", "expected_path"),
    [
        (QuantType.W8A8, True, False, SharedExpertMLPPath.A8_INT_FUSED),
        (QuantType.W4A8, True, False, SharedExpertMLPPath.A8_INT_FUSED),
        (QuantType.W4A8MXFP, True, False, SharedExpertMLPPath.A8_MXFP_FUSED),
        # These schemes retain their registered linear implementation.
        (QuantType.W8A8MXFP, True, False, SharedExpertMLPPath.W8A8_MXFP_LINEAR),
        (QuantType.W8A8FP, True, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W4A4MXFP, True, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.NONE, False, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        # LoRA must not bypass the linear wrappers even for A8 quantization.
        (QuantType.W8A8, True, True, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8MXFP, True, True, SharedExpertMLPPath.LINEAR_WRAPPER),
        # W8A8MXFP also preserves both linears before scales are initialized.
        (QuantType.W8A8MXFP, False, False, SharedExpertMLPPath.W8A8_MXFP_LINEAR),
        # A partially initialized quant layer must fail closed to wrappers.
        (QuantType.W8A8, False, False, SharedExpertMLPPath.LINEAR_WRAPPER),
    ],
)
def test_shared_expert_mlp_path_preserves_quant_and_lora_semantics(
    monkeypatch,
    quant_type,
    has_scales,
    has_active_lora,
    expected_path,
):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    gate_up_proj = SimpleNamespace()
    down_proj = SimpleNamespace()
    if has_scales:
        gate_up_proj.output_size_per_partition = 128
        gate_up_proj.weight_scale = torch.ones(128)
        down_proj.weight_scale = torch.ones(1)
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        down_proj=down_proj,
    )
    shared_experts.quant_type = quant_type
    shared_experts.lora_context = object() if has_active_lora else None
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: has_active_lora)

    assert shared_experts._select_mlp_path() is expected_path


@pytest.mark.parametrize("quant_type", [QuantType.W8A8, QuantType.W4A8])
@pytest.mark.parametrize(
    ("width", "use_situ", "expected_path"),
    [
        (704, False, SharedExpertMLPPath.A8_INT_FUSED),
        (192, False, SharedExpertMLPPath.A8_INT_FUSED),
        (128, False, SharedExpertMLPPath.A8_INT_FUSED),
        (352, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (176, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (64, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (352, True, SharedExpertMLPPath.A8_INT_FUSED),
    ],
)
def test_shared_expert_int_path_guards_dequant_swiglu_quant_width(
    monkeypatch,
    quant_type,
    width,
    use_situ,
    expected_path,
):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(output_size_per_partition=width, weight_scale=torch.ones(width)),
        down_proj=SimpleNamespace(weight_scale=torch.ones(1)),
    )
    shared_experts.quant_type = quant_type
    shared_experts.lora_context = None
    shared_experts.situ_activation = SimpleNamespace(beta=4.0, linear_beta=25.0) if use_situ else None
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)

    assert shared_experts._select_mlp_path() is expected_path


@pytest.mark.parametrize("has_expert_gate", [False, True])
def test_mxfp_shared_expert_preserves_output_gate(monkeypatch, has_expert_gate):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.multistream_overlap = False
    shared_experts.situ_activation = None
    shared_experts.swiglu_limit = None
    hidden_states = torch.tensor([[1.0, -1.0], [2.0, 1.0]])
    down_output = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
    gate_weight = torch.tensor([[1.0, 2.0]])
    expert_gate = MagicMock(side_effect=lambda x: (F.linear(x, gate_weight), None))
    shared_experts.layer = SimpleNamespace(down_proj=MagicMock(return_value=(down_output, None)))
    if has_expert_gate:
        shared_experts.layer.expert_gate = expert_gate
    quantized_x = torch.ones(2, 2)
    scale = torch.ones(2, 1)
    monkeypatch.setattr(
        shared_experts_module.torch.ops._C_ascend,
        "npu_swiglu_group_quant",
        MagicMock(return_value=(quantized_x, scale, None)),
        raising=False,
    )
    submitted = SubmittedSharedExpertGateUp(
        hidden_states=hidden_states,
        gate_up=torch.ones(2, 4),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.A8_MXFP_FUSED,
    )

    result = shared_experts._run_a8_mxfp_mlp(submitted, RoutedMoEMilestones())

    expected = down_output
    if has_expert_gate:
        expected = down_output * torch.sigmoid(F.linear(hidden_states, gate_weight))
        expert_gate.assert_called_once_with(hidden_states)
    else:
        expert_gate.assert_not_called()
    torch.testing.assert_close(result, expected)
    shared_experts.layer.down_proj.assert_called_once_with((quantized_x, scale))


@pytest.mark.parametrize("quant_type", [QuantType.W8A8, QuantType.W4A8])
@pytest.mark.parametrize("gate_mode", ["absent", "none", "present"])
@pytest.mark.parametrize("use_situ", [False, True])
@pytest.mark.parametrize("multistream_overlap", [False, True])
def test_int_shared_expert_preserves_output_gate(monkeypatch, quant_type, gate_mode, use_situ, multistream_overlap):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.multistream_overlap = multistream_overlap
    shared_experts.situ_activation = SimpleNamespace(beta=4.0, linear_beta=25.0) if use_situ else None
    shared_experts.swiglu_limit = 0.0
    shared_experts.quant_type = quant_type
    shared_experts.lora_context = None
    hidden_states = torch.tensor([[1.0, -1.0], [2.0, 1.0]], dtype=torch.bfloat16)
    down_output = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=hidden_states.dtype)
    gate_weight = torch.tensor([[1.0, 2.0]], dtype=hidden_states.dtype)
    expert_gate = MagicMock(side_effect=lambda x: (F.linear(x, gate_weight), None))
    gate_up_width = 128
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            output_size_per_partition=gate_up_width,
            weight_scale=torch.ones(gate_up_width),
            weight_scale_fp32=torch.ones(gate_up_width),
        ),
        down_proj=SimpleNamespace(weight=torch.ones(2, 2, dtype=torch.int8), weight_scale=torch.ones(2)),
    )
    if gate_mode != "absent":
        shared_experts.layer.expert_gate = expert_gate if gate_mode == "present" else None
    quantized_x = torch.ones(2, 2, dtype=torch.int8)
    scale = torch.ones(2)
    activation = MagicMock(return_value=(quantized_x, scale))
    down_matmul = MagicMock(return_value=down_output)
    current_stream = MagicMock()
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(
        shared_experts_module, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    monkeypatch.setattr(shared_experts_module.torch_npu, "npu_quant_matmul", down_matmul, raising=False)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(
        shared_experts_module.torch.ops,
        "_C_ascend",
        SimpleNamespace(dequant_situ_quant=activation, npu_dequant_swiglu_quant=activation),
    )
    path = shared_experts._select_mlp_path()
    assert path is SharedExpertMLPPath.A8_INT_FUSED
    submitted = SubmittedSharedExpertGateUp(
        hidden_states=hidden_states,
        gate_up=torch.ones(2, gate_up_width, dtype=torch.int32),
        gate_up_input_scale=torch.ones(2),
        local_dp_metadata=None,
        path=path,
    )
    milestones = RoutedMoEMilestones(
        shared_activation_overlap_start=MagicMock(),
        routed_combine_start=MagicMock(),
    )

    result = shared_experts._finish_shared_mlp(submitted, milestones)

    expected = down_output
    if gate_mode == "present":
        expected = down_output * torch.sigmoid(F.linear(hidden_states, gate_weight))
        expert_gate.assert_called_once_with(hidden_states)
    else:
        expert_gate.assert_not_called()
        assert result is down_output
    torch.testing.assert_close(result, expected)
    activation.assert_called_once()
    down_matmul.assert_called_once_with(
        quantized_x,
        shared_experts.layer.down_proj.weight,
        shared_experts.layer.down_proj.weight_scale,
        pertoken_scale=scale,
        bias=None,
        output_dtype=hidden_states.dtype,
    )
    expected_waits = (
        [call(milestones.shared_activation_overlap_start), call(milestones.routed_combine_start)]
        if multistream_overlap
        else []
    )
    assert current_stream.wait_event.call_args_list == expected_waits


def test_multistream_missing_required_milestone_fails_fast():
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.multistream_overlap = True

    with pytest.raises(RuntimeError, match="router_output_ready"):
        shared_experts._wait_for_milestone(None, "router_output_ready")


def test_partially_missing_routed_stage_milestones_fail_fast():
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.multistream_overlap = True
    milestones = RoutedMoEMilestones(
        routed_dispatch_start=MagicMock(),
        routed_combine_start=MagicMock(),
    )

    with pytest.raises(RuntimeError, match="shared_activation_overlap_start"):
        shared_experts._wait_for_routed_stage(
            milestones,
            milestones.shared_activation_overlap_start,
            "shared_activation_overlap_start",
        )


def test_fused_routed_backend_without_stage_events_runs_shared_mlp(monkeypatch):
    """A monolithic routed op, such as FusedMC2, has no stage events."""
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(),
        down_proj=SimpleNamespace(),
    )
    shared_experts.multistream_overlap = True
    shared_experts.quant_type = QuantType.NONE
    shared_experts.lora_context = None
    shared_experts.parallel_mode = MagicMock(return_value=SharedExpertParallelMode.TENSOR_PARALLEL)
    hidden_states = torch.randn(2, 4)
    gate_up = torch.randn(2, 8)
    activation = torch.randn(2, 4)
    expected = torch.randn(2, 4)
    shared_experts.part1 = MagicMock(return_value=gate_up)
    shared_experts.apply_activation = MagicMock(return_value=activation)
    shared_experts.part2 = MagicMock(return_value=expected)
    shared_input_ready = MagicMock()
    router_output_ready = MagicMock()
    milestones = RoutedMoEMilestones(
        shared_input_ready=shared_input_ready,
        router_output_ready=router_output_ready,
    )
    main_stream = MagicMock()
    auxiliary_stream = MagicMock()
    stream_state = {"current": main_stream}

    @contextmanager
    def switch_stream(stream, enabled):
        previous_stream = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = previous_stream

    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])

    result = shared_experts.forward(
        PreparedSharedExpertInput(hidden_states),
        milestones,
    )

    assert result is expected
    assert [wait.args[0] for wait in auxiliary_stream.wait_event.call_args_list] == [
        shared_input_ready,
        router_output_ready,
    ]
    main_stream.wait_stream.assert_called_once_with(auxiliary_stream)


def test_w8a8_shared_situ_uses_dequant_situ_quant(monkeypatch):
    gate_up_proj = SimpleNamespace(
        weight=torch.ones(4, 4, dtype=torch.int8),
        weight_scale=torch.ones(4),
        weight_scale_fp32=torch.ones(4),
    )
    down_proj = SimpleNamespace(
        weight=torch.ones(2, 4, dtype=torch.int8),
        weight_scale=torch.ones(2),
    )
    shared_experts = _make_quantized_situ_shared_experts(QuantType.W8A8, gate_up_proj, down_proj)
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    quantized_input = torch.ones(2, 4, dtype=torch.int8)
    input_scale = torch.ones(2)
    gate_up_out = torch.ones(2, 4, dtype=torch.int32)
    quantized_situ = torch.ones(2, 2, dtype=torch.int8)
    situ_scale = torch.ones(2)
    expected = torch.randn(2, 2, dtype=torch.bfloat16)
    dequant_situ_quant = MagicMock(return_value=(quantized_situ, situ_scale))

    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", MagicMock())
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(
        shared_experts_module.torch_npu,
        "npu_dynamic_quant",
        MagicMock(return_value=(quantized_input, input_scale)),
        raising=False,
    )
    monkeypatch.setattr(
        shared_experts_module.torch_npu,
        "npu_quant_matmul",
        MagicMock(side_effect=[gate_up_out, expected]),
    )
    monkeypatch.setattr(
        shared_experts_module.torch.ops,
        "_C_ascend",
        SimpleNamespace(dequant_situ_quant=dequant_situ_quant),
    )

    output = shared_experts.forward(
        PreparedSharedExpertInput(hidden_states),
        _make_shared_expert_events(),
    )

    assert output is expected
    situ_kwargs = dequant_situ_quant.call_args.kwargs
    assert situ_kwargs["x"] is gate_up_out
    assert situ_kwargs["beta"] == 4.0
    assert situ_kwargs["linear_beta"] == 25.0


def test_w4a8_mxfp_shared_situ_uses_situ_mx_quant(monkeypatch):
    quantized_input = torch.ones(2, 4, dtype=torch.float8_e4m3fn)
    input_scale = torch.ones(2, 1)
    gate_up_out = torch.randn(2, 4, dtype=torch.bfloat16)
    quantized_situ = torch.ones(2, 2, dtype=torch.float8_e4m3fn)
    situ_scale = torch.ones(2, 1)
    expected = torch.randn(2, 2, dtype=torch.bfloat16)
    gate_up_proj = MagicMock(return_value=(gate_up_out, None))
    gate_up_proj.weight_scale = torch.ones(1)
    down_proj = MagicMock(return_value=(expected, None))
    down_proj.weight_scale = torch.ones(1)
    shared_experts = _make_quantized_situ_shared_experts(QuantType.W4A8MXFP, gate_up_proj, down_proj)
    situ_mx_quant = MagicMock(return_value=(quantized_situ, situ_scale))

    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", MagicMock())
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(
        shared_experts_module.torch_npu,
        "npu_dynamic_mx_quant",
        MagicMock(return_value=(quantized_input, input_scale)),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace(situ_mx_quant=situ_mx_quant))
    monkeypatch.setattr(
        shared_experts_module,
        "situ_mx_quant",
        MagicMock(side_effect=AssertionError("shared experts must import the CANN operator at the call site")),
        raising=False,
    )

    output = shared_experts.forward(
        PreparedSharedExpertInput(torch.randn(2, 4, dtype=torch.bfloat16)),
        _make_shared_expert_events(),
    )

    assert output is expected
    situ_kwargs = situ_mx_quant.call_args.kwargs
    assert situ_kwargs["x"] is gate_up_out
    assert situ_kwargs["beta"] == 4.0
    assert situ_kwargs["linear_beta"] == 25.0
    assert situ_kwargs["dst_type"] == shared_experts_module.SITU_MX_DST_TYPE_E4M3FN


def test_w4a8_mxfp_gate_up_waits_for_router_output(monkeypatch):
    quantized_input = torch.ones(2, 4, dtype=torch.float8_e4m3fn)
    input_scale = torch.ones(2, 1)
    gate_up_out = torch.randn(2, 4, dtype=torch.bfloat16)
    quantized_act = torch.ones(2, 2, dtype=torch.float8_e4m3fn)
    act_scale = torch.ones(2, 1)
    expected = torch.randn(2, 2, dtype=torch.bfloat16)
    gate_up_proj = MagicMock(return_value=(gate_up_out, None))
    gate_up_proj.weight_scale = torch.ones(1)
    down_proj = MagicMock(return_value=(expected, None))
    down_proj.weight_scale = torch.ones(1)
    shared_experts = _make_quantized_situ_shared_experts(QuantType.W4A8MXFP, gate_up_proj, down_proj)
    shared_experts.multistream_overlap = True
    milestones = RoutedMoEMilestones(
        shared_input_ready=MagicMock(),
        router_output_ready=MagicMock(),
        routed_dispatch_start=MagicMock(),
        shared_activation_overlap_start=MagicMock(),
        routed_combine_start=MagicMock(),
    )
    auxiliary_stream = MagicMock()

    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(
        shared_experts_module.torch_npu,
        "npu_dynamic_mx_quant",
        MagicMock(return_value=(quantized_input, input_scale)),
        raising=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_nn",
        SimpleNamespace(situ_mx_quant=MagicMock(return_value=(quantized_act, act_scale))),
    )
    monkeypatch.setattr(
        shared_experts_module,
        "situ_mx_quant",
        MagicMock(side_effect=AssertionError("shared experts must import the CANN operator at the call site")),
        raising=False,
    )

    output = shared_experts.forward(
        PreparedSharedExpertInput(torch.randn(2, 4, dtype=torch.bfloat16)),
        milestones,
    )

    assert output is expected
    auxiliary_stream.wait_event.assert_any_call(milestones.router_output_ready)
    assert not any(
        call.args == (milestones.routed_dispatch_start,) for call in auxiliary_stream.wait_event.call_args_list
    )


def test_linear_wrapper_uses_cv_parallel_milestones(monkeypatch):
    activation = MagicMock()
    down_proj = MagicMock()
    down_proj.quant_method = None
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(),
        act_fn=activation,
        down_proj=down_proj,
        expert_gate=None,
    )
    shared_experts.multistream_overlap = True
    shared_experts.quant_type = QuantType.NONE
    shared_experts.lora_context = None
    shared_experts.parallel_mode = MagicMock(return_value=SharedExpertParallelMode.TENSOR_PARALLEL)
    hidden_states = torch.randn(2, 4)
    part1_out = torch.randn(2, 8)
    shared_act = torch.randn(2, 4)
    expected = torch.randn(2, 4)
    shared_experts.part1 = MagicMock(return_value=part1_out)
    activation.return_value = shared_act
    down_proj.return_value = (expected, None)
    milestones = RoutedMoEMilestones(
        shared_input_ready=MagicMock(),
        router_output_ready=MagicMock(),
        routed_dispatch_start=MagicMock(),
        shared_activation_overlap_start=MagicMock(),
        routed_combine_start=MagicMock(),
    )
    auxiliary_stream = MagicMock()
    main_stream = MagicMock()
    active_stream = {"stream": main_stream}

    @contextmanager
    def switch_stream(stream, *, enabled):
        previous_stream = active_stream["stream"]
        if enabled:
            active_stream["stream"] = stream
        try:
            yield
        finally:
            active_stream["stream"] = previous_stream

    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: active_stream["stream"])

    output = shared_experts.forward(
        PreparedSharedExpertInput(hidden_states),
        milestones,
    )

    assert output is expected
    assert auxiliary_stream.wait_event.call_args_list == [
        call(milestones.shared_input_ready),
        call(milestones.router_output_ready),
        call(milestones.shared_activation_overlap_start),
        call(milestones.routed_combine_start),
    ]
    main_stream.wait_stream.assert_called_once_with(auxiliary_stream)
    assert not any(
        call.args == (milestones.routed_dispatch_start,) for call in auxiliary_stream.wait_event.call_args_list
    )
    shared_experts.part1.assert_called_once_with(hidden_states)
    activation.assert_called_once_with(part1_out)
    down_proj.assert_called_once_with(shared_act)


def test_linear_wrapper_prepares_gate_input_before_router_stage(monkeypatch):
    operation_order = []
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    quantized_gate_input = torch.ones(2, 6, dtype=torch.float8_e4m3fn)
    gate_input_scale = torch.ones(2, 1)
    quantized_down_input = torch.ones(2, 4, dtype=torch.float8_e4m3fn)
    down_input_scale = torch.ones(2, 1)
    gate_up = torch.randn(2, 8, dtype=torch.bfloat16)
    shared_act = torch.randn(2, 4, dtype=torch.bfloat16)
    expected = torch.randn(2, 4, dtype=torch.bfloat16)

    quant_scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    quant_scheme.dynamic_mx_quant_scale_alg = 1
    gate_up_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=quant_scheme), mxfp8_tp_padding=(1, 1))
    down_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=quant_scheme))
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.layer = SimpleNamespace(gate_up_proj=gate_up_proj, down_proj=down_proj, act_fn=MagicMock())
    shared_experts.multistream_overlap = True
    shared_experts.quant_type = QuantType.W8A8MXFP
    shared_experts.lora_context = None
    shared_experts.parallel_mode = MagicMock(return_value=SharedExpertParallelMode.TENSOR_PARALLEL)

    def gate_up_side_effect(_value):
        operation_order.append("gate_up")
        return gate_up

    def activation_side_effect(_value):
        operation_order.append("activation")
        return shared_act

    def down_side_effect(*_args):
        operation_order.append("down")
        return expected

    shared_experts.part1 = MagicMock(side_effect=gate_up_side_effect)
    shared_experts.apply_activation = MagicMock(side_effect=activation_side_effect)
    shared_experts.part2 = MagicMock(side_effect=down_side_effect)
    milestones = RoutedMoEMilestones(
        shared_input_ready=MagicMock(),
        router_output_ready=MagicMock(),
        shared_activation_overlap_start=MagicMock(),
        routed_combine_start=MagicMock(),
    )
    stream = MagicMock()
    event_names = {
        milestones.shared_input_ready: "shared_input",
        milestones.router_output_ready: "router",
        milestones.shared_activation_overlap_start: "activation_overlap",
        milestones.routed_combine_start: "combine",
    }
    stream.wait_event.side_effect = lambda event: operation_order.append(f"wait_{event_names[event]}")

    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream)

    def dynamic_quant(value, **_kwargs):
        if value.shape[-1] == 6:
            operation_order.append("prequantize_gate_up")
            return quantized_gate_input, gate_input_scale
        operation_order.append("prequantize_down")
        return quantized_down_input, down_input_scale

    dynamic_quant = MagicMock(side_effect=dynamic_quant)
    monkeypatch.setattr(shared_experts_module.torch_npu, "npu_dynamic_mx_quant", dynamic_quant)

    prepared_execution = shared_experts.prepare_for_router_overlap(
        PreparedSharedExpertInput(hidden_states),
        milestones.shared_input_ready,
    )
    assert prepared_execution is not None
    submitted_gate_up = shared_experts.enqueue_gate_up_after_router(
        prepared_execution,
        milestones.router_output_ready,
    )
    result = shared_experts._finish_shared_mlp(
        submitted_gate_up,
        milestones,
    )

    assert result is expected
    assert operation_order == [
        "wait_shared_input",
        "prequantize_gate_up",
        "wait_router",
        "gate_up",
        "wait_activation_overlap",
        "activation",
        "prequantize_down",
        "wait_combine",
        "down",
    ]
    gate_quant_input = dynamic_quant.call_args_list[0].args[0]
    assert gate_quant_input.shape == (2, 6)
    torch.testing.assert_close(gate_quant_input[:, 1:5], hidden_states)
    assert dynamic_quant.call_args_list[0].kwargs == {
        "dst_type": torch.float8_e4m3fn,
        "scale_alg": 1,
    }
    prepared_gate_input = shared_experts.part1.call_args.args[0]
    assert isinstance(prepared_gate_input, PreparedLinearInput)
    assert prepared_gate_input.quantized is quantized_gate_input
    assert prepared_gate_input.scale is gate_input_scale
    assert prepared_gate_input.output_dtype == torch.bfloat16
    _, prepared_down_input = shared_experts.part2.call_args.args
    assert isinstance(prepared_down_input, PreparedLinearInput)
    assert prepared_down_input.quantized is quantized_down_input
    assert prepared_down_input.scale is down_input_scale
    assert prepared_down_input.output_dtype == torch.bfloat16


def test_linear_wrapper_preserves_prequantized_activation_for_down_proj(monkeypatch):
    quant_scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    down_proj = MagicMock(return_value=(torch.randn(2, 4), None))
    down_proj.quant_method = SimpleNamespace(quant_method=quant_scheme)
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.layer = SimpleNamespace(down_proj=down_proj)
    shared_experts.multistream_overlap = True
    shared_experts.lora_context = None
    shared_experts._wait_for_routed_stage = MagicMock()

    hidden_states = torch.randn(2, 4)
    quantized = torch.ones(2, 4, dtype=torch.float8_e4m3fn)
    scale = torch.ones(2, 1)
    prequantized_activation = (quantized, scale)
    shared_experts.apply_activation = MagicMock(return_value=prequantized_activation)
    submitted_gate_up = SubmittedSharedExpertGateUp(
        hidden_states=hidden_states,
        gate_up=torch.randn(2, 8),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)

    with patch.object(
        quant_scheme, "prepare_input_for_overlap", wraps=quant_scheme.prepare_input_for_overlap
    ) as prepare:
        result = shared_experts._finish_linear_wrapped_mlp(submitted_gate_up, RoutedMoEMilestones())

    assert result is down_proj.return_value[0]
    prepare.assert_not_called()
    down_proj.assert_called_once_with(prequantized_activation)
    assert down_proj.call_args.args[0] is prequantized_activation


@pytest.mark.parametrize(
    "device_type",
    [
        AscendDeviceType.A3,
        AscendDeviceType.A5,
    ],
)
@pytest.mark.parametrize(
    "parallel_mode",
    [SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL],
)
def test_k3_w4a8_mxfp_multistream_schedule_on_a3_and_a5(monkeypatch, parallel_mode, device_type):
    """Verify shared quantization and matmuls follow routed milestones on A3/A5."""
    quantized_input = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
    input_scale = torch.ones(4, 1)
    gate_up_out = torch.randn(4, 4, dtype=torch.bfloat16)
    quantized_activation = torch.ones(4, 2, dtype=torch.float8_e4m3fn)
    activation_scale = torch.ones(4, 1)
    shared_out = torch.randn(4, 2, dtype=torch.bfloat16)
    reduced_out = torch.randn(2, 2, dtype=torch.bfloat16)
    operation_order = []

    def gate_up(*_args):
        operation_order.append("shared_gate_up")
        return gate_up_out, None

    def down(*_args):
        operation_order.append("shared_down")
        return shared_out, None

    gate_up_proj = MagicMock(side_effect=gate_up)
    gate_up_proj.weight_scale = torch.ones(1)
    down_proj = MagicMock(side_effect=down)
    down_proj.weight_scale = torch.ones(1)
    shared_experts = _make_quantized_situ_shared_experts(QuantType.W4A8MXFP, gate_up_proj, down_proj)
    shared_experts.multistream_overlap = True
    shared_experts.parallel_mode = MagicMock(return_value=parallel_mode)

    milestones = RoutedMoEMilestones(
        shared_input_ready=MagicMock(),
        router_output_ready=MagicMock(),
        routed_dispatch_start=MagicMock(),
        shared_activation_overlap_start=MagicMock(),
        routed_combine_start=MagicMock(),
        routed_finalize_done=MagicMock(),
    )
    event_names = {
        milestones.shared_input_ready: "shared_input_ready",
        milestones.router_output_ready: "router_output_ready",
        milestones.shared_activation_overlap_start: "shared_activation_overlap_start",
        milestones.routed_combine_start: "routed_combine_start",
        milestones.routed_finalize_done: "routed_finalize_done",
    }
    main_stream = MagicMock()
    auxiliary_stream = MagicMock()
    stream_state = {"current": main_stream}

    @contextmanager
    def switch_stream(stream, enabled):
        previous_stream = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = previous_stream

    def dynamic_quant(_states, **_kwargs):
        operation_order.append("dynamic_quant")
        return quantized_input, input_scale

    def activation(**_kwargs):
        operation_order.append("shared_activation")
        return quantized_activation, activation_scale

    def reduce_scatter(_states):
        operation_order.append("reduce_scatter")
        return reduced_out

    auxiliary_stream.wait_event.side_effect = lambda event: operation_order.append(f"wait_{event_names[event]}")
    shared_experts._pad_and_reduce_scatter = MagicMock(side_effect=reduce_scatter)
    monkeypatch.setattr(shared_experts_module, "has_lora", lambda _: False)
    if hasattr(shared_experts_module, "get_current_hardware_profile"):
        monkeypatch.setattr(
            shared_experts_module,
            "get_current_hardware_profile",
            lambda: SimpleNamespace(supports=lambda _: device_type == AscendDeviceType.A5),
        )
    else:
        monkeypatch.setattr(shared_experts_module, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])
    monkeypatch.setattr(shared_experts_module, "_EXTRA_CTX", SimpleNamespace(num_tokens=4))
    monkeypatch.setattr(shared_experts_module.torch_npu, "npu_dynamic_mx_quant", dynamic_quant, raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace(situ_mx_quant=MagicMock(side_effect=activation)))
    monkeypatch.setattr(
        shared_experts_module,
        "situ_mx_quant",
        MagicMock(side_effect=AssertionError("shared experts must import the CANN operator at the call site")),
        raising=False,
    )

    result = shared_experts.forward(
        PreparedSharedExpertInput(torch.randn(4, 4, dtype=torch.bfloat16), is_gathered=True),
        milestones,
        defer_output_wait=True,
    )

    assert result is reduced_out
    assert operation_order == [
        "wait_shared_input_ready",
        "dynamic_quant",
        "wait_router_output_ready",
        "shared_gate_up",
        "wait_shared_activation_overlap_start",
        "shared_activation",
        "wait_routed_combine_start",
        "shared_down",
        "wait_routed_finalize_done",
        "reduce_scatter",
    ]
    main_stream.wait_stream.assert_not_called()
    shared_experts.wait_for_output()
    main_stream.wait_stream.assert_called_once_with(auxiliary_stream)


@pytest.mark.parametrize(
    (
        "weights_replicated",
        "native_sequence_parallel",
        "expected_mode",
    ),
    [
        (False, False, SharedExpertParallelMode.TENSOR_PARALLEL),
        (True, False, SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY),
        # Decoupled: SP no longer implies weight replication.
        # SP+DP -> SEQUENCE_PARALLEL_SEDP (replicated weights, compute on the shard).
        # SP-only -> SEQUENCE_PARALLEL_ONLY (TP-sharded weights, gather then TP).
        (True, True, SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP),
        (False, True, SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY),
    ],
)
def test_shared_expert_parallel_mode_matches_activation_and_weight_layout(
    weights_replicated,
    native_sequence_parallel,
    expected_mode,
):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.weights_replicated = weights_replicated
    shared_experts.moe_config = SimpleNamespace(
        is_sequence_parallel=native_sequence_parallel,
        tp_size=1,
        tp_rank=0,
        ep_size=2,
        tp_group=SimpleNamespace(world_size=2, rank_in_group=1),
    )

    assert shared_experts.parallel_mode() is expected_mode


@pytest.mark.parametrize("num_tokens,routed_rows", [(0, 0), (5, 5), (5, 6)])
def test_local_shared_expert_dp_pads_splits_gathers_and_unpads(monkeypatch, num_tokens, routed_rows):
    expert = AscendSharedExperts.__new__(AscendSharedExperts)
    tp_group = MagicMock(world_size=2, rank_in_group=1)
    expert.moe_config = SimpleNamespace(tp_group=tp_group, is_sequence_parallel=False)
    expert.weights_replicated = True
    expert.multistream_overlap = False
    hidden = torch.arange(num_tokens * 2, dtype=torch.float32).view(num_tokens, 2)
    local, metadata = expert._prepare_local_dp_input(hidden)
    padded = F.pad(hidden, (0, 0, 0, num_tokens % 2))
    assert metadata == (num_tokens, num_tokens % 2)
    torch.testing.assert_close(local, padded[padded.shape[0] // 2 :])
    tp_group.all_gather.return_value = padded
    gate = local[:, :1]
    expert.layer = SimpleNamespace(
        act_fn=nn.Identity(), down_proj=lambda x: (x, None), expert_gate=lambda x: (gate, None)
    )
    combine = MagicMock(return_value=local)
    monkeypatch.setattr(torch.npu, "current_stream", MagicMock())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", MagicMock())
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.qwen4_exp.moe_gate_add", SimpleNamespace(shared_expert_gate_add=combine)
    )
    submitted = SubmittedSharedExpertGateUp(
        hidden_states=local,
        gate_up=local,
        gate_up_input_scale=None,
        local_dp_metadata=metadata,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )
    routed = padded[:routed_rows]
    result = expert.forward(
        PreparedSharedExpertInput(hidden),
        RoutedMoEMilestones(),
        submitted_gate_up=submitted,
        routed_output=routed,
        routed_output_is_reduced=True,
    )
    # For five tokens, rank 1 starts at row 3 with or without global padding.
    combine.assert_called_once_with(local, gate, routed, 3 if num_tokens else 0)
    tp_group.all_gather.assert_called_once_with(local, dim=0)
    torch.testing.assert_close(result, hidden)


@pytest.mark.parametrize(
    "metadata",
    [
        (5, 1, 2, 0, 2, 5),  # Wrong local stride: would shift rank 1's rows.
        (5, 0, 2, 1, 3, 5),  # Padding disagrees with the actual split.
        (5, 1, 2, 1, 3, 7),  # Dispatcher/global token count mismatch.
        (5, 1, 2, 1, 3, 4),
        (5, 1, 2, 2, 3, 5),
        (5, 1, 0, 0, 3, 5),
        (-1, 1, 2, 0, 0, 0),
    ],
)
def test_shared_gate_add_rejects_incompatible_split(metadata):
    with pytest.raises(ValueError):
        shared_experts_module.validate_shared_gate_add_shard_layout(*metadata)


@pytest.mark.parametrize("num_tokens", [4, 5])
def test_sequence_parallel_only_gathers_unpads_pads_and_reduce_scatters(monkeypatch, num_tokens):
    """SP-only (TP-sharded weights): all-gather + unpad the shard up front,
    pad + reduce-scatter the full output back to the SP shard layout."""
    tp_size = 2
    shard_size = (num_tokens + tp_size - 1) // tp_size
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.moe_config = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=tp_size, rank_in_group=0),
    )
    hidden_shard = torch.randn(shard_size, 2)
    gathered = torch.randn(shard_size * tp_size, 2)
    all_gather = MagicMock(return_value=gathered)
    reduce_scatter = MagicMock(return_value=torch.zeros(shard_size, 2))
    pad_rows = MagicMock(side_effect=lambda x, rows: F.pad(x, (0, 0, 0, rows)))
    monkeypatch.setattr(shared_experts_module, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(shared_experts_module, "tensor_model_parallel_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(shared_experts_module, "pad_rows", pad_rows)
    monkeypatch.setattr(shared_experts_module, "_EXTRA_CTX", SimpleNamespace(num_tokens=num_tokens))

    full_input = shared_experts._gather_sp_input(hidden_shard)
    all_gather.assert_called_once_with(hidden_shard, dim=0)
    torch.testing.assert_close(full_input, gathered[:num_tokens])

    full_output = torch.randn(num_tokens, 2)
    shared_experts._pad_and_reduce_scatter(full_output)
    reduce_scatter.assert_called_once()
    scattered = reduce_scatter.call_args.args[0]
    assert reduce_scatter.call_args.kwargs["dim"] == 0
    assert scattered.shape[0] == shard_size * tp_size
    torch.testing.assert_close(scattered[:num_tokens], full_output)
    if num_tokens % tp_size:
        pad_rows.assert_called_once_with(full_output, tp_size - num_tokens % tp_size)
        torch.testing.assert_close(
            scattered[num_tokens:],
            torch.zeros(tp_size - num_tokens % tp_size, 2),
        )
    else:
        pad_rows.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "multistream_overlap", "starts_all_gather", "reuse_input_event"),
    [
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, True, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, True, True),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, False, False, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP, True, False, False),
        (SharedExpertParallelMode.TENSOR_PARALLEL, True, False, False),
    ],
)
def test_early_all_gather_only_runs_for_sp_with_tp_sharded_weights(
    monkeypatch,
    mode,
    multistream_overlap,
    starts_all_gather,
    reuse_input_event,
):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.multistream_overlap = multistream_overlap
    shared_experts.parallel_mode = MagicMock(return_value=mode)
    hidden_states = torch.randn(2, 4)
    gathered_states = torch.randn(4, 4)
    all_gather = MagicMock(return_value=gathered_states)
    main_stream = MagicMock()
    auxiliary_stream = MagicMock()
    input_ready = MagicMock()
    all_gather_done = MagicMock()
    main_stream.record_event.return_value = input_ready
    auxiliary_stream.record_event.return_value = all_gather_done
    stream_state = {"current": main_stream}

    @contextmanager
    def switch_stream(stream, enabled):
        previous_stream = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = previous_stream

    monkeypatch.setattr(shared_experts_module, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])

    prepared = shared_experts.prepare_input_async(hidden_states, input_ready=input_ready if reuse_input_event else None)

    if starts_all_gather:
        assert prepared.hidden_states is gathered_states
        assert prepared.is_gathered
        assert prepared.ready_event is all_gather_done
        if reuse_input_event:
            main_stream.record_event.assert_not_called()
        else:
            main_stream.record_event.assert_called_once_with()
        auxiliary_stream.wait_event.assert_called_once_with(input_ready)
        all_gather.assert_called_once_with(hidden_states, dim=0)
        auxiliary_stream.record_event.assert_called_once_with()
    else:
        assert prepared.hidden_states is hidden_states
        assert not prepared.is_gathered
        assert prepared.ready_event is None
        main_stream.record_event.assert_not_called()
        all_gather.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "multistream_overlap", "gathers_before_routed"),
    [
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, True),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, False, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP, True, False),
        (SharedExpertParallelMode.TENSOR_PARALLEL, True, False),
    ],
)
def test_prepare_input_before_routed_keeps_tp_gather_on_calling_stream(
    monkeypatch,
    mode,
    multistream_overlap,
    gathers_before_routed,
):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.multistream_overlap = multistream_overlap
    shared_experts.parallel_mode = MagicMock(return_value=mode)
    hidden_states = torch.randn(2, 4)
    gathered_states = torch.randn(4, 4)
    default_stream = MagicMock()

    def all_gather(states, dim):
        assert states is hidden_states
        assert dim == 0
        assert shared_experts_module.torch.npu.current_stream() is default_stream
        return gathered_states

    all_gather_mock = MagicMock(side_effect=all_gather)
    monkeypatch.setattr(shared_experts_module, "tensor_model_parallel_all_gather", all_gather_mock)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: default_stream)

    prepared = shared_experts.prepare_input_before_routed(hidden_states)

    if gathers_before_routed:
        assert prepared.hidden_states is gathered_states
        assert prepared.is_gathered
        assert prepared.ready_event is None
        all_gather_mock.assert_called_once_with(hidden_states, dim=0)
    else:
        assert prepared.hidden_states is hidden_states
        assert not prepared.is_gathered
        all_gather_mock.assert_not_called()


@pytest.mark.parametrize("hidden_dim_unpadded", [0, 3])
def test_sp_multistream_custom_op_fake_returns_local_token_shape(hidden_dim_unpadded):
    routed_states = torch.randn(2, 4)
    gathered_shared_states = torch.randn(8, 6)

    shared_out, routed_out = fused_moe_module._ascend_moe_forward_shared_sp_fake(
        routed_states,
        router_logits=torch.randn(2, 4),
        shared_experts_input=gathered_shared_states,
        input_ids=None,
        layer_name="layer",
        hidden_dim_unpadded=hidden_dim_unpadded,
    )

    assert shared_out.shape == torch.Size([2, 6])
    expected_routed_width = hidden_dim_unpadded or routed_states.shape[-1]
    assert routed_out.shape == torch.Size([2, expected_routed_width])


@pytest.mark.parametrize(
    ("mode", "multistream_overlap", "has_routed_input_transform", "uses_sp_custom_op"),
    [
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, True, True),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, True, False, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, False, True, False),
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP, True, True, False),
        (SharedExpertParallelMode.TENSOR_PARALLEL, True, True, False),
    ],
)
def test_runner_selects_sp_multistream_custom_op(
    monkeypatch,
    mode,
    multistream_overlap,
    has_routed_input_transform,
    uses_sp_custom_op,
):
    upstream_forward_entry = object()
    moe_config = SimpleNamespace(hidden_dim=4, ep_size=1, deepgemm_mega_moe=False)
    routed_experts = SimpleNamespace(
        quant_type=QuantType.NONE,
        quant_method=object(),
        return_with_event=False,
    )
    shared_executor = SimpleNamespace(
        multistream_overlap=multistream_overlap,
        parallel_mode=MagicMock(return_value=mode),
        megamoe_shared_fusion=MagicMock(return_value=SimpleNamespace()),
    )

    def init_base_runner(
        runner,
        layer_name,
        config,
        _router,
        experts,
        _enable_dbo,
        gate,
        shared_experts,
        _shared_expert_gate,
        routed_input_transform,
        routed_output_transform,
        routed_scaling_factor,
        routed_scale_mode=None,
    ):
        nn.Module.__init__(runner)
        runner.layer_name = layer_name
        runner.moe_config = config
        runner.routed_experts = experts
        runner._shared_experts = shared_experts
        runner._gate = gate
        runner.routed_input_transform = routed_input_transform
        runner.routed_output_transform = routed_output_transform
        runner.routed_scaling_factor = routed_scaling_factor
        runner.routed_scale_mode = routed_scale_mode
        runner._forward_entry = upstream_forward_entry

    monkeypatch.setattr(fused_moe_module.MoERunner, "__init__", init_base_runner)
    monkeypatch.setattr(fused_moe_module, "AscendSharedExperts", MagicMock(return_value=shared_executor))
    monkeypatch.setattr(fused_moe_module, "get_tp_group", MagicMock(return_value=object()))
    monkeypatch.setattr(fused_moe_module, "get_dp_group", MagicMock(return_value=object()))
    monkeypatch.setattr(fused_moe_module, "setup_moe_comm_method", MagicMock())
    monkeypatch.setattr(fused_moe_module, "get_moe_comm_method", MagicMock(return_value=None))

    runner = AscendMoERunner(
        "model.layers.0.mlp",
        moe_config,
        router=object(),
        routed_experts=routed_experts,
        shared_experts=object(),
        routed_input_transform=object() if has_routed_input_transform else None,
    )

    if uses_sp_custom_op:
        assert runner._forward_entry is torch.ops.vllm.ascend_moe_forward_shared_sp
    else:
        assert runner._forward_entry is upstream_forward_entry


@pytest.mark.parametrize(
    "parallel_mode",
    [SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL],
)
def test_sp_multistream_all_gather_starts_before_routed_input_transform(monkeypatch, parallel_mode):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    hidden_states = torch.randn(4, 4)
    gathered_states = torch.randn(8, 4)
    routed_states = torch.randn(4, 2)
    all_gather_done = MagicMock()
    operation_order = []
    current_stream = MagicMock()
    current_stream.wait_event.side_effect = lambda event: operation_order.append("wait_all_gather")

    def prepare_input(states):
        operation_order.append("all_gather")
        assert states is hidden_states
        return PreparedSharedExpertInput(gathered_states, is_gathered=True, ready_event=all_gather_done)

    def latent_down(states):
        operation_order.append("latent_down")
        assert states is hidden_states
        return routed_states, None

    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=parallel_mode),
        prepare_input_async=MagicMock(side_effect=prepare_input),
    )
    runner.routed_input_transform = MagicMock(side_effect=latent_down)
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)

    result, shared_input = runner.apply_routed_input_transform(hidden_states)

    assert result is routed_states
    assert shared_input is gathered_states
    assert operation_order == ["all_gather", "latent_down", "wait_all_gather"]
    current_stream.wait_event.assert_called_once_with(all_gather_done)


@pytest.mark.parametrize(
    "parallel_mode",
    [SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL],
)
def test_runner_without_routed_input_transform_keeps_original_shared_input_path(
    parallel_mode,
):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    hidden_states = torch.randn(4, 4)
    runner._shared_experts = object()
    runner.routed_input_transform = None
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=parallel_mode),
        prepare_input_async=MagicMock(),
    )

    routed_input, shared_input = runner.apply_routed_input_transform(hidden_states)

    assert routed_input is hidden_states
    assert shared_input is hidden_states
    runner.ascend_shared_experts.prepare_input_async.assert_not_called()


@pytest.mark.parametrize(
    "parallel_mode",
    [SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL],
)
def test_sp_multistream_reduce_scatter_overlaps_routed_output_transform(
    parallel_mode,
):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    latent_states = torch.randn(4, 2)
    full_states = torch.randn(4, 4)
    operation_order = []

    def latent_up(states):
        operation_order.append("latent_up")
        assert states is latent_states
        return full_states, None

    runner.routed_output_transform = MagicMock(side_effect=latent_up)
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=parallel_mode),
        wait_for_output=MagicMock(side_effect=lambda: operation_order.append("join_shared_output")),
    )

    result = runner.apply_routed_output_transform(latent_states)

    assert result is full_states
    assert operation_order == ["latent_up", "join_shared_output"]


@pytest.mark.parametrize(
    "parallel_mode",
    [SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL],
)
def test_runner_without_routed_output_transform_does_not_defer_shared_output_join(
    parallel_mode,
):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    fused_output = torch.randn(4, 4)
    runner.routed_output_transform = None
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=parallel_mode),
        wait_for_output=MagicMock(),
    )

    result = runner.apply_routed_output_transform(fused_output)

    assert result is fused_output
    runner.ascend_shared_experts.wait_for_output.assert_not_called()


@pytest.mark.parametrize(
    ("parallel_mode", "early_reduce_scatter"),
    [
        (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, False),
        (SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL, False),
        (SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL, True),
    ],
)
def test_sp_multistream_down_projection_overlaps_combine_and_orders_reduce_scatter(
    monkeypatch,
    parallel_mode,
    early_reduce_scatter,
):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(),
        down_proj=SimpleNamespace(),
    )
    shared_experts.multistream_overlap = True
    shared_experts.quant_type = QuantType.NONE
    shared_experts.lora_context = None
    shared_experts.parallel_mode = MagicMock(return_value=parallel_mode)
    hidden_states = torch.randn(4, 4)
    part1_out = torch.randn(4, 8)
    shared_out = torch.randn(4, 4)
    shared_act = torch.randn(4, 4)
    reduced_out = torch.randn(2, 4)
    operation_order = []
    shared_experts.part1 = MagicMock(return_value=part1_out)
    shared_experts.apply_activation = MagicMock(return_value=shared_act)

    def run_down_projection(*_args):
        operation_order.append("down_projection")
        return shared_out

    def run_reduce_scatter(*_args):
        operation_order.append("reduce_scatter")
        return reduced_out

    shared_experts.part2 = MagicMock(side_effect=run_down_projection)
    shared_experts._gather_sp_input = MagicMock()
    shared_experts._pad_and_reduce_scatter = MagicMock(side_effect=run_reduce_scatter)
    default_stream = MagicMock()
    auxiliary_stream = MagicMock()
    stream_state = {"current": default_stream}
    milestones = RoutedMoEMilestones(
        shared_input_ready=MagicMock(),
        router_output_ready=MagicMock(),
        routed_dispatch_start=MagicMock(),
        shared_activation_overlap_start=MagicMock(),
        routed_combine_start=MagicMock(),
        routed_finalize_done=MagicMock(),
    )

    @contextmanager
    def switch_stream(stream, enabled):
        previous_stream = stream_state["current"]
        if enabled:
            stream_state["current"] = stream
        try:
            yield
        finally:
            stream_state["current"] = previous_stream

    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", switch_stream)
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", lambda: auxiliary_stream)
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: stream_state["current"])

    def record_wait(event):
        if event is milestones.routed_combine_start:
            operation_order.append("wait_before_combine")
        elif event is milestones.routed_finalize_done:
            operation_order.append("wait_after_routed_finalize")

    monkeypatch.setattr(shared_experts_module, "_EXTRA_CTX", SimpleNamespace(num_tokens=hidden_states.shape[0]))
    auxiliary_stream.wait_event.side_effect = record_wait

    result = shared_experts.forward(
        PreparedSharedExpertInput(hidden_states, is_gathered=True),
        milestones,
        defer_output_wait=True,
        early_reduce_scatter=early_reduce_scatter,
    )

    assert result is reduced_out
    shared_experts._gather_sp_input.assert_not_called()
    expected_order = ["wait_before_combine", "down_projection"]
    if not early_reduce_scatter:
        expected_order.append("wait_after_routed_finalize")
    assert operation_order == [*expected_order, "reduce_scatter"]
    auxiliary_stream.wait_event.assert_any_call(milestones.shared_activation_overlap_start)
    shared_experts.apply_activation.assert_called_once_with(part1_out)
    shared_experts.part2.assert_called_once()
    part2_hidden_states, part2_shared_act = shared_experts.part2.call_args.args
    torch.testing.assert_close(part2_hidden_states, hidden_states)
    assert part2_shared_act is shared_act
    shared_experts._pad_and_reduce_scatter.assert_called_once_with(shared_out)
    default_stream.wait_stream.assert_not_called()

    shared_experts.wait_for_output()

    default_stream.wait_stream.assert_called_once_with(auxiliary_stream)

    default_stream.wait_stream.reset_mock()
    shared_experts.forward(
        PreparedSharedExpertInput(hidden_states, is_gathered=True),
        milestones,
        defer_output_wait=False,
        early_reduce_scatter=early_reduce_scatter,
    )
    default_stream.wait_stream.assert_called_once_with(auxiliary_stream)


def test_sequence_parallel_sedp_forward_skips_token_comms(monkeypatch):
    """SP+DP (replicated weights) computes directly on the SP shard without
    any token gather/scatter."""
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(),
        down_proj=SimpleNamespace(),
    )  # no weight_scale -> dense split path
    shared_experts.multistream_overlap = False
    shared_experts.quant_type = QuantType.NONE
    shared_experts.lora_context = None
    shared_experts.parallel_mode = MagicMock(return_value=SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP)
    hidden_states = torch.randn(2, 4)
    part1_out = torch.randn(2, 8)
    shared_act = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    shared_experts.part1 = MagicMock(return_value=part1_out)
    shared_experts.apply_activation = MagicMock(return_value=shared_act)
    shared_experts.part2 = MagicMock(return_value=shared_out)
    current_stream = MagicMock()
    milestones = RoutedMoEMilestones()
    all_gather = MagicMock()
    reduce_scatter = MagicMock()
    monkeypatch.setattr(shared_experts_module, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(shared_experts_module, "tensor_model_parallel_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", MagicMock())
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: current_stream)

    output = shared_experts.forward(
        PreparedSharedExpertInput(hidden_states),
        milestones,
    )

    assert output is shared_out
    all_gather.assert_not_called()
    reduce_scatter.assert_not_called()
    shared_experts.part1.assert_called_once_with(hidden_states)
    shared_experts.apply_activation.assert_called_once_with(part1_out)
    shared_experts.part2.assert_called_once_with(hidden_states, shared_act)
    current_stream.wait_event.assert_not_called()


def test_active_shared_expert_lora_uses_dense_wrappers(monkeypatch):
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.layer = SimpleNamespace(
        gate_up_proj=SimpleNamespace(output_size_per_partition=128, weight_scale=torch.ones(128)),
        down_proj=SimpleNamespace(weight_scale=torch.ones(1)),
    )
    shared_experts.multistream_overlap = False
    shared_experts.quant_type = QuantType.W8A8
    shared_experts.parallel_mode = MagicMock(return_value=SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP)
    hidden_states = torch.randn(2, 4)
    part1_out = torch.randn(2, 8)
    shared_act = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    shared_experts.part1 = MagicMock(return_value=part1_out)
    shared_experts.apply_activation = MagicMock(return_value=shared_act)
    shared_experts.part2 = MagicMock(return_value=shared_out)
    current_stream = MagicMock()
    lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False))
    milestones = RoutedMoEMilestones()

    monkeypatch.setattr(shared_experts_module, "npu_stream_switch", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(shared_experts_module, "shared_experts_calculation_stream", MagicMock())
    monkeypatch.setattr(shared_experts_module.torch.npu, "current_stream", lambda: current_stream)
    shared_experts.set_lora_context(lora_context)

    with patch.object(shared_experts_module.torch_npu, "npu_dynamic_quant", create=True) as dynamic_quant:
        output = shared_experts.forward(
            PreparedSharedExpertInput(hidden_states),
            milestones,
        )

    assert output is shared_out
    dynamic_quant.assert_not_called()
    shared_experts.part1.assert_called_once_with(hidden_states)
    shared_experts.apply_activation.assert_called_once_with(part1_out)
    shared_experts.part2.assert_called_once_with(hidden_states, shared_act)


@pytest.mark.parametrize("has_shared_experts", [False, True])
def test_set_lora_context_updates_experts(has_shared_experts):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace()
    shared_experts = MagicMock() if has_shared_experts else None
    runner.ascend_shared_experts = shared_experts
    lora_context = object()

    runner.set_lora_context(lora_context)

    assert runner.routed_experts._ascend_moe_lora_context is lora_context
    if shared_experts is not None:
        shared_experts.set_lora_context.assert_called_once_with(lora_context)


@pytest.mark.parametrize("has_shared_experts", [False, True])
def test_forward_impl_returns_current_runner_contract(monkeypatch, has_shared_experts):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 3)
    input_ids = torch.tensor([11, 22])
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    prepared_shared_input = PreparedSharedExpertInput(hidden_states)
    ascend_shared_experts = SimpleNamespace(
        multistream_overlap=False,
        prepare_input_before_routed=MagicMock(return_value=prepared_shared_input),
        forward=MagicMock(return_value=shared_out),
    )
    milestones = RoutedMoEMilestones()
    runner.routed_experts = SimpleNamespace(
        forward_impl=MagicMock(return_value=(routed_out, milestones) if has_shared_experts else routed_out)
    )
    runner.ascend_shared_experts = ascend_shared_experts if has_shared_experts else None
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    current_stream = MagicMock()

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    # Milestones are only recorded when the shared-expert multistream overlap
    # is enabled; enable it so the recording contract is exercised here.
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    result = runner._forward_impl(
        hidden_states,
        router_logits,
        shared_experts_input=None,
        input_ids=input_ids,
    )

    if has_shared_experts:
        ascend_shared_experts.prepare_input_before_routed.assert_called_once_with(hidden_states)
        runner.routed_experts.forward_impl.assert_called_once_with(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )
        assert result[0] is shared_out
        assert result[1] is routed_out
        assert milestones.shared_input_ready is current_stream.record_event.return_value
        assert milestones.router_output_ready is current_stream.record_event.return_value
        ascend_shared_experts.forward.assert_called_once_with(
            prepared_shared_input,
            milestones,
            defer_output_wait=False,
        )
    else:
        runner.routed_experts.forward_impl.assert_called_once_with(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )
        assert result is routed_out
        ascend_shared_experts.forward.assert_not_called()


def test_forward_impl_gathers_sp_input_before_routed_collectives(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    hidden_states = torch.randn(2, 4)
    gathered_states = torch.randn(4, 4)
    router_logits = torch.randn(2, 3)
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    milestones = RoutedMoEMilestones()
    operation_order = []
    prepared_execution = PreparedSharedExpertExecution(
        hidden_states=gathered_states,
        gate_up_input=gathered_states,
        local_dp_metadata=None,
    )
    submitted_gate_up = SubmittedSharedExpertGateUp(
        hidden_states=gathered_states,
        gate_up=torch.randn_like(gathered_states),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )

    def prepare_input(states):
        operation_order.append("tp_all_gather")
        assert states is hidden_states
        return PreparedSharedExpertInput(gathered_states, is_gathered=True)

    def routed_forward(**kwargs):
        operation_order.append("routed_collectives")
        assert kwargs["hidden_states"] is hidden_states
        return routed_out, milestones

    def prepare_for_router_overlap(prepared_input, event):
        operation_order.append("shared_prepare")
        assert prepared_input.hidden_states is gathered_states
        assert event is shared_input_ready
        return prepared_execution

    def enqueue_gate_up(actual_execution, event):
        operation_order.append("shared_gate_up")
        assert actual_execution is prepared_execution
        assert event is shared_input_ready
        return submitted_gate_up

    def shared_forward(prepared_input, routed_milestones, **kwargs):
        operation_order.append("shared_compute")
        assert prepared_input.hidden_states is gathered_states
        assert routed_milestones is milestones
        assert kwargs == {
            "defer_output_wait": False,
            "submitted_gate_up": submitted_gate_up,
        }
        return shared_out

    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY),
        prepare_input_before_routed=MagicMock(side_effect=prepare_input),
        prepare_for_router_overlap=MagicMock(side_effect=prepare_for_router_overlap),
        enqueue_gate_up_after_router=MagicMock(side_effect=enqueue_gate_up),
        forward=MagicMock(side_effect=shared_forward),
    )
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(side_effect=routed_forward))
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    shared_input_ready = MagicMock()
    routed_finalize_done = MagicMock()
    current_stream = MagicMock()
    current_stream.record_event.side_effect = [shared_input_ready, routed_finalize_done]

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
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
    assert operation_order == [
        "tp_all_gather",
        "shared_prepare",
        "shared_gate_up",
        "routed_collectives",
        "shared_compute",
    ]
    assert milestones.shared_input_ready is shared_input_ready
    assert milestones.router_output_ready is shared_input_ready
    assert milestones.routed_finalize_done is routed_finalize_done


@pytest.mark.parametrize("capture", [False, True])
def test_shared_expert_exclusion_stays_in_superkernel_capture(capture):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace()
    runner.routed_input_transform = None
    runner.ascend_shared_experts = SimpleNamespace(multistream_overlap=True)
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    runner._can_overlap_sp_shared_with = MagicMock(side_effect=RuntimeError("shared expert failure"))

    with (
        patch.object(torch.npu, "super_kernel_scope_begin") as begin,
        patch.object(torch.npu, "super_kernel_scope_end") as end,
        pytest.raises(RuntimeError, match="shared expert failure"),
        super_kernel_scope("full_model", capture),
    ):
        runner._forward_impl(torch.empty(0), torch.empty(0), None)

    assert begin.call_args_list == ([call("full_model"), call(None)] if capture else [])
    assert end.call_args_list == ([call(None), call("full_model")] if capture else [])


def test_forward_impl_records_router_milestones(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    hidden_states = torch.randn(2, 4, dtype=torch.float16)
    router_input_fp32 = hidden_states.float()
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    gate_weight = torch.randn(3, 4, dtype=torch.float32)
    runner.gate = SimpleNamespace(weight_fp32=gate_weight)
    milestones = RoutedMoEMilestones()
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed_out, milestones)))
    prepared_shared_input = PreparedSharedExpertInput(hidden_states)
    runner.ascend_shared_experts = SimpleNamespace(
        prepare_input_before_routed=MagicMock(return_value=prepared_shared_input),
        forward=MagicMock(return_value=shared_out),
    )
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    shared_input_ready = MagicMock()
    router_output_ready = MagicMock()
    current_stream = MagicMock()
    current_stream.record_event.side_effect = [shared_input_ready, router_output_ready]

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: True))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    result = runner._forward_impl(
        hidden_states,
        router_logits=router_input_fp32,
        shared_experts_input=None,
    )

    assert result[0] is shared_out
    assert result[1] is routed_out
    assert milestones.shared_input_ready is shared_input_ready
    assert milestones.router_output_ready is router_output_ready
    routed_router_logits = runner.routed_experts.forward_impl.call_args.kwargs["router_logits"]
    torch.testing.assert_close(routed_router_logits, F.linear(router_input_fp32, gate_weight))


def test_internal_router_releases_shared_stream_after_input_cast(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    gate_weight = torch.randn(3, 4, dtype=torch.float32)
    runner.gate = SimpleNamespace(weight_fp32=gate_weight)
    prepared_shared_input = PreparedSharedExpertInput(hidden_states)
    prepared_execution = PreparedSharedExpertExecution(
        hidden_states=hidden_states,
        gate_up_input=hidden_states,
        local_dp_metadata=None,
    )
    submitted_gate_up = SubmittedSharedExpertGateUp(
        hidden_states=hidden_states,
        gate_up=torch.randn_like(hidden_states),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )
    operation_order = []
    shared_input_ready = MagicMock()
    router_output_ready = MagicMock()
    events = iter(
        [
            ("record_shared_input_ready", shared_input_ready),
            ("record_router_output_ready", router_output_ready),
        ]
    )
    current_stream = MagicMock()

    def record_event():
        name, event = next(events)
        operation_order.append(name)
        return event

    current_stream.record_event.side_effect = record_event
    original_prepare_router_input = runner._prepare_router_input

    def prepare_router_input(*args):
        operation_order.append("cast_router_input")
        return original_prepare_router_input(*args)

    original_linear = F.linear

    def router_linear(*args, **kwargs):
        operation_order.append("router_matmul")
        return original_linear(*args, **kwargs)

    def prepare_for_router_overlap(actual_input, actual_event):
        operation_order.append("prepare_shared_input")
        assert actual_input is prepared_shared_input
        assert actual_event is shared_input_ready
        return prepared_execution

    def enqueue_gate_up(actual_execution, actual_event):
        operation_order.append("submit_gate_up")
        assert actual_execution is prepared_execution
        assert actual_event is router_output_ready
        return submitted_gate_up

    runner._prepare_router_input = MagicMock(side_effect=prepare_router_input)
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        prepare_for_router_overlap=MagicMock(side_effect=prepare_for_router_overlap),
        enqueue_gate_up_after_router=MagicMock(side_effect=enqueue_gate_up),
    )
    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: True))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(fused_moe_module.F, "linear", MagicMock(side_effect=router_linear))
    # Milestones are only recorded when the shared-expert multistream overlap
    # is enabled; enable it so the recording contract is exercised here.
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    router_logits, actual_shared_ready, actual_router_ready, actual_submitted_gate_up = (
        runner._prepare_router_and_milestones(
            prepared_shared_input,
            hidden_states,
            hidden_states,
        )
    )

    assert operation_order == [
        "cast_router_input",
        "record_shared_input_ready",
        "prepare_shared_input",
        "router_matmul",
        "record_router_output_ready",
        "submit_gate_up",
    ]
    assert actual_shared_ready is shared_input_ready
    assert actual_router_ready is router_output_ready
    assert actual_submitted_gate_up is submitted_gate_up
    torch.testing.assert_close(router_logits, original_linear(hidden_states.float(), gate_weight))


def test_internal_router_without_precast_keeps_registered_gate_forward(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = MagicMock()
    hidden_states.float.side_effect = AssertionError("fallback must not allocate an unused FP32 input")
    prepared_input = PreparedSharedExpertInput(hidden_states)
    shared_input_ready = object()
    router_output_ready = object()
    prepared_execution = object()
    submitted_gate_up = object()
    gate_logits = object()
    operation_order = []
    events = iter((shared_input_ready, router_output_ready))

    def record_event():
        event = next(events)
        operation_order.append("shared_input_ready" if event is shared_input_ready else "router_output_ready")
        return event

    def gate_forward(states):
        assert states is hidden_states
        operation_order.append("gate_forward")
        return gate_logits, None

    def prepare_shared(actual_input, actual_event):
        assert actual_input is prepared_input
        assert actual_event is shared_input_ready
        operation_order.append("prepare_shared")
        return prepared_execution

    def enqueue_gate_up(actual_execution, actual_event):
        assert actual_execution is prepared_execution
        assert actual_event is router_output_ready
        operation_order.append("submit_gate_up")
        return submitted_gate_up

    runner.gate = MagicMock(spec=AscendGateLinear, side_effect=gate_forward)
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        prepare_for_router_overlap=MagicMock(side_effect=prepare_shared),
        enqueue_gate_up_after_router=MagicMock(side_effect=enqueue_gate_up),
    )
    current_stream = MagicMock()
    current_stream.record_event.side_effect = record_event
    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: True))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    # Milestones are only recorded when the shared-expert multistream overlap
    # is enabled; enable it so the recording contract is exercised here.
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=True),
    )

    result = runner._prepare_router_and_milestones(prepared_input, hidden_states, object())

    assert result == (gate_logits, shared_input_ready, router_output_ready, submitted_gate_up)
    assert operation_order == [
        "shared_input_ready",
        "prepare_shared",
        "gate_forward",
        "router_output_ready",
        "submit_gate_up",
    ]
    hidden_states.float.assert_not_called()


def test_forward_impl_skips_milestones_when_overlap_disabled(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    hidden_states = torch.randn(2, 4)
    router_logits = torch.randn(2, 3)
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    milestones = RoutedMoEMilestones()
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed_out, milestones)))
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=False,
        prepare_input_before_routed=MagicMock(return_value=PreparedSharedExpertInput(hidden_states)),
        forward=MagicMock(return_value=shared_out),
    )
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    current_stream = MagicMock()

    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
        lambda: SimpleNamespace(multistream_overlap_shared_expert=False),
    )

    result = runner._forward_impl(hidden_states, router_logits, shared_experts_input=None)

    assert result[0] is shared_out
    assert result[1] is routed_out
    current_stream.record_event.assert_not_called()
    assert milestones.shared_input_ready is None
    assert milestones.router_output_ready is None


@pytest.mark.parametrize("has_shared_experts", [False, True])
@pytest.mark.parametrize("has_fp32_input", [False, True])
def test_internal_router_reuses_fused_fp32_input(monkeypatch, has_shared_experts, has_fp32_input):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    router_input = hidden_states.float() if has_fp32_input else hidden_states
    input_ids = torch.tensor([11, 22])
    weight = torch.randn(3, 4)
    routed_out = torch.randn_like(hidden_states)
    shared_out = torch.randn_like(hidden_states)
    milestones = RoutedMoEMilestones()
    runner.routed_experts = SimpleNamespace(
        forward_impl=MagicMock(return_value=(routed_out, milestones) if has_shared_experts else routed_out)
    )
    runner.ascend_shared_experts = (
        SimpleNamespace(
            prepare_input_before_routed=MagicMock(return_value=PreparedSharedExpertInput(hidden_states)),
            forward=MagicMock(return_value=shared_out),
        )
        if has_shared_experts
        else None
    )
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    runner.gate = SimpleNamespace(weight_fp32=weight)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    monkeypatch.setattr(AscendMoERunner, "is_internal_router", property(lambda _: True))
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", MagicMock())
    linear = MagicMock(wraps=F.linear)
    monkeypatch.setattr(fused_moe_module.F, "linear", linear)

    runner._forward_impl(hidden_states, router_input, shared_experts_input=None, input_ids=input_ids)

    linear.assert_called_once()
    assert linear.call_args.args[0].dtype == torch.float32
    if has_fp32_input:
        assert linear.call_args.args[0] is router_input
    routed_kwargs = runner.routed_experts.forward_impl.call_args.kwargs
    assert routed_kwargs["hidden_states"] is hidden_states
    assert routed_kwargs["input_ids"] is input_ids
    torch.testing.assert_close(routed_kwargs["router_logits"], hidden_states.float() @ weight.T)
    if has_shared_experts:
        assert runner.ascend_shared_experts is not None
        runner.ascend_shared_experts.prepare_input_before_routed.assert_called_once_with(hidden_states)
        runner.ascend_shared_experts.forward.assert_called_once()


@pytest.mark.parametrize("router_input_dtype", [torch.bfloat16, torch.float32])
def test_compute_router_logits_bounds_fp32_cast_lifetime(monkeypatch, router_input_dtype):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.gate = SimpleNamespace(weight_fp32=torch.randn(3, 4, dtype=torch.float32))
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    router_logits = hidden_states if router_input_dtype == torch.bfloat16 else torch.randn(2, 4, dtype=torch.float32)
    router_logits_before = router_logits.clone()
    captured: dict[str, Any] = {}

    def fake_linear(input_tensor, weight):
        captured["input_ref"] = weakref.ref(input_tensor)
        captured["input_is_router_logits"] = input_tensor is router_logits
        captured["input_dtype"] = input_tensor.dtype
        assert weight is runner.gate.weight_fp32
        return torch.empty(input_tensor.shape[0], weight.shape[0])

    monkeypatch.setattr(fused_moe_module.F, "linear", fake_linear)

    result = runner._compute_router_logits(hidden_states, router_logits)

    assert result.shape == (2, 3)
    assert captured["input_dtype"] == torch.float32
    if router_input_dtype == torch.float32:
        assert captured["input_is_router_logits"]
        assert captured["input_ref"]() is router_logits
    else:
        assert not captured["input_is_router_logits"]
        assert captured["input_ref"]() is None
    torch.testing.assert_close(router_logits, router_logits_before)


def test_compute_router_logits_fallback_does_not_cast_unused_input():
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = MagicMock()
    hidden_states.float.side_effect = AssertionError("fallback must not allocate an unused FP32 input")
    router_logits = SimpleNamespace(dtype=torch.bfloat16)
    expected = object()

    class FallbackGate:
        def __call__(self, states):
            assert states is hidden_states
            return expected, None

    runner.gate = FallbackGate()

    result = runner._compute_router_logits(hidden_states, router_logits)

    assert result is expected
    hidden_states.float.assert_not_called()


def test_forward_impl_keeps_full_width_input_for_shared_experts(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    routed_hidden_states = torch.randn(2, 4)
    shared_hidden_states = torch.randn(4, 8)
    router_logits = torch.randn(2, 3)
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 8)
    milestones = RoutedMoEMilestones()
    prepared_execution = PreparedSharedExpertExecution(
        hidden_states=shared_hidden_states,
        gate_up_input=shared_hidden_states,
        local_dp_metadata=None,
    )
    submitted_gate_up = SubmittedSharedExpertGateUp(
        hidden_states=shared_hidden_states,
        gate_up=torch.randn_like(shared_hidden_states),
        gate_up_input_scale=None,
        local_dp_metadata=None,
        path=SharedExpertMLPPath.LINEAR_WRAPPER,
    )
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed_out, milestones)))
    runner.routed_input_transform = object()
    runner.routed_output_transform = object()
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        parallel_mode=MagicMock(return_value=SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY),
        prepare_input_async=MagicMock(),
        prepare_for_router_overlap=MagicMock(return_value=prepared_execution),
        enqueue_gate_up_after_router=MagicMock(return_value=submitted_gate_up),
        forward=MagicMock(return_value=shared_out),
    )
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    current_stream = MagicMock()

    monkeypatch.setattr(
        AscendMoERunner,
        "is_internal_router",
        property(lambda _: False),
    )
    monkeypatch.setattr(
        fused_moe_module.torch.npu,
        "current_stream",
        lambda: current_stream,
    )
    result = runner._forward_impl(
        routed_hidden_states,
        router_logits,
        shared_experts_input=shared_hidden_states,
    )

    runner.routed_experts.forward_impl.assert_called_once_with(
        hidden_states=routed_hidden_states,
        router_logits=router_logits,
        input_ids=None,
    )
    current_stream.wait_event.assert_not_called()
    assert milestones.routed_finalize_done is current_stream.record_event.return_value
    runner.ascend_shared_experts.prepare_input_async.assert_not_called()
    runner.ascend_shared_experts.forward.assert_called_once()
    prepared_arg, milestones_arg = runner.ascend_shared_experts.forward.call_args.args
    assert prepared_arg.hidden_states is shared_hidden_states
    assert prepared_arg.is_gathered
    assert milestones_arg is milestones
    assert runner.ascend_shared_experts.forward.call_args.kwargs == {
        "defer_output_wait": True,
        "submitted_gate_up": submitted_gate_up,
    }
    assert result[0] is shared_out
    assert result[1] is routed_out


def test_maybe_fused_muls_add_dispatch(monkeypatch):
    expected = torch.empty((2, 4), dtype=torch.bfloat16)
    fused_op = MagicMock(return_value=expected)
    monkeypatch.setattr(torch.ops.vllm, "muls_add", fused_op, raising=False)
    routed = torch.ones((2, 4), dtype=torch.bfloat16)
    shared = torch.ones_like(routed)
    runner = SimpleNamespace(
        _explicit_muls_add=True,
        _megamoe_shared_expert_fused=False,
        routed_output_transform=None,
        routed_scaling_factor=2.5,
    )

    result = AscendMoERunner._maybe_fused_muls_add(runner, shared, routed)
    assert result is expected
    fused_op.assert_called_once_with(routed, shared, 2.5)


def test_maybe_fused_muls_add_skips_megamoe(monkeypatch):
    fused_op = MagicMock()
    monkeypatch.setattr(torch.ops.vllm, "muls_add", fused_op, raising=False)
    routed = torch.ones((2, 4), dtype=torch.bfloat16)
    runner = SimpleNamespace(
        _explicit_muls_add=True,
        _megamoe_shared_expert_fused=True,
        routed_output_transform=None,
        _maybe_apply_routed_scale_to_output=MagicMock(),
        apply_routed_output_transform=MagicMock(return_value=routed),
    )

    result = AscendMoERunner._maybe_fused_muls_add(runner, None, routed)

    assert result is routed
    fused_op.assert_not_called()
    runner._maybe_apply_routed_scale_to_output.assert_not_called()


def _stub_moe_runner_init(
    monkeypatch,
    *,
    gate=None,
    shared_experts=None,
    fused_mc2_comm=None,
    divide_shared_output_in_fp16=False,
    routed_scale_mode=None,
    deepgemm=False,
    routed_scaling_factor=1.0,
):
    """Construct AscendMoERunner with a lightweight MoERunner.__init__ stub."""
    moe_config = SimpleNamespace(hidden_dim=4, ep_size=8 if deepgemm else 1, deepgemm_mega_moe=deepgemm)
    routed_experts = SimpleNamespace(
        quant_type=QuantType.W4A8MXFP if deepgemm else QuantType.NONE,
        quant_method=object(),
        return_with_event=False,
        router=None,
    )

    def init_base_runner(
        runner,
        layer_name,
        config,
        _router,
        experts,
        _enable_dbo,
        gate_arg,
        shared_experts_arg,
        _shared_expert_gate,
        routed_input_transform,
        routed_output_transform,
        routed_scaling_factor,
        routed_scale_mode=None,
    ):
        nn.Module.__init__(runner)
        runner.layer_name = layer_name
        runner.moe_config = config
        runner.routed_experts = experts
        runner._shared_experts = shared_experts_arg
        runner._gate = gate_arg
        runner.gate = gate_arg
        runner.routed_input_transform = routed_input_transform
        runner.routed_output_transform = routed_output_transform
        runner.routed_scaling_factor = routed_scaling_factor
        runner.routed_scale_mode = routed_scale_mode
        runner._forward_entry = object()

    if deepgemm:
        monkeypatch.setattr(fused_moe_module, "get_ep_group", MagicMock())
        monkeypatch.setattr(fused_moe_module, "get_mc2_group", MagicMock())
    monkeypatch.setattr(fused_moe_module.MoERunner, "__init__", init_base_runner)
    monkeypatch.setattr(fused_moe_module, "AscendSharedExperts", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(fused_moe_module, "get_tp_group", MagicMock(return_value=object()))
    monkeypatch.setattr(fused_moe_module, "get_dp_group", MagicMock(return_value=object()))
    monkeypatch.setattr(fused_moe_module, "setup_moe_comm_method", MagicMock())

    def get_comm_method(kind, config):
        assert config is moe_config
        return fused_mc2_comm if kind == MoECommType.FUSED_MC2 else None

    monkeypatch.setattr(
        fused_moe_module,
        "get_moe_comm_method",
        get_comm_method,
    )

    return AscendMoERunner(
        "model.layers.0.mlp",
        moe_config,
        router=object(),
        routed_experts=routed_experts,
        gate=gate,
        shared_experts=shared_experts,
        divide_shared_output_in_fp16=divide_shared_output_in_fp16,
        routed_scale_mode=routed_scale_mode,
        routed_scaling_factor=routed_scaling_factor,
    )


@pytest.mark.parametrize("divide_shared", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_shared", [False, True])
def test_runner_preserves_native_shared_scaling(monkeypatch, divide_shared, dtype, with_shared):
    runner = _stub_moe_runner_init(monkeypatch, divide_shared_output_in_fp16=divide_shared)
    runner.routed_scaling_factor = 2.0
    assert runner.routed_scale_mode.value == ("output_fp16_guard" if divide_shared else "router")
    shared = torch.full((2, 4), 2.0, dtype=dtype) if with_shared else None
    fused = torch.full((2, 4), 3.0, dtype=dtype)
    shared, fused = runner._maybe_apply_routed_scale_to_output(shared, fused)
    divides = with_shared and dtype == torch.float16 and divide_shared
    torch.testing.assert_close(fused, torch.full_like(fused, 3.0 if divides else 6.0), rtol=0, atol=0)
    if shared is not None:
        torch.testing.assert_close(shared, torch.full_like(shared, 1.0 if divides else 2.0), rtol=0, atol=0)


@pytest.mark.parametrize("with_shared", [True, False])
def test_deepgemm_runner_leaves_step_execution_to_the_backend(monkeypatch, with_shared):
    shared = nn.Module() if with_shared else None
    if shared is not None:
        shared.gate_up_proj = nn.Linear(4, 8, bias=False)
        shared.down_proj = nn.Linear(4, 4, bias=False)
    runner = _stub_moe_runner_init(monkeypatch, shared_experts=shared, deepgemm=True, routed_scaling_factor=1.5)

    if shared is not None:
        assert dict(runner.named_parameters())["_shared_experts.gate_up_proj.weight"] is shared.gate_up_proj.weight
        assert runner.routed_experts._deepgemm_mega_moe_shared_experts() is runner.ascend_shared_experts
        assert runner.routed_experts.return_with_event
    assert runner.moe_config.deepgemm_mega_moe
    assert runner.routed_scaling_factor == 1.5


@pytest.mark.parametrize("constraint", [None, "tp", "scale", "transform", "padding", "superkernel", "gate"])
def test_shared_gate_add_requires_local_complete_outputs(monkeypatch, constraint):
    mode = shared_experts_module.SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP
    if constraint == "tp":
        mode = shared_experts_module.SharedExpertParallelMode.TENSOR_PARALLEL
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.ascend_shared_experts = SimpleNamespace(
        layer=SimpleNamespace(expert_gate=None if constraint == "gate" else object()),
        parallel_mode=lambda: mode,
    )
    runner._plain_tail_add = constraint != "superkernel"
    runner.routed_scaling_factor = 2 if constraint == "scale" else 1
    runner.routed_output_transform = object() if constraint == "transform" else None
    runner.moe_config = SimpleNamespace(hidden_dim=128, hidden_dim_unpadded=127 if constraint == "padding" else 128)
    monkeypatch.setattr(AscendMoERunner, "_megamoe_shared_expert_fused", property(lambda _: False))
    assert runner._shared_gate_add_enabled is (constraint is None)


def test_shared_gate_add_waits_only_after_gate_projection(monkeypatch):
    events = []
    hidden = torch.randn(2, 4)
    shared = torch.randn_like(hidden)
    routed = torch.randn_like(hidden)
    gate = torch.randn(2, 1)
    ready = object()
    expected = torch.randn_like(hidden)

    def project(x):
        assert x is hidden
        events.append("gate")
        return gate, None

    def combine(s, g, r):
        assert s is shared and g is gate and r is routed
        events.append("combine")
        return expected

    expert = shared_experts_module.AscendSharedExperts.__new__(shared_experts_module.AscendSharedExperts)
    expert.layer = SimpleNamespace(expert_gate=project)
    expert.moe_config = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))
    stream = SimpleNamespace(wait_event=lambda event: events.append("wait") if event is ready else None)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.triton.qwen4_exp.moe_gate_add",
        SimpleNamespace(shared_expert_gate_add=combine),
    )
    assert expert._apply_output_gate(hidden, shared, (routed, ready)) is expected
    assert events == ["gate", "wait", "combine"]


def test_runner_keeps_mega_moe_activation_with_each_layer(monkeypatch):
    first_kwargs = {"activation": "situglu", "activation_params": {"beta": 4.0, "linear_beta": 25.0}}
    first = _stub_moe_runner_init(monkeypatch, fused_mc2_comm=SimpleNamespace(mega_moe_activation_kwargs=first_kwargs))
    second_kwargs = {"activation_clamp": None}
    second = _stub_moe_runner_init(
        monkeypatch, fused_mc2_comm=SimpleNamespace(mega_moe_activation_kwargs=second_kwargs)
    )
    assert first.routed_experts.mega_moe_activation_kwargs is first_kwargs
    assert second.routed_experts.mega_moe_activation_kwargs is second_kwargs


def test_runner_does_not_force_precast_fp32_weight(monkeypatch):
    """Init must not force precast: without a model-side forced fp32 weight,
    the gate routes through its own forward (AscendGateLinear)."""
    gate = SimpleNamespace(weight=torch.randn(8, 4, dtype=torch.float16))
    runner = _stub_moe_runner_init(monkeypatch, gate=gate)

    assert runner._gate is gate
    assert not hasattr(gate, "precast_fp32_weight")
    assert not hasattr(gate, "weight_fp32")


def test_runner_skips_precast_when_weight_fp32_already_exists(monkeypatch):
    gate = SimpleNamespace(weight_fp32=torch.randn(8, 4, dtype=torch.float32))
    runner = _stub_moe_runner_init(monkeypatch, gate=gate)

    assert runner._gate is gate
    assert not hasattr(gate, "precast_fp32_weight")


def test_runner_skips_precast_without_internal_router(monkeypatch):
    runner = _stub_moe_runner_init(monkeypatch, gate=None)
    assert runner._gate is None


def test_forward_impl_uses_gate_weight_fp32(monkeypatch):
    """Hot path only reads gate.weight_fp32; the forced-fp32 judgment lives
    in the model (precast_fp32_weight), not in the runner."""
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = torch.randn(2, 4, dtype=torch.float16)
    # FP16 router_logits forces the path that uses hidden_states.float() + gate weight.
    router_logits = torch.randn(2, 3, dtype=torch.float16)
    weight_fp32 = torch.randn(3, 4, dtype=torch.float32)
    weight = MagicMock()
    weight.to = MagicMock(side_effect=AssertionError("forward must not Cast gate.weight"))
    gate = SimpleNamespace(weight=weight, weight_fp32=weight_fp32)
    routed_out = torch.randn(2, 4)
    recomputed_logits = torch.randn(2, 3, dtype=torch.float32)

    def fake_linear(x, w):
        assert w is weight_fp32
        assert x.dtype == torch.float32
        return recomputed_logits

    runner._gate = gate
    runner.gate = gate
    runner.ascend_shared_experts = None
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=routed_out))
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(fused_moe_module.F, "linear", fake_linear)

    result = runner._forward_impl(
        hidden_states,
        router_logits,
        shared_experts_input=None,
        input_ids=None,
    )

    assert result is routed_out
    weight.to.assert_not_called()
    runner.routed_experts.forward_impl.assert_called_once_with(
        hidden_states=hidden_states,
        router_logits=recomputed_logits,
        input_ids=None,
    )


def test_forward_impl_routes_gate_without_weight_fp32(monkeypatch):
    """Gates without weight_fp32 (no forced fp32 conversion) route through
    the gate's own forward, letting AscendGateLinear self-manage precision."""
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    # vllm#51838 wiring: internal-router models pass hidden_states as the
    # router_logits placeholder.
    router_logits = hidden_states
    gate_logits = torch.randn(2, 3, dtype=torch.float32)
    routed_out = torch.randn(2, 4)
    # spec restricts attribute access to the real class surface: a bare
    # MagicMock auto-creates weight_fp32, which would flip the runner into
    # the forced-fp32 branch.
    gate = MagicMock(spec=AscendGateLinear, return_value=(gate_logits, None))

    runner._gate = gate
    runner.gate = gate
    runner.ascend_shared_experts = None
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=routed_out))
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(
        fused_moe_module.F,
        "linear",
        MagicMock(side_effect=AssertionError("fp32 F.linear path must not run")),
    )

    result = runner._forward_impl(
        hidden_states,
        router_logits,
        shared_experts_input=None,
        input_ids=None,
    )

    assert result is routed_out
    gate.assert_called_once()
    # mock's argument equality is unreliable for torch tensors on some
    # Python versions (tensor.__eq__ returns a Tensor, not a bool);
    # compare by identity instead.
    assert gate.call_args[0][0] is hidden_states
    runner.routed_experts.forward_impl.assert_called_once_with(
        hidden_states=hidden_states,
        router_logits=gate_logits,
        input_ids=None,
    )


def test_forward_impl_shared_experts_uses_gate_weight_fp32(monkeypatch):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    hidden_states = torch.randn(2, 4, dtype=torch.float16)
    router_logits = torch.randn(2, 3, dtype=torch.float16)
    weight_fp32 = torch.randn(3, 4, dtype=torch.float32)
    weight = MagicMock()
    weight.to = MagicMock(side_effect=AssertionError("forward must not Cast gate.weight"))
    gate = SimpleNamespace(weight=weight, weight_fp32=weight_fp32)
    routed_out = torch.randn(2, 4)
    shared_out = torch.randn(2, 4)
    recomputed_logits = torch.randn(2, 3, dtype=torch.float32)
    milestones = RoutedMoEMilestones()
    prepared_shared_input = PreparedSharedExpertInput(hidden_states)

    def fake_linear(x, w):
        assert w is weight_fp32
        assert x.dtype == torch.float32
        return recomputed_logits

    runner._gate = gate
    runner.gate = gate
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=False,
        parallel_mode=MagicMock(return_value=None),
        prepare_input_before_routed=MagicMock(return_value=prepared_shared_input),
        forward=MagicMock(return_value=shared_out),
    )
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed_out, milestones)))
    runner._sequence_parallel_context = MagicMock(return_value=nullcontext())
    current_stream = MagicMock()
    monkeypatch.setattr(fused_moe_module.F, "linear", fake_linear)
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: current_stream)

    result = runner._forward_impl(
        hidden_states,
        router_logits,
        shared_experts_input=None,
        input_ids=None,
    )

    assert result == (shared_out, routed_out)
    weight.to.assert_not_called()
    runner.routed_experts.forward_impl.assert_called_once_with(
        hidden_states=hidden_states,
        router_logits=recomputed_logits,
        input_ids=None,
    )
    runner.ascend_shared_experts.forward.assert_called_once_with(
        prepared_shared_input,
        milestones,
        defer_output_wait=False,
    )


@pytest.mark.parametrize("initial_comm", [MoECommType.ALLGATHER, MoECommType.MC2])
@pytest.mark.parametrize("layout", ["tp", "no_shared", "shared_dp", "sp", "latent"])
def test_maybe_all_reduce_graph_replay_preserves_shared_and_routed_outputs(
    monkeypatch,
    runtime_moe_all_reduce,
    initial_comm,
    layout,
):
    from torch.fx.experimental.proxy_tensor import make_fx

    context = runtime_moe_all_reduce
    tp_size = 8
    is_sp = layout == "sp"
    has_shared = layout != "no_shared"
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.layer_name = "test.runtime_maybe_all_reduce"
    context.no_compile_layers[runner.layer_name] = runner
    runner.moe_config = SimpleNamespace(
        is_sequence_parallel=is_sp,
        tp_size=1,
        ep_size=tp_size,
        tp_group=SimpleNamespace(world_size=tp_size),
        skip_final_all_reduce=False,
    )
    runner.routed_experts = SimpleNamespace(quant_method=SimpleNamespace(has_unpadded_output=False))
    runner.routed_scaling_factor = 1.0
    runner.routed_output_transform = (lambda x: x.square()) if layout == "latent" else None
    mode = {
        "sp": SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
        "shared_dp": SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
    }.get(layout, SharedExpertParallelMode.TENSOR_PARALLEL)
    runner.ascend_shared_experts = SimpleNamespace(parallel_mode=lambda: mode, multistream_overlap=False)
    runner.apply_routed_input_transform = lambda x: (x, x if has_shared else None)
    runner._maybe_pad_hidden_states = lambda shared, x: (x, None, 3)
    runner._encode_layer_name = lambda: runner.layer_name
    runner._maybe_add_zero_expert_output = lambda x: x
    monkeypatch.setattr(fused_moe_module, "tensor_model_parallel_all_reduce", lambda x: x * tp_size)

    library = torch.library.Library("moe_reduction_test", "FRAGMENT")
    library.define("experts(Tensor x) -> (Tensor, Tensor)")

    def experts(x):
        routed_reduced = is_sp or context.moe_comm_type != MoECommType.ALLGATHER
        shared = x * (tp_size if layout in ("sp", "shared_dp") else 1)
        routed = x * (2 * tp_size if routed_reduced else 2)
        return shared, routed

    library.impl("experts", experts, "CPU")
    torch.library.register_fake(
        "moe_reduction_test::experts",
        lambda x: (torch.empty_like(x), torch.empty_like(x)),
        lib=library,
    )

    def forward_entry(x, *args):
        shared, routed = torch.ops.moe_reduction_test.experts(x)
        return (shared, routed) if has_shared else routed

    runner._forward_entry = forward_entry
    try:
        context.moe_comm_type = initial_comm
        states = torch.ones(2, 4)
        graph = make_fx(lambda x: runner(x, x))(states)
        expected_routed = (2 * tp_size) ** 2 if layout == "latent" else 2 * tp_size
        expected = expected_routed + (tp_size if has_shared else 0)
        for comm in (MoECommType.ALLGATHER, MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.FUSED_MC2):
            context.moe_comm_type = comm
            torch.testing.assert_close(graph(states), torch.full((2, 3), float(expected)))
        if not is_sp:
            assert any(
                node.target == torch.ops.vllm.maybe_all_reduce_tensor_model_parallel.default
                for node in graph.graph.nodes
            )
        assert not any("ascend_moe_forward_complete" in str(node.target) for node in graph.graph.nodes)
    finally:
        library._destroy()


@pytest.mark.parametrize("mode_name", ["ROUTER", "OUTPUT", "OUTPUT_FP16_GUARD"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_shared", [False, True])
def test_runner_preserves_native_routed_scale_mode(monkeypatch, mode_name, dtype, with_shared):
    mode = None
    from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode

    mode = RoutedScaleMode[mode_name]
    runner = _stub_moe_runner_init(monkeypatch, routed_scale_mode=mode)
    runner.routed_scaling_factor = 2.0
    assert runner.routed_scale_mode is mode
    shared = torch.full((2, 4), 2.0, dtype=dtype) if with_shared else None
    fused = torch.full((2, 4), 3.0, dtype=dtype)
    shared, fused = runner._maybe_apply_routed_scale_to_output(shared, fused)
    divides = mode_name == "OUTPUT_FP16_GUARD" and with_shared and dtype == torch.float16
    torch.testing.assert_close(fused, torch.full_like(fused, 3.0 if divides else 6.0), rtol=0, atol=0)
    if shared is not None:
        torch.testing.assert_close(shared, torch.full_like(shared, 1.0 if divides else 2.0), rtol=0, atol=0)


@pytest.mark.parametrize("tp_size,expected", [(1, True), (2, False), (4, False)])
def test_shared_gate_add_tp_mode_requires_a_single_physical_rank(monkeypatch, tp_size, expected):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.ascend_shared_experts = SimpleNamespace(
        layer=SimpleNamespace(expert_gate=object()),
        parallel_mode=lambda: shared_experts_module.SharedExpertParallelMode.TENSOR_PARALLEL,
    )
    runner._plain_tail_add = True
    runner.routed_scaling_factor = 1
    runner.routed_output_transform = None
    runner.moe_config = SimpleNamespace(
        hidden_dim=128, hidden_dim_unpadded=128, tp_group=SimpleNamespace(world_size=tp_size)
    )
    monkeypatch.setattr(AscendMoERunner, "_megamoe_shared_expert_fused", property(lambda _: False))
    assert runner._shared_gate_add_enabled is expected


@pytest.mark.parametrize(
    "device,comm",
    [(AscendDeviceType.A5, comm) for comm in MoECommType]
    + [(AscendDeviceType.A2, MoECommType.ALLGATHER), (AscendDeviceType.A3, MoECommType.ALLGATHER)],
)
def test_shared_dp_gate_add_policy_is_static_across_communication_modes(monkeypatch, comm, device):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.ascend_shared_experts = SimpleNamespace(
        layer=SimpleNamespace(expert_gate=object()),
        parallel_mode=lambda: shared_experts_module.SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY,
    )
    runner._plain_tail_add = True
    runner.routed_scaling_factor = 1
    runner.routed_output_transform = None
    runner.moe_config = SimpleNamespace(
        hidden_dim=128,
        hidden_dim_unpadded=128,
        tp_group=SimpleNamespace(world_size=2),
        is_sequence_parallel=False,
    )
    monkeypatch.setattr(AscendMoERunner, "_megamoe_shared_expert_fused", property(lambda _: False))
    monkeypatch.setattr(fused_moe_module, "_EXTRA_CTX", SimpleNamespace(moe_comm_type=comm))
    monkeypatch.setattr(fused_moe_module, "get_ascend_device_type", lambda: device)
    assert runner._shared_gate_add_enabled is (device is AscendDeviceType.A5)


@pytest.mark.parametrize(
    "replicated,reduced", [(True, False), (False, True)], ids=["unreduced-shared-dp", "tp-sharded-weights"]
)
def test_shared_gate_add_forward_rejects_incomplete_outputs(monkeypatch, replicated, reduced):
    expert = AscendSharedExperts.__new__(AscendSharedExperts)
    expert.weights_replicated = replicated
    expert.moe_config = SimpleNamespace(
        is_sequence_parallel=False, tp_group=SimpleNamespace(world_size=2, rank_in_group=1)
    )
    monkeypatch.setattr(torch.npu, "current_stream", MagicMock())
    hidden = torch.randn(4, 8)
    local, metadata = expert._prepare_local_dp_input(hidden) if replicated else (hidden, None)
    submitted = SubmittedSharedExpertGateUp(
        hidden_states=local,
        gate_up=local,
        gate_up_input_scale=None,
        local_dp_metadata=metadata,
        path=SharedExpertMLPPath.A8_INT_FUSED,
    )
    with pytest.raises(ValueError, match="requires complete token-local shared experts"):
        expert.forward(
            PreparedSharedExpertInput(hidden),
            RoutedMoEMilestones(),
            submitted_gate_up=submitted,
            routed_output=torch.randn_like(hidden),
            routed_output_is_reduced=reduced,
        )


@pytest.mark.parametrize("comm", [MoECommType.ALLGATHER, MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.FUSED_MC2])
def test_shared_dp_gate_add_reduces_partial_routed_once_before_join(monkeypatch, runtime_moe_all_reduce, comm):
    monkeypatch.setattr(fused_moe_module, "get_ascend_device_type", lambda: AscendDeviceType.A5)
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.routed_input_transform = runner.routed_output_transform = None
    runner.routed_scaling_factor = 1
    runner._plain_tail_add = True
    runner.moe_config = SimpleNamespace(
        hidden_dim=4, hidden_dim_unpadded=4, tp_group=SimpleNamespace(world_size=2), is_sequence_parallel=False
    )
    hidden = torch.randn(4, 4)
    routed = torch.randn_like(hidden)
    reduced = routed + 2
    combined = torch.randn_like(hidden)
    prepared = PreparedSharedExpertInput(hidden)
    mode = SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
    shared = SimpleNamespace(
        multistream_overlap=False,
        layer=SimpleNamespace(expert_gate=object()),
        parallel_mode=lambda: mode,
        prepare_input_before_routed=MagicMock(return_value=prepared),
        forward=MagicMock(return_value=combined),
    )
    runner.ascend_shared_experts = shared
    runner.routed_experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed, RoutedMoEMilestones())))
    runner._sequence_parallel_context = lambda: nullcontext()
    runner._prepare_router_and_milestones = lambda prepared, hidden, logits: (logits, None, None, None)
    monkeypatch.setattr(AscendMoERunner, "_megamoe_shared_expert_fused", property(lambda _: False))
    runtime_moe_all_reduce.moe_comm_type = comm
    runner.layer_name = "test.already_fused_reduction"
    runtime_moe_all_reduce.no_compile_layers[runner.layer_name] = runner
    reducer = MagicMock(return_value=reduced)
    monkeypatch.setattr(fused_moe_module, "tensor_model_parallel_all_reduce", reducer)
    first, last = runner._forward_impl(hidden, torch.randn(4, 3), None)
    assert first is None and last is combined
    if comm is MoECommType.ALLGATHER:
        reducer.assert_called_once_with(routed)
        assert shared.forward.call_args.kwargs["routed_output"] is reduced
    else:
        reducer.assert_not_called()
        assert shared.forward.call_args.kwargs["routed_output"] is routed
    assert shared.forward.call_args.kwargs["routed_output_is_reduced"] is True

    # Exercise the outer hook too: the former test stopped at _forward_impl
    # and missed a second runtime all-reduce of the already-combined tensor.
    result, is_reduced = runner._maybe_reduce_routed_output_before_transform(combined, False)
    assert result is combined
    assert is_reduced
    assert reducer.call_count == int(comm is MoECommType.ALLGATHER)


@pytest.mark.parametrize("initial_comm", [MoECommType.ALLGATHER, MoECommType.MC2])
def test_runtime_reduction_recognizes_already_fused_shared_shards(monkeypatch, runtime_moe_all_reduce, initial_comm):
    from torch.fx.experimental.proxy_tensor import make_fx
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import register_layer_for_moe_forward_op

    context = runtime_moe_all_reduce
    context.moe_comm_type = initial_comm
    enabled = {"value": True}
    runner = SimpleNamespace(moe_config=SimpleNamespace(is_sequence_parallel=False))

    class FusedRunner:
        layer_name: str
        moe_config = runner.moe_config

        @property
        def _shared_gate_add_returns_reduced_output(self):
            return enabled["value"]

    name = "test.complete_fused_shared"
    registered_runner = FusedRunner()
    registered_runner.layer_name = name
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context.no_compile_layers, static_all_moe_layers=[])
    )
    register_layer_for_moe_forward_op(config, registered_runner)
    assert context.no_compile_layers[name] is registered_runner
    reducer = MagicMock(side_effect=lambda x: x * 2)
    monkeypatch.setattr(fused_moe_module, "tensor_model_parallel_all_reduce", reducer)
    states = torch.full((2, 4), 7.0)

    def reduce_in_place(x):
        # Current main's custom op mutates x and returns None.
        torch.ops.vllm.maybe_all_reduce_tensor_model_parallel(x, name)
        return x

    # This is FX/custom-op runtime coverage, not ACL capture/replay evidence.
    expected = states.clone()
    graph = make_fx(reduce_in_place)(states.clone())
    for comm in (MoECommType.ALLGATHER, MoECommType.MC2, MoECommType.ALLGATHER):
        context.moe_comm_type = comm
        torch.testing.assert_close(graph(states.clone()), expected, rtol=0, atol=0)
    reducer.assert_not_called()
    # The pre-existing unfused ALLGATHER path must still perform its reduction.
    enabled["value"] = False
    before = states.clone()
    torch.testing.assert_close(graph(states), before * 2, rtol=0, atol=0)
    reducer.assert_called_once()
