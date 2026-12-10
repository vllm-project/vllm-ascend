# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for the main MoE dispatch boundary; no device emulation."""

import ast
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.quantization.quant_type import QuantType

ROOT = Path(__file__).resolve().parents[3]


def load_function(relative, name, scope, owner=None):
    source = ROOT / relative
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = tree.body
    if owner is not None:
        nodes = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == owner).body
    function = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), scope)
    return scope[name]


def mlp_input():
    return NS(
        quant=NS(quant_type=QuantType.W2A8, is_quant=True),
        layer=NS(w2a8_weights=NS(apply=Mock(return_value=(object(), None))), global_redundant_expert_num=0),
        hidden_states=torch.zeros(3, 64, dtype=torch.bfloat16),
        group_list=torch.tensor([1, 0, 2]),
        group_list_type=1,
        dynamic_scale=None,
        dynamic_eplb=False,
        lora_context=None,
        activation="silu",
        swiglu_limit=0.5,
    )


def mlp_dispatch(scope=None):
    return load_function(
        "vllm_ascend/ops/fused_moe/moe_mlp.py",
        "apply_moe_mlp",
        {"QuantType": QuantType, **(scope or {})},
    )


def w2a8_hooks():
    scope = {}
    methods = {
        name: load_function(
            "vllm_ascend/quantization/methods/w2a8/w2a8.py",
            name,
            scope,
            owner="AscendW2A8FusedMoEMethod",
        )
        for name in ("supports_fused_mlp", "apply_fused_mlp")
    }
    return type("Scheme", (), methods)()


@pytest.mark.parametrize("group_type,quantized", [(0, False), (1, False), (0, True), (1, True)])
def test_w2a8_dispatch_preserves_whole_ffn_and_group_metadata(group_type, quantized):
    value = mlp_input()
    value.group_list_type = group_type
    if quantized:
        value.dynamic_scale = torch.ones(3, 2, dtype=torch.uint8)
        value.hidden_states = value.hidden_states.to(torch.float8_e4m3fn)
    if group_type == 0:
        value.group_list = value.group_list.cumsum(0)
    hooks = w2a8_hooks()
    assert mlp_dispatch()(value, hooks) == value.layer.w2a8_weights.apply.return_value
    value.layer.w2a8_weights.apply.assert_called_once_with(
        value.hidden_states,
        value.group_list,
        group_type,
        value.swiglu_limit,
        dynamic_scale=value.dynamic_scale,
    )


@pytest.mark.parametrize("fault", ["payload", "dynamic_eplb", "lora_context", "activation"])
def test_w2a8_dispatch_rejects_unsupported_inputs_before_any_projection(fault):
    value = mlp_input()
    bank = value.layer.w2a8_weights
    if fault == "payload":
        value.layer.w2a8_weights = None
    else:
        setattr(value, fault, "gelu" if fault == "activation" else object())
    with pytest.raises(ValueError, match="payload|EPLB|LoRA|silu"):
        w2a8_hooks().apply_fused_mlp(value)
    bank.apply.assert_not_called()


@pytest.mark.parametrize("fused", [False, True])
def test_other_quant_methods_keep_v030_gmm_hooks(fused):
    value = mlp_input()
    value.quant.quant_type = QuantType.W4A8MXFP
    hidden, scale, result, event = object(), object(), object(), object()
    hooks = Mock()
    hooks.supports_fused_mlp.return_value = False
    hooks.supports_fused_activation.return_value = fused
    hooks.apply_gmm1_act_quant.return_value = hidden, scale
    hooks.apply_act_quant.return_value = hidden, scale
    hooks.apply_gmm2.return_value = result
    npu = NS(current_stream=lambda: NS(record_event=lambda: event))
    activation = Mock(return_value=object())
    dispatch = mlp_dispatch(
        {"torch": NS(npu=npu), "_unified_apply_activation": activation, "maybe_record_event": lambda: event}
    )
    assert dispatch(value, hooks) == (result, event)
    hooks.apply_gmm2.assert_called_once_with(value, hidden, scale)
    value.layer.w2a8_weights.apply.assert_not_called()
    if fused:
        hooks.apply_gmm1_act_quant.assert_called_once_with(value)
        hooks.apply_gmm1.assert_not_called()
        activation.assert_not_called()
    else:
        hooks.apply_gmm1.assert_called_once_with(value)
        activation.assert_called_once_with(value, hooks.apply_gmm1.return_value, hooks)
        hooks.apply_act_quant.assert_called_once_with(value, activation.return_value)


def test_w2a8_shared_activation_starts_with_dispatch_before_ffn(monkeypatch):
    events = Mock()
    ready, before_combine = (object() for _ in range(2))
    events.record.side_effect = (ready, before_combine)
    events.dispatch.return_value = NS(combine_metadata=None, group_list_type=1, group_list=None)
    events.ffn.return_value = (object(), None)
    comm = NS(
        moe_config=object(),
        token_dispatcher=NS(token_dispatch=events.dispatch, token_combine=events.combine),
    )
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: NS(record_event=events.record)), raising=False)
    fused = load_function(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        "fused_experts",
        {
            "torch": torch,
            "QuantType": QuantType,
            "_EXTRA_CTX": NS(moe_comm_method=comm),
            "FusedExpertsResult": NS,
            "build_token_dispatch_input": Mock(),
            "build_mlp_compute_input": Mock(),
            "apply_moe_mlp": events.ffn,
            "maybe_record_event": events.record,
        },
        owner="MoECommMethod",
    )
    value = NS(hidden_states=NS(dtype=torch.bfloat16), quant=NS(quant_type=QuantType.W2A8))
    result = fused(comm, value, quant_method=NS(shared_activation_overlap_before_mlp=True))
    assert result.shared_activation_overlap_start_evt is ready
    assert [name for name, *_ in events.mock_calls] == ["record", "dispatch", "ffn", "record", "combine"]


def test_w2a8_scheme_supplies_quant_method_to_v030_communicator():
    builder, comm = Mock(), Mock()
    apply = load_function(
        "vllm_ascend/quantization/methods/w2a8/w2a8.py",
        "apply",
        {"_EXTRA_CTX": NS(moe_comm_method=comm), "build_fused_experts_input": builder},
        owner="AscendW2A8FusedMoEMethod",
    )
    layer = NS(
        w2a8_weights=object(),
        ascend_expert_map=None,
        global_redundant_expert_num=0,
        ascend_mc2_mask=None,
        apply_router_weight_on_input=False,
        ascend_pertoken_scale=None,
        activation="silu",
    )
    scheme = NS(quant_type=QuantType.W2A8, projection_anchor=lambda *_: object(), native_options={})
    hidden, weights, ids = object(), object(), object()
    assert apply(scheme, layer, hidden, weights, ids) is comm.fused_experts.return_value
    comm.fused_experts.assert_called_once_with(fused_experts_input=builder.return_value, quant_method=scheme)
    assert builder.call_args.kwargs["layer"] is layer
    assert "w2a8" not in builder.call_args.kwargs
    assert builder.call_args.kwargs["hidden_states"] is hidden
    assert builder.call_args.kwargs["topk_weights"] is weights
    assert builder.call_args.kwargs["topk_ids"] is ids


@pytest.mark.parametrize(
    "quant_type,per_channel,expected",
    [
        (QuantType.W2A8, False, 1),
        (QuantType.W4A8, True, 1),
        (QuantType.W4A8, False, 0),
        (QuantType.W4A8MXFP, False, 0),
    ],
)
def test_mc2_group_list_type_keeps_counts_for_w2a8_and_per_channel_w4a8(quant_type, per_channel, expected):
    quant = NS(quant_type=quant_type, is_per_channel_weight=per_channel)
    per_channel_property = load_function(
        "vllm_ascend/ops/fused_moe/dataclass/moe_quant.py",
        "use_w4a8_per_channel_gmm_swiglu",
        {"QuantType": QuantType},
        owner="MoEQuantParams",
    )
    quant.use_w4a8_per_channel_gmm_swiglu = per_channel_property.fget(quant)
    group_list_type = load_function(
        "vllm_ascend/ops/fused_moe/token_dispatcher.py",
        "_get_expert_token_nums_type",
        {"QuantType": QuantType, "EXPERT_TOKEN_NUMS_TYPE_COUNT": 1, "EXPERT_TOKEN_NUMS_TYPE_CUMSUM": 0},
    )
    assert group_list_type(NS(quant=quant)) == expected


def test_w2a8_mc2_quantizes_dispatch_and_keeps_combine_bf16():
    hidden = torch.ones(3, 64, dtype=torch.bfloat16)
    active_mask = torch.tensor([True, True, False])
    counts = torch.tensor([2, 0, 1, 0, 0, 0, 0, 0], dtype=torch.int64)
    routed = hidden.to(torch.float8_e4m3fn)
    scale = torch.ones(3, 2, dtype=torch.uint8)
    assist, ep_counts, tp_counts = object(), object(), object()
    dispatch_op = Mock(return_value=(routed, scale, assist, counts, ep_counts, tp_counts, None))
    combine_op = Mock()
    scope = dict(
        torch=torch,
        torch_npu=NS(npu_moe_distribute_dispatch_v2=dispatch_op, npu_moe_distribute_combine_v2=combine_op),
        QuantType=QuantType,
        MoETokenDispatchOutput=NS,
        MoEMC2CombineMetadata=NS,
        get_ascend_config=lambda: NS(combine_quant_mode=0),
        EXPERT_TOKEN_NUMS_TYPE_COUNT=1,
        EXPERT_TOKEN_NUMS_TYPE_CUMSUM=0,
    )
    source = "vllm_ascend/ops/fused_moe/token_dispatcher.py"
    load_function(source, "_get_expert_token_nums_type", scope)
    dispatcher = NS(
        fault_tolerance_enabled=False,
        need_shared_expert_args=True,
        need_extra_args=True,
        need_expert_scale=False,
        global_bs=0,
        moe_all_to_all_group_name="ep",
        ep_world_size=4,
        ep_rank_id=0,
        mc2_comm_alg="",
    )
    for name in ("get_dispatch_mc2_kwargs", "get_combine_mc_kwargs"):
        method = load_function(source, name, scope, owner="TokenDispatcherWithMC2")
        setattr(dispatcher, name, method.__get__(dispatcher))
    dispatch = load_function(source, "token_dispatch", scope, owner="TokenDispatcherWithMC2")
    combine = load_function(source, "token_combine", scope, owner="TokenDispatcherWithMC2")
    inputs = NS(
        hidden_states=hidden,
        topk_weights=torch.ones(3, 1),
        topk_ids=torch.zeros(3, 1, dtype=torch.int32),
        routing=NS(expert_map=list(range(8)), global_redundant_expert_num=0, mc2_mask=active_mask),
        quant=NS(
            quant_type=QuantType.W2A8,
            comm_quant_mode=None,
            dispatch_with_quant=False,
            is_mxfp=False,
            is_fp8=False,
            mxfp=None,
            use_w4a8_per_channel_gmm_swiglu=False,
        ),
    )

    result = dispatch(dispatcher, inputs)
    kwargs = dispatch_op.call_args.kwargs
    assert kwargs["quant_mode"] == 4
    assert kwargs["expert_token_nums_type"] == 1
    assert kwargs["x_active_mask"] is active_mask
    assert kwargs["x"] is hidden
    assert result.group_list is counts and result.group_list_type == 1
    assert result.hidden_states is routed
    assert kwargs["y_dtype"] == torch.float8_e4m3fn
    assert result.dynamic_scale is scale

    ff_output = torch.zeros_like(hidden)
    assert combine(dispatcher, ff_output, result.combine_metadata) is combine_op.return_value
    kwargs = combine_op.call_args.kwargs
    assert kwargs["expand_x"] is ff_output and kwargs["comm_quant_mode"] == 0
    assert kwargs["assist_info_for_combine"] is assist and kwargs["ep_send_counts"] is ep_counts
    assert kwargs["tp_send_counts"].numel() == 1


def test_complete_checkpoint_uses_upstream_distinct_profile_routes():
    select = load_function(
        "vllm_ascend/ops/fused_moe/routed_experts.py",
        "_select_experts",
        {
            "torch": torch,
            "get_ascend_config": lambda: NS(enable_force_eplb=False),
            "get_moe_num_logical_experts": lambda *args, **kwargs: 256,
        },
        owner="AscendRoutedExperts",
    )
    weights = torch.ones(16, 8)
    layer = NS(
        router=NS(_select_experts=Mock(return_value=(weights, torch.zeros(16, 8, dtype=torch.int32)))),
        n_shared_experts=0,
        global_redundant_expert_num=0,
        moe_config=NS(num_experts=256),
    )
    hidden = torch.empty(16, 64)
    actual_weights, ids = select(layer, hidden, hidden, True)
    assert actual_weights is weights
    assert ids.dtype == torch.int32 and ids.shape == (16, 8)
    assert ((ids >= 0) & (ids < 256)).all()
    assert all(row.unique().numel() == 8 for row in ids)


@pytest.mark.parametrize("backend", ["baseline", "w2a8", "deepgemm"])
def test_w2a8_comm_setup_keeps_shape_owned_cache_and_model_snapshots(backend):
    class CommType(Enum):
        ALLGATHER = auto()
        ALLTOALL = auto()
        MC2 = auto()
        FUSED_MC2 = auto()

    constructors = {
        "AllGatherCommImpl": Mock(side_effect=lambda _: object()),
        "AlltoAllCommImpl": Mock(side_effect=lambda _: object()),
        "MC2CommImpl": Mock(side_effect=lambda _: object()),
        "FusedMC2CommImpl": Mock(side_effect=lambda _: object()),
        "DeepGemmFusedMC2CommImpl": Mock(side_effect=lambda _: object()),
    }
    scope = {
        "MoECommType": CommType,
        "_MoECommMethods": {},
        "QuantType": QuantType,
        "HardwareCapability": NS(DEEPGEMM_MEGA_MOE=object()),
        "is_deepgemm_mega_moe_requested": lambda: True,
        "get_current_hardware_profile": lambda: NS(supports=lambda _: True),
        "deepgemm_device_supported": lambda _: True,
        "w2a8_mc2_enabled": lambda _: False,
        "get_current_vllm_config": lambda: NS(
            additional_config={}, parallel_config=NS(prefill_context_parallel_size=1)
        ),
        **constructors,
    }
    source = "vllm_ascend/ops/fused_moe/moe_comm_method.py"
    for name in ("_moe_config_key", "get_moe_comm_method", "setup_moe_comm_method"):
        load_function(source, name, scope)
    configs = [
        NS(ep_size=2, num_experts=experts, num_local_experts=experts // 2, ep_group=object()) for experts in (128, 256)
    ]
    quant_type = QuantType.W2A8 if backend == "w2a8" else QuantType.W4A8MXFP
    packed_weights = object() if backend == "deepgemm" else None
    for config in configs:
        scope["setup_moe_comm_method"](config, quant_type, packed_weights=packed_weights)
    methods = [scope["get_moe_comm_method"](CommType.ALLGATHER, config) for config in configs]
    assert methods[0] is not None and methods[1] is not None and methods[0] is not methods[1]
    assert len(scope["_MoECommMethods"]) == (3 if backend == "w2a8" else 12)
    assert scope["get_moe_comm_method"](CommType.ALLGATHER) is methods[-1]
    if backend == "w2a8":
        for name in ("AlltoAllCommImpl", "MC2CommImpl", "FusedMC2CommImpl", "DeepGemmFusedMC2CommImpl"):
            constructors[name].assert_not_called()
    else:
        selected = "DeepGemmFusedMC2CommImpl" if backend == "deepgemm" else "FusedMC2CommImpl"
        for name in ("AllGatherCommImpl", "AlltoAllCommImpl", "MC2CommImpl", selected):
            assert constructors[name].call_count == 2
        unselected = "FusedMC2CommImpl" if backend == "deepgemm" else "DeepGemmFusedMC2CommImpl"
        constructors[unselected].assert_not_called()
    assert all(config.deepgemm_mega_moe == (backend == "deepgemm") for config in configs)

    # Existing shape entries and the model snapshot must not keep a stale
    # fused/all-to-all route when this shape is registered as W2A8.
    config = configs[-1]
    scope["setup_moe_comm_method"](config, QuantType.W2A8)
    for kind in (CommType.ALLTOALL, CommType.MC2, CommType.FUSED_MC2):
        assert scope["get_moe_comm_method"](kind, config) is None
        assert scope["get_moe_comm_method"](kind) is None
    scope["w2a8_mc2_enabled"] = lambda _: True
    scope["setup_moe_comm_method"](config, QuantType.W2A8)
    assert scope["get_moe_comm_method"](CommType.MC2, config) is not None
    assert scope["get_moe_comm_method"](CommType.MC2) is scope["get_moe_comm_method"](CommType.MC2, config)


def token_dispatch_input(fused):
    return load_function(
        "vllm_ascend/ops/fused_moe/dataclass/token_dispatcher.py",
        "build_token_dispatch_input",
        {"MoETokenDispatchInput": NS, "QuantType": QuantType},
    )(fused_experts_input=fused)


@pytest.mark.parametrize("quant_type", (QuantType.NONE, QuantType.W8A8MXFP, QuantType.W2A8))
def test_dispatch_input_preserves_unmodified_routing_contract(quant_type):
    value = mlp_input()
    value.topk_weights, value.topk_ids, value.routing = object(), object(), object()
    value.quant.quant_type = quant_type
    result = token_dispatch_input(value)
    assert not hasattr(result, "mlp_ignores_dispatch_padding")
    assert result.hidden_states is value.hidden_states
    assert result.routing is value.routing
    assert result.quant is value.quant


@pytest.mark.parametrize(
    "quant_type,dtype,dispatch_with_quant,is_mxfp",
    [
        (QuantType.NONE, torch.bfloat16, False, False),
        (QuantType.W8A8, torch.int8, True, False),
        (QuantType.W4A8, torch.int8, True, False),
        (QuantType.W8A8MXFP, torch.float8_e4m3fn, True, True),
        (QuantType.W4A16, torch.bfloat16, False, False),
        (QuantType.W4A4MXFP, torch.bfloat16, True, True),
        (QuantType.W4A8MXFP, torch.float8_e4m3fn, True, True),
        (QuantType.W8A8FP, torch.float8_e4m3fn, True, False),
        (QuantType.W4A16MXFP, torch.bfloat16, False, True),
        (QuantType.W8A8FP8_BLOCK, torch.float8_e4m3fn, True, False),
    ],
    ids=lambda value: value.name if isinstance(value, QuantType) else str(value),
)
def test_allgather_preserves_routing_buffer_without_extra_padding_work(quant_type, dtype, dispatch_with_quant, is_mxfp):
    # Alternate schemes on a shared dispatcher. Padding stays byte-for-byte
    # identical to init_routing output, and no new padding kernel is launched.
    counts = torch.tensor([1, 0, 1], dtype=torch.int64)
    expanded = torch.arange(4, dtype=torch.int32)
    routing_op = Mock()
    dispatch = load_function(
        "vllm_ascend/ops/fused_moe/token_dispatcher.py",
        "token_dispatch",
        {
            "torch": torch,
            "QuantType": QuantType,
            "has_lora": lambda _: False,
            "get_dynamic_mx_quant_scale_alg": lambda: 0,
            "DynamicMXQuantScaleAlg": NS(CEIL=1),
            "DeviceOperator": NS(npu_moe_init_routing=routing_op),
            "MoETokenDispatchOutput": NS,
            "MoEAllGatherCombineMetadata": NS,
        },
        owner="TokenDispatcherWithAllGather",
    )
    dispatcher = NS(top_k=2, num_experts_local=3, lora_context=None)
    value = NS(
        hidden_states=torch.ones(2, 64, dtype=torch.bfloat16),
        topk_weights=torch.ones(2, 2),
        topk_ids=torch.zeros(2, 2, dtype=torch.int32),
        routing=NS(
            pertoken_scale=None, expert_map=None, global_redundant_expert_num=0, apply_router_weight_on_input=False
        ),
    )
    for w2a8 in (False, True, False):
        value.quant = NS(
            quant_type=QuantType.W2A8 if w2a8 else quant_type,
            dispatch_with_quant=dispatch_with_quant,
            is_mxfp=is_mxfp,
            mxfp=None,
        )
        actual_dtype = torch.float8_e4m3fn if w2a8 else dtype
        sorted_hidden = torch.ones(4, 64).to(actual_dtype)
        sorted_hidden.view(torch.uint8)[2:].fill_(255)
        original_bytes = sorted_hidden.view(torch.uint8).clone()
        scales = torch.full((4, 2), 127, dtype=torch.uint8)
        routing_op.return_value = sorted_hidden, expanded, counts, scales
        with (
            patch("torch.arange", side_effect=AssertionError("dispatch must not allocate a padding mask")),
            patch.object(torch.Tensor, "masked_fill_", side_effect=AssertionError("dispatch must not clear padding")),
        ):
            result = dispatch(dispatcher, token_dispatch_input(value))
        assert result.group_list is counts
        assert result.combine_metadata.expanded_row_idx is expanded
        assert result.hidden_states is sorted_hidden
        torch.testing.assert_close(result.hidden_states.view(torch.uint8), original_bytes)
        if w2a8:
            assert result.dynamic_scale is scales
            assert routing_op.call_args.kwargs["quant_mode"] == 3
            assert routing_op.call_args.kwargs["act_quant_type"] is None


@pytest.mark.parametrize("invalid", ["quantized_input", "existing_scale"])
def test_allgather_w2a8_requires_unquantized_bf16(invalid):
    routing_op = Mock()
    dispatch = load_function(
        "vllm_ascend/ops/fused_moe/token_dispatcher.py",
        "token_dispatch",
        {
            "torch": torch,
            "QuantType": QuantType,
            "has_lora": lambda _: False,
            "get_dynamic_mx_quant_scale_alg": lambda: 0,
            "DynamicMXQuantScaleAlg": NS(CEIL=1),
            "DeviceOperator": NS(npu_moe_init_routing=routing_op),
            "MoETokenDispatchOutput": NS,
            "MoEAllGatherCombineMetadata": NS,
        },
        owner="TokenDispatcherWithAllGather",
    )
    dispatcher = NS(top_k=2, num_experts_local=3, lora_context=None)
    value = NS(
        hidden_states=torch.ones(2, 64, dtype=torch.bfloat16),
        topk_weights=torch.ones(2, 2),
        topk_ids=torch.zeros(2, 2, dtype=torch.int32),
        layer=NS(),
        quant=NS(quant_type=QuantType.W2A8, dispatch_with_quant=False, is_mxfp=False, mxfp=None),
        routing=NS(
            pertoken_scale=None, expert_map=None, global_redundant_expert_num=0, apply_router_weight_on_input=False
        ),
    )
    if invalid == "quantized_input":
        value.hidden_states = value.hidden_states.to(torch.float8_e4m3fn)
    else:
        value.routing.pertoken_scale = torch.ones(2, 2, dtype=torch.uint8)
    with pytest.raises(ValueError, match="unquantized BF16"):
        dispatch(dispatcher, token_dispatch_input(value))
    routing_op.assert_not_called()
