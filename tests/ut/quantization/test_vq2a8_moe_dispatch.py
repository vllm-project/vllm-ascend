# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for the v0.30 MoE dispatch boundary; no device emulation."""

import ast
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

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
        quant=NS(quant_type=QuantType.VQ2A8, is_quant=True),
        weights=NS(vq2a8=NS(apply=Mock(return_value=(object(), None)))),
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


@pytest.mark.parametrize("group_type,quantized", [(0, False), (1, False), (0, True), (1, True)])
def test_gs32_dispatch_preserves_whole_ffn_and_group_metadata(group_type, quantized):
    value = mlp_input()
    value.group_list_type = group_type
    if quantized:
        value.dynamic_scale = torch.ones(3, 2, dtype=torch.uint8)
        value.hidden_states = value.hidden_states.to(torch.float8_e4m3fn)
    if group_type == 0:
        value.group_list = value.group_list.cumsum(0)
    hooks = Mock()
    assert mlp_dispatch()(value, hooks) is value.weights.vq2a8.apply.return_value
    value.weights.vq2a8.apply.assert_called_once_with(
        value.hidden_states,
        value.group_list,
        group_type,
        value.swiglu_limit,
        dynamic_scale=value.dynamic_scale,
    )
    assert not hooks.mock_calls


@pytest.mark.parametrize("fault", ["payload", "dynamic_eplb", "lora_context", "activation"])
def test_gs32_dispatch_rejects_unsupported_inputs_before_any_projection(fault):
    value = mlp_input()
    bank = value.weights.vq2a8
    if fault == "payload":
        value.weights.vq2a8 = None
    else:
        setattr(value, fault, "gelu" if fault == "activation" else object())
    with pytest.raises(ValueError, match="payload|EPLB|LoRA|silu"):
        mlp_dispatch()(value, Mock())
    bank.apply.assert_not_called()


@pytest.mark.parametrize("fused", [False, True])
def test_other_quant_methods_keep_v030_gmm_hooks(fused):
    value = mlp_input()
    value.quant.quant_type = QuantType.W4A8MXFP
    hidden, scale, result, event = object(), object(), object(), object()
    hooks = Mock()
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
    value.weights.vq2a8.apply.assert_not_called()
    if fused:
        hooks.apply_gmm1_act_quant.assert_called_once_with(value)
        hooks.apply_gmm1.assert_not_called()
        activation.assert_not_called()
    else:
        hooks.apply_gmm1.assert_called_once_with(value)
        activation.assert_called_once_with(value, hooks.apply_gmm1.return_value, hooks)
        hooks.apply_act_quant.assert_called_once_with(value, activation.return_value)


def test_gs32_shared_activation_starts_after_dispatch_before_ffn(monkeypatch):
    events = Mock()
    ready, activation_start, before_combine = (object() for _ in range(3))
    events.record.side_effect = (ready, activation_start, before_combine)
    events.dispatch.return_value = NS(combine_metadata=None, group_list_type=1, group_list=None)
    events.ffn.return_value = (object(), None)
    comm = NS(
        moe_config=object(),
        shared_activation_overlaps_routed_gmm1=True,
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
    value = NS(hidden_states=NS(dtype=torch.bfloat16), quant=NS(quant_type=QuantType.VQ2A8))
    result = fused(comm, value, quant_method=object())
    assert result.shared_activation_overlap_start_evt is activation_start
    assert [name for name, *_ in events.mock_calls] == ["record", "dispatch", "record", "ffn", "record", "combine"]


def test_gs32_scheme_supplies_quant_method_to_v030_communicator():
    builder, comm = Mock(), Mock()
    apply = load_function(
        "vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py",
        "apply",
        {"_EXTRA_CTX": NS(moe_comm_method=comm), "build_fused_experts_input": builder},
        owner="AscendGS32FusedMoEScheme",
    )
    layer = NS(
        vq2a8_weights=object(),
        ascend_expert_map=None,
        global_redundant_expert_num=0,
        ascend_mc2_mask=None,
        apply_router_weight_on_input=False,
        ascend_pertoken_scale=None,
        activation="silu",
    )
    scheme = NS(quant_type=QuantType.VQ2A8, projection_anchor=lambda *_: object(), native_options={})
    hidden, weights, ids = object(), object(), object()
    assert apply(scheme, layer, hidden, weights, ids) is comm.fused_experts.return_value
    comm.fused_experts.assert_called_once_with(fused_experts_input=builder.return_value, quant_method=scheme)
    assert builder.call_args.kwargs["layer"] is layer
    assert builder.call_args.kwargs["vq2a8"] is layer.vq2a8_weights
    assert builder.call_args.kwargs["hidden_states"] is hidden
    assert builder.call_args.kwargs["topk_weights"] is weights
    assert builder.call_args.kwargs["topk_ids"] is ids


@pytest.mark.parametrize(
    "quant_type,per_channel,expected",
    [
        (QuantType.VQ2A8, False, 1),
        (QuantType.W4A8, True, 1),
        (QuantType.W4A8, False, 0),
        (QuantType.W4A8MXFP, False, 0),
    ],
)
def test_mc2_group_list_type_keeps_counts_for_gs32_and_per_channel_w4a8(quant_type, per_channel, expected):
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


def test_gs32_mc2_quantizes_dispatch_and_keeps_combine_bf16():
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
        dynamic_mx_quant_scale_alg=0,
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
            quant_type=QuantType.VQ2A8,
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


def test_gs32_mc2_profile_routes_to_distinct_cached_checkpoint_experts():
    dtype = torch.int32
    mc2 = object()
    select = load_function(
        "vllm_ascend/ops/fused_moe/routed_experts.py",
        "_select_experts",
        {
            "torch": NS(rand=torch.rand),
            "QuantType": QuantType,
            "MoECommType": NS(MC2=mc2),
            "_EXTRA_CTX": NS(moe_comm_type=mc2),
            "get_ascend_config": lambda: NS(enable_force_eplb=False),
            "get_moe_num_logical_experts": lambda *args, **kwargs: 64,
        },
        owner="AscendRoutedExperts",
    )
    # Noncontiguous expert IDs model a sparse checkpoint inventory. With
    # exactly top-k experts, each must appear in every synthetic token route.
    inventory = (3, 12, 41, 63)
    weights = torch.ones(2, len(inventory))
    dummy_ids = torch.zeros_like(weights, dtype=dtype)
    layer = NS(
        router=NS(_select_experts=Mock(return_value=(weights, dummy_ids))),
        quant_type=QuantType.VQ2A8,
        log2phy=None,
        n_shared_experts=0,
        global_redundant_expert_num=0,
        moe_config=NS(num_experts=64),
        vq2a8_profile_expert_ids=torch.tensor(inventory, dtype=torch.int32),
    )
    hidden = torch.empty(2, 64)
    _, ids = select(layer, hidden, hidden, True)
    torch.testing.assert_close(ids.sort(dim=1).values, torch.tensor(inventory, dtype=dtype).expand_as(ids))


@pytest.mark.parametrize("gs32", [False, True])
def test_gs32_comm_setup_keeps_shape_owned_v030_cache(gs32):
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
    }
    scope = {
        "get_dynamic_mx_quant_scale_alg": lambda: 0,
        "DynamicMXQuantScaleAlg": NS(CEIL=1),
        "MoECommType": CommType,
        "_MoECommMethods": {},
        "is_gs32_ep_enabled": lambda _: gs32,
        "gs32_mc2_enabled": lambda _: False,
        "get_current_vllm_config": lambda: NS(additional_config={}),
        **constructors,
    }
    source = "vllm_ascend/ops/fused_moe/moe_comm_method.py"
    for name in ("_moe_config_key", "get_moe_comm_method", "setup_moe_comm_method"):
        load_function(source, name, scope)
    configs = [NS(ep_size=2, num_experts=experts, num_local_experts=experts // 2) for experts in (128, 256)]
    for config in configs:
        scope["setup_moe_comm_method"](config)
    methods = [scope["get_moe_comm_method"](CommType.ALLGATHER, config) for config in configs]
    assert methods[0] is not None and methods[1] is not None and methods[0] is not methods[1]
    assert len(scope["_MoECommMethods"]) == (2 if gs32 else 8)
    if gs32:
        for name in ("AlltoAllCommImpl", "MC2CommImpl", "FusedMC2CommImpl"):
            constructors[name].assert_not_called()
    else:
        assert all(constructor.call_count == 2 for constructor in constructors.values())


def token_dispatch_input(fused):
    return load_function(
        "vllm_ascend/ops/fused_moe/dataclass/token_dispatcher.py",
        "build_token_dispatch_input",
        {"MoETokenDispatchInput": NS, "QuantType": QuantType},
    )(fused_experts_input=fused)


@pytest.mark.parametrize("quant_type", (QuantType.NONE, QuantType.W8A8MXFP, QuantType.VQ2A8))
@pytest.mark.parametrize("capability", (None, False, True))
def test_dispatch_padding_capability_requires_gs32_payload_and_explicit_support(quant_type, capability):
    value = mlp_input()
    value.topk_weights, value.topk_ids, value.routing = object(), object(), object()
    value.quant.quant_type = quant_type
    value.weights.vq2a8 = None if capability is None else NS(ignores_dispatch_padding=capability)
    result = token_dispatch_input(value)
    assert result.mlp_ignores_dispatch_padding is (quant_type == QuantType.VQ2A8 and capability is True)
    assert result.hidden_states is value.hidden_states
    assert result.routing is value.routing
    assert result.quant is value.quant


@pytest.mark.parametrize("fp8", (False, True), ids=("bf16", "fp8"))
def test_allgather_padding_contract_is_per_invocation_and_preserves_ordinary_mlp(fp8):
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    # Stale/nonfinite routed-buffer tails must be cleared for ordinary MLPs,
    # including a draft following the GS32 target on the same dispatcher.
    sorted_hidden = torch.ones(4, 64, dtype=torch.bfloat16).to(dtype)
    counts = torch.tensor([1, 0, 1], dtype=torch.int64)
    expanded = torch.arange(4, dtype=torch.int32)
    routing_op = Mock(return_value=(sorted_hidden, expanded, counts, None))
    dispatch = load_function(
        "vllm_ascend/ops/fused_moe/token_dispatcher.py",
        "token_dispatch",
        {
            "torch": torch,
            "QuantType": QuantType,
            "has_lora": lambda _: False,
            "DeviceOperator": NS(npu_moe_init_routing=routing_op),
            "get_dynamic_mx_quant_scale_alg": lambda: 0,
            "DynamicMXQuantScaleAlg": NS(CEIL=1),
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
        weights=NS(vq2a8=None),
        routing=NS(
            pertoken_scale=None, expert_map=None, global_redundant_expert_num=0, apply_router_weight_on_input=False
        ),
    )
    baseline_type = QuantType.W8A8MXFP if fp8 else QuantType.NONE
    # FP8 dispatch never belongs to GS32; BF16 alternates target/draft calls.
    sequence = (False,) if fp8 else (False, True, False, True, False)
    for capable in sequence:
        value.quant = NS(
            quant_type=QuantType.VQ2A8 if capable else baseline_type, dispatch_with_quant=fp8, is_mxfp=fp8, mxfp=None
        )
        value.weights.vq2a8 = NS(ignores_dispatch_padding=True) if capable else None
        if fp8:
            sorted_hidden.view(torch.uint8)[2:].fill_(255)
        else:
            sorted_hidden[2:].fill_(float("nan"))
        result = dispatch(dispatcher, token_dispatch_input(value))
        assert result.group_list is counts
        assert result.combine_metadata.expanded_row_idx is expanded
        torch.testing.assert_close(result.hidden_states[:2].float(), torch.ones(2, 64))
        if capable:
            assert result.hidden_states is sorted_hidden
            assert torch.isnan(result.hidden_states[2:]).all()
        else:
            assert not result.hidden_states[2:].float().count_nonzero()
