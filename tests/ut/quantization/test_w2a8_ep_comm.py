# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute actual communication-selection functions without initializing NPU/HCCL."""

import ast
import sys
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_functions(relative, names, namespace):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
        )
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec"), namespace)


def config(world=2, *, dp=1, pcp=1, w2a8=True, quantization="ascend", enabled=True):
    return SimpleNamespace(
        additional_config={},
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        quant_config=SimpleNamespace(quant_description={"model_quant_type": "W2A8" if w2a8 else "W8A8"}),
        model_config=SimpleNamespace(
            quantization=quantization,
            hf_config=SimpleNamespace(hidden_size=4096),
            hf_text_config=SimpleNamespace(num_experts_per_tok=6),
            get_num_experts=lambda: 256,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=world,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            enable_expert_parallel=enabled,
            world_size_across_dp=world * dp * pcp,
            pipeline_parallel_size=1,
        ),
    )


def ascend_config(**kwargs):
    defaults = dict(
        enable_fused_mc2=0,
        enable_prefill_mc2=False,
        mc2_comm_alg="",
        combine_quant_mode=0,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.fixture
def selection(monkeypatch):
    kinds = Enum("MoECommType", "ALLGATHER MC2 ALLTOALL FUSED_MC2")
    policies = Enum("MoECommPolicy", "CAPACITY_AND_EXPERT_DENSITY FUSED_OR_CAPACITY CAPACITY_AND_WORLD_SIZE ALLGATHER")
    quant_types = Enum("QuantType", "NONE MXFP8 W2A8 W4A8MXFP")
    profile = SimpleNamespace(moe_comm_policy=policies.CAPACITY_AND_WORLD_SIZE, supports=lambda _: False)
    namespace = {
        "VllmConfig": object,
        "FusedMoEConfig": object,
        "MoECommMethod": object,
        "DeepGemmPackedWeights": object,
        "MoECommType": kinds,
        "MoECommPolicy": policies,
        "HardwareCapability": Enum("HardwareCapability", "MOE_DISPATCH_SHARED_EXPERT_ARGS"),
        "QuantType": quant_types,
        "A5_SUPPORT_MEGA_MOE_QUANT_TYPES": (quant_types.MXFP8,),
        "is_mega_moe_supported": lambda: True,
        "is_deepgemm_mega_moe_requested": lambda *_args: False,
        "_MC2_TOKENS_PER_RANK_LIMIT": 512,
        "get_current_hardware_profile": lambda: profile,
        "is_moe_model": lambda _: True,
        "get_mc2_tokens_capacity": lambda: 512,
        "get_ep_group": lambda: SimpleNamespace(world_size=8),
        "get_ascend_config": lambda: ascend_config(),
        "use_cann_megamoe": lambda _: False,
        "logger": Mock(),
    }
    namespace.update(Mapping=Mapping, Any=Any)
    load_functions("vllm_ascend/quantization/utils.py", {"is_w2a8_quant"}, namespace)
    load_functions(
        "vllm_ascend/ascend_forward_context.py",
        {
            "is_w2a8_ep_enabled",
            "w2a8_mc2_enabled",
            "get_standard_mc2_capacity",
            "select_moe_comm_method",
            "_select_capacity_and_expert_density_moe_comm_method",
            "_select_fused_or_capacity_moe_comm_method",
            "_select_capacity_and_world_size_moe_comm_method",
            "_MOE_COMM_SELECTORS",
        },
        namespace,
    )
    # Model only the upstream shape-provider boundary. Communication selection
    # and capacity calculations still execute the production Ascend functions.
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.compilation",
        SimpleNamespace(
            decode_cudagraph_capture_shapes=lambda sizes, query_lens, limit: [
                (size, query_len) for size in sizes for query_len in query_lens if size * query_len <= limit
            ]
        ),
    )
    return namespace


@pytest.mark.parametrize("tp_size,dp_size", [(2, 1), (4, 1), (1, 2), (1, 4)])
def test_w2a8_mc2_selects_and_registers_the_staged_communicator(selection, tp_size, dp_size):
    cfg = config(tp_size, dp=dp_size)
    selection["get_current_hardware_profile"]().supports = lambda _: True
    selection.update(
        _MoECommMethods={},
        get_current_vllm_config=lambda: cfg,
        AllGatherCommImpl=Mock(return_value=object()),
        MC2CommImpl=Mock(return_value=object()),
        get_mc2_tokens_capacity=lambda: 12,
    )
    load_functions(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        {"setup_moe_comm_method", "_moe_config_key", "get_moe_comm_method"},
        selection,
    )
    ep_size = tp_size * dp_size
    moe = SimpleNamespace(ep_size=ep_size, num_experts=256, num_local_experts=256 // ep_size)
    selection["setup_moe_comm_method"](moe, selection["QuantType"].W2A8)
    select = selection["select_moe_comm_method"]
    lookup = selection["get_moe_comm_method"]
    assert lookup(select(12, cfg), moe) is selection["MC2CommImpl"].return_value
    assert lookup(select(13, cfg), moe) is selection["AllGatherCommImpl"].return_value
    cfg.scheduler_config.max_num_seqs = 8
    assert select(9, cfg) == selection["MoECommType"].MC2
    assert select(12, cfg) == selection["MoECommType"].MC2
    assert select(13, cfg) == selection["MoECommType"].ALLGATHER
    cfg.speculative_config = object()
    assert select(1, cfg) == selection["MoECommType"].ALLGATHER


@pytest.mark.parametrize("tp_size,dp_size", [(4, 1), (1, 4)])
def test_unsupported_hardware_never_initializes_or_selects_mc2(selection, tp_size, dp_size):
    cfg = config(tp_size, dp=dp_size)
    selection["get_current_hardware_profile"]().supports = lambda _: False
    selection.update(
        _MoECommMethods={},
        get_current_vllm_config=lambda: cfg,
        AllGatherCommImpl=Mock(return_value=object()),
        MC2CommImpl=Mock(side_effect=RuntimeError("EI0009: The network port is down")),
    )
    load_functions(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        {"setup_moe_comm_method", "_moe_config_key", "get_moe_comm_method"},
        selection,
    )
    moe = SimpleNamespace(ep_size=4, num_experts=256, num_local_experts=64)
    selection["setup_moe_comm_method"](moe, selection["QuantType"].W2A8)
    selection["MC2CommImpl"].assert_not_called()
    assert cfg.parallel_config.enable_expert_parallel
    for tokens in (0, 1, 2, 64, 8192):
        method = selection["select_moe_comm_method"](tokens, cfg)
        assert method == selection["MoECommType"].ALLGATHER
        assert selection["get_moe_comm_method"](method, moe) is selection["AllGatherCommImpl"].return_value


@pytest.mark.parametrize("pcp_size", [2, 4])
def test_pcp_keeps_all_ranks_on_allgather_without_mc2_initialization(selection, pcp_size):
    cfg = config(1, pcp=pcp_size)
    selection["get_current_hardware_profile"]().supports = lambda _: True
    selection.update(
        _MoECommMethods={},
        get_current_vllm_config=lambda: cfg,
        AllGatherCommImpl=Mock(return_value=object()),
        MC2CommImpl=Mock(side_effect=AssertionError("PCP must not construct MC2")),
        AlltoAllCommImpl=Mock(side_effect=AssertionError("PCP must not construct AllToAll")),
        FusedMC2CommImpl=Mock(side_effect=AssertionError("PCP must not construct FusedMC2")),
    )
    load_functions(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        {"setup_moe_comm_method", "_moe_config_key", "get_moe_comm_method"},
        selection,
    )
    moe = SimpleNamespace(ep_size=pcp_size, num_experts=256, num_local_experts=256 // pcp_size)
    selection["setup_moe_comm_method"](moe, selection["QuantType"].W2A8)
    assert selection["is_w2a8_ep_enabled"](cfg)
    assert not selection["w2a8_mc2_enabled"](cfg)
    for tokens in (None, 0, 1, 2, 16, 17, 2048, 8192):
        method = selection["select_moe_comm_method"](tokens, cfg)
        assert method == selection["MoECommType"].ALLGATHER
        assert selection["get_moe_comm_method"](method, moe) is selection["AllGatherCommImpl"].return_value
    for name in ("MC2CommImpl", "AlltoAllCommImpl", "FusedMC2CommImpl"):
        selection[name].assert_not_called()


@pytest.mark.parametrize("options", [{"mc2_comm_alg": "fullmesh"}, {"combine_quant_mode": 4}, {"enable_fused_mc2": 1}])
def test_incompatible_existing_mc2_options_select_allgather(selection, options):
    cfg = config(4)
    selection["get_current_hardware_profile"]().supports = lambda _: True
    selection["get_ascend_config"] = lambda: ascend_config(**options)
    assert not selection["w2a8_mc2_enabled"](cfg)
    assert selection["select_moe_comm_method"](16, cfg) == selection["MoECommType"].ALLGATHER


def test_w2a8_tp2_mc2_mask_accounts_for_odd_token_budget(selection):
    cfg = config(2)
    selection["get_current_hardware_profile"]().supports = lambda _: True
    cfg.scheduler_config = SimpleNamespace(max_num_batched_tokens=3)
    torch = SimpleNamespace(zeros=Mock(), bool="bool")
    selection.update(torch=torch, _reserved_mc2_mask=None)
    load_functions("vllm_ascend/ascend_forward_context.py", {"set_mc2_mask"}, selection)
    selection["set_mc2_mask"](cfg, "npu")
    torch.zeros.assert_called_once_with(4, dtype=torch.bool, device="npu")


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("batch", [128, 256])
def test_ordinary_decode_mc2_capacity_scales_with_large_graph_buckets(selection, tp_size, batch):
    cfg = config(tp_size)
    cfg.scheduler_config = SimpleNamespace(max_num_seqs=batch, max_num_batched_tokens=8192)
    cfg.compilation_config = SimpleNamespace(
        cudagraph_capture_sizes=[1, batch],
        max_cudagraph_capture_size=batch,
        decode_cudagraph_capture_request_sizes=[1, batch],
        max_decode_cudagraph_capture_tokens=batch,
        max_prefill_cudagraph_capture_tokens=0,
    )
    cfg.get_decode_cudagraph_query_lens = lambda query_len: [query_len]
    selection.update(
        _mc2_tokens_capacity=None,
        _MC2_TOKENS_PER_RANK_LIMIT=512,
        get_ascend_config=lambda: ascend_config(),
    )
    load_functions("vllm_ascend/ascend_forward_context.py", {"set_mc2_tokens_capacity"}, selection)
    selection["set_mc2_tokens_capacity"](cfg, batch, 1)
    assert selection["_mc2_tokens_capacity"] == batch
    assert selection["_mc2_tokens_capacity"] // tp_size <= 512
    if tp_size > 1:
        selection["get_current_hardware_profile"]().supports = lambda _: True
        selection["get_mc2_tokens_capacity"] = lambda: selection["_mc2_tokens_capacity"]
        assert selection["select_moe_comm_method"](batch, cfg) == selection["MoECommType"].MC2
        assert selection["select_moe_comm_method"](batch + 1, cfg) == selection["MoECommType"].ALLGATHER


@pytest.mark.parametrize("prefill_cap,expected_capacity", [(0, 96), (128, 128)])
def test_mc2_capacity_uses_target_shapes_not_shared_draft_union(selection, monkeypatch, prefill_cap, expected_capacity):
    cfg = config(4)
    cfg.scheduler_config = SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=8192)
    cfg.compilation_config = SimpleNamespace(
        cudagraph_capture_sizes=[8, 16, 48, 96, 256],
        max_cudagraph_capture_size=256,
        decode_cudagraph_capture_request_sizes=[8, 16],
        max_decode_cudagraph_capture_tokens=96,
        max_prefill_cudagraph_capture_tokens=prefill_cap,
    )
    cfg.get_decode_cudagraph_query_lens = Mock(return_value=[6])
    shapes = Mock(return_value=[(8, 6), (16, 6)])
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", SimpleNamespace(decode_cudagraph_capture_shapes=shapes))
    selection.update(
        _mc2_tokens_capacity=None,
        _MC2_TOKENS_PER_RANK_LIMIT=512,
        get_ascend_config=lambda: ascend_config(),
    )
    load_functions("vllm_ascend/ascend_forward_context.py", {"set_mc2_tokens_capacity"}, selection)
    selection["set_mc2_tokens_capacity"](cfg, 64, 6)
    shapes.assert_called_once_with([8, 16], [6], 96)
    cfg.get_decode_cudagraph_query_lens.assert_called_once_with(6)
    assert selection["_mc2_tokens_capacity"] == expected_capacity


@pytest.mark.parametrize("world,dp", [(2, 1), (4, 1), (8, 1), (1, 2), (1, 4), (1, 8)])
@pytest.mark.parametrize("tokens", [1, 32, 128, 1024])
@pytest.mark.parametrize("is_draft_model", [False, True])
def test_w2a8_ep_comm_always_selects_allgather(selection, world, dp, tokens, is_draft_model):
    actual = selection["select_moe_comm_method"](
        tokens, config(world, dp=dp), is_draft_model=is_draft_model, draft_moe_quant_type=selection["QuantType"].NONE
    )
    assert actual == selection["MoECommType"].ALLGATHER


@pytest.mark.parametrize("tokens", [1, 8192])
@pytest.mark.parametrize("dp_size", [4, 8])
@pytest.mark.parametrize(
    "policy", ["CAPACITY_AND_EXPERT_DENSITY", "FUSED_OR_CAPACITY", "CAPACITY_AND_WORLD_SIZE", "ALLGATHER"]
)
def test_w2a8_ep_comm_dp_does_not_fall_into_hardware_fused_policy(selection, tokens, policy, dp_size):
    selection["get_current_hardware_profile"] = lambda: SimpleNamespace(
        moe_comm_policy=selection["MoECommPolicy"][policy], supports=lambda _: True
    )
    selection["get_ascend_config"] = lambda: ascend_config(enable_fused_mc2=1)
    selection["use_cann_megamoe"] = lambda _: True
    cfg = config(1, dp=dp_size)
    cfg.additional_config["enable_fused_mc2"] = 1
    actual = selection["select_moe_comm_method"](tokens, cfg)
    assert actual == selection["MoECommType"].ALLGATHER


@pytest.mark.parametrize("supported", [False, True])
def test_non_w2a8_draft_retains_hardware_quantization_policy(selection, supported):
    selection["get_ascend_config"] = lambda: ascend_config(enable_fused_mc2=1)
    quant_type = selection["QuantType"].MXFP8 if supported else selection["QuantType"].NONE
    actual = selection["select_moe_comm_method"](
        1, config(w2a8=False), is_draft_model=True, draft_moe_quant_type=quant_type
    )
    expected = selection["MoECommType"].FUSED_MC2 if supported else selection["MoECommType"].MC2
    assert actual == expected


@pytest.mark.parametrize("w2a8,quantization", [(False, "ascend"), (False, "w8a8"), (False, None)])
@pytest.mark.parametrize("world,dp", [(2, 1), (1, 4)])
def test_w2a8_ep_comm_does_not_change_other_quantization(selection, w2a8, quantization, world, dp):
    actual = selection["select_moe_comm_method"](1, config(world, dp=dp, w2a8=w2a8, quantization=quantization))
    assert actual == selection["MoECommType"].MC2


def test_w2a8_ep_comm_non_moe_still_has_no_method(selection):
    selection["is_moe_model"] = lambda _: False
    assert selection["select_moe_comm_method"](1, config()) is None


@pytest.mark.parametrize(
    "world,dp,w2a8,enabled",
    [
        (1, 1, True, False),
        (1, 1, True, True),
        (2, 1, False, True),
        (4, 1, True, False),
        (1, 4, True, False),
        (1, 4, False, True),
    ],
)
def test_w2a8_ep_comm_override_requires_both_w2a8_and_ep(selection, world, dp, w2a8, enabled):
    assert "is_w2a8_ep_enabled" in selection
    assert not selection["is_w2a8_ep_enabled"](config(world, dp=dp, w2a8=w2a8, enabled=enabled))


@pytest.mark.parametrize("world,dp", [(2, 1), (4, 1), (8, 1), (1, 2), (1, 4)])
def test_w2a8_ep_comm_setup_does_not_construct_unsupported_backends(selection, world, dp):
    assert "is_w2a8_ep_enabled" in selection
    selection.update(
        _MoECommMethods={},
        get_current_vllm_config=lambda: config(world, dp=dp),
        AllGatherCommImpl=Mock(return_value=object()),
        AlltoAllCommImpl=Mock(side_effect=AssertionError("W2A8 must not initialize AlltoAll")),
        MC2CommImpl=Mock(side_effect=AssertionError("W2A8 must not initialize MC2")),
        FusedMC2CommImpl=Mock(side_effect=AssertionError("W2A8 must not initialize FusedMC2")),
    )
    load_functions(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        {"setup_moe_comm_method", "_moe_config_key", "get_moe_comm_method"},
        selection,
    )
    moe = SimpleNamespace(ep_size=world * dp, num_experts=256, num_local_experts=256 // (world * dp))
    selection["setup_moe_comm_method"](moe, selection["QuantType"].W2A8)
    selection["AllGatherCommImpl"].assert_called_once_with(moe)
    assert list(selection["_MoECommMethods"]) == [
        (selection["MoECommType"].ALLGATHER, (256, 256 // (world * dp), 0)),
        (selection["MoECommType"].ALLGATHER, (0, 0, 0)),
    ]
    assert selection["get_moe_comm_method"](selection["MoECommType"].ALLGATHER, moe) is (
        selection["AllGatherCommImpl"].return_value
    )


def test_w2a8_ep_comm_setup_preserves_other_models(selection):
    selection.update(_MoECommMethods={}, get_current_vllm_config=lambda: config(w2a8=False))
    names = ("AllGatherCommImpl", "AlltoAllCommImpl", "MC2CommImpl", "FusedMC2CommImpl")
    selection.update({name: Mock(return_value=object()) for name in names})
    load_functions(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        {"setup_moe_comm_method", "_moe_config_key", "get_moe_comm_method"},
        selection,
    )
    moe = SimpleNamespace(ep_size=4)
    selection["setup_moe_comm_method"](moe)
    for name in names:
        selection[name].assert_called_once_with(moe)


def test_w2a8_ep_comm_setup_keeps_distinct_expert_banks(selection):
    first, second = object(), object()
    selection.update(
        _MoECommMethods={},
        get_current_vllm_config=lambda: config(),
        AllGatherCommImpl=Mock(side_effect=[first, second]),
    )
    load_functions(
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        {"setup_moe_comm_method", "_moe_config_key", "get_moe_comm_method"},
        selection,
    )
    target = SimpleNamespace(ep_size=2, num_experts=256, num_local_experts=128)
    draft = SimpleNamespace(ep_size=2, num_experts=128, num_local_experts=64)
    selection["setup_moe_comm_method"](target, selection["QuantType"].W2A8)
    selection["setup_moe_comm_method"](draft, selection["QuantType"].W2A8)
    kind = selection["MoECommType"].ALLGATHER
    assert selection["get_moe_comm_method"](kind, target) is first
    assert selection["get_moe_comm_method"](kind, draft) is second


def test_modelslim_metadata_identifies_w2a8_without_custom_quantization_name(selection):
    cfg = config(4, quantization="ascend")
    assert selection["is_w2a8_ep_enabled"](cfg)
    assert selection["select_moe_comm_method"](1, cfg) == selection["MoECommType"].ALLGATHER
