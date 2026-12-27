# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops.fused_moe.router import fused_topk_router as module
from vllm_ascend.ops.fused_moe.router import router_factory
from vllm_ascend.patch.platform import patch_fused_moe


@pytest.fixture(autouse=True)
def hardware_profile():
    with (
        patch.object(module, "get_current_hardware_profile") as profile,
        patch.object(module, "enable_custom_op", return_value=True),
    ):
        profile.return_value.supports.return_value = True
        yield profile.return_value


def make_router(**kwargs):
    router = module.AscendFusedTopKRouter(
        top_k=2, global_num_experts=2048, **({"scoring_func": "sqrtsoftplus"} | kwargs)
    )
    device = torch.device("npu:0")
    logits = SimpleNamespace(device=device, dtype=torch.float32, shape=(3, 2048))
    table = SimpleNamespace(device=device, dtype=torch.int32, shape=(1024, 2048), ndim=2, is_contiguous=lambda: True)
    router.eplb_state = SimpleNamespace(
        expert_replica_routing_table=table, allgather_expert_replica_routing_table=table
    )
    router._validate_eplb_state = Mock()
    router._apply_eplb_mapping = MethodType(patch_fused_moe._ascend_apply_eplb_mapping, router)
    return router, logits, table


def routing_table_used(router, logits):
    result = (torch.ones(3, 2), torch.ones(3, 2, dtype=torch.int32), None)
    with (
        patch.object(torch.ops._C_ascend, "moe_gating_top_k_hash", return_value=result, create=True) as op,
        patch.object(module.torch_npu, "npu_moe_gating_top_k", return_value=result, create=True),
    ):
        router._compute_routing(logits, logits, None)
    return op.call_args.kwargs["expert_replica_routing_table"] if op.called else None


@pytest.mark.parametrize("dtype", [None, torch.int32, torch.int64])
def test_fusion_forwards_table_and_dtype_without_second_map(dtype):
    router, logits, table = make_router()
    assert "_select_experts" not in module.AscendFusedTopKRouter.__dict__
    standalone_map = Mock(side_effect=AssertionError("Physical IDs must not be mapped again"))
    op = Mock(return_value=(torch.ones(3, 2), torch.full((3, 2), 2050, dtype=torch.int32), None))
    with (
        patch.object(module, "use_allgather_eplb", return_value=False),
        patch.object(torch.ops._C_ascend, "moe_gating_top_k_hash", op, create=True),
        patch.object(torch.ops.vllm, "ascend_eplb_map_to_physical", standalone_map, create=True),
    ):
        weights, ids = router._select_experts(logits, logits, dtype)
    assert op.call_args.kwargs["expert_replica_routing_table"] is table
    assert ids.dtype == (dtype or torch.int32)
    assert torch.all(ids == 2050)
    assert weights.dtype == torch.float32
    standalone_map.assert_not_called()
    assert router._use_gating_top_k_with_map
    router._validate_eplb_state.assert_called_once()


def test_capture_configured_before_routing_uses_standalone_map():
    router, logits, table = make_router()
    logical_ids = torch.tensor([[1, 2]] * 3, dtype=torch.int32)
    events = []

    def topk(**kwargs):
        ids = logical_ids + 10 if kwargs["expert_replica_routing_table"] is not None else logical_ids
        return torch.ones(3, 2), ids, None

    def map_ids(ids, routing_table):
        assert routing_table is table
        events.append(("map", ids))
        return ids + 10

    with (
        patch.object(module, "use_allgather_eplb", return_value=False),
        patch.object(patch_fused_moe, "use_allgather_eplb", return_value=False),
        patch.object(torch.ops._C_ascend, "moe_gating_top_k_hash", side_effect=topk, create=True),
        patch.object(torch.ops.vllm, "ascend_eplb_map_to_physical", side_effect=map_ids, create=True),
    ):
        router.set_capture_fn(lambda ids: events.append(("capture", ids)))
        _, fallback_ids = router._select_experts(logits, logits)
    assert [name for name, _ in events] == ["capture", "map"]
    assert all(value is logical_ids for _, value in events)
    torch.testing.assert_close(fallback_ids, logical_ids + 10)
    assert not router._use_gating_top_k_with_map


def test_grouped_sqrtsoftplus_falls_back():
    router, logits, _ = make_router(num_expert_group=2)
    assert routing_table_used(router, logits) is None


@pytest.mark.parametrize("renormalize", [False, True])
def test_factory_excludes_unnormalized_sigmoid(renormalize):
    with (
        patch.object(router_factory, "get_current_hardware_profile") as profile,
        patch.object(router_factory, "AscendFusedMoERouter") as fused,
        patch.object(router_factory, "AscendGroupedTopKRouter") as fallback,
    ):
        profile.return_value.supports.return_value = False
        router = router_factory.create_ascend_fused_moe_router(
            top_k=2, global_num_experts=2048, scoring_func="sigmoid", renormalize=renormalize
        )
    if not renormalize:
        assert router is fallback.return_value
        fallback.assert_called_once()
        fused.assert_not_called()
    else:
        assert router is fused.return_value
        fused.assert_called_once()
        assert fused.call_args.kwargs["renormalize"] is renormalize
        fallback.assert_not_called()


@pytest.mark.parametrize(
    "scoring_func,renormalize,norm_type", [("softmax", False, 0), ("softmax", True, 0), ("sigmoid", True, 1)]
)
@pytest.mark.parametrize("groups,selected_groups", [(1, 1), (8, 4), (8, 8)])
def test_ordinary_fusion_forwards_native_parameters(scoring_func, renormalize, norm_type, groups, selected_groups):
    router, logits, table = make_router(
        scoring_func=scoring_func,
        renormalize=renormalize,
        num_expert_group=groups,
        topk_group=selected_groups,
    )
    expected = (torch.ones(3, 2), torch.full((3, 2), 2050, dtype=torch.int32), None)
    with (
        patch.object(module, "use_allgather_eplb", return_value=False),
        patch.object(torch.ops._C_ascend, "moe_gating_top_k_hash", return_value=expected, create=True) as op,
        patch.object(module.torch_npu, "npu_moe_gating_top_k", create=True) as native,
        patch.object(torch.ops.vllm, "ascend_eplb_map_to_physical", create=True) as standalone,
    ):
        weights, ids = router._select_experts(logits, logits, torch.int64)
    native.assert_not_called()
    standalone.assert_not_called()
    assert weights is expected[0]
    assert ids.dtype == torch.int64
    assert torch.all(ids == 2050)
    kwargs = op.call_args.kwargs
    assert kwargs["norm_type"] == norm_type
    assert kwargs["renorm"] == int(renormalize)
    assert kwargs["group_count"] == groups
    assert kwargs["k_group"] == selected_groups
    assert kwargs["expert_replica_routing_table"] is table
    assert "input_ids" not in kwargs and "tid2eid" not in kwargs and "bias_vl" not in kwargs


@pytest.mark.parametrize("reason", ["capture", "no_eplb"])
def test_ordinary_fusion_eligibility(reason):
    router, _, _ = make_router(scoring_func="softmax", renormalize=True)
    if reason == "capture":
        router.capture_fn = Mock()
    else:
        router.eplb_state = None
    assert not router._can_fuse_gating_map()


@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("custom_op_enabled", [False, True], ids=["disabled", "missing_operator"])
def test_ordinary_fusion_falls_back_without_custom_op(scoring_func, custom_op_enabled):
    router, logits, table = make_router(scoring_func=scoring_func)
    logical_ids = torch.tensor([[1, 2]] * 3, dtype=torch.int32)
    native_result = (torch.ones(3, 2), logical_ids, None)
    mapped_ids = logical_ids + 10
    custom_ops = SimpleNamespace()
    if not custom_op_enabled:
        custom_ops.moe_gating_top_k_hash = Mock(side_effect=AssertionError("Custom op must not be called"))

    with (
        patch.object(module, "enable_custom_op", return_value=custom_op_enabled),
        patch.object(torch.ops, "_C_ascend", custom_ops),
        patch.object(module.torch_npu, "npu_moe_gating_top_k", return_value=native_result, create=True) as native,
        patch.object(patch_fused_moe, "use_allgather_eplb", return_value=False),
        patch.object(torch.ops.vllm, "ascend_eplb_map_to_physical", return_value=mapped_ids, create=True) as map_op,
    ):
        weights, ids = router._select_experts(logits, logits)

    native.assert_called_once()
    map_op.assert_called_once_with(logical_ids, table)
    assert weights is native_result[0]
    assert ids is mapped_ids
    assert not router._use_gating_top_k_with_map


@pytest.mark.parametrize("allgather", [False, True])
def test_table_selection_observes_replacement(allgather):
    router, logits, table = make_router()
    name = "allgather_expert_replica_routing_table" if allgather else "expert_replica_routing_table"
    replacement = SimpleNamespace(**vars(table))
    with patch.object(module, "use_allgather_eplb", return_value=allgather):
        assert routing_table_used(router, logits) is table
        setattr(router.eplb_state, name, replacement)
        assert routing_table_used(router, logits) is replacement


def test_parent_fallback_does_not_mark_ids_as_mapped():
    router, logits, _ = make_router()
    with (
        patch.object(router, "is_fused_supported", return_value=False),
        patch.object(module.AscendGroupedTopKRouter, "_compute_routing", return_value=(None, None)) as fallback,
        patch.object(torch.ops._C_ascend, "moe_gating_top_k_hash", create=True) as op,
    ):
        router._compute_routing(logits, logits, None)
    fallback.assert_called_once()
    op.assert_not_called()
    assert not router._use_gating_top_k_with_map


@pytest.mark.parametrize("vision_supported", [False, True])
def test_vision_branch_selects_mapping_once(hardware_profile, vision_supported):
    router, logits, table = make_router(bias_vl=torch.ones(2048))
    hardware_profile.supports.side_effect = lambda capability: (
        capability != module.HardwareCapability.MOE_GATING_TOP_K_HASH_VISION or vision_supported
    )
    logical_ids = torch.ones(3, 2, dtype=torch.int32)
    context = SimpleNamespace(
        moe_comm_type=module.MoECommType.ALLGATHER,
        moe_comm_method=SimpleNamespace(prepare_finalize=SimpleNamespace(all_gather_input_ids=lambda ids: ids)),
    )
    with (
        patch.object(module, "_EXTRA_CTX", context),
        patch.object(module, "use_allgather_eplb", return_value=False),
        patch.object(patch_fused_moe, "use_allgather_eplb", return_value=False),
        patch.object(
            module, "select_deepseek_v4_vision_experts", return_value=(torch.ones(3, 2), logical_ids)
        ) as fallback,
        patch.object(
            torch.ops._C_ascend,
            "moe_gating_top_k_hash",
            return_value=(torch.ones(3, 2), logical_ids + 10, None),
            create=True,
        ) as op,
        patch.object(
            torch.ops.vllm,
            "ascend_eplb_map_to_physical",
            return_value=logical_ids + 10,
            create=True,
        ) as map_op,
    ):
        _, ids = router._select_experts(logits, logits, input_ids=torch.arange(3))
    torch.testing.assert_close(ids, logical_ids + 10)
    if vision_supported:
        assert op.call_args.kwargs["expert_replica_routing_table"] is table
        fallback.assert_not_called()
        map_op.assert_not_called()
    else:
        fallback.assert_called_once()
        op.assert_not_called()
        map_op.assert_called_once_with(logical_ids, table)
    assert router._use_gating_top_k_with_map is vision_supported


def test_lplb_enabled_disables_fused_gating_map():
    router, logits, table = make_router()
    logical_ids = torch.ones(3, 2, dtype=torch.int32)
    lplb_out = logical_ids + 100
    with (
        patch.object(module, "use_allgather_eplb", return_value=False),
        patch.object(patch_fused_moe, "use_allgather_eplb", return_value=False),
        patch.object(patch_fused_moe, "_lplb_extra_ctx", return_value=SimpleNamespace(in_profile_run=False)),
        patch.object(patch_fused_moe, "get_ep_group", return_value=SimpleNamespace(world_size=1)),
        patch.object(patch_fused_moe, "lplb_redirect", return_value=lplb_out) as redirect,
        patch.object(
            torch.ops._C_ascend,
            "moe_gating_top_k_hash",
            return_value=(torch.ones(3, 2), logical_ids, None),
            create=True,
        ) as op,
        patch.object(
            torch.ops.vllm,
            "ascend_eplb_map_to_physical",
            return_value=logical_ids + 10,
            create=True,
        ) as map_op,
    ):
        assert router._can_fuse_gating_map() is True
        router._lplb_enabled = True
        assert router._can_fuse_gating_map() is False
        _, ids = router._select_experts(logits, logits)
    assert router._use_gating_top_k_with_map is False
    assert op.call_args.kwargs["expert_replica_routing_table"] is None
    redirect.assert_called_once()
    map_op.assert_not_called()
    torch.testing.assert_close(ids, lplb_out)
