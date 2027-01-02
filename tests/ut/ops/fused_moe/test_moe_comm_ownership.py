# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe import moe_comm_method as comm
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights


@pytest.mark.parametrize(
    "ep_size,requested,target_declares,draft_declares",
    [(1, False, False, False), (8, False, True, False), (8, True, True, False), (8, True, True, True)],
)
def test_model_snapshots_and_layer_lookup_survive_draft_registration(
    monkeypatch, ep_size, requested, target_declares, draft_declares
):
    monkeypatch.setattr(comm, "_MoECommMethods", {})
    monkeypatch.setattr(comm, "is_deepgemm_mega_moe_requested", lambda: requested)
    for name in (
        "AllGatherCommImpl",
        "AlltoAllCommImpl",
        "MC2CommImpl",
        "FusedMC2CommImpl",
        "DeepGemmFusedMC2CommImpl",
    ):
        monkeypatch.setattr(comm, name, lambda config, name=name: SimpleNamespace(moe_config=config, backend=name))
    monkeypatch.setattr(comm, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(comm, "deepgemm_device_supported", lambda _: True)
    target = SimpleNamespace(ep_group=object(), ep_size=ep_size, num_experts=384, num_local_experts=384 // ep_size)
    draft_experts = target.num_experts if requested and not draft_declares else 128
    draft = SimpleNamespace(
        ep_group=target.ep_group, ep_size=ep_size, num_experts=draft_experts, num_local_experts=draft_experts // ep_size
    )
    target_layout = DeepGemmPackedWeights(1) if target_declares else None
    draft_layout = DeepGemmPackedWeights(1) if draft_declares else None
    comm.setup_moe_comm_method(target, comm.QuantType.W4A8MXFP, packed_weights=target_layout)
    target_snapshot = {kind: comm.get_moe_comm_method(kind) for kind in MoECommType}
    comm.setup_moe_comm_method(draft, comm.QuantType.W4A8MXFP, packed_weights=draft_layout)
    draft_snapshot = {kind: comm.get_moe_comm_method(kind) for kind in MoECommType}
    assert target.deepgemm_packed_weights is target_layout
    assert draft.deepgemm_packed_weights is draft_layout
    if ep_size > 1:
        assert target_snapshot[MoECommType.FUSED_MC2].backend == (
            "DeepGemmFusedMC2CommImpl" if requested and target_declares else "FusedMC2CommImpl"
        )
        assert draft_snapshot[MoECommType.FUSED_MC2].backend == (
            "DeepGemmFusedMC2CommImpl" if requested and draft_declares else "FusedMC2CommImpl"
        )
    kinds = list(MoECommType) if ep_size > 1 else [MoECommType.ALLGATHER]
    for kind in kinds:
        assert target_snapshot[kind] is not None
        assert draft_snapshot[kind] is not None
        assert target_snapshot[kind] is comm.get_moe_comm_method(kind, target)
        assert draft_snapshot[kind] is comm.get_moe_comm_method(kind, draft)
        assert target_snapshot[kind] is not draft_snapshot[kind]


def test_deepgemm_uses_common_prepare_execute_finalize_contract(monkeypatch):
    prepare_finalize = Mock()
    make_prepare = Mock(return_value=prepare_finalize)
    monkeypatch.setattr(comm, "PrepareAndFinalizeWithAll2All", make_prepare)
    monkeypatch.setattr(comm, "TokenDispatcherWithMC2", Mock)
    backend = comm.DeepGemmFusedMC2CommImpl(SimpleNamespace())
    make_prepare.assert_called_once_with(backend.moe_config)
    tokens, logits, weights, ids, result = (object() for _ in range(5))
    layer = SimpleNamespace(_deepgemm_mega_moe=SimpleNamespace(apply=Mock(return_value=result)))
    backend.prepare(tokens, logits)
    prepare_finalize.prepare.assert_called_once_with(
        hidden_states=tokens, router_logits=logits, replace_allreduce=True, quant_type=comm.QuantType.NONE
    )
    inputs = SimpleNamespace(layer=layer, hidden_states=tokens, topk_weights=weights, topk_ids=ids)
    assert backend.fused_experts(inputs) is result
    layer._deepgemm_mega_moe.apply.assert_called_once_with(layer, tokens, weights, ids)
    backend.finalize(result, reduce_results=False)
    prepare_finalize.finalize.assert_called_once_with(result, False, None)
    backend.pad_and_split_input_ids(ids)
    prepare_finalize.pad_and_split_input_ids.assert_called_once_with(ids)


def test_local_prepare_preserves_an_empty_rank(monkeypatch):
    from vllm_ascend.ops.fused_moe import prepare_finalize as pf

    monkeypatch.setattr(pf, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(pf, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pf, "get_dynamic_mx_quant_scale_alg", lambda: 0)
    monkeypatch.setattr(comm, "TokenDispatcherWithMC2", Mock)
    local = comm.DeepGemmFusedMC2CommImpl(SimpleNamespace())
    tokens, logits, ids = torch.empty(0, 128), torch.empty(0, 16), torch.empty(0, dtype=torch.long)
    prepared = local.prepare(tokens, logits)
    assert prepared.hidden_states is tokens and prepared.router_logits is logits
    assert local.pad_and_split_input_ids(ids) is ids
    assert local.finalize(tokens, False) is tokens


def test_mc2_comm_registration_isolates_target_and_draft_with_same_expert_shape(monkeypatch):
    monkeypatch.setattr(comm, "_MoECommMethods", {})
    monkeypatch.setattr(comm, "is_deepgemm_mega_moe_requested", lambda: False)
    monkeypatch.setattr(comm, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(comm, "deepgemm_device_supported", lambda _: False)

    active_fp8_alg = 1
    active_mc2_alg = 1
    monkeypatch.setattr(comm, "get_dynamic_mx_quant_scale_alg", lambda: active_fp8_alg)
    monkeypatch.setattr(comm, "get_mc2_dynamic_mx_quant_scale_alg", lambda: active_mc2_alg)
    for name in ("AllGatherCommImpl", "AlltoAllCommImpl", "MC2CommImpl", "FusedMC2CommImpl"):
        monkeypatch.setattr(
            comm,
            name,
            lambda config, name=name: SimpleNamespace(
                moe_config=config,
                backend=name,
                fp8_scale_alg=active_fp8_alg,
                mc2_scale_alg=active_mc2_alg,
            ),
        )

    ep_group = object()
    target = SimpleNamespace(ep_group=ep_group, ep_size=8, num_experts=64, num_local_experts=8)
    draft = SimpleNamespace(ep_group=ep_group, ep_size=8, num_experts=64, num_local_experts=8)

    comm.setup_moe_comm_method(target, comm.QuantType.W8A8MXFP)
    target_mc2 = comm.get_moe_comm_method(MoECommType.MC2, target)
    assert target_mc2 is not None
    assert target_mc2.mc2_scale_alg == 1
    assert target.mc2_dynamic_mx_quant_scale_alg == 1

    active_fp8_alg = 0
    active_mc2_alg = 0
    comm.setup_moe_comm_method(draft, comm.QuantType.W8A8MXFP)
    draft_mc2 = comm.get_moe_comm_method(MoECommType.MC2, draft)
    assert draft_mc2 is not None
    assert draft_mc2.mc2_scale_alg == 0
    assert draft.mc2_dynamic_mx_quant_scale_alg == 0

    # Draft registration with the exact same expert shape must not overwrite
    # target's MC2 communication implementation.
    assert comm.get_moe_comm_method(MoECommType.MC2, target) is target_mc2
    assert comm.get_moe_comm_method(MoECommType.MC2, target).mc2_scale_alg == 1
    assert target_mc2 is not draft_mc2


def test_allgather_comm_registration_isolates_fp8_scale_alg_with_same_mc2_alg(monkeypatch):
    from vllm_ascend.ops.fused_moe import prepare_finalize as pf

    monkeypatch.setattr(comm, "_MoECommMethods", {})
    monkeypatch.setattr(comm, "is_deepgemm_mega_moe_requested", lambda: False)
    monkeypatch.setattr(comm, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(comm, "deepgemm_device_supported", lambda _: False)
    monkeypatch.setattr(pf, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pf, "get_tensor_model_parallel_rank", lambda: 0)

    active_fp8_alg = 1
    monkeypatch.setattr(comm, "get_dynamic_mx_quant_scale_alg", lambda: active_fp8_alg)
    monkeypatch.setattr(pf, "get_dynamic_mx_quant_scale_alg", lambda: active_fp8_alg)
    monkeypatch.setattr(comm, "get_mc2_dynamic_mx_quant_scale_alg", lambda: 0)
    monkeypatch.setattr(comm, "TokenDispatcherWithAllGather", Mock)
    for name in ("AlltoAllCommImpl", "MC2CommImpl", "FusedMC2CommImpl"):
        monkeypatch.setattr(comm, name, lambda config, name=name: SimpleNamespace(moe_config=config, backend=name))

    ep_group = object()
    # Qwen3.5 target (fp8=1, mc2=0) vs default draft (fp8=0, mc2=0) with identical expert shape.
    qwen_target = SimpleNamespace(
        ep_group=ep_group, ep_size=4, num_experts=64, num_local_experts=16, experts_per_token=8
    )
    plain_draft = SimpleNamespace(
        ep_group=ep_group, ep_size=4, num_experts=64, num_local_experts=16, experts_per_token=8
    )

    comm.setup_moe_comm_method(qwen_target, comm.QuantType.W8A8MXFP)
    target_ag = comm.get_moe_comm_method(MoECommType.ALLGATHER, qwen_target)
    assert target_ag is not None
    assert target_ag.prepare_finalize.dynamic_mx_quant_scale_alg == 1

    active_fp8_alg = 0
    comm.setup_moe_comm_method(plain_draft, comm.QuantType.W8A8MXFP)
    draft_ag = comm.get_moe_comm_method(MoECommType.ALLGATHER, plain_draft)
    assert draft_ag is not None
    assert draft_ag.prepare_finalize.dynamic_mx_quant_scale_alg == 0

    # Target ALLGATHER must keep its cached FP8 CEIL scale_alg=1 after draft setup.
    looked_up_target = comm.get_moe_comm_method(MoECommType.ALLGATHER, qwen_target)
    assert looked_up_target is target_ag
    assert looked_up_target is not draft_ag
    assert looked_up_target.prepare_finalize.dynamic_mx_quant_scale_alg == 1
