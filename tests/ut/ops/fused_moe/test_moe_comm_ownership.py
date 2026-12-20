# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_config import MoonEPConfig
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
    monkeypatch.setattr(comm, "get_ascend_config", lambda: SimpleNamespace(moonep_config=MoonEPConfig()))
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
    assert target_snapshot[MoECommType.MOONEP_SHMEM] is None
    assert draft_snapshot[MoECommType.MOONEP_SHMEM] is None
    kinds = [MoECommType.ALLGATHER]
    if ep_size > 1:
        kinds.extend((MoECommType.ALLTOALL, MoECommType.MC2, MoECommType.FUSED_MC2))
    for kind in kinds:
        assert target_snapshot[kind] is not None
        assert draft_snapshot[kind] is not None
        assert target_snapshot[kind] is comm.get_moe_comm_method(kind, target)
        assert draft_snapshot[kind] is comm.get_moe_comm_method(kind, draft)
        assert target_snapshot[kind] is not draft_snapshot[kind]


def test_moonep_registers_only_shmem_for_ep_layers(monkeypatch):
    from vllm_ascend.ops.fused_moe import moonep_comm

    config = SimpleNamespace(moonep_config=MoonEPConfig(enable_moonep=True))
    monkeypatch.setattr(comm, "get_ascend_config", lambda: config)
    monkeypatch.setattr(comm, "_MoECommMethods", {})
    backend = object()
    monkeypatch.setattr(moonep_comm, "MoonEPCommImpl", lambda _: backend)
    layer = SimpleNamespace(ep_group=object(), ep_size=8, num_experts=256, num_local_experts=32)
    comm.setup_moe_comm_method(layer)
    for kind in MoECommType:
        expected = backend if kind == MoECommType.MOONEP_SHMEM else None
        assert comm.get_moe_comm_method(kind, layer) is expected
        assert comm.get_moe_comm_method(kind) is expected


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
