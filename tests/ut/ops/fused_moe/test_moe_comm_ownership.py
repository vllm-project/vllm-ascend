# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe import moe_comm_method as comm
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights


def _patch_comm_stubs(
    monkeypatch,
    *,
    requested: bool = True,
    is_opt: bool | None = None,
    full_fp4: bool | None = None,
) -> None:
    monkeypatch.setattr(comm, "_MoECommMethods", {})
    monkeypatch.setattr(comm, "is_deepgemm_mega_moe_requested", lambda: requested)
    if is_opt is not None:
        monkeypatch.setattr(comm, "is_optimized_deepgemm_mega_moe_requested", lambda: is_opt)
    if full_fp4 is not None:
        monkeypatch.setattr(comm, "is_deepgemm_mega_moe_full_fp4_enabled", lambda: full_fp4)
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


def _setup_comm_for_test(
    monkeypatch,
    quant_type,
    mma_type: str,
    *,
    is_opt: bool = False,
    full_fp4: bool = False,
) -> SimpleNamespace:
    _patch_comm_stubs(monkeypatch, requested=True, is_opt=is_opt, full_fp4=full_fp4)
    cfg = SimpleNamespace(ep_group=object(), ep_size=8, num_experts=384, num_local_experts=48)
    packed = DeepGemmPackedWeights(1, mma_type=mma_type)
    comm.setup_moe_comm_method(cfg, quant_type, packed_weights=packed)
    return cfg


@pytest.mark.parametrize(
    "ep_size,requested,target_declares,draft_declares",
    [(1, False, False, False), (8, False, True, False), (8, True, True, False), (8, True, True, True)],
)
def test_model_snapshots_and_layer_lookup_survive_draft_registration(
    monkeypatch, ep_size, requested, target_declares, draft_declares
):
    _patch_comm_stubs(monkeypatch, requested=requested)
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


@pytest.mark.parametrize(
    ("quant_type", "mma_type", "is_opt", "expected"),
    [
        (comm.QuantType.W4A8MXFP, "fp8xfp4", False, "DeepGemmFusedMC2CommImpl"),
        (comm.QuantType.W4A8MXFP, "fp8xfp4", True, "DeepGemmFusedMC2CommImpl"),
        (comm.QuantType.W8A8MXFP, "fp8xfp8", False, "DeepGemmFusedMC2CommImpl"),
        (comm.QuantType.W8A8MXFP, "fp8xfp8", True, "FusedMC2CommImpl"),
        (comm.QuantType.W4A4MXFP, "fp4xfp4", False, "DeepGemmFusedMC2CommImpl"),
        (comm.QuantType.W4A4MXFP, "fp4xfp4", True, "FusedMC2CommImpl"),
        (comm.QuantType.NONE, "fp8xfp4", False, "FusedMC2CommImpl"),
    ],
)
def test_setup_moe_comm_method_supports_w4a4_only_on_standard_deepgemm_backend(
    monkeypatch, quant_type, mma_type, is_opt, expected
):
    cfg = _setup_comm_for_test(monkeypatch, quant_type, mma_type, is_opt=is_opt)

    assert cfg.deepgemm_mega_moe is (expected == "DeepGemmFusedMC2CommImpl")
    assert comm.get_moe_comm_method(MoECommType.FUSED_MC2, cfg).backend == expected


@pytest.mark.parametrize(
    ("quant_type", "mma_type"),
    [
        (comm.QuantType.W4A8MXFP, "fp4xfp4"),
        (comm.QuantType.W4A4MXFP, "fp8xfp4"),
        (comm.QuantType.NONE, "fp4xfp4"),
    ],
)
def test_setup_moe_comm_method_ignores_mismatched_packed_weights_mma_type(monkeypatch, quant_type, mma_type):
    cfg = _setup_comm_for_test(monkeypatch, quant_type, mma_type)

    assert cfg.deepgemm_mega_moe is False
    assert cfg.deepgemm_packed_weights is None
    assert comm.get_moe_comm_method(MoECommType.FUSED_MC2, cfg).backend == "FusedMC2CommImpl"


@pytest.mark.parametrize(
    ("quant_type", "declared_mma", "full_fp4", "expected_mma", "expected_enabled"),
    [
        (comm.QuantType.W4A4MXFP, "fp4xfp4", False, "fp4xfp4", True),
        (comm.QuantType.W4A4MXFP, "fp4xfp4", True, "fp4xfp4_full", True),
        (comm.QuantType.W4A4MXFP, "fp4xfp4_full", False, "fp4xfp4_full", True),
        (comm.QuantType.W4A8MXFP, "fp8xfp4", True, "fp8xfp4", True),
        (comm.QuantType.W4A8MXFP, "fp4xfp4_full", True, None, False),
    ],
)
def test_setup_moe_comm_method_full_fp4_opt_in(
    monkeypatch, quant_type, declared_mma, full_fp4, expected_mma, expected_enabled
):
    cfg = _setup_comm_for_test(monkeypatch, quant_type, declared_mma, full_fp4=full_fp4)

    assert cfg.deepgemm_mega_moe is expected_enabled
    if expected_mma is None:
        assert cfg.deepgemm_packed_weights is None
    else:
        assert cfg.deepgemm_packed_weights == DeepGemmPackedWeights(1, mma_type=expected_mma)
