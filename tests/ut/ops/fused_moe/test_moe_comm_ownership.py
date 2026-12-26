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


@pytest.mark.parametrize("change", [None, "hidden", "group"])
def test_deepep_reuses_only_compatible_runtime(monkeypatch, change):
    group = object()
    params = dict(num_experts=16, num_max_tokens_per_rank=256, num_topk=2, hidden=1024, intermediate_hidden=512)
    buffer = SimpleNamespace(group=group, **params)
    if change:
        setattr(buffer, change, object())
    previous = SimpleNamespace(mega_moe_backend="deepep", mega_moe_symm_buffer=buffer)
    monkeypatch.setattr(comm, "get_moe_comm_method", lambda *_: previous)
    monkeypatch.setattr(comm, "get_mc2_group", lambda: SimpleNamespace(device_group=group))
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    method = SimpleNamespace(
        mega_moe_backend="deepep",
        moe_config=object(),
        mega_moe_buffer_params=lambda *_: params,
        token_dispatcher=SimpleNamespace(fault_tolerance_enabled=False),
    )
    init = comm.FusedMC2CommImpl._init_mega_moe_symm_buffer
    if change:
        with pytest.raises(ValueError, match="symmetric buffer shape"):
            init(method, is_decode_only_node=False)
    else:
        assert init(method, is_decode_only_node=False) is buffer


@pytest.mark.parametrize("tokens", [1, 2, 64, 256, 257, 490])
def test_deepep_direct_dispatch(tokens):
    inputs = SimpleNamespace(
        hidden_states=torch.ones(tokens, 16),
        topk_ids=torch.zeros(tokens, 2, dtype=torch.long),
        topk_weights=torch.ones(tokens, 2, dtype=torch.bfloat16),
        quant=SimpleNamespace(quant_type=comm.QuantType.W4A8MXFP),
    )
    weights = SimpleNamespace(shared_w1=None, w1=object(), w2=object())
    method = SimpleNamespace(
        token_dispatcher=SimpleNamespace(max_num_tokens_per_rank=490),
        mega_moe_symm_buffer=object(),
        mega_moe=Mock(),
    )
    forward = comm.FusedMC2CommImpl._apply_deepep_mega_moe
    assert forward(method, inputs, weights) is method.mega_moe.return_value
    x, ids, scores, w1, w2, buf = method.mega_moe.call_args.args
    assert x is inputs.hidden_states and ids.shape == scores.shape == (tokens, 2)
    assert ids.dtype == torch.int32 and scores.dtype == torch.float32
    assert (w1, w2, buf) == (weights.w1, weights.w2, method.mega_moe_symm_buffer)
    method.token_dispatcher.max_num_tokens_per_rank = tokens - 1
    with pytest.raises(ValueError, match="symmetric buffer"):
        forward(method, inputs, weights)
    method.mega_moe.assert_called_once()


def test_deepep_provider_is_opt_in(monkeypatch):
    from vllm_ascend import ascend_config

    monkeypatch.delenv("VLLM_ASCEND_MEGAMOE_BACKEND", raising=False)
    assert ascend_config.get_mega_moe_backend() == "cann"
    monkeypatch.setenv("VLLM_ASCEND_MEGAMOE_BACKEND", "unavailable")
    with pytest.raises(ValueError, match="cann or deepep"):
        ascend_config.get_mega_moe_backend()
    monkeypatch.setenv("VLLM_ASCEND_MEGAMOE_BACKEND", "deepep")
    monkeypatch.setattr(ascend_config.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="deep_ep_experimental"):
        ascend_config._has_mega_moe_provider()
