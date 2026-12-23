# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops.fused_moe import moe_comm_method as comm


def _fake_ops():
    return SimpleNamespace(
        w4a8_small_m_gmm1_swiglu=Mock(
            side_effect=lambda x, w1, s1, ids: torch.zeros((ids.numel(), 512), dtype=torch.float32)
        ),
        w4a8_small_m_gmm2_unpermute_f32=Mock(
            side_effect=lambda act, w2, s2, ids, probs: torch.zeros((ids.shape[0], 2048), dtype=torch.bfloat16)
        ),
        w4a8_small_m_gmm2_unpermute=Mock(
            side_effect=lambda x, xs, w2, s2, ids, ridx, probs: torch.zeros((ids.shape[0], 2048), dtype=torch.bfloat16)
        ),
    )


def _make_allgather(
    monkeypatch,
    *,
    swiglu_limit: float = 0.0,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    intermediate_size_per_partition: int = 512,
):
    monkeypatch.setattr(
        comm,
        "TokenDispatcherWithAllGather",
        lambda **kwargs: SimpleNamespace(token_dispatch=Mock(), token_combine=Mock()),
    )
    monkeypatch.setattr(comm, "PrepareAndFinalizeWithAllGather", lambda cfg: Mock())
    cfg = SimpleNamespace(
        experts_per_token=8,
        num_experts=256,
        num_local_experts=256,
        intermediate_size_per_partition=intermediate_size_per_partition,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )
    return comm.AllGatherCommImpl(cfg)


def _make_inputs(
    *,
    T: int = 1,
    K: int = 2048,
    top_k: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    eplb_state=None,
    expert_map=None,
    redundant: int = 0,
    lora=None,
    activation=MoEActivation.SILU,
    use_w4a8: bool = True,
    apply_router_weight: bool = False,
    shape_3d: bool = False,
):
    x_shape = (1, T, K) if shape_3d else (T, K)
    return SimpleNamespace(
        hidden_states=torch.zeros(x_shape, dtype=dtype),
        topk_ids=torch.zeros((T, top_k), dtype=torch.int32),
        topk_weights=torch.full((T, top_k), 1.0 / top_k, dtype=torch.float32),
        quant=SimpleNamespace(use_w4a8_per_channel_gmm_swiglu=use_w4a8),
        layer=SimpleNamespace(router=SimpleNamespace(eplb_state=eplb_state)),
        lora_context=lora,
        routing=SimpleNamespace(
            apply_router_weight_on_input=apply_router_weight,
            expert_map=expert_map,
            global_redundant_expert_num=redundant,
        ),
        activation=activation,
    )


def _make_qm(*, weight_list: bool = False, fused_act: bool = True):
    w1, s1, w2, s2 = object(), object(), object(), object()
    return SimpleNamespace(
        use_expert_weight_list=weight_list,
        supports_fused_activation=lambda act: fused_act,
        _get_mlp_weights=lambda layer: ([w1], [s1], [w2], [s2]),
        apply_gmm1_act_quant=Mock(
            return_value=(torch.zeros((8, 512), dtype=torch.int8), torch.ones((8,), dtype=torch.float32))
        ),
    )


def test_full_moe_gates_and_dispatch_bypasses_token_dispatch(monkeypatch):
    ops = _fake_ops()
    monkeypatch.setattr(comm, "_get_small_m_w4a8_aiv_ops", lambda: ops)
    monkeypatch.setattr(
        comm,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap is HardwareCapability.SMALL_M_W4A8_AIV_MOE),
    )
    evts = [object(), object(), object()]
    monkeypatch.setattr(comm, "maybe_record_event", Mock(side_effect=evts))

    backend = _make_allgather(monkeypatch)
    monkeypatch.setattr(comm, "_EXTRA_CTX", SimpleNamespace(moe_comm_method=backend))

    inp = _make_inputs(T=2, shape_3d=True)
    qm = _make_qm()
    res = backend.fused_experts(inp, quant_method=qm)

    assert res.routed_out.shape == (1, 2, 2048)
    assert res.routed_out.dtype == torch.bfloat16
    assert res.before_dispatch_evt is evts[0]
    assert res.before_gmm2_evt is evts[1]
    assert res.shared_activation_overlap_start_evt is evts[1]
    assert res.before_combine_evt is evts[2]
    assert res.expert_tokens is None
    backend.token_dispatcher.token_dispatch.assert_not_called()
    backend.token_dispatcher.token_combine.assert_not_called()
    ops.w4a8_small_m_gmm1_swiglu.assert_called_once()
    ops.w4a8_small_m_gmm2_unpermute_f32.assert_called_once()


@pytest.mark.parametrize(
    "kwargs,swiglu_limit,weight_list,cap_enabled,has_ops",
    [
        ({"T": 5}, 0.0, False, True, True),
        ({"T": 8}, 0.0, False, True, True),
        ({"dtype": torch.float16}, 0.0, False, True, True),
        ({"K": 4096}, 0.0, False, True, True),
        ({"eplb_state": object()}, 0.0, False, True, True),
        ({"expert_map": object()}, 0.0, False, True, True),
        ({"redundant": 1}, 0.0, False, True, True),
        ({"lora": object()}, 0.0, False, True, True),
        ({"activation": MoEActivation.SITU}, 0.0, False, True, True),
        ({"apply_router_weight": True}, 0.0, False, True, True),
        ({"use_w4a8": False}, 0.0, False, True, True),
        ({}, 7.0, False, True, True),
        ({}, 0.0, True, True, True),
        ({}, 0.0, False, False, True),
        ({}, 0.0, False, True, False),
    ],
)
def test_full_moe_guard_rejects_ineligible_cases(
    monkeypatch, kwargs, swiglu_limit, weight_list, cap_enabled, has_ops
):
    monkeypatch.setattr(comm, "_get_small_m_w4a8_aiv_ops", lambda: (_fake_ops() if has_ops else None))
    monkeypatch.setattr(
        comm,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap_enabled and cap is HardwareCapability.SMALL_M_W4A8_AIV_MOE),
    )
    backend = _make_allgather(monkeypatch, swiglu_limit=swiglu_limit)
    assert not comm._can_use_small_m_w4a8_aiv_full_moe(
        backend, _make_inputs(**kwargs), _make_qm(weight_list=weight_list)
    )


def test_gmm2_only_gate_honors_cap_and_fused_activation(monkeypatch):
    monkeypatch.setattr(comm, "_get_small_m_w4a8_aiv_ops", _fake_ops)
    monkeypatch.setattr(
        comm,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap is HardwareCapability.SMALL_M_W4A8_AIV_MOE),
    )
    backend = _make_allgather(monkeypatch)
    disp = SimpleNamespace(combine_metadata=SimpleNamespace(expanded_row_idx=torch.arange(8, dtype=torch.int32)))
    mlp = SimpleNamespace(activation=MoEActivation.SILU)

    assert comm._can_use_small_m_w4a8_aiv_gmm2_only(backend, _make_inputs(T=4), disp, mlp, _make_qm())
    assert not comm._can_use_small_m_w4a8_aiv_gmm2_only(backend, _make_inputs(T=8), disp, mlp, _make_qm())
    assert not comm._can_use_small_m_w4a8_aiv_gmm2_only(
        backend, _make_inputs(T=1), disp, mlp, _make_qm(fused_act=False)
    )

    bad_inter_backend = _make_allgather(monkeypatch, intermediate_size_per_partition=1536)
    assert not comm._can_use_small_m_w4a8_aiv_full_moe(bad_inter_backend, _make_inputs(T=1), _make_qm())
    assert not comm._can_use_small_m_w4a8_aiv_gmm2_only(bad_inter_backend, _make_inputs(T=1), disp, mlp, _make_qm())

    unaligned_inter_backend = _make_allgather(monkeypatch, intermediate_size_per_partition=192)
    assert not comm._can_use_small_m_w4a8_aiv_full_moe(unaligned_inter_backend, _make_inputs(T=1), _make_qm())

    alpha_backend = _make_allgather(monkeypatch, swiglu_alpha=1.702)
    assert not comm._can_use_small_m_w4a8_aiv_full_moe(alpha_backend, _make_inputs(T=1), _make_qm())

    beta_backend = _make_allgather(monkeypatch, swiglu_beta=1.0)
    assert not comm._can_use_small_m_w4a8_aiv_full_moe(beta_backend, _make_inputs(T=1), _make_qm())
