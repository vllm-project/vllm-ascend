# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for small-M UB-resident MoE routing guards and AllGather dispatch."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import token_dispatcher as td_mod
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoEAllGatherCombineMetadata, MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton import moe_small_m_routing as mod
from vllm_ascend.quantization.quant_type import QuantType

A2, A3, A5, A6 = AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType.A6
COMPAT_DEV = AscendDeviceType._310P
BF16, FP16, FP32, FP64, I32, I64 = torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int32, torch.int64
_MX = mod._FP8_E4M3FN_DTYPE is not None and mod._E8M0_DTYPE is not None
_UNPERMUTE_OP = "vllm_ascend.device.device_op.torch_npu.npu_moe_token_unpermute"
_RKW: MappingProxyType[str, Any] = MappingProxyType(
    {
        "expert_map": None,
        "global_redundant_expert_num": 0,
        "num_experts": 256,
        "num_local_experts": 256,
        "quant_mode": -1,
        "dynamic_scale": None,
        "has_lora_active": False,
    }
)


def _fake(shape: tuple[int, ...], dtype: torch.dtype = BF16, dev: int = 0) -> MagicMock:
    t = MagicMock(spec=torch.Tensor)
    t.shape, t.ndim, t.dtype = torch.Size(shape), len(shape), dtype
    t.device, t.stride.return_value, t.is_contiguous.return_value = SimpleNamespace(type="npu", index=dev), 1, True
    t.to.side_effect = lambda dt: _fake(shape, dt if isinstance(dt, torch.dtype) else dtype, dev)
    return t


def _normal_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(zero_expert_num=0, zero_expert_type=None))
    )


def _set_profile(mp: pytest.MonkeyPatch, chip: AscendDeviceType, inv: bool = False) -> None:
    getter = partial(get_hardware_profile, chip)
    mp.setattr(mod, "HAS_TRITON", True)
    mp.setattr(mod, "_is_super_kernel_enabled", lambda: False)
    mp.setattr(mod.envs, "VLLM_BATCH_INVARIANT", inv)
    mp.setattr(mod, "get_current_hardware_profile", getter)
    mp.setattr(td_mod, "get_current_hardware_profile", getter)
    mp.setattr(mod, "get_current_vllm_config_or_none", _normal_vllm_config)


def _dispatcher(num_local_experts: int = 256, lora_context: Any = None) -> TokenDispatcherWithAllGather:
    d = object.__new__(TokenDispatcherWithAllGather)
    d.num_experts, d.num_experts_local, d.top_k, d.lora_context = 256, num_local_experts, 8, lora_context
    return d


def _ref_unpermute(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    assert sorted_indices.dtype == I32
    m, k = probs.shape
    out = torch.zeros((m, permuted_tokens.shape[1]), dtype=FP32)
    for t in range(m):
        for j in range(k):
            r = int(sorted_indices[t * k + j].item())
            if 0 <= r < permuted_tokens.shape[0]:
                out[t] += permuted_tokens[r].to(FP32) * float(probs[t, j].item())
    return out.to(permuted_tokens.dtype)


@pytest.mark.parametrize(
    "case",
    [
        (A5, 16, 2048, {}, False, 0, True),
        (A5, 16, 2048, {"quant_mode": 1}, False, 0, True),
        (A5, 16, 2048, {"quant_mode": 3}, False, 0, _MX),
        (A5, 16, 2048, {"quant_mode": 3, "act_quant_type": mod._FP8_E4M3FN_DTYPE}, False, 0, _MX),
        (A5, 16, 2048, {"quant_mode": 3, "act_quant_type": FP16}, False, 0, False),
        (A5, 4, 2064, {"quant_mode": 3}, False, 0, False),
        (A5, 4, 2080, {"quant_mode": 3}, False, 0, False),
        (A5, 4, 4096, {"quant_mode": 3}, False, 0, _MX),
        (A5, 4, 4096, {"quant_mode": 1}, False, 0, False),
        (A5, 4, 4096, {"quant_mode": -1}, False, 0, True),
        (A5, 16, 2048, {"quant_mode": 9}, False, 0, False),
        (A5, 16, 2048, {"has_lora_active": True}, False, 0, False),
        (A5, 16, 2048, {"num_local_experts": 128}, False, 0, False),
        (A5, 17, 2048, {}, False, 0, False),
        (A5, 4, 2048, {}, False, 1, False),
        (A5, 8, 2048, {}, True, 0, False),
        (A2, 1, 2048, {}, False, 0, False),
        (A2, 2, 2048, {}, False, 0, False),
        (A2, 8, 2048, {}, False, 0, False),
        (A2, 8, 2048, {"quant_mode": 1}, False, 0, False),
        (A2, 8, 2048, {"quant_mode": 3}, False, 0, False),
        (A3, 8, 2048, {}, False, 0, False),
        (A6, 8, 2048, {}, False, 0, False),
        (COMPAT_DEV, 8, 2048, {}, False, 0, False),
    ],
)
def test_init_routing_guards(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, m, h, kw, inv, dev, exp = case
    _set_profile(monkeypatch, chip, inv)
    x, ids = _fake((m, h)), _fake((m, 8), I32, dev)
    assert mod.can_use_small_m_moe_init_routing(x, ids, **{**_RKW, **kw}) is exp


@pytest.mark.parametrize(
    "case",
    [
        (A5, 16, 0, BF16, True),
        (A2, 16, 0, BF16, False),
        (A3, 16, 0, BF16, False),
        (A6, 16, 0, BF16, False),
        (COMPAT_DEV, 16, 0, BF16, False),
        (A5, 17, 0, BF16, False),
        (A5, 4, 1, BF16, False),
        (A5, 4, 0, FP64, False),
    ],
)
def test_unpermute_guards(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, m, dev, pdt, exp = case
    _set_profile(monkeypatch, chip)
    args = (_fake((m * 8, 2048)), _fake((m * 8,), I32, dev), _fake((m, 8), pdt))
    got = mod.can_use_small_m_moe_token_unpermute(*args, num_experts=256, num_local_experts=256, has_lora_active=False)
    assert got is exp


@pytest.mark.parametrize(
    "case",
    [
        (2, 1, 2048, 8, 256, -1, BF16, "Routing input mismatch"),
        (4, 4, 0, 8, 256, -1, BF16, "Routing input mismatch"),
        (4, 4, 2048, 0, 256, -1, BF16, "Routing input mismatch"),
        (4, 4, 2048, mod.SMALL_M_MAX_TOPK + 1, 256, -1, BF16, "Routing input mismatch"),
        (mod.SMALL_M_MAX_TOKENS + 1, mod.SMALL_M_MAX_TOKENS + 1, 2048, 8, 256, -1, BF16, "Routing input mismatch"),
        (17, 17, 2048, 16, 256, -1, BF16, "Routing input mismatch"),
        (4, 4, 2048, 8, mod.SMALL_M_MAX_EXPERTS + 1, -1, BF16, "Routing input mismatch"),
        (4, 4, 4096, 8, 256, 1, BF16, "Unsupported quant_mode"),
        (4, 4, 2064, 8, 256, 3, BF16, "Unsupported quant_mode"),
        (4, 4, 2080, 8, 256, 3, BF16, "Unsupported quant_mode"),
        (4, 4, 2048, 8, 256, 9, BF16, "Unsupported quant_mode"),
        (4, 4, 2048, 8, 256, -1, FP32, "Unsupported routing tensor layout/dtype/device"),
        (4, 4, 2048, 8, 256, -1, BF16, "requires NPU tensors"),
    ],
)
def test_routing_validation(case: tuple[Any, ...]) -> None:
    m, im, h, k, e, qm, dt, match = case
    x, ids = torch.empty((m, h), dtype=dt), torch.zeros((im, k), dtype=I32)
    with pytest.raises(ValueError, match=match):
        mod.small_m_moe_init_routing(x, ids, num_experts=e, quant_mode=qm)


def test_unpermute_validation_and_empty_inputs() -> None:
    for ps, ix, pdt, match in (
        ((8, 2048), (7,), BF16, "Unpermute input mismatch"),
        ((8, 2048), (8, 1), BF16, "Unpermute input mismatch"),
        ((8, 0), (8,), BF16, "Unpermute input mismatch"),
        ((8, 2048), (8,), FP64, "Unpermute input mismatch"),
        ((8, 2048), (8,), BF16, "requires NPU tensors"),
    ):
        p, s, pr = torch.empty(ps, dtype=BF16), torch.zeros(ix, dtype=I32), torch.empty((1, 8), dtype=pdt)
        with pytest.raises(ValueError, match=match):
            mod.small_m_moe_token_unpermute(p, s, pr)
    # Direct-call safety: non-unit last stride, non-contiguous indices, and device mismatch must still raise.
    with pytest.raises(ValueError, match="Unpermute input mismatch"):
        mod.small_m_moe_token_unpermute(
            torch.empty((8, 64), dtype=BF16)[:, ::2], torch.zeros((8,), dtype=I32), torch.empty((1, 8), dtype=BF16)
        )
    with pytest.raises(ValueError, match="Unpermute input mismatch"):
        mod.small_m_moe_token_unpermute(
            torch.empty((8, 64), dtype=BF16), torch.zeros((16,), dtype=I32)[::2], torch.empty((1, 8), dtype=BF16)
        )
    with pytest.raises(ValueError, match="Unpermute input mismatch"):
        mod.small_m_moe_token_unpermute(_fake((8, 64), dev=0), _fake((8,), I32, dev=1), _fake((1, 8), dev=0))
    with pytest.raises(ValueError, match="Unsupported routing tensor layout/dtype/device"):
        mod.small_m_moe_init_routing(_fake((2, 64), dev=0), _fake((2, 4), I32, dev=1), num_experts=8)
    with pytest.raises(ValueError, match="Routing input mismatch"):
        mod.small_m_moe_init_routing(
            torch.empty((2, 64), dtype=BF16)[:, ::2], torch.zeros((2, 4), dtype=I32), num_experts=8
        )
    ex, ei, ec, es = mod.small_m_moe_init_routing(
        torch.empty((0, 64), dtype=BF16), torch.empty((0, 4), dtype=I32), num_experts=8
    )
    eo = mod.small_m_moe_token_unpermute(
        torch.empty((0, 64), dtype=BF16), torch.empty((0,), dtype=I32), torch.empty((0, 4), dtype=BF16)
    )
    assert (ex.shape, ei.shape, ec.shape, es, eo.shape) == ((0, 64), (0,), (8,), None, (0, 64))


@pytest.mark.parametrize(
    "case",
    [
        # (chip, m, ep_gt1, lora, bias, exp_triton_dispatch, exp_triton_unpermute)
        (A5, 16, False, False, False, True, True),
        (A5, 16, False, False, True, True, False),
        (A5, 17, False, False, False, False, False),
        (A5, 8, True, False, False, False, False),
        (A5, 8, True, True, False, False, False),
        (A2, 1, False, False, False, False, False),
        (A2, 2, False, False, False, False, False),
        (A2, 8, False, False, False, False, False),
        (A2, 8, False, False, True, False, False),
        (A2, 9, False, False, False, False, False),
        (A2, 8, True, False, False, False, False),
        (A2, 8, True, True, False, False, False),
        (A2, 8, True, False, True, False, False),
        (A3, 1, False, False, False, False, False),
        (A6, 1, False, False, False, False, False),
    ],
)
def test_allgather_dispatch_and_combine_guards(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, m, ep_gt1, lora, use_bias, exp_d, exp_u = case
    _set_profile(monkeypatch, chip)
    assert not hasattr(TokenDispatcherWithAllGather, "_combine_with_invalid_route_guard")
    d = _dispatcher(num_local_experts=128 if ep_gt1 else 256, lora_context="active" if lora else None)
    ret = (_fake((m * 8, 2048)), _fake((m * 8,), I32), _fake((256 if not ep_gt1 else 128,), I64), None)
    if ep_gt1:
        expert_map = torch.cat([torch.arange(128, dtype=I32), torch.full((128,), -1, dtype=I32)])
        topk_ids: Any = torch.tensor([[0, 128, 1, 129, 2, 130, 3, 131]] * m, dtype=I32)
        topk_w: Any = torch.full((m, 8), 0.125, dtype=FP32)
    else:
        expert_map, topk_ids, topk_w = None, _fake((m, 8), I32), _fake((m, 8), FP32)
    din = MoETokenDispatchInput(
        _fake((m, 2048)), topk_w, topk_ids, MoeRouterInput(expert_map, 0, None, False), MoEQuantParams(QuantType.NONE)
    )
    with (
        patch.object(td_mod, "has_lora", return_value=lora),
        patch.object(td_mod, "get_ep_group", return_value=SimpleNamespace(rank_in_group=0)),
        patch.object(td_mod, "small_m_moe_init_routing", return_value=ret) as mt,
        patch.object(td_mod.DeviceOperator, "npu_moe_init_routing", return_value=ret) as mn,
    ):
        out = d.token_dispatch(din)
    assert (mt.call_count, mn.call_count) == (int(exp_d), int(not exp_d))
    if exp_d:
        assert mt.call_args.kwargs["validate"] is False
    if ep_gt1:
        assert out.combine_metadata.topk_weights[:, 1::2].sum().item() == 0.0
        assert mn.call_args.kwargs["active_expert_range"] == [0, 128]
    perm, idx = _fake((m * 8, 16)), _fake((m * 8,), I32)
    et, en = torch.randn((m, 16), dtype=BF16), torch.randn((m, 16), dtype=BF16)
    meta = MoEAllGatherCombineMetadata(_fake((m, 8), FP32), idx, torch.Size((m, 16)))
    bias = torch.zeros((16,), dtype=BF16) if use_bias else None
    with (
        patch.object(td_mod, "has_lora", return_value=lora),
        patch.object(td_mod, "small_m_moe_token_unpermute", return_value=et) as mut,
        patch.object(td_mod.DeviceOperator, "npu_moe_token_unpermute", return_value=en) as mun,
    ):
        comb = d.token_combine(perm, meta, bias=bias)
    assert comb is (et if exp_u else en) and (mut.call_count, mun.call_count) == (int(exp_u), int(not exp_u))
    if exp_u:
        assert mut.call_args.kwargs["validate"] is False
    else:
        # Direct passthrough to native unpermute with zero intermediate guard tensors/ops.
        assert mun.call_args.kwargs["permuted_tokens"] is perm
        assert mun.call_args.kwargs["sorted_indices"] is idx


@pytest.mark.parametrize(
    "case",
    [
        # A2 EP=1 valid routes (with and without bias): direct BaseDeviceAdaptor passthrough, 0 guard ops.
        (
            A2,
            False,
            False,
            [10.0, 20.0, 30.0, 40.0],
            [0, 1, 2, 3],
            [[0.5, 0.5], [0.5, 0.5]],
            [0, 1, 2, 3],
            [15.0, 35.0],
        ),
        (A2, False, True, [10.0, 20.0, 30.0, 40.0], [2, 0, 3, 1], [[0.5, 0.5], [0.5, 0.5]], [2, 0, 3, 1], [20.0, 30.0]),
        # A2 EP>1 with masked remote-expert weights (with bias): BaseDeviceAdaptor abs(-1)=1 * 0.0 == 0.0.
        (A2, True, True, [10.0, 20.0, 30.0, 40.0], [-1, 1, 0, 2], [[0.0, 0.5], [0.5, 0.5]], [1, 1, 0, 2], [10.0, 20.0]),
        # A5 fallback (bias forces native A5DeviceAdaptor): preserves raw -1 indices without torch.abs.
        (
            A5,
            False,
            True,
            [10.0, 20.0, 30.0, 99.0],
            [-1, 1, 0, 2],
            [[0.5, 0.5], [0.5, 0.5]],
            [-1, 1, 0, 2],
            [10.0, 20.0],
        ),
        (
            A5,
            True,
            True,
            [10.0, 20.0, 30.0, 99.0],
            [-1, 1, 0, 2],
            [[0.0, 0.5], [0.5, 0.5]],
            [-1, 1, 0, 2],
            [10.0, 20.0],
        ),
    ],
)
def test_direct_unpermute_fallback_semantics(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, ep_gt1, use_bias, pvals, ivals, wvals, eidx, eout = case
    _set_profile(monkeypatch, chip)
    monkeypatch.setattr(td_mod, "DeviceOperator", A5DeviceAdaptor if chip == A5 else BaseDeviceAdaptor)
    perm = torch.tensor([[v, v] for v in pvals], dtype=BF16)
    idx, w = torch.tensor(ivals, dtype=I32), torch.tensor(wvals, dtype=FP32)
    meta = MoEAllGatherCombineMetadata(w, idx, torch.Size((len(wvals), 2)))
    bias = torch.zeros((2,), dtype=BF16) if use_bias else None
    d = _dispatcher(num_local_experts=128 if ep_gt1 else 256)
    with patch(_UNPERMUTE_OP, side_effect=_ref_unpermute) as op:
        out = d.token_combine(perm, meta, bias=bias)
        sent_perm = op.call_args.kwargs["permuted_tokens"]
        sent_idx = op.call_args.kwargs["sorted_indices"]
    assert sent_perm is perm
    assert sent_idx.dtype == I32 and sent_idx.tolist() == eidx
    for i, val in enumerate(eout):
        torch.testing.assert_close(out[i], torch.tensor([val, val], dtype=BF16))


def test_cache_count_and_npu_device_context(monkeypatch: pytest.MonkeyPatch) -> None:
    npu_path = "tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_moe_small_m_routing_npu"
    with patch.dict(sys.modules, {"torch_npu": MagicMock()}):
        npu_mod = importlib.import_module(npu_path)
    c = {"v0": object()}
    kv36 = SimpleNamespace(device_caches={0: (c, None, None, None, None)})
    assert npu_mod._kernel_cache_count(kv36) == 1
    c["v1"] = object()
    assert npu_mod._kernel_cache_count(kv36) == 2 and npu_mod._kernel_cache_count(SimpleNamespace(cache={0: c})) == 2

    entered: list[Any] = []

    @contextmanager
    def _dev_ctx(dev: Any):
        entered.append(dev)
        yield

    _set_profile(monkeypatch, A5)
    for obj, attr, val in (
        (mod.torch, "npu", SimpleNamespace(device=_dev_ctx)),
        (mod.torch, "empty", lambda s, dtype, device: _fake(s, dtype, device.index)),
        (mod, "_small_m_moe_init_routing_kernel", MagicMock()),
        (mod, "_small_m_moe_token_unpermute_kernel", MagicMock()),
        (mod, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)),
    ):
        monkeypatch.setattr(obj, attr, val, raising=False)
    mod.small_m_moe_init_routing(_fake((2, 64), dev=1), _fake((2, 4), I32, 1), num_experts=8)
    mod.small_m_moe_token_unpermute(_fake((8, 64), dev=1), _fake((8,), I32, 1), _fake((2, 4), dev=1))
    assert len(entered) == 2 and all(d.type == "npu" and d.index == 1 for d in entered)

    # Pre-validated dispatcher path (can_use_* -> validate=False) must not re-run stride/contiguity checks.
    x, ids = _fake((2, 64), dev=0), _fake((2, 4), I32, 0)
    assert mod.can_use_small_m_moe_init_routing(x, ids, **{**_RKW, "num_experts": 8, "num_local_experts": 8})
    mod.small_m_moe_init_routing(x, ids, num_experts=8, validate=False)
    assert [c.args for c in x.stride.call_args_list] == [(-1,), (0,)]
    assert ids.is_contiguous.call_count == 1

    perm, idx, probs = _fake((8, 64), dev=0), _fake((8,), I32, 0), _fake((2, 4), dev=0)
    assert mod.can_use_small_m_moe_token_unpermute(
        perm, idx, probs, num_experts=8, num_local_experts=8, has_lora_active=False
    )
    mod.small_m_moe_token_unpermute(perm, idx, probs, validate=False)
    assert [c.args for c in perm.stride.call_args_list] == [(-1,), (0,)]
    assert [c.args for c in probs.stride.call_args_list] == [(-1,), (0,)]
    assert idx.is_contiguous.call_count == 1


@pytest.mark.parametrize(
    "case",
    [
        # (chip, mix_placement, hf_cfg, topk_cols, exp_triton_dispatch)
        (A2, False, SimpleNamespace(zero_expert_num=0, zero_expert_type=None), 8, True),
        (A2, False, None, 8, False),
        (A2, True, SimpleNamespace(zero_expert_num=0, zero_expert_type=None), 8, False),
        (A2, False, SimpleNamespace(zero_expert_num=4, zero_expert_type=None), 8, False),
        (A2, False, SimpleNamespace(zero_expert_num=0, zero_expert_type="identity"), 8, False),
        (A2, False, SimpleNamespace(text_config=SimpleNamespace(zero_expert_num=4)), 8, False),
        (A2, False, SimpleNamespace(zero_expert_num=0, zero_expert_type=None), 9, False),
        (A5, True, None, 8, True),
        (A5, False, SimpleNamespace(zero_expert_num=4, zero_expert_type="identity"), 8, True),
        (A5, False, None, 9, True),
    ],
)
def test_a2_excludes_out_of_range_expert_id_producers(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, mix_placement, hf_cfg, topk_cols, exp_d = case
    _set_profile(monkeypatch, chip)
    if chip == A2:
        enabled_a2 = replace(get_hardware_profile(A2), small_m_moe_init_routing_max_tokens=8)
        monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: enabled_a2)
        monkeypatch.setattr(td_mod, "get_current_hardware_profile", lambda: enabled_a2)
    monkeypatch.setattr(
        mod,
        "get_ascend_config",
        lambda: SimpleNamespace(
            mix_placement=mix_placement,
            ascend_compilation_config=SimpleNamespace(enable_super_kernel=False),
        ),
    )
    monkeypatch.setattr(
        mod,
        "get_current_vllm_config_or_none",
        lambda: None if hf_cfg is None else SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_cfg)),
    )
    d = _dispatcher()
    ret = (_fake((4 * topk_cols, 2048)), _fake((4 * topk_cols,), I32), _fake((256,), I64), None)
    din = MoETokenDispatchInput(
        _fake((4, 2048)),
        _fake((4, topk_cols), FP32),
        _fake((4, topk_cols), I32),
        MoeRouterInput(None, 0, None, False),
        MoEQuantParams(QuantType.NONE),
    )
    with (
        patch.object(td_mod, "small_m_moe_init_routing", return_value=ret) as mt,
        patch.object(td_mod.DeviceOperator, "npu_moe_init_routing", return_value=ret) as mn,
    ):
        d.token_dispatch(din)
    assert (mt.call_count, mn.call_count) == (int(exp_d), int(not exp_d))


@pytest.mark.parametrize(
    ("init_hf_cfg", "use_init", "exp_triton_dispatch"),
    [
        # LongCat captured at __init__ stays rejected on A2 even when V2 eager clears runtime vllm_config.
        (SimpleNamespace(zero_expert_num=4, zero_expert_type=None), True, False),
        # Normal model captured at __init__ stays accepted on A2 even when V2 eager clears runtime vllm_config.
        (SimpleNamespace(zero_expert_num=0, zero_expert_type=None), True, True),
        # Uninitialized dispatcher with no runtime vllm_config conservatively falls back on A2.
        (None, False, False),
    ],
)
def test_a2_zero_expert_flag_survives_eager_none_vllm_config(
    monkeypatch: pytest.MonkeyPatch,
    init_hf_cfg: Any,
    use_init: bool,
    exp_triton_dispatch: bool,
) -> None:
    _set_profile(monkeypatch, A2)
    enabled_a2 = replace(get_hardware_profile(A2), small_m_moe_init_routing_max_tokens=8)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: enabled_a2)
    monkeypatch.setattr(td_mod, "get_current_hardware_profile", lambda: enabled_a2)
    monkeypatch.setattr(
        mod,
        "get_ascend_config",
        lambda: SimpleNamespace(
            mix_placement=False,
            ascend_compilation_config=SimpleNamespace(enable_super_kernel=False),
        ),
    )
    if use_init:
        monkeypatch.setattr(
            mod,
            "get_current_vllm_config_or_none",
            lambda: SimpleNamespace(model_config=SimpleNamespace(hf_config=init_hf_cfg)),
        )
        d = TokenDispatcherWithAllGather(num_experts=256, num_local_experts=256, top_k=8)
    else:
        d = _dispatcher()
    # Simulate V2 eager set_forward_context() where _current_vllm_config is None at dispatch time.
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: None)
    ret = (_fake((32, 2048)), _fake((32,), I32), _fake((256,), I64), None)
    din = MoETokenDispatchInput(
        _fake((4, 2048)),
        _fake((4, 8), FP32),
        _fake((4, 8), I32),
        MoeRouterInput(None, 0, None, False),
        MoEQuantParams(QuantType.NONE),
    )
    with (
        patch.object(td_mod, "small_m_moe_init_routing", return_value=ret) as mt,
        patch.object(td_mod.DeviceOperator, "npu_moe_init_routing", return_value=ret) as mn,
    ):
        d.token_dispatch(din)
    assert (mt.call_count, mn.call_count) == (int(exp_triton_dispatch), int(not exp_triton_dispatch))


def test_oversized_profile_caps_clamped_to_small_m_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    oversized = replace(
        get_hardware_profile(A5),
        small_m_moe_init_routing_max_tokens=64,
        small_m_moe_unpermute_max_tokens=64,
    )
    _set_profile(monkeypatch, A5)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: oversized)
    # K=4 keeps M*K <= 256 so only the SMALL_M_MAX_TOKENS (32) clamp decides M=32 vs M=33.
    assert mod.can_use_small_m_moe_init_routing(_fake((32, 2048)), _fake((32, 4), I32), **_RKW) is True
    assert mod.can_use_small_m_moe_init_routing(_fake((33, 2048)), _fake((33, 4), I32), **_RKW) is False
    assert (
        mod.can_use_small_m_moe_token_unpermute(
            _fake((32 * 4, 2048)),
            _fake((32 * 4,), I32),
            _fake((32, 4)),
            num_experts=256,
            num_local_experts=256,
            has_lora_active=False,
        )
        is True
    )
    assert (
        mod.can_use_small_m_moe_token_unpermute(
            _fake((33 * 4, 2048)),
            _fake((33 * 4,), I32),
            _fake((33, 4)),
            num_experts=256,
            num_local_experts=256,
            has_lora_active=False,
        )
        is False
    )
