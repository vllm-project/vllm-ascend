# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for small-M UB-resident MoE routing guards and AllGather dispatch."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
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

A2, A3, A5, D310P = AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P
BF16, FP16, FP32, FP64, I32, I64 = torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int32, torch.int64
_MX = mod._FP8_E4M3FN_DTYPE is not None and mod._E8M0_DTYPE is not None
_UNPERMUTE_OP = "vllm_ascend.device.device_op.torch_npu.npu_moe_token_unpermute"
_RKW: dict[str, Any] = dict(
    expert_map=None,
    global_redundant_expert_num=0,
    num_experts=256,
    num_local_experts=256,
    quant_mode=-1,
    dynamic_scale=None,
    has_lora_active=False,
)


def _fake(shape: tuple[int, ...], dtype: torch.dtype = BF16, dev: int = 0) -> MagicMock:
    t = MagicMock(spec=torch.Tensor)
    t.shape, t.ndim, t.dtype = torch.Size(shape), len(shape), dtype
    t.device, t.stride.return_value, t.is_contiguous.return_value = SimpleNamespace(type="npu", index=dev), 1, True
    t.to.side_effect = lambda dt: _fake(shape, dt if isinstance(dt, torch.dtype) else dtype, dev)
    return t


def _set_profile(mp: pytest.MonkeyPatch, chip: AscendDeviceType, inv: bool = False) -> None:
    getter = partial(get_hardware_profile, chip)
    mp.setattr(mod, "HAS_TRITON", True)
    mp.setattr(mod, "_is_super_kernel_enabled", lambda: False)
    mp.setattr(mod.envs, "VLLM_BATCH_INVARIANT", inv)
    mp.setattr(mod, "get_current_hardware_profile", getter)
    mp.setattr(td_mod, "get_current_hardware_profile", getter)


def _dispatcher() -> TokenDispatcherWithAllGather:
    d = object.__new__(TokenDispatcherWithAllGather)
    d.num_experts, d.num_experts_local, d.top_k, d.lora_context = 256, 256, 8, None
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
        (A2, 16, 2048, {}, False, 0, False),
        (A2, 8, 2048, {}, False, 0, True),
        (A2, 8, 2048, {"quant_mode": 1}, False, 0, True),
        (A2, 8, 2048, {"quant_mode": 3}, False, 0, False),
        (A2, 8, 2048, {}, True, 0, False),
        (A3, 8, 2048, {}, False, 0, False),
        (D310P, 8, 2048, {}, False, 0, False),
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
        (D310P, 16, 0, BF16, False),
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
    ex, ei, ec, es = mod.small_m_moe_init_routing(
        torch.empty((0, 64), dtype=BF16), torch.empty((0, 4), dtype=I32), num_experts=8
    )
    eo = mod.small_m_moe_token_unpermute(
        torch.empty((0, 64), dtype=BF16), torch.empty((0,), dtype=I32), torch.empty((0, 4), dtype=BF16)
    )
    assert (ex.shape, ei.shape, ec.shape, es, eo.shape) == ((0, 64), (0,), (8,), None, (0, 64))


@pytest.mark.parametrize("case", [(A5, 16, True), (A5, 17, False), (A2, 8, True), (A2, 9, False), (A3, 1, False)])
def test_allgather_dispatch_and_combine_guards(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, m, exp_d = case
    _set_profile(monkeypatch, chip)
    d, ret = _dispatcher(), (_fake((m * 8, 2048)), _fake((m * 8,), I32), _fake((256,), I64), None)
    r_in, q_in = MoeRouterInput(None, 0, None, False), MoEQuantParams(QuantType.NONE)
    din = MoETokenDispatchInput(_fake((m, 2048)), _fake((m, 8), FP32), _fake((m, 8), I32), r_in, q_in)
    with (
        patch.object(td_mod, "small_m_moe_init_routing", return_value=ret) as mt,
        patch.object(td_mod.DeviceOperator, "npu_moe_init_routing", return_value=ret) as mn,
    ):
        out = d.token_dispatch(din)
    assert out.combine_metadata.used_small_m_routing is exp_d
    assert (mt.call_count, mn.call_count) == (int(exp_d), int(not exp_d))
    exp_u, et, en = chip == A5 and m <= 16, torch.randn((m, 16), dtype=BF16), torch.randn((m, 16), dtype=BF16)
    meta = MoEAllGatherCombineMetadata(_fake((m, 8), FP32), _fake((m * 8,), I32), torch.Size((m, 16)))
    with (
        patch.object(td_mod, "small_m_moe_token_unpermute", return_value=et) as mut,
        patch.object(td_mod.DeviceOperator, "npu_moe_token_unpermute", return_value=en) as mun,
    ):
        comb = d.token_combine(_fake((m * 8, 16)), meta)
    assert comb is (et if exp_u else en) and (mut.call_count, mun.call_count) == (int(exp_u), int(not exp_u))


@pytest.mark.parametrize(
    "case",
    [
        (A2, False, [10.0, 20.0, 30.0, 99.0], [-1, 1, 0, 2], (2, 2), [3, 1, 0, 2], [10.0, 20.0]),
        (A2, False, [10.0, 20.0, 30.0, 99.0], [0, 1, 2, 3], (2, 2), [0, 1, 2, 3], [15.0, 64.5]),
        (A2, False, [float("nan"), 20.0, 30.0, float("nan")], [-1, 1, 0, 2], (2, 2), [3, 1, 0, 2], [10.0, None]),
        (A2, False, [float("nan")], [-1], (1, 1), [0], [0.0]),
        (
            A2,
            False,
            [12.0, float("nan"), float("nan"), float("nan")],
            [-1, -1, 0, -1],
            (2, 2),
            [1, 2, 0, 3],
            [0.0, 6.0],
        ),
        (A5, True, [10.0, 20.0, 30.0, 99.0], [-1, 1, 0, 2], (2, 2), [-1, 1, 0, 2], [10.0, 20.0]),
    ],
)
def test_invalid_route_guard_and_a5_fallback(monkeypatch: pytest.MonkeyPatch, case: tuple[Any, ...]) -> None:
    chip, use_bias, pvals, ivals, ws, eidx, eout = case
    _set_profile(monkeypatch, chip)
    monkeypatch.setattr(td_mod, "DeviceOperator", A5DeviceAdaptor if chip == A5 else BaseDeviceAdaptor)
    perm = torch.tensor([[v, v] for v in pvals], dtype=BF16)
    idx, w = torch.tensor(ivals, dtype=I32), torch.full(ws, 0.5, dtype=FP32)
    meta = MoEAllGatherCombineMetadata(w, idx, torch.Size((ws[0], 2)), used_small_m_routing=True)
    bias = torch.zeros((2,), dtype=BF16) if use_bias else None
    with patch(_UNPERMUTE_OP, side_effect=_ref_unpermute) as op:
        if chip == A2 and ivals == [-1, 1, 0, 2] and pvals[0] == 10.0:
            raw = BaseDeviceAdaptor.npu_moe_token_unpermute(perm, idx, w.to(BF16))
            torch.testing.assert_close(raw[0], torch.tensor([20.0, 20.0], dtype=BF16))
        out, sent = _dispatcher().token_combine(perm, meta, bias=bias), op.call_args.kwargs["sorted_indices"]
    assert sent.dtype == I32 and sent.tolist() == eidx
    if chip == A2:
        assert sorted(sent.tolist()) == list(range(len(eidx)))
    for i, val in enumerate(eout):
        if val is not None:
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
