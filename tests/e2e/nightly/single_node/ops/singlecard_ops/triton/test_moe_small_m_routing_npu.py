# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU parity, NPUGraph, and zero-recompilation tests for small-M MoE routing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.fused_moe import token_dispatcher as td_mod
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton import moe_small_m_routing as routing_mod
from vllm_ascend.ops.triton.moe_small_m_routing import small_m_moe_init_routing, small_m_moe_token_unpermute
from vllm_ascend.quantization.quant_type import QuantType

A2, A5, BF16, FP16, FP32 = AscendDeviceType.A2, AscendDeviceType.A5, torch.bfloat16, torch.float16, torch.float32
I32, I64, U8 = torch.int32, torch.int64, torch.uint8
_REQ_A2_A5 = pytest.mark.skipif(get_ascend_device_type() not in (A2, A5), reason="Requires Atlas A2 or Atlas A5")


def _kernel_cache_count(kernel) -> int:
    # Triton 3.6.0.post2 stores a 5-tuple per device in device_caches where entry[0] holds compiled variants.
    if hasattr(kernel, "device_caches"):
        return sum(len(entry[0]) for entry in kernel.device_caches.values())
    return sum(len(cache) for cache in getattr(kernel, "cache", {}).values())


def _clear_cache(kernel) -> None:
    vals = kernel.device_caches.values() if hasattr(kernel, "device_caches") else getattr(kernel, "cache", {}).values()
    for entry in vals:
        (entry[0] if isinstance(entry, tuple) else entry).clear()


def _aclnn(x: torch.Tensor, ids: torch.Tensor, e: int, qm: int):
    kw = {"active_num": ids.numel(), "expert_num": e, "expert_tokens_num_type": 1, "expert_tokens_num_flag": True}
    return torch_npu.npu_moe_init_routing_v2(x, ids, active_expert_range=[0, e], quant_mode=qm, **kw)


def _normal_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(zero_expert_num=0, zero_expert_type=None))
    )


def _dispatcher(e: int = 256, k: int = 8) -> TokenDispatcherWithAllGather:
    d = object.__new__(TokenDispatcherWithAllGather)
    d.num_experts, d.num_experts_local, d.top_k, d.lora_context, d._has_zero_experts = e, e, k, None, False
    return d


def _dispatch(d: TokenDispatcherWithAllGather, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor):
    return d.token_dispatch(
        MoETokenDispatchInput(x, w, ids, MoeRouterInput(None, 0, None, False), MoEQuantParams(QuantType.NONE))
    )


def _ref_routing(hidden: torch.Tensor, ids: torch.Tensor, e: int):
    hc, ic = hidden.detach().cpu(), ids.detach().cpu().to(I64)
    m, k = ic.shape
    rx, ri = torch.zeros((m * k, hc.shape[1]), dtype=hc.dtype), torch.full((m * k,), -1, dtype=I32)
    rc = torch.zeros((e,), dtype=I64)
    for dst, (eid, p) in enumerate(sorted((eid, p) for p, eid in enumerate(ic.reshape(-1).tolist()) if 0 <= eid < e)):
        ri[p], rc[eid], rx[dst] = dst, rc[eid] + 1, hc[p // k]
    return rx.to(hidden.device), ri.to(hidden.device), rc.to(hidden.device)


def _eq(*pairs: tuple[torch.Tensor, torch.Tensor]) -> None:
    for got, ref in pairs:
        assert torch.equal(got, ref)


def _g(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _forbid_native_dispatch(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("Unexpected fallback to native npu_moe_init_routing")


def _forbid_triton_dispatch(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("Unexpected small-M Triton dispatch on disabled profile")


@_REQ_A2_A5
@pytest.mark.parametrize(
    "case",
    [
        *((m, 8, 256, 2048, p, BF16) for m in (1, 2, 4, 8, 16) for p in ("random", "single_expert", "skewed")),
        (1, 8, 256, 2048, "random", FP16),
        (4, 8, 256, 2048, "random", FP16),
        (4, 16, 512, 2560, "random", BF16),
    ],
)
def test_small_m_moe_routing_matches_aclnn_bit_exact(case: tuple[int, int, int, int, str, torch.dtype]) -> None:
    m, k, e, h, pat, dt = case
    dev, g = torch.device("npu:0"), _g(100 + m + k)
    x = torch.randn((m, h), generator=g, dtype=dt).to(dev)
    if pat == "single_expert":
        ids = torch.full((m, k), 137, dtype=I32, device=dev)
    else:
        ids = torch.randint(0, e if pat == "random" else 4, (m, k), generator=g, dtype=I32).to(dev)
    probs = torch.softmax(torch.randn((m, k), generator=g, dtype=FP32), dim=-1).to(device=dev, dtype=dt)
    rx, ri, rc, _ = _aclnn(x, ids, e, -1)
    gx, gi, gc, gs = small_m_moe_init_routing(x, ids, num_experts=e, quant_mode=-1)
    perm = torch.randn((m * k, h), generator=g, dtype=dt).to(dev)
    ro, go = torch_npu.npu_moe_token_unpermute(perm, ri, probs), small_m_moe_token_unpermute(perm, gi, probs)
    torch.npu.synchronize()
    assert gs is None
    _eq((gc, rc.to(I64)), (gi, ri), (gx, rx), (go, ro))


@_REQ_A2_A5
@pytest.mark.parametrize("case", ["mixed_invalid", "all_invalid", "int64_overflow"])
def test_small_m_moe_routing_invalid_ids(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dev, g = torch.device("npu:0"), _g(420)
    if case == "mixed_invalid":
        x = torch.randn((2, 2048), generator=g, dtype=BF16).to(dev)
        ids = torch.tensor([[-1, 1], [0, 2]], dtype=I32, device=dev)
        rx, ri, rc = _ref_routing(x, ids, 4)
        gx, gi, gc, _ = small_m_moe_init_routing(x, ids, num_experts=4, quant_mode=-1)
        # Also verify out-of-range positive expert IDs (>= num_experts) emit -1 on both A2 and A5.
        ids_hi = torch.tensor([[4, 1], [0, 2]], dtype=I32, device=dev)
        rx_hi, ri_hi, rc_hi = _ref_routing(x, ids_hi, 4)
        gx_hi, gi_hi, gc_hi, _ = small_m_moe_init_routing(x, ids_hi, num_experts=4, quant_mode=-1)
        torch.npu.synchronize()
        v = gi[gi >= 0]
        _eq((gc, rc), (gi, ri), (gx[v], rx[v]), (gc_hi, rc_hi), (gi_hi, ri_hi), (gx_hi[v], rx_hi[v]))
        if get_ascend_device_type() == A5:
            ax, ai, ac, _ = _aclnn(x, ids, 4, -1)
            torch.npu.synchronize()
            _eq((gc, ac.to(I64)), (gi, ai), (gx[v], ax[v]))
            monkeypatch.setattr(td_mod.DeviceOperator, "npu_moe_init_routing", _forbid_native_dispatch)
            d = _dispatcher(4, 2)
            dispatch_out = _dispatch(d, x, ids, torch.full((2, 2), 0.5, dtype=FP32, device=dev))
            eo = (
                torch.tensor([10.0, 20.0, 30.0, float("nan")], dtype=BF16, device=dev)[:, None]
                .expand(4, 2048)
                .contiguous()
            )
            comb = d.token_combine(eo, dispatch_out.combine_metadata)
            torch.npu.synchronize()
            assert torch.equal(comb, torch.tensor([10.0, 20.0], dtype=BF16, device=dev)[:, None].expand(2, 2048))
        else:
            # On Atlas A2 (BaseDeviceAdaptor), out-of-range producers must fall back to native dispatch.
            d = _dispatcher(4, 2)
            with monkeypatch.context() as mp:
                mp.setattr(
                    routing_mod,
                    "get_ascend_config",
                    lambda: SimpleNamespace(
                        mix_placement=True,
                        ascend_compilation_config=SimpleNamespace(enable_super_kernel=False),
                    ),
                )
                mp.setattr(
                    td_mod,
                    "small_m_moe_init_routing",
                    lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("mix_placement must use native dispatch")),
                )
                _dispatch(
                    d,
                    x,
                    torch.tensor([[0, 1], [2, 3]], dtype=I32, device=dev),
                    torch.full((2, 2), 0.5, dtype=FP32, device=dev),
                )
            with monkeypatch.context() as mp:
                mp.setattr(
                    routing_mod,
                    "get_current_vllm_config_or_none",
                    lambda: SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(zero_expert_num=4))),
                )
                d_zero = TokenDispatcherWithAllGather(num_experts=4, num_local_experts=4, top_k=2)
                # Keep fallback active even when runtime vllm_config is None (V2 eager execution).
                mp.setattr(routing_mod, "get_current_vllm_config_or_none", lambda: None)
                mp.setattr(
                    td_mod,
                    "small_m_moe_init_routing",
                    lambda *_a, **_kw: (_ for _ in ()).throw(
                        AssertionError("zero_expert_num must use native dispatch")
                    ),
                )
                _dispatch(
                    d_zero,
                    x,
                    torch.tensor([[0, 1], [2, 3]], dtype=I32, device=dev),
                    torch.full((2, 2), 0.5, dtype=FP32, device=dev),
                )
    elif case == "all_invalid":
        x = torch.randn((2, 2048), generator=g, dtype=BF16).to(dev)
        ids = torch.full((2, 4), -1, dtype=I32, device=dev)
        gx, gi, gc, _ = small_m_moe_init_routing(x, ids, num_experts=8, quant_mode=-1)
        torch.npu.synchronize()
        _eq((gc, torch.zeros((8,), dtype=I64, device=dev)), (gi, torch.full((8,), -1, dtype=I32, device=dev)))
        assert gx.shape == (8, 2048)
    else:
        x, hi = torch.randn((1, 2048), generator=g, dtype=BF16).to(dev), 1 << 32
        _, gi, gc, _ = small_m_moe_init_routing(x, torch.tensor([[hi, 0]], dtype=I64, device=dev), num_experts=4)
        perm = torch.randn((2, 2048), generator=g, dtype=BF16).to(dev)
        p = torch.tensor([[0.5, 0.5]], dtype=FP32, device=dev)
        go = small_m_moe_token_unpermute(perm, torch.tensor([hi, 0], dtype=I64, device=dev), p)
        ro = small_m_moe_token_unpermute(perm, torch.tensor([-1, 0], dtype=I32, device=dev), p)
        torch.npu.synchronize()
        ec, ei = torch.tensor([1, 0, 0, 0], dtype=I64, device=dev), torch.tensor([-1, 0], dtype=I32, device=dev)
        _eq((gc, ec), (gi, ei), (go, ro))


@_REQ_A2_A5
@pytest.mark.parametrize(("m", "dt"), [(1, BF16), (2, BF16), (4, BF16), (8, BF16), (1, FP16), (4, FP16)])
def test_small_m_moe_init_routing_quant_mode1_parity(m: int, dt: torch.dtype) -> None:
    dev, g = torch.device("npu:0"), _g(200 + m)
    x = torch.randn((m, 2048), generator=g, dtype=dt).to(dev)
    x[0].zero_()
    x[0, :7] = torch.tensor([127.0, 2.5, -2.5, 0.5, -0.5, 63.5, -63.5], dtype=dt, device=dev)
    if m >= 2:
        x[1].zero_()
        x[1, :4] = torch.tensor([3.75, 1.875, -1.875, -3.75], dtype=dt, device=dev)
    if m >= 4:
        x[2].zero_()
    ids = torch.randint(0, 256, (m, 8), generator=g, dtype=I32).to(dev)
    rx, ri, rc, rs = _aclnn(x, ids, 256, 1)
    gx, gi, gc, gs = small_m_moe_init_routing(x, ids, num_experts=256, quant_mode=1)
    torch.npu.synchronize()
    assert gs is not None
    _eq((gc, rc.to(I64)), (gi, ri), (gx, rx))
    torch.testing.assert_close(gs, rs, atol=1e-7, rtol=1e-6)
    exp = [127, 3, -3, 1, -1, 64, -64] if get_ascend_device_type() == A5 else [127, 2, -2, 0, 0, 64, -64]
    assert gx[int(gi[0].item()), :7].tolist() == exp


@pytest.mark.skipif(get_ascend_device_type() != A5, reason="Requires Atlas A5 for MXFP8 quant_mode=3")
@pytest.mark.parametrize(
    "case",
    [
        (1, 8, 2048, BF16),
        (4, 8, 2048, BF16),
        (8, 8, 2048, BF16),
        (16, 8, 2048, BF16),
        (4, 8, 2048, FP16),
        (4, 6, 1536, BF16),
        (2, 8, 3584, BF16),
    ],
)
def test_small_m_moe_init_routing_quant_mode3_mxfp8_bit_exact(case: tuple[int, int, int, torch.dtype]) -> None:
    m, k, h, dt = case
    dev, g = torch.device("npu:0"), _g(300 + m * 13 + k + h)
    x = ((torch.randn((m, h + 64), generator=g, dtype=FP32) * 10.0).to(dt).to(dev))[:, :h]
    x[0, :224] = 0.0
    for col, val in (
        (32, 1e-36 if dt == BF16 else 1e-4),
        (64, 224.0),
        (96, 448.0),
        (128, 1.75 if dt == BF16 else 1.7568359375),
        (160, 1.7578125),
        (192, float(torch.finfo(dt).max)),
    ):
        x[0, col] = val
    ids = torch.randint(0, 256, (m, k), generator=g, dtype=I32).to(dev)
    rx, ri, rc, rs = _aclnn(x.contiguous(), ids, 256, 3)
    gx, gi, gc, gs = small_m_moe_init_routing(x, ids, num_experts=256, quant_mode=3)
    torch.npu.synchronize()
    assert gs is not None and rs is not None and (gx.dtype, gs.dtype, gs.shape) == (rx.dtype, rs.dtype, rs.shape)
    _eq((gc, rc.to(I64)), (gi, ri), (gs.view(U8), rs.view(U8)), (gx.view(U8), rx.view(U8)))


@_REQ_A2_A5
def test_small_m_moe_routing_npugraph_and_zero_serving_recompiles(monkeypatch: pytest.MonkeyPatch) -> None:
    dev, is_a5 = torch.device("npu:0"), get_ascend_device_type() == A5
    if is_a5:
        monkeypatch.setattr(td_mod.DeviceOperator, "npu_moe_init_routing", _forbid_native_dispatch)
    else:
        monkeypatch.setattr(td_mod, "small_m_moe_init_routing", _forbid_triton_dispatch)
    e, k, h, max_m = 256, 8, 2048, (16 if is_a5 else 8)
    k0, k1 = routing_mod._small_m_moe_init_routing_kernel, routing_mod._small_m_moe_token_unpermute_kernel
    _clear_cache(k0)
    _clear_cache(k1)
    assert _kernel_cache_count(k0) == 0 and _kernel_cache_count(k1) == 0
    with monkeypatch.context() as mp:
        mp.setattr(routing_mod, "get_current_vllm_config_or_none", _normal_vllm_config)
        d = TokenDispatcherWithAllGather(num_experts=e, num_local_experts=e, top_k=k)
    ba = torch.randn((max_m + 2, h + 64), dtype=BF16, device=dev)
    bm = torch.randn((max_m + 2, h + 3), dtype=BF16, device=dev)

    def _mk(m: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.randint(0, e, (m, k), dtype=I32, device=dev), torch.full((m, k), 0.125, dtype=FP32, device=dev)

    def _step(x: torch.Tensor, ids: torch.Tensor, p: torch.Tensor) -> None:
        dispatch_out = _dispatch(d, x, ids, p)
        d.token_combine(dispatch_out.hidden_states, dispatch_out.combine_metadata)
        if not is_a5:
            small_m_moe_init_routing(x, ids, num_experts=e, quant_mode=-1)
        small_m_moe_init_routing(x, ids, num_experts=e, quant_mode=1)
        if is_a5:
            small_m_moe_init_routing(x, ids, num_experts=e, quant_mode=3)

    idsw, pw = _mk(4)
    for xw in (ba[1:5, :h], bm[1:5, 1 : 1 + h]):
        _step(xw, idsw, pw)
    torch.npu.synchronize()
    warm = (_kernel_cache_count(k0), _kernel_cache_count(k1))
    assert warm[0] > 0 and (not is_a5 or warm[1] > 0)
    for s, m in enumerate((1, 2, 3, 7, 8, 12, 16) if is_a5 else (1, 2, 3, 5, 7, 8)):
        if s % 3 == 0:
            xv = ba[1 : 1 + m, :h]
        elif s % 3 == 1:
            xv = bm[1 : 1 + m, 1 : 1 + h]
        else:
            xv = torch.randn((m, h), dtype=BF16, device=dev)
        _step(xv, *_mk(m))
    torch.npu.synchronize()
    assert (_kernel_cache_count(k0), _kernel_cache_count(k1)) == warm

    xg, (idsg, pg) = torch.randn((4, h), dtype=BF16, device=dev), _mk(4)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        gd = _dispatch(d, xg, idsg, pg)
        go = d.token_combine(gd.hidden_states, gd.combine_metadata)
        if not is_a5:
            gr, gri, grc, _ = small_m_moe_init_routing(xg, idsg, num_experts=e, quant_mode=-1)
        gq, gqi, gqc, gqs = small_m_moe_init_routing(xg, idsg, num_experts=e, quant_mode=1)
        if is_a5:
            gmx, gmxi, gmxc, gmxs = small_m_moe_init_routing(xg, idsg, num_experts=e, quant_mode=3)
    for seed in (901, 902):
        gs = _g(seed)
        xg.copy_(torch.randn((4, h), generator=gs, dtype=BF16))
        idsg.copy_(torch.randint(0, e, (4, k), generator=gs, dtype=I32))
        pg.copy_(torch.softmax(torch.randn((4, k), generator=gs, dtype=FP32), dim=-1))
        g.replay()
        rp, ri, rc, _ = _aclnn(xg, idsg, e, -1)
        rq, rqi, rqc, rqs = _aclnn(xg, idsg, e, 1)
        ro = torch_npu.npu_moe_token_unpermute(rp, ri, pg.to(BF16))
        if is_a5:
            rmx, rmxi, rmc, rms = _aclnn(xg, idsg, e, 3)
        torch.npu.synchronize()
        _eq((gd.group_list, rc.to(I64)), (gd.combine_metadata.expanded_row_idx, ri), (gd.hidden_states, rp), (go, ro))
        if not is_a5:
            _eq((grc, rc.to(I64)), (gri, ri), (gr, rp))
        _eq((gq, rq), (gqi, rqi), (gqc, rqc.to(I64)))
        assert gqs is not None and rqs is not None
        torch.testing.assert_close(gqs, rqs, atol=1e-7, rtol=1e-6)
        if is_a5:
            assert gmxs is not None and rms is not None
            _eq((gmxc, rmc.to(I64)), (gmxi, rmxi), (gmx.view(U8), rmx.view(U8)), (gmxs.view(U8), rms.view(U8)))
