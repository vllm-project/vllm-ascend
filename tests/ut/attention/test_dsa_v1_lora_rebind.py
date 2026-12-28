# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.lora.layers import ColumnParallelLinearWithShardedLoRA
from vllm.lora.layers.base import BaseLayerWithLoRA

import vllm_ascend.lora.dsa as ld
import vllm_ascend.lora.utils as lu
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention
from vllm_ascend.quantization.methods.w8a8 import AscendW8A8DynamicLinearMethod

DSA_MOD, LORA_DSA = "vllm_ascend.attention.dsa_v1", "vllm_ascend.lora.dsa"
PROJS = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")


def _wrap(delta=None, *, sharded: bool = False, **kw) -> BaseLayerWithLoRA:
    w = object.__new__(ColumnParallelLinearWithShardedLoRA if sharded else BaseLayerWithLoRA)
    torch.nn.Module.__init__(w)
    d = {"quant_method": None, "gather_output": False, "_apply_lora_to_output": delta or (lambda _x, o: o)}
    for k, v in (d | kw).items():
        object.__setattr__(w, k, v)
    return w


def _impl(n_g: int = 1) -> AscendDSAImpl:
    impl = object.__new__(AscendDSAImpl)
    for n in PROJS:
        setattr(impl, n, MagicMock(quant_method=None, gather_output=False))
    impl.cv_wq_a, impl.cv_wkv, impl.cv_wq_b = MagicMock(), MagicMock(), MagicMock()
    impl.n_local_groups, impl.multistream_dsv4_dsa_overlap = n_g, True
    return impl


def test_rebind_tagging_wo_a_w8_prequant_wo_b_no_bypass_and_flashmla_guards(monkeypatch) -> None:
    monkeypatch.setattr(f"{DSA_MOD}.oproj_tp_enable", lambda: False)
    monkeypatch.setattr(f"{LORA_DSA}.oproj_tp_enable", lambda: False)
    dsa, base, li = object.__new__(AscendDeepseekSparseAttention), {}, _impl(4)
    torch.nn.Module.__init__(dsa)
    li.pcp_q_projection_overlap = True
    for n in PROJS:
        base[n] = lyr = torch.nn.Linear(4, 4, bias=False)
        lyr.quant_method, lyr.gather_output = None, False
        setattr(dsa, n, lyr)
        setattr(li, n, lyr)
    dsa.n_local_groups, dsa.dsa_attn = 4, SimpleNamespace(impl=li)
    model = torch.nn.Module()
    model.dsa = dsa
    ld.tag_dsa_lora_constraints(model)
    assert (base["wo_a"]._ascend_dsa_n_local_groups, base["wo_b"]._ascend_dsa_wo_b_n_local_groups) == (4, 4)
    assert "wo_b" in (lu._get_unsupported_lora_module_reason(base["wo_b"], None) or "")
    from vllm_ascend.models.deepseek_v4.grouped_wo_a import AscendDeepseekV4GroupedWoA

    v4_dsa, v4_wo_b = object.__new__(AscendDeepseekSparseAttention), torch.nn.Linear(4, 4, bias=False)
    torch.nn.Module.__init__(v4_dsa)
    v4_dsa.n_local_groups, v4_dsa.dsa_attn = 4, SimpleNamespace(impl=li)
    v4_dsa.wo_a, v4_dsa.wo_b = object.__new__(AscendDeepseekV4GroupedWoA), v4_wo_b
    torch.nn.Module.__init__(v4_dsa.wo_a)
    ld.tag_dsa_lora_constraints(SimpleNamespace(modules=lambda: [v4_dsa]))
    assert getattr(v4_wo_b, "_ascend_dsa_wo_b", False) and not hasattr(v4_wo_b, "_ascend_dsa_wo_b_n_local_groups")
    assert lu._get_unsupported_lora_module_reason(v4_wo_b, None) is None
    wrapped, cvs = {f"dsa.{n}": _wrap(base_layer=lyr) for n, lyr in base.items()}, ("cv_wq_a", "cv_wkv", "cv_wq_b")
    am = SimpleNamespace(model=model, modules=wrapped, lora_config=None, unsupported_lora_modules=set())
    lu.finalize_mla_lora(model, pp_group=None, lora_manager=SimpleNamespace(_adapter_manager=am))
    assert not li.pcp_q_projection_overlap and all(getattr(dsa, n) is wrapped[f"dsa.{n}"] for n in PROJS)
    assert all(getattr(li, n) is wrapped[f"dsa.{n}"] for n in PROJS) and all(
        getattr(li, n).linear is wrapped[f"dsa.{n[3:]}"] for n in cvs
    )
    refs = [getattr(li, n) for n in cvs]
    lu.finalize_mla_lora(model, pp_group=None, lora_manager=SimpleNamespace(_adapter_manager=am))
    assert [getattr(li, n) for n in cvs] == refs

    x, out, pw_on, bf = torch.zeros(4, 2, 8), torch.zeros(4, 2, 8), SimpleNamespace(no_lora=False), torch.bfloat16
    pw_off = SimpleNamespace(no_lora=True)
    assert ld.apply_dsa_wo_a_lora_delta(_wrap(punica_wrapper=pw_off), x, out, n_local_groups=2) is out
    sm = _impl(1)
    sm.support_fp8_attention = False
    sm.wo_a = _wrap(lambda _x, o: o + 2.0, punica_wrapper=pw_on, weight=torch.ones(1, 8, 6), weight_scale=None)
    torch.testing.assert_close(sm._wo_a_bmm(torch.ones(4, 1, 8)), torch.full((4, 1, 6), 10.0))
    for n_g, otp, sh, msg in (
        (2, False, False, "n_local_groups"),
        (1, True, False, "o_proj TP"),
        (1, False, True, "fully"),
    ):
        with patch(f"{LORA_DSA}.oproj_tp_enable", return_value=otp), pytest.raises(NotImplementedError, match=msg):
            ld.apply_dsa_wo_a_lora_delta(_wrap(sharded=sh, punica_wrapper=pw_on), x, out, n_local_groups=n_g)

    ip, w8 = _impl(), SimpleNamespace(quant_method=object.__new__(AscendW8A8DynamicLinearMethod))
    assert not ld.dsa_prolog_uses_lora(ip)
    ip.indexer = SimpleNamespace(wq_b=_wrap())
    assert ld.dsa_prolog_uses_lora(ip)
    ip.wq_a = MagicMock(return_value=torch.ones(2, 8, dtype=bf), quant_method=None)
    ip.wq_b = MagicMock(return_value=torch.ones(2, 16, dtype=bf), quant_method=w8)
    ip.q_norm, ip.q_norm_without_weight = MagicMock(side_effect=lambda t: t + 1.0), False
    ip.__dict__.update({"eps": 1e-6, "n_local_heads": 2, "head_dim": 8, "nope_head_dim": 4, "rope_head_dim": 4})
    fc = SimpleNamespace(
        npu_rms_norm_dynamic_quant=MagicMock(side_effect=AssertionError("prequant")),
        inplace_partial_rotary_mul=MagicMock(),
    )
    monkeypatch.setattr(f"{DSA_MOD}.DeviceOperator.apply_dsa_q_rms", lambda q, *_: q)
    monkeypatch.setattr(torch.ops, "_C_ascend", fc, raising=False)
    o28, o24, z24 = torch.ones(2, 8, dtype=bf), torch.ones(2, 4, dtype=bf), torch.zeros(2, 4, dtype=bf)
    q, qr, sc = ip._mla_prolog_single_stream(o28, o24, z24, None, None, False)
    assert (sc, qr.dtype, tuple(q.shape)) == (None, bf, (2, 2, 8))

    class _WoBLoRA(BaseLayerWithLoRA):
        forward = lambda self, t: t + 3.0  # type: ignore[assignment]

    wo_b = object.__new__(_WoBLoRA)
    torch.nn.Module.__init__(wo_b)
    object.__setattr__(wo_b, "custom_op", SimpleNamespace(apply_into=MagicMock(side_effect=AssertionError("bypass"))))
    ib = _impl(1)
    ib.wo_b, ib._wo_a_bmm = wo_b, MagicMock(side_effect=lambda t: t)  # type: ignore[method-assign]
    assert "forward" not in vars(wo_b) and not ib._can_bypass_module_call(wo_b)
    torch.testing.assert_close(ib._forward_o_proj(torch.ones(2, 1, 4), torch.zeros(2, 4)), torch.full((2, 4), 4.0))
    io = _impl(2)
    io.wo_b, io._wo_a_bmm = _wrap(), MagicMock(side_effect=lambda t: t)  # type: ignore[method-assign]
    io._oproj_send_buf = io._oproj_recv_buf = torch.zeros(2, 2, 1, 2)
    monkeypatch.setattr(f"{DSA_MOD}.oproj_tp_enable", lambda: True)
    monkeypatch.setattr(f"{DSA_MOD}.get_otp_group", lambda: SimpleNamespace(world_size=2, device_group=None))
    monkeypatch.setattr(f"{DSA_MOD}.get_potential_max_tokens", lambda: 2)
    monkeypatch.setattr(f"{DSA_MOD}.dist.all_to_all_single", lambda *a, **k: None)
    with pytest.raises(NotImplementedError, match="wo_b"):
        io._forward_o_proj(torch.ones(2, 2, 2), torch.zeros(2, 4))
