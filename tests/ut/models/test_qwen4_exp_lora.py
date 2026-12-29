# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4Exp HyperConnection, SP, and router gate LoRA support on Ascend."""

from __future__ import annotations

import sys
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig
from vllm.config.lora import LoRAConfig
from vllm.lora import model_manager
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearWithLoRA as MCPLoRA
from vllm.lora.layers.replicated_linear import ReplicatedLinearWithLoRA as RepLoRA
from vllm.lora.ops import torch_ops
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.models.interfaces import SupportsLoRA, supports_lora
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

from vllm_ascend.device import hardware, hardware_profile
from vllm_ascend.lora import fused_moe, punica_npu, utils
from vllm_ascend.models.qwen4_exp import hc_fused, model
from vllm_ascend.ops import linear
from vllm_ascend.ops.fused_moe import gate_linear, prepare_finalize, shared_experts
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.quantization.quant_type import QuantType

BF16, FP32, CPU = torch.bfloat16, torch.float32, torch.device("cpu")
K_DBI = "input_mix_weight_down_block_inject"
close = torch.testing.assert_close


def _lcfg(ml: int = 1, r: int = 8) -> LoRAConfig:
    return LoRAConfig(max_loras=ml, max_cpu_loras=ml, max_lora_rank=r, lora_dtype=BF16)


def _tp(mp: pytest.MonkeyPatch, ws: int, rk: int, fn: Any, *args: Any) -> Any:
    mp.setattr(hc_fused, "get_tensor_model_parallel_world_size", lambda: ws)
    mp.setattr(hc_fused, "get_tensor_model_parallel_rank", lambda: rk)
    return fn(*args)


@pytest.fixture(autouse=True)
def _cpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    tp1, a2 = NS(rank_in_group=0, world_size=1), hardware.AscendDeviceType.A2
    dcfg = NS(model_config=None, parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1))
    for tgt, val in (
        ("vllm.config.get_current_vllm_config", lambda: dcfg),
        ("vllm.models.qwen4_exp.amd.hyperconnection.get_current_vllm_config", lambda: dcfg),
        ("vllm_ascend.ops.linear_op.get_tp_group", lambda: tp1),
        (
            "vllm.lora.punica_wrapper.utils.async_tensor_h2d",
            lambda v, dtype, device, **_: torch.tensor(v, dtype=dtype, device=device),
        ),
        ("vllm.lora.model_manager.is_pooling_model", lambda *_a: False),
        ("vllm.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False),
        ("vllm.distributed.parallel_state._TP", tp1),
        ("vllm.distributed.parallel_state.get_tp_group", lambda: tp1),
    ):
        monkeypatch.setattr(tgt, val, raising=False)
    monkeypatch.setattr(fused_moe, "get_ascend_config", lambda: NS(enable_fused_mc2=0))
    monkeypatch.setattr(fused_moe, "_get_lora_device", lambda _b: CPU)
    monkeypatch.setattr(punica_npu, "get_current_hardware_profile", lambda: hardware_profile.get_hardware_profile(a2))
    monkeypatch.setattr(punica_npu, "get_ascend_device_type", lambda: a2)
    monkeypatch.setattr(
        linear.AscendUnquantizedLinearMethod, "apply", lambda _s, m, x, bias=None: F.linear(x, m.weight, bias)
    )
    monkeypatch.setattr(hc_fused, "_hc_decomposed_scope_active", lambda: False)


class _M(torch.nn.Module, SupportsLoRA):
    lora_skip_prefixes = ["mtp."]

    def __init__(self, _m: Any = (), _p: Any = None, **kw: Any) -> None:
        super().__init__()
        self.__dict__.update(
            supported_lora_modules=list(_m), packed_modules_mapping=dict(_p or {}), config=PretrainedConfig()
        )
        self.embed_input_ids = torch.nn.Identity()
        for k, v in kw.items():
            setattr(self, k, v)

    def get_expert_mapping(self) -> list[Any]:
        return []


def _wrap(lyr: Any, cfg: Any = None, sc: Any = (), pw: Any = None) -> Any:
    w = (MCPLoRA if isinstance(lyr, MergedColumnParallelLinear) else RepLoRA)(lyr)
    if cfg is not None:
        w.create_lora_weights(cfg.max_loras, cfg)
    for i, va, vb in sc:
        for a, b in zip(w.lora_a_stacked, w.lora_b_stacked):
            a[i, 0], b[i, 0] = va, vb
    if pw is not None:
        w.set_mapping(pw)
    return w


def _lin(i: int, o: int | list[int], cfg: Any = None, sc: Any = (), pw: Any = None) -> Any:
    cls, ex = (MergedColumnParallelLinear, {"disable_tp": True}) if isinstance(o, list) else (ReplicatedLinear, {})
    m = cls(i, o, bias=False, params_dtype=BF16, return_bias=False, **ex)  # type: ignore[arg-type]
    torch.nn.init.constant_(m.weight, 0.1)
    return _wrap(m, cfg, sc, pw) if cfg else m


def _hc(comb: bool, lr: int = 4) -> hc_fused.AscendTextGatedResidual:
    m = hc_fused.AscendTextGatedResidual(HyperConnectionConfig(2, 8, BF16, False, lr, 1e-6, True), use_combine=comb)
    for p in m.parameters():
        p.data.fill_(0.0 if p.ndim == 1 else 0.1)
    return m


def _punica(slots: list[int], ml: int = 2, prefill: bool = False, max_tok: int = 8, stale: bool = False) -> Any:
    with patch.object(punica_npu, "refresh_all_lora_classes"):
        pw: Any = punica_npu.PunicaWrapperNPU(max_tok, max_tok, CPU, lora_config=_lcfg(ml, 16))
    for k in ("bgmv_shrink", "bgmv_expand", "bgmv_expand_slice", "sgmv_shrink", "sgmv_expand", "sgmv_expand_slice"):
        setattr(pw, k, getattr(torch_ops, k))
    rt = lambda sl: [s + 1 if s >= 0 else 0 for s in sl]
    pw.upd = lambda sl, n=ml: pw.update_metadata(
        NS(is_prefill=prefill, index_mapping=rt(sl), prompt_mapping=rt(sl)), list(range(1, n + 1)), n, 16
    )
    for sl in ([0] * max_tok, slots) if stale and len(slots) < max_tok else (slots,):
        pw.upd(sl)
    return pw


def _sp_chk(mp: pytest.MonkeyPatch, proj: Any, xf: torch.Tensor, pw: Any) -> None:
    c = (xf.shape[0] + 1) // 2
    pad = torch.cat([xf, xf[:1].expand(c * 2 - xf.shape[0], -1)], dim=0)
    got = [_tp(mp, 2, r, proj, s) for r, s in enumerate((pad[:c], pad[c:]))]
    close(torch.cat(got, dim=0)[: xf.shape[0]], _tp(mp, 1, 0, proj, xf), atol=1e-2, rtol=1e-2)
    if c * 2 > xf.shape[0]:
        pw.no_lora = True
        close(got[1][-1:], _tp(mp, 1, 0, proj, xf[:1]), atol=1e-2, rtol=1e-2)
        pw.no_lora = False


def test_qwen4_hc_chain_dflash2_aux_and_mtp_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    req = {"qkv_proj", "gate_up_proj", "kv_proj", "in_proj_qkvz", "in_proj_ba", K_DBI}
    for cls in (model.AscendQwen4ExpForCausalLM, model.AscendQwen4ExpForConditionalGeneration):
        assert supports_lora(cls) and "mtp." in cls.lora_skip_prefixes and req <= set(cls.packed_modules_mapping)
    parts = ("cann_ops_transformer", "ops", "mhc", "text_gated_residual", "text_gated_residual")
    for idx in range(1, 6):
        monkeypatch.setitem(sys.modules, ".".join(parts[:idx]), NS(text_gated_residual_op_builder=1))

    def fop(h: torch.Tensor, _d: Any, _u: Any, *, w_gate: Any, **_k: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append("textgr")
        return (
            torch.zeros(h.shape[0], h.shape[1], h.shape[2] // 2, dtype=h.dtype),
            torch.ones(h.shape[0], h.shape[1], 2, dtype=h.dtype) if w_gate is not None else torch.empty(0),
        )

    def fnz(s: Any) -> bool:
        s._textgr_nz_down = s._merged_textgr_down() if s._textgr_enabled and s._textgr_up is not None else None
        s._textgr_nz_up = s._textgr_up if s._textgr_enabled else None
        return s._textgr_nz_up is not None

    monkeypatch.setattr(torch.ops, "cann_ops_transformer", NS(text_gated_residual=fop), raising=False)
    monkeypatch.setattr(hc_fused.AscendTextGatedResidual, "prepare_textgr_nz_weights", fnz)

    def _build(on: bool) -> model.AscendQwen4ExpModel:
        def sup(s: Any, **_k: Any) -> None:
            torch.nn.Module.__init__(s)
            s.config, s.use_hc_sequence_parallel = NS(hc_count=2, hidden_size=8), True
            s.start_layer, s.end_layer, s._mtp_hidden_buffer, s.aux_hidden_state_layers = 0, 2, None, (1,)
            s.hyper_connection_mixer = _hc(False)
            mk = lambda hcm: _M(
                mlp_hyper_connection=hcm,
                forward=lambda **kw: (lambda r: (r[0], r[1] * 0.5, r[2]))(
                    hcm.mix(kw["hidden_states"])
                    if kw.get("prev_block_output") is None
                    else hcm.combine_and_mix(kw["hidden_states"], kw["prev_block_output"], kw["prev_injection"])
                ),
            )
            s.layers = torch.nn.ModuleList([mk(_hc(True)), mk(_hc(True))])

        vcfg = NS(
            parallel_config=NS(prefill_context_parallel_size=1, use_ubatching=False),
            lora_config=_lcfg() if on else None,
            compilation_config=NS(mode=0, custom_ops=[], splitting_ops=[], compile_sizes=[]),
        )
        with patch.object(model.AscendQwen4ExpModel.__bases__[0], "__init__", sup):
            return model.AscendQwen4ExpModel(vllm_config=vcfg)  # type: ignore[arg-type]

    no_l, q4m, mtp = _build(False), _build(True), _M(hc=_hc(True))
    assert (
        no_l.layers[0].mlp_hyper_connection._textgr_chain_state is not no_l.hyper_connection_mixer._textgr_chain_state
    )
    assert q4m.layers[0].mlp_hyper_connection._textgr_chain_state is q4m.hyper_connection_mixer._textgr_chain_state
    assert q4m.hyper_connection_mixer._textgr_chain_state.use_hc_sequence_parallel
    bcls, l0, l1 = hc_fused.AscendTextGatedResidual.__bases__[0], q4m.layers[0], q4m.layers[1]
    mods = (l0.mlp_hyper_connection, l1.mlp_hyper_connection, q4m.hyper_connection_mixer)
    hc0, x8 = mods[0], torch.arange(16, dtype=BF16).view(2, 8) * 0.1 + 0.5
    x16 = x8.repeat(1, 2)
    monkeypatch.setattr(model, "get_pp_group", lambda: NS(is_first_rank=True, is_last_rank=True))
    for mod in (model.upstream_model, model):
        for fn in ("sp_shard", "sp_all_gather"):
            if hasattr(mod, fn):
                monkeypatch.setattr(mod, fn, lambda t: t)
    hc_fused.prepare_model_textgr_weights(q4m)
    hc_fused.prepare_model_textgr_weights(mtp)
    for m in mods:
        m._textgr_enabled = False
    base_s, base_a = q4m._forward_with_dflash2_aux(None, torch.arange(2), inputs_embeds=x8)
    for m in mods:
        m._textgr_enabled = True
    calls.clear()
    hc0.mix(x16), mtp.hc.mix(x16)
    assert calls == ["textgr", "textgr"] and all(m._textgr_nz_down is not None for m in mods)
    ou = hc0.input_mix_weight_up
    hc0.input_mix_weight_up = _wrap(ou, _lcfg(), ((0, 0.5, 1.5),), _punica([0, 0], 1, max_tok=2))
    hc_fused.prepare_model_textgr_weights(q4m)
    assert all(not m._textgr_enabled and m._textgr_nz_down is None for m in mods) and mtp.hc._textgr_enabled
    calls.clear()
    so, ao = q4m._forward_with_dflash2_aux(None, torch.arange(2), inputs_embeds=x8)
    assert calls == [] and not torch.allclose(ao[0], base_a[0]) and not torch.allclose(so, base_s)
    comb0 = bcls.combine(hc0, *l0(hidden_states=x16))
    close(ao[0], comb0.view(-1, 2, 8).mean(dim=-2))
    close(so, mods[2].combine_and_mix(*l1(hidden_states=comb0))[1])
    hc0.input_mix_weight_up, nz = ou, []
    assert hc0._textgr_up is not None and all(m._textgr_enabled and m._textgr_nz_up is not None for m in mods)
    monkeypatch.setattr(hc_fused, "_hc_decomposed_scope_active", lambda: True)

    def _mix_decomposed(
        _s: object, h: torch.Tensor, *, use_nz: bool = False, **_k: object
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        nz.append(use_nz)
        return h, h[:, :4], None

    monkeypatch.setattr(hc_fused.AscendTextGatedResidual, "mix_textgr_decomposed", _mix_decomposed)
    assert hc0._can_mix_textgr_nz(x16) and hc0.mix(x16)[1].shape == (2, 4) and nz == [True]


@pytest.mark.parametrize(("prefill", "single"), [(True, False), (False, True)])
def test_tp_sharded_punica_hc_sp_and_a5_triton(monkeypatch: pytest.MonkeyPatch, prefill: bool, single: bool) -> None:
    bp = _punica([0, -1, 0, -1, 0] if single else [0, 0, 1, 1, -1], 1 if single else 2, prefill=prefill, stale=True)
    xf = torch.linspace(0.2, 1.8, 80, dtype=BF16).view(5, 16)
    sc = ((0, 0.2, 0.5),) if single else ((0, 0.5, 2.0), (1, -0.5, 3.0))

    def _bhc(hc_sp: bool) -> hc_fused.AscendTextGatedResidual:
        h = _M(hc=_hc(True, 16))
        hc_fused.bind_model_textgr_chain(h, use_hc_sequence_parallel=hc_sp)
        h.hc.input_mix_weight_up = _wrap(
            h.hc.input_mix_weight_up, _lcfg(1 if single else 2, 16 if single else 8), sc, bp
        )
        hc_fused.prepare_model_textgr_weights(h)
        return h.hc

    hc_ref, hc_sp = _tp(monkeypatch, 1, 0, _bhc, False), _bhc(True)
    assert isinstance(hc_sp.input_mix_weight_up.punica_wrapper, hc_fused._TPShardedPunicaWrapper)
    _sp_chk(monkeypatch, lambda xs: hc_sp.mix(xs)[1], xf, bp)
    close(
        _tp(monkeypatch, 1, 0, lambda: hc_sp.mix(xf)[2]),
        _tp(monkeypatch, 1, 0, lambda: hc_ref.mix(xf)[2]),
        atol=2e-2,
        rtol=2e-2,
    )
    if not single:
        return
    p8 = _punica([0, -1, 0, -1, 0, -1, 0, -1], 1, max_tok=8)
    sh8 = hc_fused._TPShardedPunicaWrapper(p8)
    z4 = torch.zeros((4, 8), dtype=BF16)
    ci = _tp(monkeypatch, 2, 1, sh8._get_token_lora_indices, z4)
    assert ci.data_ptr() == p8._token_lora_indices[4:].data_ptr()
    for sl, ei, em in (
        (None, [0, -1, 0, -1], [1.0, 0.0, 1.0, 0.0]),
        ([-1, 0, -1, -1, 0], [0, -1, -1, -1], [1.0, 0.0, 0.0, 0.0]),
        ([-1] * 5 + [0, -1, 0], [-1, 0, -1, 0], [0.0, 1.0, 0.0, 1.0]),
    ):
        if sl is not None:
            p8.upd(sl, 1)
        got_i = _tp(monkeypatch, 2, 1, sh8._get_token_lora_indices, z4)
        got_m = _tp(monkeypatch, 2, 1, sh8._slice_single_lora_mask, 4)
        assert got_i.tolist() == ei and got_m.squeeze(1).tolist() == em
    monkeypatch.setattr(punica_npu, "get_ascend_device_type", lambda: hardware.AscendDeviceType.A5)
    monkeypatch.setattr(punica_npu, "refresh_all_lora_classes", lambda: None)
    monkeypatch.setattr("vllm_ascend.lora.triton_ops.HAS_TRITON", False)
    a5 = punica_npu.PunicaWrapperNPU(8, 4, CPU, lora_config=_lcfg(2, 8))
    a5.update_metadata(NS(is_prefill=True, index_mapping=[1, 0, 2, 0], prompt_mapping=[1, 0, 2, 0]), [1, 2], 2, 16)
    a5_sh = hc_fused._TPShardedPunicaWrapper(a5)
    a, b, y = torch.ones(2, 1, 8, 16, dtype=BF16), torch.ones(2, 1, 4, 8, dtype=BF16), torch.zeros(2, 4, dtype=BF16)
    b[1].mul_(3.0)
    assert a5_sh._use_triton_lora is True and _tp(monkeypatch, 2, 1, a5_sh._use_sgmv) is False
    _tp(monkeypatch, 2, 1, a5_sh.add_lora_linear, y, torch.ones(2, 16, dtype=BF16), (a,), (b,), 0.5, (4,))
    close(y, torch.tensor([[192.0] * 4, [0.0] * 4], dtype=BF16), atol=0, rtol=0)


@pytest.mark.parametrize(
    ("sp", "se_on", "rep", "stp", "wr", "fg", "g_sh", "se_sh"),
    [
        (False, True, True, 1, None, False, False, False),
        (True, True, False, 2, None, False, True, False),
        (True, True, False, 1, False, False, True, False),
        (False, True, False, 1, True, True, False, False),
        (True, False, False, 1, None, False, True, True),
        (True, True, True, 1, None, False, True, True),
        (False, True, False, 1, True, False, False, True),
    ],
)
def test_sp_lora_bindings_matrix(
    sp: bool, se_on: bool, rep: bool, stp: int, wr: Any, fg: bool, g_sh: bool, se_sh: bool
) -> None:
    bp, is_sh = _punica([0, 1], 2), lambda m: isinstance(m.punica_wrapper, hc_fused._TPShardedPunicaWrapper)
    kv_w, g_w, sg_w, gu_w = _wrap(_lin(16, [8, 8])), _wrap(_lin(16, 8)), _wrap(_lin(16, 8)), _wrap(_lin(16, [8, 8]))
    gu_w.base_layer.tp_size = stp
    se = _M(gate_up_proj=gu_w, down_proj=_lin(16, 8)) if se_on else None
    exp = _M(
        gate=g_w,
        **(
            {"ascend_shared_experts": NS(weights_replicated=wr, finegrained_tp_group=1 if fg else None)}
            if wr is not None
            else {}
        ),
    )
    hc_fused.bind_model_textgr_chain(
        _M(
            ple=_M(use_sequence_parallel=sp, kv_proj=kv_w),
            mlp=_M(
                is_sequence_parallel=sp,
                replicate_shared_expert=rep,
                gate=g_w,
                shared_expert_gate=sg_w,
                experts=exp,
                shared_expert=se,
            ),
        ),
        use_hc_sequence_parallel=sp,
    )
    for m in (kv_w, g_w, sg_w, *((gu_w,) if se_on else ())):
        m.set_mapping(bp)
    assert (is_sh(kv_w), is_sh(g_w), is_sh(sg_w), is_sh(gu_w) if se_on else se_sh) == (sp, g_sh, se_sh, se_sh)


def test_gate_linear_wrapper_router_forward_and_moe_prepare(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, sc = _lcfg(2, 8), ((0, 0.5, 1.5), (1, -0.5, 2.5))
    gate = gate_linear.AscendGateLinear(
        16, 8, bias=False, out_dtype=BF16, params_dtype=BF16, prefix="g", return_bias=True
    )
    torch.nn.init.constant_(gate.weight, 0.1)
    gate.weight_fp32 = torch.nn.Parameter(gate.weight.detach().float())  # type: ignore[attr-defined]
    utils.refresh_all_lora_classes()

    def _set_vcfg(sp: bool) -> Any:
        pc = NS(
            data_parallel_size=1,
            tensor_parallel_size=2,
            enable_eplb=False,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=sp,
        )
        vcfg = NS(
            model_config=NS(hf_config=PretrainedConfig(), get_vocab_size=lambda: 32, is_encoder_decoder=False),
            scheduler_config=NS(max_num_seqs=2, max_num_batched_tokens=8),
            parallel_config=pc,
            lora_config=cfg,
            is_lora_enabled=True,
        )
        monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: vcfg)
        monkeypatch.setattr(fused_moe, "get_current_vllm_config_or_none", lambda: vcfg)
        return vcfg

    for sp_f, ok in ((True, False), (False, True)):
        _set_vcfg(sp_f)
        assert utils.AscendGateLinearWithLoRA.can_replace_layer(gate, cfg, []) is ok

    runner = object.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    mpc = NS(tp_size=1, tp_rank=0, use_ep=False, dp_size=1, ep_rank=0, ep_size=1)
    runner.__dict__.update(
        _shared_experts=None,
        hidden_size=16,
        intermediate_size_per_partition=8,
        layer_name="mlp.experts",
        routed_experts=NS(expert_map_manager=NS(placement_strategy="linear")),
        moe_config=NS(
            dp_size=1,
            num_local_experts=2,
            is_act_and_mul=True,
            is_lora_enabled=True,
            moe_parallel_config=mpc,
            in_dtype=BF16,
            router_logit_dtype=FP32,
            hidden_size=16,
            num_experts=2,
            experts_per_token=2,
            max_num_tokens=16,
        ),
    )
    runner.w13_weight = torch.nn.Parameter(torch.zeros(2, 16, 16, dtype=BF16))
    runner.w2_weight = torch.nn.Parameter(torch.zeros(2, 16, 8, dtype=BF16))
    runner.set_lora_context = lambda _c: None  # type: ignore[method-assign]
    sg, ple = _lin(16, 1), _M(use_sequence_parallel=True, kv_proj=_lin(16, [8, 8]))
    runner.gate, runner.shared_expert_gate = gate, sg
    mlp = _M(is_sequence_parallel=True, replicate_shared_expert=True, gate=gate, shared_expert_gate=sg, experts=runner)
    q4m = _M(
        ["kv_proj", "gate", "shared_expert_gate", "experts"],
        {"kv_proj": ["k_proj", "v_proj"], "experts": ["w1", "w2", "w3"]},
        ple=ple,
        mlp=mlp,
    )
    hc_fused.bind_model_textgr_chain(q4m, use_hc_sequence_parallel=True)
    vcfg, pw4 = _set_vcfg(True), _punica([0, 1, -1, 0], 2, max_tok=4)
    assert utils.AscendGateLinearWithLoRA.can_replace_layer(gate, cfg, []) is True
    monkeypatch.setattr(model_manager, "get_punica_wrapper", lambda *_a, **_k: pw4)
    wg = model_manager.LoRAModelManager(q4m, 4, 4, 32, cfg, CPU, vllm_config=vcfg).modules["mlp.gate"]
    assert isinstance(wg, utils.AscendGateLinearWithLoRA) and isinstance(mlp.experts, fused_moe.AscendFusedMoEWithLoRA)
    assert runner.gate is wg and isinstance(runner.shared_expert_gate, RepLoRA)
    for m in (wg, ple.kv_proj, mlp.shared_expert_gate):
        for slot, va, vb in sc:
            for a, b in zip(m.lora_a_stacked, m.lora_b_stacked):
                a[slot, 0], b[slot, 0] = va, vb
    xg, mm0 = torch.linspace(0.1, 0.9, 64, dtype=BF16).view(4, 16), torch.mm
    monkeypatch.setattr(
        gate_linear.torch,
        "mm",
        lambda a, b, *, out_dtype=None: mm0(a.to(out_dtype), b.to(out_dtype)) if out_dtype else mm0(a, b),
    )
    ref_l, (base_l, bias) = (
        _tp(monkeypatch, 1, 0, runner._compute_router_logits, xg, xg),
        _tp(monkeypatch, 1, 0, gate, xg),
    )
    assert bias is None and not torch.allclose(ref_l[:2], base_l[:2])
    close(
        ref_l,
        _tp(monkeypatch, 1, 0, lambda: runner._apply_router_linear(runner._prepare_router_input(xg, xg))),
        atol=1e-4,
        rtol=1e-4,
    )
    for proj in (ple.kv_proj, mlp.shared_expert_gate, lambda xs: mlp.gate(xs)[0]):
        _sp_chk(monkeypatch, proj, xg, pw4)

    bp, prep = (
        _punica([0, 1, 0, 1, 0], 2, max_tok=8, stale=True),
        object.__new__(prepare_finalize.PrepareAndFinalizeWithAll2All),
    )
    lctx = NS(punica_wrapper=bp)
    prep.tp_size, prep.tp_rank, prep.lora_context = 2, 1, lctx  # type: ignore[assignment]
    prep.prepare(torch.zeros((3, 8), dtype=BF16), torch.zeros((3, 4)), replace_allreduce=True)
    assert lctx.split_lora_indices.tolist() == [1, 0, -1]
    bp.upd([0, 1, 0, 1, 0, 0, 0, 0], 2)
    prep.prepare(torch.zeros((4, 8), dtype=BF16), torch.zeros((4, 4)), replace_allreduce=True)
    assert lctx.split_lora_indices.data_ptr() == bp._token_lora_indices[4:].data_ptr()
    ag = object.__new__(prepare_finalize.PrepareAndFinalizeWithAllGather)
    ag.lora_context = NS()  # type: ignore[assignment]
    monkeypatch.setattr(
        "vllm_ascend.ops.fused_moe.prepare_finalize.torch_npu.npu_dynamic_quant",
        lambda *_a: (_ for _ in ()).throw(AssertionError()),
        raising=False,
    )
    monkeypatch.setattr(torch.ops.vllm, "maybe_all_gather_and_maybe_unpad", lambda x: x, raising=False)
    out = ag._prepare_with_ep_group(torch.ones((2, 4), dtype=BF16), torch.ones((2, 2)), quant_type=QuantType.W8A8)
    assert out.hidden_states.dtype == BF16 and out.pertoken_scale is None


def test_p1_lora_guards_a2_gate_shared_w8a8_fully_sharded_and_hc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P1/P2 guards: A2 FP32 gate, W8A8 shared-only LoRA, fully-sharded MoE/HC, and v0.36 gate alias."""
    from vllm.lora.layers.base import BaseLayerWithLoRA

    from vllm_ascend.utils import vllm_version_is

    # P1-1: Default FP32 router rejected on A2 (prevents C++ bgmv_expand TORCH_CHECK crash), allowed on A3/A5.
    fp32_gate = gate_linear.AscendGateLinear(16, 8, bias=False, params_dtype=BF16, prefix="g")
    bf16_gate = gate_linear.AscendGateLinear(16, 8, bias=False, out_dtype=BF16, params_dtype=BF16, prefix="g")
    cfg2 = _lcfg(2, 8)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: hardware.AscendDeviceType.A2)
    assert utils.AscendGateLinearWithLoRA.can_replace_layer(fp32_gate, cfg2, []) is False
    assert utils.AscendGateLinearWithLoRA.can_replace_layer(bf16_gate, cfg2, []) is True
    for dev in (hardware.AscendDeviceType.A3, hardware.AscendDeviceType.A5):
        monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda _d=dev: _d)
        assert utils.AscendGateLinearWithLoRA.can_replace_layer(fp32_gate, cfg2, []) is True

    # P1-2: W8A8 shared-expert-only LoRA (lora_context=None) must select LINEAR_WRAPPER, never A8_INT_FUSED.
    se = object.__new__(shared_experts.AscendSharedExperts)
    qmethod = NS(quant_type=QuantType.W8A8)
    plain_gu = NS(weight_scale=torch.ones(1), quant_method=qmethod)
    plain_dn = NS(weight_scale=torch.ones(1), quant_method=qmethod)
    se.__dict__.update(
        lora_context=None,
        quant_type=QuantType.W8A8,
        multistream_overlap=True,
        layer=NS(gate_up_proj=plain_gu, down_proj=plain_dn),
        _a8_int_fused_activation_supported=True,
    )
    assert se._select_mlp_path() is shared_experts.SharedExpertMLPPath.A8_INT_FUSED

    class _WrappedW8A8(BaseLayerWithLoRA):
        weight_scale = torch.ones(1)
        quant_method = qmethod

    se.layer = NS(gate_up_proj=_WrappedW8A8(), down_proj=plain_dn)
    assert se._select_mlp_path() is shared_experts.SharedExpertMLPPath.LINEAR_WRAPPER

    # P1-3: TP>1 && !EP && --fully-sharded-loras rejected for routed MoE LoRA (not EP or non-fully-sharded).
    fs_cfg = LoRAConfig(max_loras=2, max_cpu_loras=2, max_lora_rank=8, lora_dtype=BF16, fully_sharded_loras=True)
    for tp, ep, lcfg, should_fail in ((2, False, fs_cfg, True), (2, True, fs_cfg, False), (2, False, cfg2, False)):
        vcfg = NS(parallel_config=NS(enable_eplb=False), lora_config=lcfg)
        monkeypatch.setattr(fused_moe, "get_current_vllm_config_or_none", lambda _v=vcfg: _v)
        base = NS(moe_config=NS(enable_eplb=False, moe_parallel_config=NS(tp_size=tp, use_ep=ep, dp_size=1)))
        if should_fail:
            with pytest.raises(ValueError, match="fully-sharded-loras"):
                fused_moe._assert_ascend_moe_lora_supported(base)
        else:
            fused_moe._assert_ascend_moe_lora_supported(base)

    # P1-4: Unsharded (tp_size==1) 3-slice HC projection allowed under --fully-sharded-loras; sharded rejected.
    hc_unsharded = linear.AscendMergedColumnParallelLinear(
        16, [4, 4, 8], bias=False, params_dtype=BF16, prefix=K_DBI, return_bias=False, disable_tp=True
    )
    hc_slices = ["input_mix_weight_down", "block_inject_weight", "_input_mix_padding"]
    assert utils.AscendUnshardedVariableSliceWithLoRA.can_replace_layer(hc_unsharded, fs_cfg, hc_slices) is True
    assert utils.AscendUnshardedVariableSliceWithLoRA.can_replace_layer(hc_unsharded, cfg2, hc_slices) is False
    hc_sharded = NS(tp_size=2)
    monkeypatch.setattr(hc_unsharded, "tp_size", 2)
    assert utils.AscendUnshardedVariableSliceWithLoRA.can_replace_layer(hc_unsharded, fs_cfg, hc_slices) is False
    del hc_sharded

    # P2-1: Gate alias __setattr__ forwarding is strictly locked to vLLM v0.36.0.
    inner, wrapper = torch.nn.Module(), object.__new__(fused_moe.AscendFusedMoEWithLoRA)
    torch.nn.Module.__init__(wrapper)
    inner.gate, wrapper.base_layer = torch.nn.Linear(4, 4), inner
    fake_lora = _WrappedW8A8()
    try:
        monkeypatch.setenv("VLLM_VERSION", "0.36.0.dev0")
        vllm_version_is.cache_clear()
        wrapper.gate = fake_lora
        assert inner.gate is not fake_lora
        monkeypatch.setenv("VLLM_VERSION", "0.36.0")
        vllm_version_is.cache_clear()
        wrapper.gate = fake_lora
        assert inner.gate is fake_lora
    finally:
        monkeypatch.delenv("VLLM_VERSION", raising=False)
        vllm_version_is.cache_clear()
