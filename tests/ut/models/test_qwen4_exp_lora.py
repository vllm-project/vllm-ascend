# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4Exp HyperConnection and model LoRA support on Ascend."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import PretrainedConfig
from vllm.config.lora import LoRAConfig
from vllm.lora import lora_model, model_manager, ops, request
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearWithLoRA as MCPLoRA
from vllm.lora.layers.replicated_linear import ReplicatedLinearWithLoRA as RepLoRA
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
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

BF16, FP16, FP32, CPU = torch.bfloat16, torch.float16, torch.float32, torch.device("cpu")
K_DBI, K_DN = "input_mix_weight_down_block_inject", "input_mix_weight_down"
K_BI, K_UP = "block_inject_weight", "input_mix_weight_up"
close = torch.testing.assert_close
_lcfg = lambda ml=1, r=8, dt=BF16, fs=False, tgs=None, cpu=0: LoRAConfig(
    max_loras=ml, max_cpu_loras=cpu or ml, max_lora_rank=r, lora_dtype=dt, fully_sharded_loras=fs, target_modules=tgs
)
_tp = lambda mp, ws, rk, fn, *a: (
    mp.setattr(hc_fused, "get_tensor_model_parallel_world_size", lambda: ws),
    mp.setattr(hc_fused, "get_tensor_model_parallel_rank", lambda: rk),
    fn(*a),
)[2]


@pytest.fixture(autouse=True)
def _cpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    tp1, a2 = NS(rank_in_group=0, world_size=1), hardware.AscendDeviceType.A2
    dcfg = NS(model_config=None, parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1))
    h2d = lambda v, dtype, device, **_: torch.tensor(v, dtype=dtype, device=device)
    for tgt, val in (
        ("vllm.config.get_current_vllm_config", lambda: dcfg),
        ("vllm.models.qwen4_exp.amd.hyperconnection.get_current_vllm_config", lambda: dcfg),
        ("vllm_ascend.ops.linear_op.get_tp_group", lambda: tp1),
        ("vllm.lora.punica_wrapper.utils.async_tensor_h2d", h2d),
        ("vllm.lora.lora_model.PIN_MEMORY", False),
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

    def __init__(self, _m: Any = (), _p: Any = None, _e: Any = None, _em: Any = (), **kw: Any) -> None:
        super().__init__()
        self.__dict__.update(supported_lora_modules=list(_m), packed_modules_mapping=dict(_p or {}))
        self.__dict__.update(embedding_modules=dict(_e or {}), _emap=list(_em), config=PretrainedConfig())
        self.embed_input_ids = torch.nn.Identity()
        for k, v in kw.items():
            setattr(self, k, v)

    def get_expert_mapping(self) -> list[Any]:
        return self._emap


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


def _hc(comb: bool, lr: int = 4) -> Any:
    m = hc_fused.AscendTextGatedResidual(HyperConnectionConfig(2, 8, BF16, False, lr, 1e-6, True), use_combine=comb)
    for p in m.parameters():
        p.data.fill_(0.0 if p.ndim == 1 else 0.1)
    return m


def _punica(slots: list[int], ml: int = 2, prefill: bool = False, max_tok: int = 8, stale: bool = False) -> Any:
    with patch.object(punica_npu, "refresh_all_lora_classes"):
        pw: Any = punica_npu.PunicaWrapperNPU(max_tok, max_tok, CPU, lora_config=_lcfg(ml, 16))
    for k in ("bgmv_shrink", "bgmv_expand", "bgmv_expand_slice", "sgmv_shrink", "sgmv_expand", "sgmv_expand_slice"):
        setattr(pw, k, getattr(ops.torch_ops, k))
    rt = lambda sl: [s + 1 if s >= 0 else 0 for s in sl]
    pw.upd = lambda sl, n=ml: pw.update_metadata(
        NS(is_prefill=prefill, index_mapping=rt(sl), prompt_mapping=rt(sl)), list(range(1, n + 1)), n, 16
    )
    for sl in ([0] * max_tok, slots) if stale and len(slots) < max_tok else (slots,):
        pw.upd(sl)
    return pw


def _sp_chk(mp: pytest.MonkeyPatch, proj: Any, xf: torch.Tensor, pw: Any, tol: float = 1e-2) -> None:
    c = (xf.shape[0] + 1) // 2
    pad = torch.cat([xf, xf[:1].expand(c * 2 - xf.shape[0], -1)], dim=0)
    got = [_tp(mp, 2, r, proj, s) for r, s in enumerate((pad[:c], pad[c:]))]
    close(torch.cat(got, dim=0)[: xf.shape[0]], _tp(mp, 1, 0, proj, xf), atol=tol, rtol=tol)
    if c * 2 > xf.shape[0]:
        pw.no_lora = True
        close(got[1][-1:], _tp(mp, 1, 0, proj, xf[:1]), atol=1e-2, rtol=1e-2)
        pw.no_lora = False


def _moe(dp: int = 1, tp: int = 1, lora: bool = True, ep: bool = False) -> Any:
    m = object.__new__(AscendMoERunner)
    torch.nn.Module.__init__(m)
    mpc = NS(tp_size=1 if ep else tp, tp_rank=0, use_ep=ep, dp_size=dp, ep_rank=0, ep_size=tp if ep else 1)
    mc = NS(dp_size=dp, num_local_experts=2, is_act_and_mul=True, is_lora_enabled=lora, moe_parallel_config=mpc)
    mc.__dict__.update(
        in_dtype=BF16, router_logit_dtype=FP32, hidden_size=16, num_experts=2, experts_per_token=2, max_num_tokens=16
    )
    m.__dict__.update(_shared_experts=None, hidden_size=16, intermediate_size_per_partition=8, layer_name="mlp.experts")
    m.__dict__.update(routed_experts=NS(expert_map_manager=NS(placement_strategy="linear")), moe_config=mc)
    m.w13_weight = torch.nn.Parameter(torch.zeros(2, 16, 16, dtype=BF16))
    m.w2_weight = torch.nn.Parameter(torch.zeros(2, 16, 8, dtype=BF16))
    m.set_lora_context = lambda _c: None  # type: ignore[method-assign]
    return m


def _vcfg(
    mp: pytest.MonkeyPatch, lcfg: LoRAConfig, dp: int = 1, tp: int = 1, ep: bool = False, sp: bool = False
) -> Any:
    pc = NS(data_parallel_size=dp, tensor_parallel_size=tp, enable_eplb=False, enable_expert_parallel=ep)
    pc.use_sequence_parallel_moe = sp
    mc = NS(hf_config=PretrainedConfig(), get_vocab_size=lambda: 32, is_encoder_decoder=False)
    cfg = NS(model_config=mc, scheduler_config=NS(max_num_seqs=2, max_num_batched_tokens=8), parallel_config=pc)
    cfg.lora_config, cfg.is_lora_enabled = lcfg, True
    mp.setattr("vllm.config.get_current_vllm_config_or_none", lambda: cfg)
    mp.setattr(fused_moe, "get_current_vllm_config_or_none", lambda: cfg)
    return cfg


def _peft(root: Any, name: str, lid: int, specs: dict[str, tuple[int, int, float]], inplace: bool = False) -> Any:
    (d := root / name).mkdir()
    tgs = sorted({k.rsplit(".", 1)[-1] for k in specs})
    (d / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 8, "target_modules": tgs}))
    ts = {
        f"base_model.model.{m}.lora_{ab}.weight": torch.full((8, i) if ab == "A" else (o, 8), v, dtype=BF16)
        for m, (i, o, v) in specs.items()
        for ab in ("A", "B")
    }
    save_file(ts, str(d / "adapter_model.safetensors"))
    return request.LoRARequest(name, lid, str(d), load_inplace=inplace)


def test_qwen4_hc_chain_dflash2_aux_and_mtp_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, req = [], {"qkv_proj", "gate_up_proj", "kv_proj", "in_proj_qkvz", "in_proj_ba", K_DBI}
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
        s._textgr_nz_down = s._merged_textgr_down() if s._textgr_enabled and s._textgr_down is not None else None
        s._textgr_nz_up = s._textgr_up if s._textgr_enabled else None
        return s._textgr_nz_up is not None

    monkeypatch.setattr(torch.ops, "cann_ops_transformer", NS(text_gated_residual=fop), raising=False)
    monkeypatch.setattr(hc_fused.AscendTextGatedResidual, "prepare_textgr_nz_weights", fnz)
    mk = lambda hcm: _M(
        mlp_hyper_connection=hcm,
        forward=lambda **kw: (lambda r: (r[0], r[1] * 0.5, r[2]))(
            hcm.mix(kw["hidden_states"])
            if kw.get("prev_block_output") is None
            else hcm.combine_and_mix(kw["hidden_states"], kw["prev_block_output"], kw["prev_injection"])
        ),
    )

    def _build(on: bool) -> model.AscendQwen4ExpModel:
        def sup(s, **_k):
            torch.nn.Module.__init__(s)
            s.config = NS(hc_count=2, hidden_size=8)
            s.use_hc_sequence_parallel = True
            s.start_layer, s.end_layer = 0, 2
            s._mtp_hidden_buffer, s.aux_hidden_state_layers = None, (1,)
            s.hyper_connection_mixer = _hc(False)
            s.layers = torch.nn.ModuleList([mk(_hc(True)), mk(_hc(True))])

        vcfg = NS(
            parallel_config=NS(prefill_context_parallel_size=1, use_ubatching=False),
            lora_config=_lcfg() if on else None,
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

    def tgr(fn: Any) -> tuple[Any, list[str]]:
        calls.clear()
        return fn(), list(calls)

    x16 = x8.repeat(1, 2)
    monkeypatch.setattr(model, "get_pp_group", lambda: NS(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(model.upstream_model, "sp_shard", lambda t: t)
    monkeypatch.setattr(model.upstream_model, "sp_all_gather", lambda t: t)
    hc_fused.prepare_model_textgr_weights(q4m)
    hc_fused.prepare_model_textgr_weights(mtp)
    for m in mods:
        m._textgr_enabled = False
    base_s, base_a = q4m._forward_with_dflash2_aux(None, torch.arange(2), inputs_embeds=x8)
    for m in mods:
        m._textgr_enabled = True
    assert tgr(lambda: (hc0.mix(x16), mtp.hc.mix(x16)))[1] == ["textgr", "textgr"] and all(
        m._textgr_nz_down is not None for m in mods
    )
    ou = hc0.input_mix_weight_up
    hc0.input_mix_weight_up = ou
    assert hc0._textgr_enabled
    hc0.input_mix_weight_up = _wrap(ou, _lcfg(), ((0, 0.5, 1.5),), _punica([0, 0], 1, max_tok=2))
    hc_fused.prepare_model_textgr_weights(q4m)
    assert all(not m._textgr_enabled and m._textgr_nz_down is None for m in mods) and mtp.hc._textgr_enabled
    assert (hc0._textgr_down, hc0._textgr_gate, hc0._textgr_up) == (None, None, None) and tgr(lambda: mtp.hc.mix(x16))[
        1
    ] == ["textgr"]
    (so, ao), c2 = tgr(lambda: q4m._forward_with_dflash2_aux(None, torch.arange(2), inputs_embeds=x8))
    assert c2 == [] and not torch.allclose(ao[0], base_a[0]) and not torch.allclose(so, base_s)
    comb0 = bcls.combine(hc0, *l0(hidden_states=x16))
    close(ao[0], comb0.view(-1, 2, 8).mean(dim=-2))
    close(so, mods[2].combine_and_mix(*l1(hidden_states=comb0))[1])
    hc0.input_mix_weight_up, nz = ou, []
    assert hc0._textgr_gate is not None and all(m._textgr_enabled and m._textgr_nz_up is not None for m in mods)
    assert tgr(lambda: hc0.mix(x16))[1] == ["textgr"]
    monkeypatch.setattr(hc_fused, "_hc_decomposed_scope_active", lambda: True)

    def _fake_decomp(_s: Any, h: torch.Tensor, *, use_nz: bool = False, **_k: Any) -> tuple[Any, Any, None]:
        nz.append(use_nz)
        return h, h[:, :4], None

    monkeypatch.setattr(hc_fused.AscendTextGatedResidual, "mix_textgr_decomposed", _fake_decomp)
    assert hc0._can_mix_textgr_nz(x16) and tgr(lambda: hc0.mix(x16))[1] == [] and nz == [True]


@pytest.mark.parametrize("case", range(3))
def test_tp_sharded_punica_hc_sp_ple_moe_and_gate_fp32(monkeypatch: pytest.MonkeyPatch, case: int) -> None:
    prefill, single, up_dt = ((True, False, BF16), (False, True, BF16), (True, False, FP16))[case]
    bp = _punica([0, -1, 0, -1, 0] if single else [0, 0, 1, 1, -1], 1 if single else 2, prefill=prefill, stale=True)
    xf = torch.linspace(0.2, 1.8, 80, dtype=BF16).view(5, 16)

    def _bhc(hc_sp: bool) -> hc_fused.AscendTextGatedResidual:
        h = _M(hc=_hc(True, 16))
        hc_fused.bind_model_textgr_chain(h, use_hc_sequence_parallel=hc_sp)
        if up_dt == FP16:
            h.hc.input_mix_weight_down_block_inject = _wrap(
                h.hc.input_mix_weight_down_block_inject, _lcfg(2, 16), ((0, 0.1, 0.3), (1, 0.1, -0.4)), bp
            )
        sc = ((0, 0.2, 0.5),) if single else ((0, 0.5, 2.0), (1, -0.5, 3.0))
        h.hc.input_mix_weight_up = _wrap(
            h.hc.input_mix_weight_up, _lcfg(1 if single else 2, 32 if single else 8, up_dt), sc, bp
        )
        hc_fused.prepare_model_textgr_weights(h)
        return h.hc

    hc_ref, hc_sp = _tp(monkeypatch, 1, 0, _bhc, False), _bhc(True)
    pw = hc_sp.input_mix_weight_up.punica_wrapper
    assert isinstance(pw, hc_fused._TPShardedPunicaWrapper) and hc_sp._textgr_chain_state.use_hc_sequence_parallel
    if up_dt == FP16:
        monkeypatch.setattr(pw, "_lora_linear_kernel", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError()))
    _sp_chk(monkeypatch, lambda xs: hc_sp.mix(xs)[1], xf, bp, tol=2e-2 if up_dt == FP16 else 1e-2)
    close(
        _tp(monkeypatch, 1, 0, lambda: hc_sp.mix(xf)[2]),
        _tp(monkeypatch, 1, 0, lambda: hc_ref.mix(xf)[2]),
        atol=2e-2,
        rtol=2e-2,
    )
    if case == 1:
        p8 = _punica([0, -1, 0, -1, 0, -1, 0, -1], 1, max_tok=8)
        sh8 = hc_fused._TPShardedPunicaWrapper(p8)
        ci = _tp(monkeypatch, 2, 1, sh8._get_token_lora_indices, torch.zeros((4, 8), dtype=BF16))
        cm = _tp(monkeypatch, 2, 1, sh8._slice_single_lora_mask, 4)
        assert ci.data_ptr() == p8._token_lora_indices[4:].data_ptr()
        for sl, ei, em in (
            (None, [0, -1, 0, -1], [1.0, 0.0, 1.0, 0.0]),
            ([-1, 0, -1, -1, 0], [0, -1, -1, -1], [1.0, 0.0, 0.0, 0.0]),
            ([-1] * 5 + [0, -1, 0], [-1, 0, -1, 0], [0.0, 1.0, 0.0, 1.0]),
        ):
            if sl is not None:
                p8.upd(sl, 1)
            assert ci.tolist() == ei and cm.squeeze(1).tolist() == em
        monkeypatch.setattr(punica_npu, "get_ascend_device_type", lambda: hardware.AscendDeviceType.A5)
        monkeypatch.setattr(punica_npu, "refresh_all_lora_classes", lambda: None)
        monkeypatch.setattr("vllm_ascend.lora.triton_ops.HAS_TRITON", False)
        a5 = punica_npu.PunicaWrapperNPU(8, 4, CPU, lora_config=_lcfg(2, 8))
        a5.update_metadata(NS(is_prefill=True, index_mapping=[1, 0, 2, 0], prompt_mapping=[1, 0, 2, 0]), [1, 2], 2, 16)
        a5_sh, a, b, y = (
            hc_fused._TPShardedPunicaWrapper(a5),
            torch.ones(2, 1, 8, 16, dtype=BF16),
            torch.ones(2, 1, 4, 8, dtype=BF16),
            torch.zeros(2, 4, dtype=BF16),
        )
        b[1].mul_(3.0)
        assert a5_sh._use_triton_lora is True and _tp(monkeypatch, 2, 1, a5_sh._use_sgmv) is False
        _tp(monkeypatch, 2, 1, a5_sh.add_lora_linear, y, torch.ones(2, 16, dtype=BF16), (a,), (b,), 0.5, (4,))
        close(y, torch.tensor([[192.0] * 4, [0.0] * 4], dtype=BF16), atol=0, rtol=0)
    if case != 0:
        return

    cfg, sc, b8, b88 = _lcfg(2, 8), ((0, 0.5, 1.5), (1, -0.5, 2.5)), _lin(16, 8), _lin(16, [8, 8])
    is_sh = lambda m: isinstance(m.punica_wrapper, hc_fused._TPShardedPunicaWrapper)
    for sp, se_on, rep, stp, wr, fg, g_sh, se_sh in (
        (False, True, True, 1, None, False, False, False),
        (True, True, False, 2, None, False, True, False),
        (True, True, False, 1, False, False, True, False),
        (False, True, False, 1, True, True, False, False),
        (True, False, False, 1, None, False, True, True),
        (True, True, True, 1, None, False, True, True),
        (False, True, False, 1, True, False, False, True),
    ):
        kv_w, g_w, sg_w, gu_w = _wrap(b88), _wrap(b8), _wrap(b8), _wrap(_lin(16, [8, 8]))
        gu_w.base_layer.tp_size = stp
        se = _M(gate_up_proj=gu_w, down_proj=b8) if se_on else None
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
    sedp_sg = _lin(16, 1, cfg, sc)
    hc_fused.bind_model_textgr_chain(
        _M(
            mlp=_M(
                is_sequence_parallel=False,
                replicate_shared_expert=False,
                gate=_lin(16, 8),
                shared_expert_gate=sedp_sg,
                experts=_M(ascend_shared_experts=NS(weights_replicated=True, finegrained_tp_group=None)),
                shared_expert=_M(),
            )
        ),
        use_hc_sequence_parallel=False,
    )
    sedp_sg.set_mapping(bp)
    _sp_chk(monkeypatch, sedp_sg, xf, bp)

    gate = gate_linear.AscendGateLinear(
        16, 8, bias=False, out_dtype=FP32, params_dtype=BF16, prefix="g", return_bias=True
    )
    torch.nn.init.constant_(gate.weight, 0.1)
    gate.weight_fp32 = torch.nn.Parameter(gate.weight.detach().float())  # type: ignore[attr-defined]
    utils.refresh_all_lora_classes()
    for sp_f, ok in ((True, False), (False, True)):
        _vcfg(monkeypatch, cfg, tp=2, sp=sp_f)
        assert utils.AscendGateLinearWithLoRA.can_replace_layer(gate, cfg, []) is ok
    runner, sg, ple = _moe(), _lin(16, 1), _M(use_sequence_parallel=True, kv_proj=_lin(16, [8, 8]))
    runner.gate, runner.shared_expert_gate = gate, sg
    mlp = _M(is_sequence_parallel=True, replicate_shared_expert=True, gate=gate, shared_expert_gate=sg, experts=runner)
    q4m = _M(
        ["kv_proj", "gate", "shared_expert_gate", "experts"],
        {"kv_proj": ["k_proj", "v_proj"], "experts": ["w1", "w2", "w3"]},
        ple=ple,
        mlp=mlp,
    )
    hc_fused.bind_model_textgr_chain(q4m, use_hc_sequence_parallel=True)
    vcfg, pw4 = _vcfg(monkeypatch, cfg, tp=2, sp=True), _punica([0, 1, -1, 0], 2, max_tok=4)
    assert utils.AscendGateLinearWithLoRA.can_replace_layer(gate, cfg, []) is True
    monkeypatch.setattr(model_manager, "get_punica_wrapper", lambda *_a, **_k: pw4)
    mods = model_manager.LoRAModelManager(q4m, 4, 4, 32, cfg, CPU, vllm_config=vcfg).modules
    wg = mods["mlp.gate"]
    assert isinstance(wg, utils.AscendGateLinearWithLoRA) and isinstance(mlp.experts, fused_moe.AscendFusedMoEWithLoRA)
    assert runner.gate is wg and isinstance(runner.shared_expert_gate, RepLoRA) and is_sh(ple.kv_proj)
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
    monkeypatch.setattr(
        wg.punica_wrapper, "_lora_linear_kernel", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError())
    )
    ref_l, (base_l, bias) = (
        _tp(monkeypatch, 1, 0, runner._compute_router_logits, xg, xg),
        _tp(monkeypatch, 1, 0, gate, xg),
    )
    assert ref_l.dtype == FP32 and bias is None and not torch.allclose(ref_l[:2], base_l[:2])
    close(
        ref_l,
        _tp(monkeypatch, 1, 0, lambda: runner._apply_router_linear(runner._prepare_router_input(xg, xg))),
        atol=1e-4,
        rtol=1e-4,
    )
    for proj in (ple.kv_proj, mlp.shared_expert_gate, lambda xs: mlp.gate(xs)[0]):
        _sp_chk(monkeypatch, proj, xg, pw4)


@pytest.mark.parametrize("topo", range(3))
def test_moe_and_hc_fully_sharded_dp_pp_load_guards(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, topo: int) -> None:
    dp, tp, ep, fs, err = (
        (2, 1, False, False, "data_parallel_size > 1"),
        (1, 2, False, True, "fully-sharded"),
        (1, 2, True, True, "fully-sharded"),
    )[topo]
    emap = [
        (p, f"experts.{e}.{w}.", e, w)
        for e in range(2)
        for p, w in (("w13_weight", "w1"), ("w2_weight", "w2"), ("w13_weight", "w3"))
    ]
    utils.refresh_all_lora_classes()
    monkeypatch.setattr(model_manager, "get_punica_wrapper", lambda *_a, **_k: _punica([0, -1], 1, max_tok=4))
    pp_grp = NS(world_size=2, cpu_group=object())
    ctx_calls: list[Any] = []
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.get_pp_group", lambda: pp_grp)

    def _gm(i: int, hm: bool = True, wm: bool = True) -> _M:
        moe = _moe(dp, tp, wm, ep) if hm else None
        if moe is not None:
            moe.set_lora_context = ctx_calls.append
        lyr = _M(q_proj=_lin(16, 16), **({"mlp": _M(experts=moe)} if moe else {}))
        return _M(
            ["q_proj", "experts"], {"experts": ["w1", "w2", "w3"]}, _em=emap, layers=torch.nn.ModuleDict({str(i): lyr})
        )

    def _run(m: torch.nn.Module, c: Any, use_pp: bool = False) -> NPUModelRunner:
        r = NPUModelRunner.__new__(NPUModelRunner)
        r.use_pp = use_pp
        r.load_lora_model(m, c, CPU)
        return r

    cfg = _vcfg(monkeypatch, _lcfg(fs=fs), dp, tp, ep)
    if ep and fs:
        base_ep = _moe(dp, tp, ep=True)
        base_ep.set_lora_context = ctx_calls.append
        w_ep = fused_moe.AscendFusedMoEWithLoRA(base_ep)
        w_ep.set_mapping(NS())
        w_ep.set_lora(0, [torch.zeros(4, 8)], [torch.zeros(8, 4)])
        with pytest.raises(ValueError, match=err):
            w_ep.set_lora(0, [torch.ones(4, 8)], [torch.zeros(8, 4)])
        with pytest.raises(AssertionError, match="fully_sharded_loras"):
            _run(_gm(0), cfg)
    else:
        sr = _run(_gm(0), cfg)
        ew = sr.lora_manager._adapter_manager.modules["layers.0.mlp.experts"]
        ew.set_lora(0, [torch.zeros(4, 8)], [torch.zeros(8, 4)])
        assert (
            ctx_calls == [None]
            and sr.add_lora(_peft(tmp_path, f"s_ok_{topo}", 1, {"layers.0.q_proj": (16, 16, 0.25)})) is True
        )
        with pytest.raises(ValueError, match=err):
            sr.add_lora(
                _peft(
                    tmp_path,
                    f"s_bad_{topo}",
                    1,
                    {"layers.0.q_proj": (16, 16, 0.5), "layers.0.mlp.experts.0.w1": (16, 8, 1.0)},
                    True,
                )
            )

    pcfg = _vcfg(monkeypatch, _lcfg(fs=fs, tgs=["q_proj"]), dp, tp, ep)
    wires: dict[int, set[str]] = {}
    rs: dict[int, NPUModelRunner] = {}
    for idx, m_st in ((1, _gm(1, True, False)), (0, _gm(0, False))):

        def _ag(ps_l: list[Any], loc: Any, group: Any = None, _i: int = idx, _w: dict[int, set[str]] = wires) -> None:
            assert group is pp_grp.cpu_group
            _w[_i], ps_l[:] = set(loc), [_w.get(0, set()), _w.get(1, set())]
            ps_l[_i] = _w[_i]

        monkeypatch.setattr("torch.distributed.all_gather_object", _ag)
        rs[idx] = _run(m_st, pcfg, True)
    runners, qks = (rs[0], rs[1]), ("layers.0.q_proj", "layers.1.q_proj")
    mgs = [st.lora_manager._adapter_manager for st in runners]
    for st in runners:
        assert st.lora_manager.add_dummy_lora(request.LoRARequest("d_pp", 99, "/no"), rank=8) is True
        st.lora_manager.remove_all_adapters()
    assert not any(k.startswith("__ascend_routed_moe_") for mg in mgs for k in mg.unsupported_lora_modules)
    ok_pp = _peft(tmp_path, f"pp_ok_{topo}", 1, {qks[0]: (16, 16, 0.25), qks[1]: (16, 16, 0.25)})
    assert all(st.add_lora(ok_pp) is True for st in runners)
    snaps = [(mg.get_adapter(1), mg.modules[qk].lora_a_stacked[0].clone()) for mg, qk in zip(mgs, qks)]
    for ci, (ekey, pats, lid, val, inpl) in enumerate(
        (
            ("layers.1.mlp.experts.0.w1", (None, err), 1, 0.0, True),
            ("layers.1.mlp.experts.base_layer", (err, err), 2, 1.0, False),
        )
    ):
        bad = _peft(tmp_path, f"b_{ci}_{topo}", lid, {qks[1]: (16, 16, 0.7), ekey: (16, 8, val)}, inpl)
        for st, pat in zip(runners, pats):
            with pytest.raises(ValueError, match=pat):
                st.add_lora(bad)
        for st, mg, qk, (oa, oq) in zip(runners, mgs, qks, snaps):
            assert st.list_loras() == {1} and 1 in mg._active_adapters and mg.get_adapter(1) is oa
            close(mg.modules[qk].lora_a_stacked[0], oq)

    if topo == 1:
        hcs = [K_DN, K_BI, "_input_mix_padding"]
        mk_hm = lambda: _M(
            ["q_proj", "embed_tokens", "lm_head", K_DBI, *hcs, K_UP],
            {K_DBI: hcs},
            {"embed_tokens": "embed_tokens", "lm_head": "lm_head"},
            model=_M(
                layers=torch.nn.ModuleList([_M(self_attn=_M(q_proj=_lin(16, 16)), attn_hyper_connection=_hc(True))]),
                hyper_connection_mixer=_hc(False),
            ),
            lm_head=_lin(16, 32),
        )
        for tgs in ([K_DBI], [K_DN]):
            with pytest.raises(ValueError, match="could not be wrapped"):
                _run(mk_hm(), _vcfg(monkeypatch, _lcfg(fs=True, tgs=tgs, cpu=2)))
        hmgr = _run(mk_hm(), _vcfg(monkeypatch, _lcfg(fs=True, cpu=2))).lora_manager
        amgr = hmgr._adapter_manager
        pfx, qk = "model.layers.0.attn_hyper_connection", "model.layers.0.self_attn.q_proj"
        assert f"{pfx}.{K_UP}" in amgr.modules and f"model.hyper_connection_mixer.{K_DN}" in amgr.modules
        assert "lm_head" not in amgr.modules and "lm_head" not in amgr.unsupported_lora_modules
        assert all(f"{pfx}.{s}" in amgr.unsupported_lora_modules for s in (K_DBI, K_DN, K_BI))
        assert (
            amgr.add_adapter(
                hmgr._load_adapter(_peft(tmp_path, "q_lm", 1, {qk: (16, 16, 0.25), "lm_head": (16, 32, 0.25)}))
            )
            is True
        )
        for idx, (s, pat) in enumerate(((K_DN, "not a LoRA layer"), (K_DBI, "expected target modules")), 2):
            bmod = f"{pfx}.{s}"
            with pytest.raises(ValueError, match=pat):
                hmgr._load_adapter(_peft(tmp_path, f"hc_bad_{idx}", idx, {qk: (16, 16, 0.25), bmod: (16, 16, 0.25)}))
            with pytest.raises(ValueError, match="Unsupported LoRA target modules"):
                amgr.add_adapter(
                    lora_model.LoRAModel(
                        idx,
                        8,
                        {
                            bmod: lora_model.LoRALayerWeights(
                                bmod, 8, 8, torch.ones(8, 16, dtype=BF16), torch.ones(16, 8, dtype=BF16)
                            )
                        },
                    )
                )


def test_moe_prepare_all2all_ep_stable_ids_and_quantized_shared_expert(monkeypatch: pytest.MonkeyPatch) -> None:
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
    bp.upd([0, 1, 0], 2)
    for rk, exp_s, exp_p in ((0, [0, 1], [0, 1, 0, 1]), (1, [0, -1], [0, -1, 0, -1])):
        fused_moe.prepare_lora_indices(lctx, num_tokens=4, pad_size=0, tp_size=2, tp_rank=rk, already_sharded=False)
        assert lctx.split_lora_indices.tolist() == exp_s
        prep.tp_rank = rk
        prep.prepare(torch.zeros((4, 8), dtype=BF16), torch.zeros((4, 4)), replace_allreduce=False)
        fused_moe.preprocess_lora_indices(
            lctx,
            topk_ids=torch.zeros((2, 2), dtype=torch.long),
            reversed_permutation_mapping=torch.tensor([[2, 0], [3, 1]]),
        )
        assert lctx.split_lora_indices.tolist() == exp_s and lctx.permuted_lora_indices.tolist() == exp_p

    sent, noop, a2a_tgt = [], NS(wait=lambda: None), "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all"
    c0 = NS(permuted_lora_indices=torch.tensor([0, 1, -1]), punica_wrapper=NS(_slot_to_lora_id=torch.tensor([20, 10])))
    c1 = NS(
        permuted_lora_indices=torch.tensor([-1, -1, -1]), punica_wrapper=NS(_slot_to_lora_id=torch.tensor([10, 20]))
    )

    def _fake_a2a(t: torch.Tensor, *_a: Any, **_k: Any) -> tuple[None, torch.Tensor, Any]:
        sent.append(t.clone())
        return None, t.clone(), noop

    monkeypatch.setattr(a2a_tgt, _fake_a2a)
    fused_moe.all2all_lora_indices(c0, output_splits=[3], input_splits=[3], ep_group=object())
    monkeypatch.setattr(a2a_tgt, lambda *_a, **_k: (None, sent[0].clone(), noop))
    fused_moe.all2all_lora_indices(c1, output_splits=[3], input_splits=[3], ep_group=object())
    assert sent[0].tolist() == [20, 10, -1] and c1.exchanged_lora_indices.tolist() == [1, 0, -1]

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

    gu, dn, x = _lin(16, 32), _lin(16, 16), torch.randn(4, 16)
    gu.weight_scale, dn.weight_scale, w_dn = torch.ones(32), torch.ones(16), RepLoRA(dn)  # type: ignore[attr-defined]
    w_dn.__dict__.update(
        weight_scale=dn.weight_scale, quant_method=NS(prepare_input_for_overlap=lambda _l, _x: NS(quantized=_x))
    )
    for qt in (QuantType.W8A8, QuantType.W4A8):
        sh = object.__new__(shared_experts.AscendSharedExperts)
        sh.__dict__.update(
            lora_context=None,
            multistream_overlap=True,
            quant_type=qt,
            layer=NS(gate_up_proj=gu, down_proj=w_dn),
            _supports_a8_int_fused_activation=lambda: True,
        )
        assert (
            sh._select_mlp_path() is shared_experts.SharedExpertMLPPath.LINEAR_WRAPPER
            and sh._prepare_linear_input_for_overlap(w_dn, x) is x
        )
        sh.layer = NS(gate_up_proj=gu, down_proj=dn)
        assert sh._select_mlp_path() is shared_experts.SharedExpertMLPPath.A8_INT_FUSED
