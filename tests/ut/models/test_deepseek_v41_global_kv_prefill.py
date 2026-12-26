# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for DeepSeek-V4.1 Layer-Pruned Global-KV Prefill."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace as _NS
from typing import Any
from unittest.mock import MagicMock as _M
from unittest.mock import patch

import pytest
import torch

import vllm_ascend.ascend_config as ac_m
import vllm_ascend.attention.context_parallel.dsa_v41_cp as cp_m
import vllm_ascend.attention.dsa_v41 as dsa_m
import vllm_ascend.models.deepseek_v41.cache_config as cc41
import vllm_ascend.models.deepseek_v41.model as m41
from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAImpl
from vllm_ascend.core.kv_cache_interface import LayerPrunedKVHandoffCapability
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

_DSA, _M41 = "vllm_ascend.attention.dsa_v41.", "vllm_ascend.models.deepseek_v41.model."
_PACKED = "vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache"
_ASYM: dict[str, Any] = {
    "num_hidden_layers": 40,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "index_topk": 512,
    "engram_layer_ids": [1, 14],
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
}


def _v41(**ov: Any) -> _NS:
    b: dict[str, Any] = {"num_hidden_layers": 40, "kv_source_layer_ids": [0, 5, 10, 15, 20]}
    b |= {"index_source_layer_ids": [0, 5, 10, 15, 20], "engram_layer_ids": [1, 15], "sliding_window": 128}
    return _NS(**(b | ov))


def _vc(
    *, opt: Any = True, role: str = "kv_producer", pp: int = 1, pcp: int = 1, dcp: int = 1, text: Any = None
) -> Any:
    kt = _NS(kv_role=role, is_kv_producer=role != "kv_consumer", is_kv_consumer=role != "kv_producer")
    pc = _NS(pipeline_parallel_size=pp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp)
    mc = _NS(hf_config=text or _v41())
    return _NS(
        additional_config={"layer_pruned_kv_prefill": opt}, kv_transfer_config=kt, model_config=mc, parallel_config=pc
    )


def _dmeta(
    n: int, s0: int, ratio: int, ln: str, cv: float | None, c2v: float | None = None
) -> dsa_m.AscendDSAV41Metadata:
    m = max(n, 1)
    qsl, sl = torch.tensor([0, n], dtype=torch.int32), torch.tensor([n], dtype=torch.int32)
    sm = torch.arange(s0, s0 + m, dtype=torch.int32).reshape(-1, 1)[:n] if n else torch.empty((0, 1), dtype=torch.int32)
    kw: dict[str, Any] = {
        "flat_slot_mapping": sm.reshape(-1),
        "cache_kind": "swa",
        "positions": torch.arange(n, dtype=torch.int64),
    }
    kw |= {"num_actual_tokens": n, "num_input_tokens": n, "num_reqs": 1, "logical_block_size": 16 * ratio}
    kw |= {"query_start_loc_cpu": qsl, "seq_lens_cpu": sl, "cache_seq_lens": sl}
    kw["c2_ring_metadata"] = torch.zeros(5, dtype=torch.int32)
    if cv is not None:
        kw |= {"cos": {ln: torch.full((m, 1, 1, 2), cv)}, "sin": {ln: torch.full((m, 1, 1, 2), -cv)}}
    if c2v is not None:
        kw |= {"c2_source_cos": torch.full((m, 1, 1, 2), c2v), "c2_source_sin": torch.full((m, 1, 1, 2), -c2v)}
    return dsa_m.AscendDSAV41Metadata(torch.zeros((1, 4), dtype=torch.int32), qsl, sl, sm, ratio, 16, False, **kw)


def _patch_all(patches: dict[str, Any]) -> ExitStack:
    st = ExitStack()
    for tgt, val in patches.items():
        st.enter_context(patch(tgt, side_effect=val) if callable(val) else patch(tgt, return_value=val))
    return st


def _make_lm(vc: Any, cfg: Any, shared_engram: Any = None, *, with_embed: bool = False) -> Any:
    class _BB(torch.nn.Module):
        def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
            super().__init__()
            del vllm_config, prefix
            self._global_kv_prefill_pruned, self._global_kv_prefill_cut = True, 20
            self.has_engram, self.make_empty_intermediate_tensors = False, None
            if with_embed:
                self.embed_tokens = torch.nn.Embedding(4, 4)

    class _LM(m41.AscendDeepseekV41LLMForCausalLM):
        model_cls = _BB

        def set_moe_parameters(self) -> None:
            self.moe_layers: list[Any] = []
            self.num_redundant_experts = 0

    p: dict[str, Any] = {f"{_M41}get_ascend_config": _NS(shared_engram=shared_engram)}
    p |= {f"{_M41}normalize_deepseek_v41_config": cfg, f"{_M41}DeviceOperator.get_dsv41_packed_cache_ops": None}
    p |= {f"{_M41}get_pp_group": _NS(is_last_rank=True), f"{_M41}LogitsProcessor": torch.nn.Identity()}
    p["vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method"] = None
    with _patch_all(p):
        return _LM(vllm_config=vc)


def test_config_boundary_and_40_layer_physical_pruning() -> None:
    from vllm.config import CompilationConfig, CompilationMode, set_current_vllm_config

    assert ac_m.uses_layer_pruned_kv_prefill_handoff(_vc()) and ac_m.is_layer_pruned_kv_prefill_producer(_vc())
    off = (_vc(role="kv_both"), _vc(role="kv_consumer"), _vc(opt=False))
    assert not any(ac_m.is_layer_pruned_kv_prefill_producer(c) for c in off)
    parse = ac_m.LayerPrunedKVPrefillConfig.from_additional_config
    assert parse({"layer_pruned_kv_prefill": True}) == ac_m.LayerPrunedKVPrefillConfig(True, None)
    assert parse(
        {"layer_pruned_kv_prefill": {"enabled": True, "boundary_layer": 22}}
    ) == ac_m.LayerPrunedKVPrefillConfig(True, 22)
    bad_opts: list[Any] = [
        {"enabled": False, "boundary_layer": 20},
        {"enabled": True, "boundary_layer": True},
        {"enabled": True, "boundary_layer": -1},
        {"enabled": True, "unknown": 1},
        123,
    ]
    for bad in bad_opts:
        with pytest.raises(ValueError):
            parse({"layer_pruned_kv_prefill": bad})

    a40 = _v41(**_ASYM, vocab_size=32, hidden_size=8, rms_norm_eps=1e-6, hc_mult=2)
    res_b = cc41.resolve_deepseek_v41_global_kv_boundary
    assert res_b(_v41()) == 20 and res_b(_v41(), requested_boundary=24) == 24
    assert res_b(_v41(num_hidden_layers=24, kv_source_layer_ids=[0, 6, 12], index_source_layer_ids=[0, 6, 12])) == 12
    assert (res_b(a40), res_b(a40, requested_boundary=20), res_b(a40, requested_boundary=24)) == (20, 20, 24)
    assert m41._resolve_global_kv_prefill_cut(a40, _vc(text=a40)) == 20
    topo = m41.build_layer_plan(a40)
    assert [i for i in range(40) if topo.layer(i).is_kv_source] == [2, 8, 14, 20]
    assert all(not topo.layer(i).is_kv_source for i in (24, 28, 32, 36))
    for cfg, rb, pat in (
        (_v41(num_hidden_layers=1), None, "num_hidden_layers >= 2"),
        (_v41(index_source_layer_ids=[0, 5, 10]), None, "cover all kv_source_layer_ids"),
        (_v41(kv_source_layer_ids=[0, 39], index_source_layer_ids=[0, 39]), None, "at least one"),
        (_v41(engram_layer_ids=[1, 20]), None, "Engram layer on boundary"),
        (_v41(), 19, "boundary_layer must be in"),
        (a40, 19, "boundary_layer must be in"),
        (_v41(), 39, "boundary_layer must be in"),
    ):
        with pytest.raises(ValueError, match=pat):
            res_b(cfg, requested_boundary=rb)

    created: list[str] = []

    class _StubL(torch.nn.Module):
        def __init__(self, _vc: Any, prefix: str, **_kw: Any) -> None:
            super().__init__()
            created.append(prefix)
            self.layer_idx = int(prefix.rsplit(".", 1)[-1])

    class _Pruned(m41.DeepseekV41Model):
        decoder_layer_cls = _StubL  # type: ignore[assignment]

    vc: Any = _vc(text=a40)
    vc.quant_config, vc.engram_config, vc.cache_config, vc.speculative_config = (
        None,
        None,
        _NS(swa_bounded_replay=True),
        None,
    )
    vc.compilation_config = CompilationConfig(mode=CompilationMode.NONE)
    vc.observability_config, vc.scheduler_config = (
        _NS(enable_layerwise_nvtx_tracing=False),
        _NS(max_num_batched_tokens=16),
    )
    pc = vc.parallel_config
    pc.use_sequence_parallel_moe = pc.enable_expert_parallel = pc.enable_sequence_parallel = pc.use_ubatching = False
    pc.tensor_parallel_size, vc.model_config.model, vc.model_config.dtype = 1, "dummy-v41", torch.bfloat16
    p: dict[str, Any] = {f"{_M41}normalize_deepseek_v41_config": a40, f"{_M41}_engram_enabled_for_runtime": False}
    p |= {f"{_M41}get_pp_group": _NS(world_size=1, is_first_rank=True, is_last_rank=True)}
    p |= {f"{_M41}VocabParallelEmbedding": lambda *_a, **_kw: torch.nn.Embedding(32, 8)}
    p |= {
        f"{_M41}make_layers": lambda n, fn, prefix="": (
            0,
            n,
            torch.nn.ModuleList([fn(f"{prefix}.{i}") for i in range(n)]),
        )
    }
    p |= {
        f"{_M41}OProjBufferPool": object(),
        f"{_M41}get_ascend_config": _NS(shared_engram=None, multistream_engram_overlap=False),
    }
    p |= {
        f"{_M41}engram_cpu_offload": False,
        f"{_M41}resolve_dp_shared_memory": False,
        f"{_M41}get_rotation_path": None,
    }
    p |= {
        f"{_M41}uses_a5_packed_cache": False,
        f"{_M41}get_tensor_model_parallel_world_size": 1,
        f"{_M41}select_moe_comm_method": None,
    }
    with set_current_vllm_config(vc), patch(f"{_M41}current_platform", _NS(device_type="cpu")), _patch_all(p):
        m = _Pruned(vllm_config=vc, prefix="model")
    assert (m._global_kv_prefill_cut, m.start_layer, m.end_layer, len(m.layers)) == (20, 0, 21, 21)
    assert created == [f"model.layers.{i}" for i in range(21)] and type(m.norm).__name__ == "PPMissingLayer"


def test_cut_weight_pruning_forward_and_capability() -> None:
    assert [m41._resolve_global_kv_prefill_cut(_v41(), _vc(pcp=p)) for p in (1, 2, 4)] == [20, 20, 20]
    assert m41._resolve_global_kv_prefill_cut(_v41(), _vc(opt={"enabled": True, "boundary_layer": 24})) == 24
    assert m41._resolve_global_kv_prefill_cut(_v41(), _vc(opt=False)) is None
    for pp, pcp, dcp in ((2, 1, 1), (1, 0, 1), (1, 2, 2)):
        with pytest.raises(ValueError, match="PP=1, PCP>=1, and DCP=1"):
            m41._resolve_global_kv_prefill_cut(_v41(), _vc(pp=pp, pcp=pcp, dcp=dcp))
    for nm, exp in (
        ("model.embed_tokens.weight", False),
        ("model.layers.20.self_attn.kv_a_proj.weight", False),
        ("model.layers.21.mlp.gate.weight", True),
        ("layers.39.self_attn.o_proj.weight", True),
        ("model.norm.weight", True),
        ("lm_head.weight", True),
    ):
        assert m41._is_global_kv_prefill_pruned_weight(nm, 20) is exp

    causal = m41.AscendDeepseekV41LLMForCausalLM.__new__(m41.AscendDeepseekV41LLMForCausalLM)
    causal._filter_engram_checkpoint_weights, causal.filter_unused_checkpoint_weights = False, True
    causal.config, causal.model = _v41(), _NS(_global_kv_prefill_pruned=True, _global_kv_prefill_cut=20)
    assert causal.is_unused_checkpoint_weight("model.layers.21.mlp.weight")
    assert not causal.is_unused_checkpoint_weight("model.layers.1.engram.embed.weight")

    layer: Any = m41.DeepseekV41DecoderLayer.__new__(m41.DeepseekV41DecoderLayer)
    layer.use_sequence_parallel, layer.prefill_context_parallel_size = True, 2
    layer._prepare_attention_input, layer.self_attn = _M(return_value=(torch.ones(2, 8), None)), _NS(write_kv=_M())
    with patch(f"{_M41}sp_all_gather", return_value=torch.ones(4, 8)) as gm:
        assert layer.write_kv(torch.zeros(2, 2, 8), torch.zeros(2, 2), torch.arange(3)).shape == (3, 8)
    gm.assert_called_once()
    layer.self_attn.write_kv.assert_called_once()

    exec_ids: list[int] = []

    class _L:
        def __init__(self, i: int) -> None:
            self.layer_idx, self.engram, self.wrote = i, None, False

        def __call__(self, _p: Any, h: Any, pm: Any, *_a: Any, **_kw: Any) -> tuple[Any, Any]:
            exec_ids.append(self.layer_idx)
            return h, pm

        def write_kv(self, _h: Any, _pm: Any, pos: torch.Tensor, input_ids: Any = None) -> torch.Tensor:
            del input_ids
            self.wrote = True
            return torch.full((pos.shape[0], 8), 7.0)

    m: Any = m41.DeepseekV41Model.__new__(m41.DeepseekV41Model)
    m.config, m._global_kv_prefill_cut, m._global_kv_prefill_pruned = _v41(), 20, True
    m.use_sequence_parallel, m.hc_mult, m.start_layer, m.end_layer = False, 2, 0, 21
    m.decoder_replay_layers, m.decoder_replay_start, m.aux_hidden_state_layers = None, 21, ()
    m.engram_rotated, m.shared_attention_state, m.pp_cache_transport = False, _M(), None
    m.embed_input_ids = lambda ids: torch.zeros(ids.shape[0], 8)
    m.prepare_engram = lambda *_a, **_kw: ({}, torch.zeros(0, dtype=torch.bool))
    m.norm, m.layers = _M(side_effect=AssertionError("norm")), [_L(i) for i in range(21)]
    with patch(f"{_M41}get_pp_group", return_value=_NS(world_size=1, is_first_rank=True, is_last_rank=True)):
        out = m.forward(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]), None, global_kv_prefill=True)
        assert out.shape == (3, 8) and exec_ids == list(range(20)) and m.layers[20].wrote
        with pytest.raises(RuntimeError, match="cannot execute full-model forward"):
            m.forward(torch.tensor([1, 2]), torch.tensor([0, 1]), None, global_kv_prefill=False)
    causal.use_flashmla, causal.model = False, _M()
    with pytest.raises(RuntimeError, match="captured graph Engram"):
        causal.forward(
            torch.tensor([1]), torch.tensor([0]), engram_query_start_loc=torch.tensor([0, 1]), global_kv_prefill=True
        )

    cap = AscendDeepseekV41ForCausalLM.layer_pruned_kv_handoff_capability
    assert (
        isinstance(cap, LayerPrunedKVHandoffCapability) and cap is cc41.DEEPSEEK_V41_LAYER_PRUNED_KV_HANDOFF_CAPABILITY
    )
    assert (
        m41.AscendDeepseekV41LLMForCausalLM.layer_pruned_kv_handoff_capability is cap
        and cap.validate_config is not None
    )
    with patch(_PACKED, return_value=False):
        cap.validate_config(_vc())
        cap.validate_config(_vc(text=_v41(sliding_window=256)))
        with pytest.raises(ValueError, match="positive integer sliding_window"):
            cap.validate_config(_vc(text=_v41(sliding_window=0)))
    with patch(_PACKED, return_value=True), pytest.raises(ValueError, match="unpacked"):
        cap.validate_config(_vc())
    with patch(f"{_DSA}get_forward_context", return_value=_NS(attn_metadata=None, no_compile_layers={})):
        assert dsa_m.dsa_v41_write_kv(torch.zeros(2, 4), "layer.20") is None
    vi = _NS(_get_layer_metadata=lambda _am: _NS(swa=_NS(num_actual_tokens=2)), _update_caches_with_metadata=_M())
    at = _NS(v41_impl=vi, dsa_attn=_NS(swa_cache_layer=_NS(kv_cache=torch.zeros(2, 4))), _save_kv_on_write_kv=False)
    ctx = _NS(attn_metadata=object(), no_compile_layers={"layer.20": at})
    with (
        _patch_all({f"{_DSA}get_forward_context": ctx, f"{_DSA}wait_for_kv_layer_from_connector": None}),
        patch(f"{_DSA}maybe_save_kv_layer_to_connector") as sm,
    ):
        dsa_m.dsa_v41_write_kv(torch.zeros(3, 4), "layer.20")
    sm.assert_not_called()
    AscendDSAV41FlashMLAImpl.__new__(AscendDSAV41FlashMLAImpl)._update_caches_with_metadata(
        object(), torch.empty((0, 4)), object(), {}
    )


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("ltok", [2, 0], ids=["busy-rank", "empty-pcp-rank"])
def test_dsa_v41_write_kv_pcp_collectives_and_save_hook(ratio: int, ltok: int) -> None:
    pfx, ln = "model.layers.20", "model.layers.20.attn"
    sp, lp, ip = f"{pfx}.swa_cache", f"{pfx}.long_kv_cache", f"{pfx}.indexer.k_cache"
    stp = f"{pfx}.compressor.state_cache" if ratio == 2 else None
    impl: Any = cp_m.AscendDSAV41PCPImpl.__new__(cp_m.AscendDSAV41PCPImpl)
    impl.multistream_dsv4_dsa_overlap, impl.prefix, impl.layer_name, impl.topology = False, pfx, ln, None
    impl.role = _NS(is_kv_source=True, is_index_source=True, compress_ratio=ratio)
    impl.swa_prefix, impl.long_kv_source_prefix, impl.index_k_source_prefix, impl.compressor_state_prefix = (
        sp,
        lp,
        ip,
        stp,
    )
    z = torch.tensor([0], dtype=torch.int64)
    c2 = cp_m.V41PCPC2Metadata(z, torch.tensor([ltok > 0]), torch.tensor([-1], dtype=torch.int64), z, z, z)
    specs: list[tuple[str, int, int, float | None, float | None]] = [
        (sp, 10, 100, 1.0 if ltok else None, None),
        (lp, 20, 200, None, None),
        (ip, 30, 300, None, None),
    ]
    if stp:
        specs.append((stp, 40, 400, None, 3.0))
    fl = cp_m.AscendDSAV41PCPMetadata.from_local_metadata
    mm = {
        p: fl(
            _dmeta(ltok, ls, ratio, ln, lc),
            _dmeta(4, gs, ratio, ln, 2.0, gc2),
            2,
            torch.arange(4, dtype=torch.int64),
            c2,
        )
        for p, ls, gs, lc, gc2 in specs
    }
    comp: Any = DeepseekV41Compressor.__new__(DeepseekV41Compressor)
    torch.nn.Module.__init__(comp)
    comp.ratio, comp.width = ratio, 4
    comp.wkv, comp.wgate = torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.eye_(comp.wkv.weight)
    torch.nn.init.eye_(comp.wgate.weight)

    class _SN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape[0] > 0
            return x

    comp.norm, comp.state_cache = _SN(), _NS(kv_cache=torch.zeros(4, 32, 1, 8))
    comp.pool_projected = _M(side_effect=lambda kv, *_a, **_kw: kv.to(torch.float32))
    idx_u, gath, scat, hid = _M(), [], [], torch.arange(8, dtype=torch.float32).reshape(2, 4)
    attn = _NS(head_dim=4, nope_head_dim=2, rotary_emb=_NS(layername=ln), wkv=torch.nn.Identity())
    attn.kv_norm, attn.compressor, attn.indexer = torch.nn.Identity(), comp, _NS(update_keys=idx_u)
    attn.long_kv_cache, attn.dsa_attn = _NS(kv_cache="long-cache"), _NS(swa_cache_layer=_NS(kv_cache="swa-cache"))
    attn.v41_impl, attn._save_kv_on_write_kv = impl, True

    def _ag(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        gath.append(tuple(t.shape))
        return torch.cat([t, t], dim=dim)

    p_map: dict[str, Any] = {
        f"{_DSA}get_forward_context": _NS(attn_metadata=mm, no_compile_layers={ln: attn}),
        f"{_DSA}wait_for_kv_layer_from_connector": None,
        f"{_DSA}scatter_cache_sk": lambda c, s, v: scat.append((str(c), s.reshape(-1).tolist(), tuple(v.shape))),
        f"{_DSA}DeviceOperator.apply_partial_rotary_inplace": lambda v, *_a, **_kw: v,
        "vllm_ascend.attention.context_parallel.dsa_v41_cp.get_pcp_group": _NS(all_gather=_ag),
    }
    ring_p = "vllm_ascend.ops.triton.compressor.compressor_triton.write_pcp_ring_rows"
    with _patch_all(p_map), patch(f"{_DSA}maybe_save_kv_layer_to_connector") as sm, patch(ring_p) as rm:
        dsa_m.dsa_v41_write_kv(hid, ln)
    sm.assert_called_once_with(ln, "swa-cache")
    assert gath == ([(2, 4), (2, 4)] if ratio == 1 else [(2, 4), (1, 8), (2, 4)])
    assert scat == [("swa-cache", [100, 101, 102, 103], (4, 4)), ("long-cache", [200, 201, 202, 203], (4, 4))]
    assert idx_u.call_args.args[1].reshape(-1).tolist() == [300, 301, 302, 303]
    assert torch.all(idx_u.call_args.args[2] == (2.0 if ratio == 1 else 3.0))
    if ratio == 2:
        rm.assert_called_once()
    cm = dsa_m.DeepseekV41CompressorMetadata(mm[lp], mm[stp] if stp else None)
    lm = dsa_m.DeepseekV41LayerMetadata(mm[lp], mm[sp], cm, dsa_m.DeepseekV41IndexerMetadata(mm[ip]))
    with pytest.raises(RuntimeError, match="full attention metadata"):
        impl._update_caches_with_metadata(attn, hid[:ltok], lm, None)


@pytest.mark.parametrize(
    ("lf", "st", "mt", "se", "exp"),
    [
        ("auto", None, False, None, False),
        ("safetensors", None, False, None, True),
        ("safetensors", "lazy", False, None, True),
        ("fastsafetensors", None, False, None, False),
        ("safetensors", "eager", False, None, False),
        ("safetensors", "lazy", True, None, False),
        ("fastsafetensors", "eager", True, ac_m.SharedEngramConfig(backend="a2", endpoints=["127.0.0.1:5000"]), True),
    ],
)
def test_lazy_weight_filter_gating(lf: str, st: str | None, mt: bool, se: Any, exp: bool) -> None:
    cfg = _v41(vocab_size=32, hidden_size=8)
    lc = _NS(load_format=lf, safetensors_load_strategy=st, model_loader_extra_config={"enable_multithread_load": mt})
    vc = _NS(model_config=_NS(hf_config=cfg), quant_config=None, attention_config=_NS(backend=None), load_config=lc)
    assert _make_lm(vc, cfg, se).filter_unused_checkpoint_weights is exp


@pytest.mark.parametrize(
    ("lf", "fn", "pre"),
    [
        ("auto", "pytorch_model.bin", False),
        ("auto", "model.pt", False),
        ("auto", "model.safetensors", False),
        ("safetensors", "model.safetensors", True),
    ],
)
def test_default_loader_format_gating(tmp_path: Any, lf: str, fn: str, pre: bool) -> None:
    from safetensors.torch import save_file
    from vllm.config import LoadConfig, set_current_vllm_config
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from vllm_ascend.patch.worker import patch_external_weight_filter

    patch_external_weight_filter.install()
    ws = {"model.embed_tokens.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    ws |= {"model.layers.21.mlp.weight": torch.full((4, 4), 2.0), "model.norm.weight": torch.full((4,), 4.0)}
    ws["lm_head.weight"] = torch.full((4, 4), 3.0)
    save_file(ws, tmp_path / fn) if fn.endswith(".safetensors") else torch.save(ws, tmp_path / fn)
    cfg = _v41(
        vocab_size=4,
        hidden_size=4,
        num_attention_heads=1,
        n_routed_experts=0,
        n_shared_experts=0,
        num_nextn_predict_layers=0,
    )
    lc = LoadConfig(load_format=lf)
    mc: Any = _NS(model=str(tmp_path), revision=None, hf_config=cfg, quantization=None)
    mc.is_multimodal_model, mc.is_moe, mc.multimodal_config = False, False, None
    vc: Any = _NS(model_config=mc, quant_config=None, attention_config=_NS(backend=None), load_config=lc)
    vc.parallel_config = _NS(enable_expert_parallel=False, tensor_parallel_size=1)
    m = _make_lm(vc, cfg, with_embed=True)
    assert m.filter_unused_checkpoint_weights is pre
    loader = DefaultModelLoader(lc)
    loader.enable_weights_track = True
    seen, orig = [], loader.get_all_weights

    def _rec(m_cfg: Any, mod: Any):
        for n, t in orig(m_cfg, mod):
            seen.append(n)
            yield n, t

    p_map: dict[str, Any] = {f"{_M41}get_ascend_config": _NS(shared_engram=None)}
    p_map |= {f"{_M41}get_tensor_model_parallel_rank": 0, f"{_M41}get_tensor_model_parallel_world_size": 1}
    p_map[f"{_M41}fused_moe_make_expert_params_mapping"] = []
    with set_current_vllm_config(vc), patch.object(loader, "get_all_weights", side_effect=_rec), _patch_all(p_map):
        loader.load_weights(m, mc)
    assert set(seen) == ({"model.embed_tokens.weight"} if pre else set(ws))
    torch.testing.assert_close(m.model.embed_tokens.weight, ws["model.embed_tokens.weight"])
