# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for mixed page sizes in layer-compact KV cache layouts."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import vllm.v1.core.kv_cache_planning as kvp
import vllm.v1.core.single_type_kv_cache_manager as stm
import vllm.v1.kv_cache_interface as kvi
from vllm.v1.kv_cache_layout import KVCacheLayout as Layout

import vllm_ascend.core.kv_cache_compat as kvc
import vllm_ascend.core.kv_cache_config_builder as bmod
import vllm_ascend.core.kv_cache_interface as akvi
import vllm_ascend.patch.platform.patch_kv_cache_layout as pkl
from vllm_ascend.utils import vllm_version_is

_BASE: dict[str, Any] = dict(block_size=16, num_kv_heads=1, dtype=torch.bfloat16)


@pytest.fixture(autouse=True)
def _registered_kv_cache_specs() -> None:
    kvc.register_all_kvcache_specs(None)
    akvi.register_ascend_kv_cache_specs()


@dataclass(frozen=True)
class _FakeSpec:
    page_size_bytes: int
    alignment: int = 1
    dcp_sharded: bool = False
    block_size: int = 16

    def get_block_stride_alignment(self) -> int:
        return self.alignment

    def is_uniform_with_collection(self, specs: dict[str, Any]) -> bool:
        return all(isinstance(s, _FakeSpec) for s in specs.values())


def _grp(specs: dict[str, Any], legacy: bool, layers: list[str] | None = None, mcfg: Any = None) -> Any:
    proj = list(specs) if layers is None else layers
    if legacy:
        u = set(specs.values())
        spec = next(iter(u)) if len(u) == 1 else kvc.UniformTypeKVCacheSpecs.from_specs(specs)
        return kvc.KVCacheGroupSpec(layer_names=proj, kv_cache_spec=spec)
    pspecs = {n: specs[n] for n in proj}
    if not vllm_version_is("0.34.0") and mcfg is not None:
        first = next(iter(specs.values()))
        return kvi.KVCacheGroup(pspecs, mcfg, first.block_size, first.dcp_sharded)
    return NS(layer_names=proj, kv_cache_specs=pspecs, manager_config=mcfg)


def _vcfg(lay: Layout | None = None, model_type: str = "qwen3") -> Any:
    cc = NS(get_resolved_kv_cache_layout=lambda: lay, num_gpu_blocks_override=None, prefix_cache_retention_interval=0)
    sc = NS(disable_hybrid_kv_cache_manager=False)
    top = dict(model_config=NS(hf_config=NS(model_type=model_type)), attention_config=NS(hisparse_config=None))
    return NS(**top, cache_config=cc, scheduler_config=sc, kv_transfer_config=None, speculative_config=None)


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "native"])
def test_mixed_page_layout_grouping_stride_and_validation(legacy: bool) -> None:
    olm, val = pkl.overlaid_layers_match, pkl.validate_kv_cache_layout_for_mixed_pages
    mla, idx, swa = _FakeSpec(4096), _FakeSpec(1024), _FakeSpec(4096)
    g_inter = _grp({"l0.mla": mla, "l0.idx": idx, "l1.mla": mla, "l1.idx": idx}, legacy)
    assert pkl.group_layers_by_spec(g_inter) == {mla: ["l0.mla", "l1.mla"], idx: ["l0.idx", "l1.idx"]}
    s2, s3 = _grp({"s0": swa, "s1": swa}, legacy), _grp({"s0": swa, "s1": swa, "s2": swa}, legacy)
    assert olm([g_inter, s2]) and not olm([g_inter, s3]) and not olm([_grp({"i": idx, "m": mla}, legacy), s2])
    aligned = _FakeSpec(3072, alignment=4096)
    assert pkl.get_layer_block_stride(aligned) == 4096 and olm([_grp({"a": aligned}, False), _grp({"b": swa}, False)])
    assert not olm([_grp({"c": _FakeSpec(2048)}, False), _grp({"d": _FakeSpec(2048, 4096)}, False)])
    val(Layout.LBHNC, [g_inter, s2])
    val(Layout.BLHNC, [g_inter, s3])
    for lay, gs, pat in ((Layout.LBNHC, [g_inter, s3], r"LBNHC.*\[1024, 4096\]"), (Layout.LHBNC, [g_inter], "LHBNC")):
        with pytest.raises(ValueError, match=pat):
            val(lay, gs)
    empty_proj = _grp({"r0": _FakeSpec(2048), "r1": _FakeSpec(512)}, True, [])
    assert pkl.group_layers_by_spec(empty_proj) == {}
    val(Layout.LHBNC, [_grp({"l0": mla}, True), empty_proj])


def test_apply_kv_cache_layout_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setattr(kvp, "validate_kv_cache_layout", sentinel)
    monkeypatch.setattr(pkl, "vllm_version_is", lambda _v: False)
    assert pkl.apply_kv_cache_layout_patch() is False and kvp.validate_kv_cache_layout is sentinel
    monkeypatch.setattr(pkl, "vllm_version_is", lambda v: v == "0.34.0")
    assert pkl.apply_kv_cache_layout_patch() is True and pkl.apply_kv_cache_layout_patch() is False
    assert kvp.validate_kv_cache_layout is pkl.validate_kv_cache_layout_for_mixed_pages


def test_replicated_draft_pools_empty_pp_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    fn_l, fn_n = bmod._get_replicated_draft_pools, bmod._get_native_replicated_draft_pools
    mamba = kvi.MambaSpec(block_size=16, shapes=((32, 16),), dtypes=(torch.bfloat16,))
    full = kvc.FullAttentionSpec(head_size=32, dcp_sharded=False, **_BASE)
    swa = kvc.SlidingWindowSpec(head_size=32, sliding_window=64, **_BASE)
    lg = lambda k, s, ls=None: _grp({k: s}, True, ls)
    m_act, m_emp, s_act, d_act, d_emp = (
        lg("l", mamba),
        lg("l", mamba, []),
        lg("s", swa),
        lg("d", full),
        lg("d", full, []),
    )
    assert fn_l([m_act, d_act]) == [[m_act], [d_act]]
    assert all(fn_l(gs) is None for gs in ([m_act, d_emp], [m_emp, d_act], [m_emp, s_act, d_act]))
    if vllm_version_is("0.34.0"):
        return

    attn = kvi.AttentionSpec(head_size=16, dcp_sharded=False, **_BASE)
    dcp = kvi.AttentionSpec(head_size=16, dcp_sharded=True, **_BASE)
    mla = kvi.MLAAttentionSpec(head_size=576, dcp_sharded=False, **_BASE)
    mc, fc = stm.MambaManager.config(), stm.FullAttentionManager.config()
    sc, cc = (
        stm.SlidingWindowManager.config(sliding_window=64),
        stm.ChunkedLocalAttentionManager.config(attention_chunk_size=64),
    )
    ng = lambda k, s, c, ls=None: _grp({k: s}, False, ls, c)
    mg, mg_e, sg, cg = ng("l0", mamba, mc), ng("l0", mamba, mc, []), ng("s", attn, sc), ng("c", attn, cc)
    mlg, dpg, drg, drg_e = ng("m", mla, fc), ng("d", dcp, fc), ng("dr", attn, fc), ng("dr", attn, fc, [])
    assert all(fn_n(gs) is None for gs in ([mg, sg], [mg, cg], [mg, drg_e], [mg_e, drg], [mg_e, sg, drg]))
    assert fn_n([mg, sg, mlg, dpg, drg]) == [[mg, sg, mlg, dpg], [drg]]
    rt, built_cfg, def_b = _vcfg(model_type="qwen3_next"), NS(kv_cache_groups=[mlg]), Mock()
    def_b.return_value = built_cfg
    monkeypatch.setattr(kvp.DefaultKVCacheConfigBuilder, "_get_pool_bytes_per_block", Mock(return_value=5120))
    monkeypatch.setattr(kvp.DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", def_b)
    monkeypatch.setattr(bmod, "plan_layerwise_cache_reuse", lambda *_a: None)
    b = bmod.AscendKVCacheConfigBuilder()
    assert b._get_pool_bytes_per_block(rt, [mlg]) == 5120
    assert b.get_kv_cache_config_from_groups(rt, [mlg], 8) is built_cfg and built_cfg.kv_transfer_config is None
    def_b.assert_called_once_with(rt, [mlg], 8)


def test_real_get_kv_cache_config_from_groups_mixed_page_lbhnc_overlay() -> None:
    """Verify real mixed-page LBHNC planning across release patch and native main."""
    mla, idx = kvi.MLAAttentionSpec(head_size=128, **_BASE), akvi.AscendSFAIndexerCacheSpec(head_size=32, **_BASE)
    mixed, v034 = {"l0.mla": mla, "l0.idx": idx, "l1.mla": mla, "l1.idx": idx}, vllm_version_is("0.34.0")
    if v034:
        pkl.apply_kv_cache_layout_patch()
        assert kvp.validate_kv_cache_layout is pkl.validate_kv_cache_layout_for_mixed_pages
        swa: Any = kvc.SlidingWindowSpec(head_size=64, sliding_window=64, **_BASE)
        fc = sc = None
    else:
        assert pkl.apply_kv_cache_layout_patch() is False
        assert kvp.validate_kv_cache_layout is not pkl.validate_kv_cache_layout_for_mixed_pages
        swa = kvi.AttentionSpec(head_size=64, **_BASE)
        fc, sc = stm.FullAttentionManager.config(), stm.SlidingWindowManager.config(sliding_window=64)
    g_mixed, s2 = _grp(mixed, v034, mcfg=fc), _grp({"s0": swa, "s1": swa}, v034, mcfg=sc)
    s3 = _grp({"s0": swa, "s1": swa, "s2": swa}, v034, mcfg=sc)
    assert (mla.page_size_bytes, idx.page_size_bytes, swa.page_size_bytes) == (4096, 1024, 4096)

    nb, mp, ip, sp = 4, mla.page_size_bytes, idx.page_size_bytes, swa.page_size_bytes
    bpb, get_cfg = 2 * mp + 2 * ip, kvp.get_kv_cache_config_from_groups
    lbhnc = get_cfg(_vcfg(Layout.LBHNC), [g_mixed, s2], nb * bpb if v034 else nb)
    assert lbhnc.num_blocks == nb and lbhnc.kv_cache_tensors == [
        kvi.KVCacheTensor(nb * bpb, ["l0.mla", "l1.mla"], nb * mp, mp, 0),
        kvi.KVCacheTensor(nb * bpb, ["l0.idx", "l1.idx"], nb * ip, ip, 2 * nb * mp),
        kvi.KVCacheTensor(nb * bpb, ["s0", "s1"], nb * sp, sp, 0),
    ]
    via = bmod.AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(_vcfg(Layout.LBHNC), [g_mixed, s2], nb)
    assert via.num_blocks == nb and via.kv_cache_tensors == lbhnc.kv_cache_tensors
    s3_b = nb * (3 * sp) if v034 else nb
    with pytest.raises(ValueError, match=r"LBHNC.*\[1024, 4096\]"):
        get_cfg(_vcfg(Layout.LBHNC), [g_mixed, s3], s3_b)
    blhnc = get_cfg(_vcfg(Layout.BLHNC), [g_mixed, s3], s3_b)
    assert blhnc.num_blocks == nb and all(t.block_stride == 3 * sp for t in blhnc.kv_cache_tensors)
