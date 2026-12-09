# SPDX-License-Identifier: Apache-2.0
import contextlib
import copy
import importlib.util
import subprocess
import sys
import types
from types import SimpleNamespace as ns
from typing import Any
from unittest.mock import MagicMock

from pydantic import TypeAdapter, ValidationError
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _pool_bytes_per_block_from_builder
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as ct
from vllm_ascend import ascend_config as acfg_mod
from vllm_ascend.core import kv_cache_interface as kci
from vllm_ascend.core import selected_kv_config as skv_cfg
from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    LegacyMambaSpec,
    legacy_group_view,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_config_builder import (
    AscendKVCacheConfigBuilder,
    KVCacheBackingGeometry,
    describe_kv_cache_backing_geometry,
)
from vllm_ascend.device import device_config as dev_cfg_mod
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.kv_transfer import selected_kv_prefill as skv_pkg
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as asc
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer as lkt
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as pw
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import (
    sparse_column_layout as scl,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import OmittedColumns
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan, runtime
from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_config, paired_sfa_pool_bytes
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker import worker as worker_mod

R, np, torch, vc, ml = ct.raises, ct.np, ct.torch, ct.make_vllm_config, ct.ml
_a64, _ab, _z = (lambda v: np.array(v, np.int64)), (lambda v: np.array(v, np.bool_)), torch.zeros
_m, _i, _sfa, _dsa = ct.mla_spec, ct.idx_spec, ct.make_sfa_impl, ct.make_dsa_impl
RM, RI, RP = scl.SparseColumnRole.SPARSE_MAIN, scl.SparseColumnRole.SPARSE_INDEXER, scl.SparseColumnRole.PASSTHROUGH


def _lay(nb, nl, kv_c, bld, sfc, ag_ls, kbs, g2l, g_fn, reused, blds, **kw):
    hf = kw.pop("hf", ns(index_topk=2048))
    rn = ns(vllm_config=vc(**{"model_config.hf_text_config": hf}), compilation_config=ns(static_forward_context=sfc))
    rn.attn_groups = [[ns(layer_names=ag_ls, kernel_block_size=128, kv_cache_group_id=0)]]
    rn.kernel_block_sizes = kbs
    w = ct.make_worker_stub(nb, nl, None, kv_caches=kv_c, **kw)
    w.__dict__.update(_extract_physical_layer_index=lambda n: int(n.split(".")[2]), _global_to_local_layer=g2l)
    w._groups_for_layerwise_transfer, w.kv_recv_thread = g_fn, ct.make_recv_thread(bld, group_builders=blds)
    w._layerwise_reuse_layout = ns(has_layer_reuse=True, draft_entry_names=(), reused_cache_names=reused)
    return rn, w


def test_selected_kv_config_validation_and_worker_routing(monkeypatch):
    py = "import sys, vllm_ascend.core.selected_kv_config; assert not any('kv_transfer' in k for k in sys.modules)"
    subprocess.run([sys.executable, "-c", py], check=True)
    val_cfg, off = TypeAdapter(skv_cfg.SelectedKVConfig).validate_python, skv_cfg.SelectedKVConfig()
    assert (off.enabled, off.max_query_ratio, off.min_history_tokens) == (False, None, None)
    assert val_cfg(None) == off and val_cfg({"enabled": False}) == off
    off.validate_deployment(vc(model_config=None))
    for inp, exp in (
        (0.2, (0.2, 32768)),
        ({"enabled": True}, (0.015, 32768)),
        ({"min_history_tokens": 65536}, (0.015, 65536)),
    ):
        c = val_cfg(inp)
        assert (c.enabled, c.max_query_ratio, c.min_history_tokens) == (True, *exp)
    c_def = val_cfg({"enabled": True})
    bads: tuple[Any, ...] = (
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        True,
        "0.015",
        {"unknown_key": 1},
        {"min_history_tokens": -1},
        {"enabled": False, "max_query_ratio": 0.1},
        {"enabled": False, "min_history_tokens": 0},
    )
    for bad in (*bads, {"min_history_tokens": 1048577}, {"min_history_tokens": True}, {"max_query_ratio": True}):
        R(ValidationError, None, val_cfg, bad)

    ex = dict(backend="memcache", use_layerwise=True, load_async=False, layerwise_num_shared_buffers=2)
    _mc = lambda cs: ns(
        kv_role="kv_producer", kv_connector="MultiConnector", kv_connector_extra_config={"connectors": cs}
    )
    for sn in ("AscendStoreConnector", "MooncakeConnectorStoreV1"):
        cfg_mc = vc(additional_config={"selected_kv_config": {"enabled": True}})
        cfg_mc.kv_transfer_config = _mc(
            [{"kv_connector": sn, "kv_role": "kv_producer", "kv_connector_extra_config": ex}]
        )
        c_def.validate_deployment(cfg_mc)
        assert skv_cfg.selected_kv_enabled(ns(selected_kv_config=c_def)) is True
        assert not skv_cfg.selected_kv_enabled(ns(selected_kv_config=off)) and not skv_cfg.selected_kv_enabled(None)

    cfg_two, bcs = vc(), ("AscendStoreConnector", "MooncakeConnectorStoreV1")
    cfg_two.kv_transfer_config = _mc(
        [{"kv_connector": s, "kv_connector_extra_config": {"backend": "memcache"}} for s in bcs]
    )
    R(ValueError, "GVA MemCache", c_def.validate_deployment, cfg_two)
    for dt in ("auto", "bfloat16", "float16", "int8", "fp8", "fp8_e4m3"):
        c_def.validate_deployment(vc(**{"cache_config.cache_dtype": dt}))
    bad_vc = (
        ({"model_config.enforce_eager": False}, "enforce_eager=True"),
        ({"model_config.enable_sleep_mode": True}, "enforce_eager=True"),
        ({"parallel_config.pipeline_parallel_size": 2}, "PP=1, PCP=1, DCP=1"),
        ({"parallel_config.prefill_context_parallel_size": 2}, "PP=1, PCP=1, DCP=1"),
        ({"parallel_config.decode_context_parallel_size": 2}, "PP=1, PCP=1, DCP=1"),
        ({"parallel_config.enable_dbo": True}, "PP=1, PCP=1, DCP=1"),
        ({"cache_config.cache_dtype": "float32"}, "cache_dtype="),
        ({"attention_config.hisparse_config": object()}, "enforce_eager=True"),
        ({"speculative_config": object()}, "enforce_eager=True"),
        (
            {"scheduler_config.max_num_batched_tokens": skv_cfg.SELECTED_KV_MAX_BATCHED_TOKENS + 1},
            "max_num_batched_tokens",
        ),
        ({"scheduler_config.max_num_seqs": 0}, "max_num_batched_tokens"),
        (
            {
                "scheduler_config.max_num_seqs": max(
                    skv_cfg.SELECTED_KV_MAX_BATCHED_TOKENS, skv_cfg.SELECTED_KV_MAX_REQUESTS
                )
                + 1
            },
            "max_num_batched_tokens",
        ),
    )
    for ovr, pat in bad_vc:
        R(ValueError, pat, c_def.validate_deployment, vc(**ovr))
    cfg_la = vc()
    cfg_la.kv_transfer_config.kv_connector_extra_config["load_async"] = True
    R(ValueError, "GVA MemCache", c_def.validate_deployment, cfg_la)
    for asc_kw in (
        {"enable_kv_nz": True},
        {"kvpp_config": ns(size=2)},
        {"sparse_kv_offload_config": ns(enabled=True)},
        {"xlite_graph_config": ns(enabled=True)},
    ):
        R(ValueError, "enforce_eager=True", c_def.validate_deployment, vc(), ns(**asc_kw))

    monkeypatch.setattr(acfg_mod, "_ASCEND_CONFIG", ns(selected_kv_config=c_def))
    monkeypatch.setattr(pw.LayerwiseKVPoolWorker, "__init__", lambda self, _vc, ul, _kc=None: setattr(self, "_ul", ul))
    ws = asc.create_kv_pool_worker(cfg_mc, True, None)
    assert asc.LayerwiseKVPoolWorker is pw.LayerwiseKVPoolWorker and isinstance(ws, pw.LayerwiseKVPoolWorker) and ws._ul


def test_ascend_config_selected_kv_entrypoint(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(acfg_mod, "validate_expert_offload_config", lambda *_a, **_kw: None)

    def _mk(sel_cfg, **ovr):
        c = vc(additional_config={"selected_kv_config": sel_cfg} if sel_cfg is not None else {}, **ovr)
        c.parallel_config.world_size, c.parallel_config.enable_ep, c.model_config.hf_config = 1, False, None
        return c

    acfg_mod.clear_ascend_config()
    try:
        asc_ok = acfg_mod.init_ascend_config(_mk({"enabled": True, "max_query_ratio": 0.2}))
        assert asc_ok.selected_kv_config.enabled and asc_ok.selected_kv_config.max_query_ratio == 0.2
        acfg_mod.clear_ascend_config()
        bad_c = _mk({"enabled": True}, **{"model_config.enforce_eager": False})
        R(ValueError, "enforce_eager=True", acfg_mod.init_ascend_config, bad_c)
    finally:
        acfg_mod.clear_ascend_config()

    def _no_find_spec(*_a, **_kw):
        raise AssertionError("find_spec must not be called")

    monkeypatch.setattr(importlib.util, "find_spec", _no_find_spec)
    pkg = tmp_path / "memcache_hybrid"
    (pkg / "lib").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    hybm_so = pkg / "lib" / "libmf_hybm_core.so"
    hybm_so.write_text("")
    m_unrel, m_mh = types.ModuleType("unrelated_pkg"), types.ModuleType("memcache_hybrid")
    m_unrel.__file__, m_mh.__file__ = str(tmp_path / "unrelated.so"), str(pkg / "__init__.py")
    m_plain = types.ModuleType("fake_plain_store")
    m_ref: Any = types.ModuleType("fake_ref_store")
    m_ref.mh = m_mh
    for k, v in (
        ("unrelated_pkg", m_unrel),
        ("memcache_hybrid", m_mh),
        ("fake_plain_store", m_plain),
        ("fake_ref_store", m_ref),
    ):
        monkeypatch.setitem(sys.modules, k, v)
    R(RuntimeError, "MemcacheBackend", scl.hybm_candidate_paths, ns(m_store=None))
    assert scl.hybm_candidate_paths(ns(m_store=ns(store=type("Plain", (), {"__module__": "fake_plain_store"})()))) == []
    cand = scl.hybm_candidate_paths(ns(m_store=ns(store=type("Ref", (), {"__module__": "fake_ref_store"})())))
    assert str(hybm_so) in cand and all("unrelated" not in p for p in cand)

    mf_so = tmp_path / "memfabric_hybrid" / "lib" / "libmf_hybm_core.so"
    mf_so.parent.mkdir(parents=True)
    mf_so.write_text("")
    m_pymmc = types.ModuleType("_pymmc")
    m_pymmc.__file__ = str(pkg / "_pymmc.so")
    monkeypatch.setitem(sys.modules, "_pymmc", m_pymmc)
    cand_pymmc = scl.hybm_candidate_paths(
        ns(m_store=ns(store=type("DistributedObjectStore", (), {"__module__": "_pymmc"})()))
    )
    assert str(mf_so.resolve()) in cand_pymmc and "libmf_hybm_core.so" in cand_pymmc


def test_sparse_column_layout_sfa_and_dsv4_discovery():
    """Verify sparse column role classification, TopK ownership, and discovery."""
    register_all_kvcache_specs(None)
    kci.register_ascend_kv_cache_specs()

    nb, pr_k, rb_m, sc = 6, 128, 528, 4
    dp, ds_pad, i8, f32 = nb * sc, pr_k * (rb_m + 64), torch.int8, torch.float32
    main_sp, idx_sfa = (
        _m(512, rb_m, i8, cache_sparse_sfa_c8=True),
        _i(512, 128, i8, scale_dim=1, scale_dtype=torch.float16),
    )
    tail_sp, mamba_sp = ct.tail_spec(), ct.mamba_spec(512)
    m_ns, i_ns = [ml(0), ml(1)], [ml(0, "indexer.k_cache"), ml(1, "indexer.k_cache")]
    t_ns, mb_ns = [ml(0, "indexer.tail_cache"), ml(1, "indexer.tail_cache")], ["model.layers.2.linear_attn.mamba_state"]
    ex_g = (KVCacheGroupSpec(t_ns, tail_sp), KVCacheGroupSpec(mb_ns, mamba_sp))
    kcfg_sfa = ct.make_kcfg(nb, {**{n: main_sp for n in m_ns}, **{n: idx_sfa for n in i_ns}}, 512, ex_g)
    m_vs = [torch.as_strided(_z(dp, ds_pad, dtype=i8), (dp, pr_k, 1, rb_m), (ds_pad, rb_m, rb_m, 1)) for _ in range(2)]
    i_vs = [_z(nb, 512, 1, 130, dtype=i8) for _ in range(2)]
    kv_c = {**{m_ns[i]: m_vs[i] for i in (0, 1)}, **{i_ns[i]: i_vs[i] for i in (0, 1)}}
    kv_c |= {n: _z(nb, 2, 128, dtype=f32) for n in t_ns} | {mb_ns[0]: (_z(nb, 2, 4, dtype=f32),)}
    addrs = [a for i in (0, 1) for a in ([m_vs[i].data_ptr() + s * ds_pad for s in range(sc)] + [i_vs[i].data_ptr()])]
    s_l, s_st = ([pr_k * rb_m] * sc + [512 * 130]) * 2, ([sc * ds_pad] * sc + [512 * 130]) * 2
    bld0, buf_s = ct.make_bld(s_l, addrs, [0, 5, 10], s_st, 4096), _z(4, 2048, dtype=torch.int32)
    sfc_s = {
        m_ns[0]: ns(impl=_sfa(topk_width=2051, topk_buf=buf_s)),
        m_ns[1]: ns(impl=_sfa(skip_topk=True, topk_width=2051, topk_buf=buf_s)),
    }
    sfc_s |= {n: ns(impl=object()) for n in (*i_ns, *t_ns, *mb_ns)}
    wk = dict(num_groups=3, sched_block_size=512, cacheable_group_ids={0, 1, 2}, hf=ns(index_topk=2048, index_kpool=4))
    g_fn = lambda lid: [(0, lid), (1, lid)] if lid < 2 else [(2, 0)]
    blds_s = [bld0, object(), object()]
    rn_sfa, w_sfa = _lay(
        nb, 3, kv_c, bld0, sfc_s, m_ns + i_ns, [128, 1, 512], {0: 0, 1: 1, 2: 2}, g_fn, (m_ns[1],), blds_s, **wk
    )
    m_ent, owners, topk_w = plan.discover_selected_main_entries(rn_sfa, w_sfa, kcfg_sfa)
    assert len(m_ent) == 1 and m_ent[0].layer_name == m_ns[1] and topk_w == 2051 and owners == {m_ns[1]: m_ns[0]}
    assert (m_ent[0].tokens_per_row, m_ent[0].page_rows, m_ent[0].block_scale) == (1, 128, 4)
    assert scl.build_role_col_masks(bld0, m_ent)[1].tolist() == [True, True, True, True, False]

    w_sfa._layerwise_reuse_layout = ns(has_layer_reuse=True, draft_entry_names=(), reused_cache_names=tuple(m_ns))
    _cls = scl.classify_kv_cache_spec_role
    assert [d.role for d in scl.discover_layer_sparse_columns(w_sfa, kcfg_sfa)] == [RM, RI] * 2
    assert _cls(t_ns[0], tail_sp, phys_layer=0, sparse_indexer_phys_layers=frozenset({0})) == RP
    assert _cls(mb_ns[0], mamba_sp, phys_layer=2, sparse_indexer_phys_layers=frozenset({0})) == RP

    c4_pr, c4_rb, f8, d4_kw = 32, 608, torch.float8_e4m3fn, dict(tokens_per_state=4, model_version="deepseek_v4")
    c4_m, c4_i = _m(128, c4_rb, f8, **d4_kw), _m(128, 128, f8, scale_dim=1, scale_dtype=f32, **d4_kw)
    swa_s, cmp_s = (
        ct.swa_spec(32, c4_rb, f8, 128, model_version="deepseek_v4"),
        ct.swa_spec(2, 2048, f32, 8, page_size_padded=32 * 608),
    )
    l_m, l_i, l_s, l_c = ml(2), ml(2, "indexer.k_cache"), ml(2, "swa_cache"), ml(2, "compressor.state_cache")
    l_128m, l_128s = ml(3), ml(3, "swa_cache")
    dsv4_sp = {
        l_m: c4_m,
        l_i: c4_i,
        l_s: swa_s,
        l_c: cmp_s,
        l_128m: _m(128, c4_rb, f8, tokens_per_state=128, model_version="deepseek_v4"),
        l_128s: swa_s,
    }
    for nm, lid, re in ((l_m, 2, RM), (l_i, 2, RI), (l_s, 2, RP), (l_c, 2, RP), (l_128m, 3, RP), (l_128s, 3, RP)):
        assert _cls(nm, dsv4_sp[nm], phys_layer=lid, sparse_indexer_phys_layers=frozenset({2})) == re

    d4_t = ((l_m, c4_pr, c4_rb, f8), (l_i, c4_pr, 132, torch.uint8), (l_s, 32, c4_rb, f8), (l_c, 2, 2048, f32))
    dsv4_kv = {
        nm: _z(nb, r, 1, rb, dtype=dt) for nm, r, rb, dt in (*d4_t, (l_128m, 1, c4_rb, f8), (l_128s, 32, c4_rb, f8))
    }
    dsv4_bld = ct.make_bld(
        [t.numel() * t.element_size() // nb for t in dsv4_kv.values()],
        [t.data_ptr() for t in dsv4_kv.values()],
        [0, 4, 6],
    )
    dsa_buf = _z(4, 2048, dtype=torch.int32)
    dsa_ok, dsa_foll = _dsa(topk_buf=dsa_buf), _dsa(skip_topk=True, topk_buf=dsa_buf)
    sp_ok = dsa_ok.sparse_kv_spec()
    assert isinstance(sp_ok, scl.SparseImplSpec) and not sp_ok.reuses_prev_topk and sp_ok.use_index_cache
    assert dsa_foll.sparse_kv_spec().reuses_prev_topk
    tw_cs = (
        ({"index_topk": None, "hf_index_topk": None, "hf_text_index_topk": 1536, "swa_prefix": ml(2, "swa")}, 1536),
        ({"index_topk": 1024, "hf_index_topk": None, "k_cache_prefix": l_i}, 1024),
        ({"index_topk": None, "topk_tokens": 512, "hf_index_topk": None}, 512),
    )
    for kw, ew in tw_cs:
        assert _dsa(**kw).sparse_kv_spec().topk_width == ew
    nil_cs: tuple[dict[str, Any], ...] = (
        {"compress_ratio": 128},
        {"turboquant": object()},
        {"prefix": "model.layers.2.mtp.self_attn.indexer"},
        {"prefix": "mtp.0.self_attn.indexer"},
        {"swa_prefix": "mtp.0.self_attn.swa"},
        {"k_cache_prefix": "mtp.0.self_attn.indexer.k_cache"},
    )
    for kw in nil_cs:
        assert _dsa(**kw).sparse_kv_spec() is None

    l_foll, resolve_owners = ml(4), scl.resolve_sparse_topk_owners
    assert resolve_owners({l_m: ns(impl=dsa_ok), l_foll: ns(impl=dsa_foll)}, [l_m, l_foll]) == (
        {l_m: l_m, l_foll: l_m},
        2048,
    )
    bad_f = _dsa(skip_topk=True, topk_buf=_z(4, 2048, dtype=torch.int32))
    R(
        ValueError,
        "share topk_indices_buffer",
        resolve_owners,
        {l_m: ns(impl=dsa_ok), l_foll: ns(impl=bad_f)},
        [l_m, l_foll],
    )

    sfc_d4 = {
        l_m: ns(impl=dsa_ok),
        l_128m: ns(impl=_dsa(compress_ratio=128)),
        **{k: ns(impl=object()) for k in (l_i, l_s, l_c, l_128s)},
    }
    rn_dsv4, w_dsv4 = _lay(
        nb, 2, dsv4_kv, dsv4_bld, sfc_d4, list(dsv4_sp), [128], {2: 0, 3: 1}, lambda lid: [(0, lid)], (l_m,), [dsv4_bld]
    )
    dsv4_kcfg = ct.make_kcfg(nb, dsv4_sp)
    de, down, dtw = plan.discover_selected_main_entries(rn_dsv4, w_dsv4, dsv4_kcfg)
    assert len(de) == 1 and de[0].layer_name == l_m and (de[0].tokens_per_row, de[0].page_rows) == (4, 32)
    assert de[0].sched_block_tokens == 128 and down == {l_m: l_m} and dtw == 2048
    assert scl.build_role_col_masks(dsv4_bld, de)[0].tolist() == [True, False, False, False]

    w_dsv4.kv_caches = {**dsv4_kv, l_m: [dsv4_kv[l_m]]}
    assert len(plan.discover_selected_main_entries(rn_dsv4, w_dsv4, dsv4_kcfg)[0]) == 1
    w_dsv4.kv_caches = {**dsv4_kv, l_m: (dsv4_kv[l_m], torch.empty(0, dtype=f8))}
    nope_e = plan.discover_selected_main_entries(rn_dsv4, w_dsv4, dsv4_kcfg)[0]
    assert len(nope_e) == 1 and len(nope_e[0].caches) == 1
    for attr, val in (("pcp_size", 2), ("use_kvpp", True)):
        wb = copy.copy(w_dsv4)
        setattr(wb, attr, val)
        R(ValueError, "synchronous GVA", scl.discover_layer_sparse_columns, wb, dsv4_kcfg)
    R(ValueError, "requires an earlier TopK owner", resolve_owners, {m_ns[1]: ns(impl=_sfa(skip_topk=True))}, [m_ns[1]])
    w_bad = copy.copy(w_sfa)
    w_bad.external_slot_release_waiter = lambda *_a: None
    R(ValueError, "external slot waiters", plan.discover_selected_main_entries, rn_sfa, w_bad, kcfg_sfa)


def test_selected_kv_workspace_budget_sfa_and_dsv4(patched_npu_env, monkeypatch):
    """Verify workspace memory reservation and budget validation for SFA and DSV4."""
    register_all_kvcache_specs(None)
    kci.register_ascend_kv_cache_specs()
    res, mp = plan.reserve_selected_kv_workspace, monkeypatch.setattr
    mp(
        current_platform,
        "get_kv_cache_config_builder_cls",
        lambda _vc: "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder",
    )

    sp1 = plan.SelectedWorkspaceSpec.from_bounds(64, 4, 4096, topk_width=2048, page_rows=128, tokens_per_row=1)
    sp4 = plan.SelectedWorkspaceSpec.from_bounds(64, 4, 4096, topk_width=2048, page_rows=32, tokens_per_row=4)
    assert sp1.union_capacity == 4096 and sp4.union_capacity == 1024 and sp4.fixed_bytes < sp1.fixed_bytes

    sel_on = TypeAdapter(skv_cfg.SelectedKVConfig).validate_python({"enabled": True})
    mp(torch.npu, "is_available", lambda: True, raising=False)
    mp(ct.ascend_utils, "enable_custom_op", lambda: True, raising=False)
    mp(dev_cfg_mod, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    w_a2 = ns(
        vllm_config=vc(),
        cache_config=vc().cache_config,
        model_runner=ns(device="cpu"),
        available_kv_cache_memory_bytes=1 << 30,
        ascend_config=ns(selected_kv_config=sel_on),
    )
    R(ValueError, "A3 build", res, w_a2)
    mp(dev_cfg_mod, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    mp(torch.npu, "is_available", lambda: False, raising=False)

    def _dsa_bw(sp, sfc, av=4 << 30, tw=2048, **o):
        h = {
            "model_config.hf_config": ns(model_type="glm_moe_dsa"),
            "model_config.hf_text_config": ns(model_type="glm_moe_dsa", index_topk=tw),
        }
        return ct.make_bw(sp, sfc, sel_on, av, **(h | o))

    sfa_l = [ml(i) for i in range(4)]
    sfa_sp = {n: _m(128, 656, torch.int8, cache_sparse_sfa_c8=True) for n in sfa_l}
    sfa_sfc = {n: ns(impl=_sfa(skip_topk=(i > 0))) for i, n in enumerate(sfa_l)}
    sfa_vc, sfa_rn, sfa_w = _dsa_bw(sfa_sp, sfa_sfc)
    exp_fb = plan.SelectedWorkspaceSpec.from_bounds(32, 4, 16384, topk_width=2048).fixed_bytes
    sfa_avail = res(sfa_w)
    assert sfa_avail < (4 << 30) and sfa_rn.selected_kv_budget.fixed_bytes == exp_fb
    b_probe = AscendKVCacheConfigBuilder()
    sfa_grps = b_probe.get_kv_cache_groups(sfa_vc, plan._builder_layer_inputs(sfa_sp))
    assert sfa_rn.selected_kv_budget.native_page_bytes >= _pool_bytes_per_block_from_builder(b_probe, sfa_vc, sfa_grps)

    is_034 = vllm_version_is("0.34.0")
    raw_in = plan._builder_layer_inputs(sfa_sp)
    assert (raw_in == sfa_sp if is_034 else set(raw_in) == set(sfa_sp)) and raw_in is not sfa_sp
    with monkeypatch.context() as mp_v:
        mp_v.setattr(plan, "vllm_version_is", lambda _v: False)
        lcfgs = {n: ns(spec=sp, is_draft=False) for n, sp in sfa_sp.items()} if is_034 else raw_in
        assert (cfg_in := plan._builder_layer_inputs(sfa_sp, lcfgs)) == lcfgs and cfg_in is not lcfgs
        seen_in: list[dict[str, Any]] = []

        class _MainBranchBuilder(AscendKVCacheConfigBuilder):
            def get_kv_cache_groups(self, vc_arg, layer_in, **kw):
                seen_in.append(layer_in)
                fwd = {k: v.spec for k, v in layer_in.items()} if is_034 else layer_in
                return b_probe.get_kv_cache_groups(vc_arg, fwd, **kw)

        mp_v.setattr(plan, "get_kv_cache_config_builder", lambda _vc: _MainBranchBuilder())
        w_main = copy.copy(sfa_w)
        w_main.get_kv_cache_layer_configs = lambda: lcfgs
        w_main.get_kv_cache_spec = MagicMock(side_effect=AssertionError("0.34.0 spec path"))
        assert res(w_main) == sfa_avail and len(seen_in) == 2 and all(v == lcfgs for v in seen_in)

    dsv4_l = [ml(i) for i in range(2)]
    dsv4_sp = {n: _m(128, 608, torch.float8_e4m3fn, tokens_per_state=4, model_version="deepseek_v4") for n in dsv4_l}
    dsv4_hf = ns(model_type="deepseek_v4", num_hidden_layers=2, compress_ratios=[4, 4], index_topk=2048)
    d4_o = {
        "model_config.hf_config": dsv4_hf,
        "model_config.hf_text_config": dsv4_hf,
        "cache_config.cache_dtype": "fp8",
    }
    d4_o |= {"model_config.get_num_layers": lambda _p=None: 2, "model_config.get_total_num_hidden_layers": lambda: 2}
    _, dsv4_rn, dsv4_w = ct.make_bw(dsv4_sp, {n: ns(impl=_dsa()) for n in dsv4_l}, sel_on, **d4_o)
    assert res(dsv4_w) < (4 << 30) and dsv4_rn.selected_kv_budget.native_padding_bytes >= plan.NATIVE_ALIGNMENT

    _, s256_rn, s256_w = _dsa_bw({n: _m(256, 656, torch.int8, cache_sparse_sfa_c8=True) for n in sfa_l}, sfa_sfc)
    res(s256_w)
    kbs_l = ml(0)
    kbs_o = {
        "model_config.max_model_len": 1024,
        "scheduler_config.max_num_batched_tokens": 1,
        "scheduler_config.max_num_seqs": 1,
    }
    kbs_sfc = {kbs_l: ns(impl=_sfa(topk_width=128), backend=ns(get_supported_kernel_block_sizes=lambda _s: [128]))}
    _, kbs_rn, kbs_w = _dsa_bw({kbs_l: _m(384, 656, torch.int8, cache_sparse_sfa_c8=True)}, kbs_sfc, tw=128, **kbs_o)
    kbs_rn.attn_groups = []
    res(kbs_w)

    rk32 = dict(max_num_batched_tokens=32, max_num_seqs=4, max_model_len=16384)
    rk1 = dict(max_num_batched_tokens=1, max_num_seqs=1, max_model_len=1024, max_topk_width=128)
    for rn_c, nl_c, wk_c, ln_c, pr_c, sc_c, nb_p, rb_c, rk_c, cap_c, ek in (
        (dsv4_rn, 2, {}, dsv4_l[0], 32, 4, 8, 608, rk32, None, {"tokens_per_row": 4}),
        (s256_rn, 4, {"sched_block_size": 256}, sfa_l[0], 256, 1, 8, 656, rk32, None, {}),
        (kbs_rn, 1, {"sched_block_size": 384}, kbs_l, 128, 3, 24, 656, rk1, 128, {}),
    ):
        ent = ct.entry(ln_c, pr_c, sc_c, (_z(nb_p, pr_c, 1, rb_c, dtype=torch.int8),), (0,), (rb_c,), **ek)
        rt_c = ct.make_rt(ct.make_worker_stub(8, nl_c, None, **wk_c), [ent], **rk_c)
        assert cap_c is None or rt_c.capacity == cap_c
        ct.assert_rt_fixed_bytes_eq(rn_c, rt_c)
        rt_c.close()

    mp(torch.npu, "is_available", lambda: True, raising=False)
    mp(ct.ascend_utils, "enable_custom_op", lambda: False, raising=False)
    R(ValueError, "custom ops", res, sfa_w)
    mp(torch.npu, "is_available", lambda: False, raising=False)
    mp(ct.ascend_utils, "enable_custom_op", lambda: True, raising=False)

    mg_m, mg_i = ml(0), "model.layers.1.linear_attn.mamba_state"
    mg_sp = {mg_m: _m(128, 656, torch.int8, cache_sparse_sfa_c8=True), mg_i: ct.mamba_spec(128)}
    mg_vc, mg_rn, _ = _dsa_bw(
        mg_sp, {mg_m: ns(impl=_sfa()), mg_i: ns(impl=object())}, **{"cache_config.kv_cache_memory_bytes": 1 << 30}
    )
    mg_rn.__dict__.update(device="cpu", model_memory_usage=64 << 20, use_sparse=True, use_compress=False)
    mg_rn.supports_standardized_shared_kv_backing, mg_rn.profile_run = False, lambda **_k: None
    mg_vc.compilation_config.static_forward_context = mg_rn.compilation_config.static_forward_context
    npu_w: Any = object.__new__(worker_mod.NPUWorker)
    npu_d = dict(vllm_config=mg_vc, cache_config=mg_vc.cache_config, parallel_config=mg_vc.parallel_config)
    npu_d |= dict(model_config=mg_vc.model_config, model_runner=mg_rn, ascend_config=ns(selected_kv_config=sel_on))
    npu_d |= dict(device=torch.device("cpu"), init_snapshot=ns(free_memory=4 << 30), requested_memory=2 << 30)
    npu_w.__dict__.update(
        npu_d,
        get_kv_cache_spec=lambda: mg_sp,
        get_kv_cache_layer_configs=lambda: plan._builder_layer_inputs(mg_sp),
        _apply_kvoffload=None,
    )
    npu_w._apply_kv_offload_decode_memory_constraints = npu_w._apply_kvpp_memory_budget = lambda x: x
    call_order: list[str] = []
    orig_scale = worker_mod.NPUWorker._scale_kv_cache_memory_for_multi_group

    def _rec_scale(s, m):
        call_order.append("scale")
        return orig_scale(s, m)

    def _rec_res(w, b=None):
        call_order.append("reserve")
        return res(w, b)

    mp(worker_mod, "maybe_apply_startup_plan", lambda _w: None)
    mp(worker_mod, "get_ascend_config", lambda: ns(selected_kv_config=sel_on))
    mp(worker_mod.NPUWorker, "_scale_kv_cache_memory_for_multi_group", _rec_scale)
    mp(skv_pkg, "reserve_selected_kv_workspace", _rec_res)
    avail_ex = npu_w.determine_available_memory()
    assert call_order == ["reserve", "scale"]
    mg_g = b_probe.get_kv_cache_groups(mg_vc, plan._builder_layer_inputs(mg_sp))
    nb_mg, mg_b = avail_ex // _pool_bytes_per_block_from_builder(b_probe, mg_vc, mg_g), mg_rn.selected_kv_budget
    mg_b.validate(nb_mg, nb_mg * sum(s.page_size_bytes for s in mg_sp.values()))
    R(ValueError, "physical memory budget", mg_b.validate, nb_mg, mg_b.available_bytes)

    ns_m, ns_i = ml(0), ml(0, "indexer.k_cache")
    ns_ms, ns_ls = (
        _m(128, 656, torch.bfloat16, cache_sparse_sfa_c8=False),
        _i(128, 512, torch.int8, scale_dim=1, scale_dtype=torch.float16),
    )
    ns_vc, ns_rn, ns_w = _dsa_bw({ns_m: ns_ms, ns_i: ns_ls}, {ns_m: ns(impl=_sfa()), ns_i: ns(impl=object())}, 20 << 20)
    ns_vc.cache_config.get_resolved_kv_cache_layout = lambda: ct.KVCacheLayout.BLHNC
    ns_vc.kv_transfer_config.kv_connector_extra_config.pop("layerwise_num_shared_buffers", None)
    with monkeypatch.context() as mp_c:
        grps = [KVCacheGroupSpec([ns_m], ns_ms), KVCacheGroupSpec([ns_i], ns_ls)]
        mp_c.setattr(AscendKVCacheConfigBuilder, "get_kv_cache_groups", lambda _s, _vc, _sp: grps)
        res(ns_w)
        ns_b = ns_rn.selected_kv_budget
        single_max, dual_max = ((20 << 20) - ns_b.native_padding_bytes) // ns_ms.page_size_bytes, ns_b.maximum_blocks
        assert dual_max < (btw := (dual_max + single_max) // 2) <= single_max
        ns_vc.cache_config.num_gpu_blocks_override = btw
        R(ValueError, "exceeds the selected-KV", res, ns_w)
        ns_vc.cache_config.num_gpu_blocks_override = None
        ns_b.validate(dual_max, dual_max * (ns_ms.page_size_bytes + ns_ls.page_size_bytes))

        cw_ns = ct.make_worker_stub(dual_max, 1, None, attach_direct_step_hook=lambda _h: None)
        mp_c.setattr(runtime, "get_kv_transfer_group", lambda: ns(connector_worker=cw_ns))
        pg_sum = ns_ms.page_size_bytes + ns_ls.page_size_bytes
        over_blk = (ns_b.available_bytes - ns_b.fixed_bytes - ns_b.bytes_per_block * dual_max) // pg_sum + 1
        t0, t1 = (
            torch.empty((over_blk, ns_ms.page_size_bytes), dtype=torch.int8),
            torch.empty((over_blk, ns_ls.page_size_bytes), dtype=torch.int8),
        )
        ns_b.validate(dual_max, t0.untyped_storage().nbytes()), ns_b.validate(dual_max, t1.untyped_storage().nbytes())
        st_sfc = {ns_m: ns(impl=_sfa(), kv_cache=(t0,)), ns_i: ns(impl=object(), kv_cache=(t1,))}
        st_rn = ns(device="cpu", vllm_config=ns_vc, ascend_config=ns_w.ascend_config, selected_kv_budget=ns_b)
        st_rn.kv_connector, st_rn.compilation_config = object(), ns(static_forward_context=st_sfc)
        R(
            ValueError,
            "physical memory budget",
            runtime.start_selected_kv,
            st_rn,
            KVCacheConfig(dual_max, [KVCacheTensor(1, [], 0, 1)], []),
        )

    call_order.clear()
    mg_vc.cache_config.kv_cache_memory_bytes = None
    prof_r = ns(
        weights_memory=64 << 20,
        non_kv_cache_memory=64 << 20,
        before_profile=ns(torch_peak=0),
        after_profile=ns(free_memory=2 << 30),
        non_torch_increase=0,
    )
    mp(worker_mod, "memory_profiling", lambda *_a, **_k: contextlib.nullcontext(prof_r))
    mp(worker_mod, "set_current_vllm_config", lambda _c: contextlib.nullcontext())
    mp(torch.npu, "memory_stats", lambda _d: {"allocated_bytes.all.peak": 64 << 20}, raising=False)
    assert npu_w.determine_available_memory() > 0 and call_order == ["reserve", "scale"]
    d4_b = dsv4_rn.selected_kv_budget
    R(ValueError, "exceeds the selected-KV", d4_b.validate, d4_b.maximum_blocks + 1)


def test_paired_sfa_and_shared_backing_geometry_probe(monkeypatch):
    """Verify backing geometry reporting and shared-backing pool probing."""
    register_all_kvcache_specs(None)
    kci.register_ascend_kv_cache_specs()
    monkeypatch.setattr(
        current_platform,
        "get_kv_cache_config_builder_cls",
        lambda _vc: "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder",
    )
    b_probe = AscendKVCacheConfigBuilder()
    p_m, p_i, p_kda = ml(0), ml(0, "indexer.k_cache"), "model.layers.1.linear_attn"
    p_sp = {
        p_m: _m(128, 656, torch.int8, cache_sparse_sfa_c8=True),
        p_i: _i(128, 128, torch.int8, scale_dim=1, scale_dtype=torch.float32, cache_sparse_li_c8=True),
        p_kda: LegacyMambaSpec(
            block_size=128,
            shapes=((3, 32), (4, 8, 8)),
            dtypes=(torch.bfloat16, torch.float32),
            mamba_cache_mode="align",
            page_size_padded=128 * 656,
        ),
    }
    k31_vc = vc(
        **{
            "model_config.hf_config": ns(model_type="kimi_k31"),
            "model_config.hf_text_config": ns(model_type="kimi_linear", index_topk=2048),
        }
    )
    k31_grps = b_probe.get_kv_cache_groups(k31_vc, plan._builder_layer_inputs(p_sp))
    k31_legacy = [legacy_group_view(g) for g in k31_grps]
    k31_direct = paired_sfa_cache_config(k31_vc, k31_legacy, num_blocks=1)
    assert getattr(k31_direct, "uses_shared_backing", False) is True
    k31_cfg = b_probe.get_kv_cache_config_from_groups(k31_vc, k31_grps, num_blocks=1)
    assert getattr(k31_cfg, "uses_shared_backing", False) is True
    non_host_descs = [t for t in k31_cfg.kv_cache_tensors if not t.host_resident]
    exp_bpb = paired_sfa_pool_bytes(k31_legacy)
    assert b_probe.describe_backing_geometry(k31_vc, k31_grps, k31_cfg) == KVCacheBackingGeometry(
        bytes_per_block=exp_bpb,
        fixed_bytes=0,
        alignment_slots=len(non_host_descs) + 2,
    )
    assert plan._probe_pool_geometry(k31_vc, p_sp) == (exp_bpb, (len(non_host_descs) + 2) * plan.NATIVE_ALIGNMENT)

    no_mamba_sp = {
        ml(0): p_sp[p_m],
        ml(0, "indexer.k_cache"): p_sp[p_i],
        ml(1): p_sp[p_m],
        ml(1, "indexer.k_cache"): p_sp[p_i],
    }
    nm_grps = b_probe.get_kv_cache_groups(k31_vc, plan._builder_layer_inputs(no_mamba_sp))
    nm_cfg = b_probe.get_kv_cache_config_from_groups(k31_vc, nm_grps, num_blocks=1)
    assert len([t for t in nm_cfg.kv_cache_tensors if not t.host_resident]) == 2
    assert getattr(nm_cfg, "uses_shared_backing", False) is True
    exp_nm_bpb = 2 * (p_sp[p_m].page_size_bytes + p_sp[p_i].page_size_bytes)
    assert plan._probe_pool_geometry(k31_vc, no_mamba_sp) == (exp_nm_bpb, 4 * plan.NATIVE_ALIGNMENT)

    def_b = DefaultKVCacheConfigBuilder()
    assert not hasattr(def_b, "describe_backing_geometry")
    def_sp = {p_m: p_sp[p_m]}
    def_grps = def_b.get_kv_cache_groups(k31_vc, plan._builder_layer_inputs(def_sp))
    def_cfg = def_b.get_kv_cache_config_from_groups(k31_vc, def_grps, num_blocks=1)
    assert describe_kv_cache_backing_geometry(def_b, k31_vc, def_grps, def_cfg) == KVCacheBackingGeometry(
        bytes_per_block=p_sp[p_m].page_size_bytes,
        fixed_bytes=0,
        alignment_slots=3,
    )

    gen_sp = {p_m: p_sp[p_m], p_i: p_sp[p_i]}
    gen_vc = vc(
        **{
            "model_config.hf_config": ns(model_type="generic_paired_sfa"),
            "model_config.hf_text_config": ns(model_type="generic_paired_sfa", index_topk=2048),
        }
    )
    gen_bpb = p_sp[p_m].page_size_bytes + p_sp[p_i].page_size_bytes

    class _GenericSharedBackingBuilder(AscendKVCacheConfigBuilder):
        def get_kv_cache_groups(self, vllm_config, kv_cache_spec, **_kw):
            specs = kv_cache_spec if vllm_version_is("0.34.0") else {k: v.spec for k, v in kv_cache_spec.items()}
            return [KVCacheGroupSpec([name], spec) for name, spec in specs.items()]

        def _get_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
            return gen_bpb

        def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks):
            cfg = KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=gen_bpb * num_blocks,
                        layers=[p_m, p_i],
                        offset=0,
                        layer_stride=gen_bpb * num_blocks,
                        block_stride=gen_bpb,
                    )
                ],
                kv_cache_groups=kv_cache_groups,
                prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
            )
            cfg.uses_shared_backing = True
            return cfg

    monkeypatch.setattr(plan, "get_kv_cache_config_builder", lambda _vc: _GenericSharedBackingBuilder())
    assert plan._probe_pool_geometry(gen_vc, gen_sp) == (gen_bpb, 3 * plan.NATIVE_ALIGNMENT)


def test_composable_omitted_entries_layer_batch_builder_and_recv_thread():
    b0, b1, b2, b3 = (torch.empty(1).data_ptr() for _ in range(4))
    tok_d = dict(group_block_len={0: [65536, 16384, 256, 65536]}, group_kv_caches_base_addr={0: [b0, b1, b2, b3]})
    tok_d |= dict(group_block_stride={0: [65536, 16384, 256, 65536]}, group_layer_cache_entry_offsets={0: [0, 3, 4]})
    bld = lkt.LayerBatchBuilder(ns(**tok_d), 82176, 2, group_id=0, layer_byte_offset=4096)

    hi_a, hi_b, hi_c = ct.HI_GVA + 0x10000, ct.HI_GVA + 0x20000, ct.HI_GVA + 0x30000
    cols_m, cols_i = {0: _ab([True, False, False]), 1: _ab([True])}, {0: _ab([False, True, True])}
    sh_s = ct.make_shared(
        _a64([10, 11, 12]),
        _a64([hi_a, hi_b, hi_c]),
        req_ids=["r0"],
        is_last_chunks=[True],
        load_keys=["k0", "k1", "k2"],
    )
    sh_s.omitted_entries = [OmittedColumns(_ab([False, True, False]), cols_m)]
    m0, bs_t = bld.build_addrs(sh_s, 0), ((b0, 65536, 0), (b1, 16384, 65536), (b2, 256, 81920))
    exp_a = [b + pg * s for pg in (10, 11, 12) for ci, (b, s, _) in enumerate(bs_t) if not (pg == 11 and ci == 0)]
    exp_g = [
        h + 4096 + o
        for pg, h in zip((10, 11, 12), (hi_a, hi_b, hi_c))
        for ci, (_, _, o) in enumerate(bs_t)
        if not (pg == 11 and ci == 0)
    ]
    assert m0.gvas_array.dtype == np.int64 and m0.addr_array.tolist() == exp_a and m0.gvas_array.tolist() == exp_g

    sh_m = copy.copy(sh_s)
    sh_m.omitted_entries = [*sh_s.omitted_entries, OmittedColumns(_ab([True, True, False]), cols_i)]
    assert bld.build_addrs(sh_m, 0).addr_array.tolist() == [
        b0 + 10 * 65536,
        b0 + 12 * 65536,
        b1 + 12 * 16384,
        b2 + 12 * 256,
    ]

    sh_empty = ct.make_shared(
        _a64([10, 11]), _a64([hi_a, hi_b]), req_ids=["r_last", "r_mid"], is_last_chunks=[True, False]
    )
    sh_empty.omitted_entries = [OmittedColumns(_ab([True, True]), cols_m)]
    me = bld.build_addrs(sh_empty, 1)
    assert me.gvas_array.size == me.addr_array.size == me.size_array.size == 0

    sh_bad = copy.copy(sh_s)
    sh_bad.omitted_entries = [OmittedColumns(_ab([True]), cols_m)]
    R(ValueError, "shape mismatch", bld.build_addrs, sh_bad, 0)

    rel_s: list[int] = []
    fin_r: list[str] = []
    g_waits: list[Any] = []
    b_copies: list[Any] = []

    def _wait_ev(ev):
        g_waits.append(ev)
        return True

    def _bcopy(*a):
        b_copies.append(a)
        return 0

    rc_kw = dict(
        group_builders=[bld],
        max_transfer_blocks=128,
        max_transfer_bytes=1 << 30,
        external_slot_release_waiter=rel_s.append,
        set_finished_request=fin_r.append,
        _wait_for_event=_wait_ev,
        _stagger_h2d_submit=lambda _l: g_waits.append("stagger"),
        _batch_copy_with_limits=_bcopy,
    )
    recv = ct.make_recv_stub(bld, 1, **rc_kw)
    t_empty = lkt.LayerLoadTask((), [ct.make_task(1, sh_empty, ["r_last", "r_mid"])], layer_id=1, load_gate=object())
    assert (
        recv._copy_gva_layers(t_empty) is True
        and rel_s == [1]
        and fin_r == ["r_last"]
        and g_waits == []
        and b_copies == []
    )


def test_gva_data_plane_step_leased_gva_meta_and_trim_load_plan(sim_env):
    ops, lib, _ = sim_env
    no_loc = MagicMock(side_effect=AssertionError("loc_list must not be called"))
    i0 = ns(size=lambda: 65536, gva_list=lambda: [0, ct.HI_GVA + 0x1000], loc_list=no_loc)
    i1 = ns(size=lambda: 32768, gva_list=lambda: [ct.HI_GVA + 0x2000], loc_list=no_loc)
    ms = ns(
        batch_add_lease=MagicMock(return_value=[0, 0]),
        batch_get_key_info=MagicMock(return_value=[i0, i1]),
        batch_remove_lease=MagicMock(return_value=0),
    )
    w_dp = ct.make_pool_worker(_direct_step_hooks=[object()], _record_failed_request=MagicMock(), m_store=ms)
    dp = GvaDataPlane(w_dp)
    assert dp._lease_load_gvas(["k1", "k2"]) == [ct.HI_GVA + 0x1000, ct.HI_GVA + 0x2000]
    assert w_dp._step_leased_gva_meta == {ct.HI_GVA + 0x1000: 65536, ct.HI_GVA + 0x2000: 32768}
    dp._prepare_load_gvas([])
    assert w_dp._step_leased_gva_meta == {}
    w_dp._direct_step_hooks.clear()
    assert dp._lease_load_gvas(["k1", "k2"]) == [ct.HI_GVA + 0x1000, ct.HI_GVA + 0x2000]
    assert w_dp._step_leased_gva_meta == {} and no_loc.call_count == 0
    dp._prepare_load_gvas([])

    fg = [ct.HI_GVA + i * 0x10000 for i in range(1, 20)]
    e0, e1 = [
        ct.entry(f"l.{i}", 128, 1, (_z(8, 128, 1, 512, dtype=torch.int8),), (0,), (512,), (65536,), lid=i)
        for i in (0, 1)
    ]
    sh_l = ct.make_shared(np.arange(1, 8, dtype=np.int64), np.array(fg[:7], np.uint64))
    sh_l.omitted_entries = [OmittedColumns(np.zeros(7, np.bool_), {0: _ab([False, True])})]
    sh_sv = ct.make_shared(_a64([5]), _a64([0]))
    w = ct.make_worker_stub(32, 2, sh_l, sh_sv, num_groups=2)
    r_sel = ct.make_req(
        "r_sel",
        511,
        1,
        [1, 2, 3, 4, 5],
        fg[:4],
        skip_tokens=512,
        partial=[fg[3]],
        num_groups=2,
        block_ids_by_group=[[1, 2, 3, 4, 5], [10, 11]],
    )
    r_den = ct.make_req("r_dense", 128, 4, [3, 6], fg[2:4], num_groups=2, block_ids_by_group=[[3, 6], [12]])
    leased = {g: 65536 for g in fg}
    pl = (plan.SelectedRequest("r_sel", 511, 1, True), plan.SelectedRequest("r_dense", 128, 4, False))
    tr = plan.trim_load_plan([r_sel, r_den], pl, leased, 65536, [e0, e1], w)
    assert tr is not None and tr.ids.tolist() == [1, 2] and tr.selected_req_ids == {"r_sel"}
    assert tr._fields == ("ids", "va_addrs", "replacements", "selected_req_ids", "domain")
    assert tr.domain == 5 and tr.va_addrs is None
    cand = plan.build_trimmed_load_tasks(w.layer_load_tasks, tr.replacements, [e0, e1])
    assert len(w.layer_load_tasks[0][0].shared_block_data.omitted_entries) == 1
    om = cand[0][0].shared_block_data.omitted_entries[1]
    assert isinstance(om, OmittedColumns) and om.block_mask.tolist() == [True, True] + [False] * 5
    assert om.column_mask_by_group_layer[0].tolist() == [True, False]
    assert om.column_mask_by_group_layer[1].tolist() == [True, False]

    span_5m = 5 << 20
    fg_5 = [ct.HI_GVA + i * span_5m for i in range(1, 20)]
    leased_5 = {g: span_5m for g in fg_5}
    sh_h = ct.make_shared(np.arange(1, 13, dtype=np.int64), np.array(fg_5[:12], np.uint64))
    w_het = ct.make_worker_stub(32, 2, sh_h, sh_sv, num_groups=2)
    rows_h = (
        ("r_loc", 256, 2, [1, 2, 3], fg_5[:2], 20, 0),
        ("r_rem", 256, 2, [4, 5, 6], fg_5[3:5], 21, 0),
        ("r_den", 128, 4, [7, 8], fg_5[6:7], 22, 0),
        ("r_hbm", 256, 2, [9, 10, 11], fg_5[8:10], 23, 128),
    )
    reqs_h = [
        ct.make_req(rid, h, q, ps, gv, vllm_cached_tokens=vt, num_groups=2, block_ids_by_group=[ps, [g1]])
        for rid, h, q, ps, gv, g1, vt in rows_h
    ]
    pl_h = tuple(
        plan.SelectedRequest(
            r.req_id, r.load_spec.kvpool_store_skip_tokens, 4 if r.req_id == "r_den" else 2, r.req_id != "r_den"
        )
        for r in reqs_h
    )
    cb_5 = ct.MAPPER_CB(
        lambda g, _m, ov: (
            ov.__setitem__(0, g + 0x50000000 + (0x1000 if g == fg_5[4] + (2 << 20) else 0)),
            0,
        )[1]
    )
    exp_het = lambda g, sz, sp, au=True: ops.selected_kv_export_bases(
        torch.from_numpy(g), torch.from_numpy(sz), int(sp), bool(au)
    ).numpy()
    tr_het = ct.with_mapper(
        lib, cb_5, lambda: plan.trim_load_plan(reqs_h, pl_h, leased_5, span_5m, [e0, e1], w_het, exporter=exp_het)
    )
    assert (
        tr_het is not None
        and tr_het.selected_req_ids == {"r_loc", "r_hbm"}
        and set(tr_het.ids.tolist()) == {1, 2, 9, 10}
    )
    assert 4 not in tr_het.ids.tolist() and 5 not in tr_het.ids.tolist()

    r_off = ct.make_req(
        "r_off",
        511,
        1,
        [1, 13, 14, 15, 16],
        fg[:4],
        skip_tokens=512,
        partial=[fg[3]],
        num_groups=2,
        block_ids_by_group=[[1, 13, 14, 15, 16], [10, 11]],
        load_gva_block_offset=1,
    )
    assert not hasattr(r_off, "load_gva_block_offset") and r_off.transfer.load_gva_block_offset == 1
    pl_off = (plan.SelectedRequest("r_off", 511, 1, True),)
    assert plan.trim_load_plan([r_off], pl_off, leased, 65536, [e0, e1], w) is None
    tr_off_mix = plan.trim_load_plan([r_sel, r_off], (pl[0], pl_off[0]), leased, 65536, [e0, e1], w)
    assert tr_off_mix is not None and tr_off_mix.selected_req_ids == {"r_sel"} and tr_off_mix.ids.tolist() == [2, 3]


def test_joint_page_major_indexer_and_selected_kv_column_masks(monkeypatch):
    """Verify 2x2 page_major + selected_kv_config discovers [True, False] on owner and [True] on follower."""
    from vllm_ascend.core.indexer_cache_config import IndexerCacheConfig, indexer_page_transfer_view
    from vllm_ascend.worker.v2 import attn_utils

    nb, pr_k, rb_m, pg_idx = 4, 128, 656, 16640
    m0, i0, m1 = ml(0), ml(0, "indexer.k_cache"), ml(1)
    sp_m = _m(pr_k, rb_m, torch.int8, cache_sparse_sfa_c8=True)
    sp_i = _i(pr_k, 128, torch.int8, scale_dim=1, scale_dtype=torch.float16, cache_sparse_li_c8=True)

    raw_idx = _z(nb * pg_idx, dtype=torch.int8)
    idx_views = tuple(
        attn_utils.create_cache_component_views(
            raw_idx, [(nb, pr_k, 1, 128), (nb, pr_k, 1, 1)], [torch.int8, torch.float16], pg_idx
        )
    )
    idx_tx = indexer_page_transfer_view(idx_views)
    m0_t, m1_t = _z(nb, pr_k, 1, rb_m, dtype=torch.int8), _z(nb, pr_k, 1, rb_m, dtype=torch.int8)
    kv_c = {m0: m0_t, i0: (idx_tx,), m1: m1_t}

    kcfg = ct.make_kcfg(nb, {m0: sp_m, i0: sp_i, m1: sp_m}, 128)
    lens = [pr_k * rb_m, pg_idx, pr_k * rb_m]
    addrs = [m0_t.data_ptr(), idx_tx.data_ptr(), m1_t.data_ptr()]
    bld = ct.make_bld(lens, addrs, [0, 2, 3], lens, 4096)
    buf = _z(4, 2048, dtype=torch.int32)
    sfc = {
        m0: ns(impl=_sfa(topk_buf=buf)),
        i0: ns(impl=object()),
        m1: ns(impl=_sfa(skip_topk=True, topk_buf=buf)),
    }
    rn, w = _lay(
        nb,
        2,
        kv_c,
        bld,
        sfc,
        [m0, i0, m1],
        [128],
        {0: 0, 1: 1},
        lambda lid: [(0, lid)],
        (m0, m1),
        [bld],
    )
    vc_joint = vc(
        **{
            "model_config.model": "/models/glm/",
            "model_config.hf_text_config": ns(model_type="glm_moe_dsa", index_topk=2048),
            "additional_config": {
                "indexer_cache_config": {"page_major": True},
                "selected_kv_config": {"enabled": True},
            },
        }
    )
    idx_cfg = IndexerCacheConfig.from_vllm_config(vc_joint)
    sel_cfg = TypeAdapter(skv_cfg.SelectedKVConfig).validate_python(vc_joint.additional_config["selected_kv_config"])
    assert idx_cfg.page_major is True and sel_cfg.enabled is True
    import vllm.triton_utils as triton_utils

    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(torch.npu, "is_available", lambda: False, raising=False)
    ascend_cfg = ns(
        enable_kv_nz=False,
        kvpp_config=ns(size=1),
        sparse_kv_offload_config=ns(enabled=False),
        xlite_graph_config=ns(enabled=False),
        selected_kv_config=sel_cfg,
    )
    idx_cfg.validate_deployment(vc_joint, ascend_cfg)
    sel_cfg.validate_deployment(vc_joint)

    entries = scl.discover_layer_sparse_columns(w, kcfg, roles=frozenset({RM}))
    assert [e.layer_name for e in entries] == [m0, m1]
    masks = scl.build_role_col_masks(bld, entries)
    assert masks[0].tolist() == [True, False]
    assert masks[1].tolist() == [True]


def test_classify_request_inclusive_ratio_and_history_boundaries():
    """Verify inclusive Q/(H+Q) <= max_query_ratio and exclusive min_history_tokens < H <= MAX_HISTORY_TOKENS."""
    eq_default = plan.classify_request("eq_default", 40000, 600)
    assert eq_default == plan.SelectedRequest("eq_default", 39400, 600, True)

    gt_default = plan.classify_request("gt_default", 40000, 601)
    assert gt_default == plan.SelectedRequest("gt_default", 39399, 601, False)

    assert plan.classify_request("h_min_eq", 32769, 1) == plan.SelectedRequest("h_min_eq", 32768, 1, False)
    assert plan.classify_request("h_min_gt", 32770, 1) == plan.SelectedRequest("h_min_gt", 32769, 1, True)
    assert plan.classify_request("h_max_eq", 1048577, 1) == plan.SelectedRequest("h_max_eq", 1048576, 1, True)
    assert plan.classify_request("h_max_gt", 1048578, 1) == plan.SelectedRequest("h_max_gt", 1048577, 1, False)

    assert plan.classify_request("ratio_zero", 40000, 1, max_query_ratio=0.0).selected is False
    assert plan.classify_request("ratio_one", 40000, 7000, max_query_ratio=1.0).selected is True
