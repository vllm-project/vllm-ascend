# SPDX-License-Identifier: Apache-2.0
import ctypes
import pathlib
import queue
import subprocess
import sys
import threading
import types
from types import SimpleNamespace as ns
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig

from tests.ut.distributed.kv_transfer.ddr_indexer_direct import _helpers as ct
from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as skv_ct
from vllm_ascend import utils as ascend_utils
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import reset_attention_load_gate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import ddr_indexer_direct as did
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer as lkt
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import sparse_column_layout as scl
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.direct_gva_step_controller import (
    HookState,
    StepFenceHandoff,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import OmittedColumns

SR, SS = scl.SparseColumnRole, scl.SparseImplSpec
R, u8, i8, f8 = ct.raises, torch.uint8, torch.int8, torch.float8_e4m3fn
_z, _a64 = (lambda *s, dt=i8: torch.zeros(s, dtype=dt)), (lambda v: np.array(v, np.int64))
_ml, _nop = (lambda i, s="indexer.k_cache": f"model.layers.{i}.self_attn.{s}"), (lambda *_a: None)


def _chk2(cs, pool_np, blk: int, offs, pbs, sb: int | None = None) -> None:
    s = blk if sb is None else sb
    for c, off, pb in zip(cs, offs, pbs):
        assert torch.equal(c[blk].view(u8).reshape(-1), torch.from_numpy(pool_np[s, off : off + pb].copy()))


def _bld2(cs, p_str: int, m_off: int, pb_k: int, pb_s: int, blen=None, addrs=None, offs=None):
    blen, addrs = blen or [pb_k, pb_s], addrs or [c.data_ptr() for c in cs]
    tok = ns(group_block_len={0: blen}, group_kv_caches_base_addr={0: addrs}, group_block_stride={0: blen})
    tok.group_layer_cache_entry_offsets = {0: offs or [0, len(blen)]}
    return lkt.LayerBatchBuilder(tok, p_str, 1, group_id=0, layer_byte_offset=m_off)


def _wire(w, g2l, g_fn, ex_fn=lambda n: int(n.split(".")[2])):
    w.__dict__.update(_extract_physical_layer_index=ex_fn, _global_to_local_layer=g2l)
    w._groups_for_layerwise_transfer, w.attach_direct_step_hook = g_fn, lambda h: w._direct_step_hooks.append(h)


def _sim_w(ops, lib, nb, nl, p_str, pages, cols=2, seed=73, mapped=None, **kw):
    pool_np, gvas, exp = skv_ct.register_sim_pool(ops, lib, nb, p_str, seed=seed, mapped_pages=mapped)
    sh = ct.make_shared(_a64(pages), _a64([int(gvas[p]) for p in pages]))
    w = ct.make_worker_stub(nb, nl, sh, cols_per_layer=cols, **kw)
    w._step_leased_gva_meta = {int(gvas[p]): p_str for p in pages}
    return pool_np, gvas, exp, sh, w


def _attach_rot(w, cs, p_str, m_off, pb_k, pb_s, blen=None):
    bld = _bld2(cs, p_str, m_off, pb_k, pb_s, blen=blen)
    w.kv_recv_thread.group_builders, w.kv_recv_thread.layer_batch_builder = None, bld
    return bld


def _reg_pw(**kw):
    d = dict(
        _extra_config={"layerwise_ddr_indexer_direct": True}, use_recoverssm=False, _dspark_draft_layer_names=set()
    )
    d |= dict(dspark_prefix_cache=None, _set_num_blocks=_nop, _register_kv_caches=_nop) | kw
    return skv_ct.make_pool_worker(**d)


def test_activation_and_complete_decoupling_from_pr1(patched_npu_env, monkeypatch):
    """Verify PR2 activation flags and complete decoupling from selected_kv_prefill."""
    root = pathlib.Path(__file__).resolve().parents[5]
    lw = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/"
    for rel in ["csrc/selected_kv_ops.cpp", "csrc/kernels/selected_kv_kernels.cpp", f"{lw}pool_worker.py"]:
        assert "selected_kv_prefill" not in (root / rel).read_text(), rel
    for f in ("ddr_indexer_direct.py", "sparse_column_layout.py", "kv_transfer.py", "metadata.py", "planes/gva.py"):
        assert "selected_kv_prefill" not in (root / (lw + f)).read_text(), f
    p = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise."
    py = f"import sys, tests.ut.conftest, {p}ddr_indexer_direct, {p}pool_worker, {p}planes.gva; "
    py += "assert not any('selected_kv_prefill' in k for k in sys.modules)"
    subprocess.run([sys.executable, "-c", py], cwd=str(root), timeout=30, check=True)

    mp, _init, _mw = monkeypatch.setattr, did.maybe_init_ddr_indexer_direct, skv_ct.make_pool_worker
    assert not did.ddr_indexer_direct_enabled(None) and not did.ddr_indexer_direct_enabled(
        {"layerwise_ddr_indexer_direct": None}
    )
    assert did.ddr_indexer_direct_enabled({"layerwise_ddr_indexer_direct": True}) is True
    for bad_flag in ("false", 1):
        R(ValueError, "must be a boolean", did.ddr_indexer_direct_enabled, {"layerwise_ddr_indexer_direct": bad_flag})
        vc_flag = skv_ct.make_vllm_config()
        vc_flag.kv_transfer_config.kv_connector_extra_config["layerwise_ddr_indexer_direct"] = bad_flag
        R(ValueError, "must be a boolean", AscendStoreConnector, vc_flag, KVConnectorRole.WORKER)

    ex_base = {"backend": "memcache", "use_layerwise": True, "load_async": False, "layerwise_ddr_indexer_direct": True}
    pw_cfg = _mw()
    for ex_ovr, vc_ovr, pat in (
        ({"backend": "mooncake"}, {}, "GVA MemCache"),
        ({"load_async": True}, {}, "GVA MemCache"),
        ({}, {"parallel_config.pipeline_parallel_size": 2}, "PP=1, DCP=1, PCP=1"),
        ({}, {"additional_config": {"enable_kvpp": True}, "parallel_config.tensor_parallel_size": 2}, "KVPP"),
    ):
        vc_bad = skv_ct.make_vllm_config(**vc_ovr)
        vc_bad.kv_transfer_config.kv_connector_extra_config = ex_base | ex_ovr
        R(ValueError, pat, AscendStoreConnector, vc_bad, KVConnectorRole.WORKER)
        pw_cfg.use_kvpp = "additional_config" in vc_ovr
        R(
            ValueError,
            pat,
            pool_worker.LayerwiseKVPoolWorker._init_kv_transfer_config,
            pw_cfg,
            vc_bad,
            vc_bad.kv_transfer_config.kv_connector_extra_config,
            True,
            None,
        )

    w_off = _mw(_extra_config={"layerwise_ddr_indexer_direct": False})
    assert _init(w_off) is None and getattr(w_off, "ddr_indexer_loader", None) is None
    mp(did, "get_ascend_device_type", lambda: did.AscendDeviceType.A2)
    ex_on = {"layerwise_ddr_indexer_direct": True}
    R(ValueError, "A3 build", _init, _mw(_extra_config=ex_on))
    mp(did, "get_ascend_device_type", lambda: did.AscendDeviceType.A3)
    empty_kc = KVCacheConfig(num_blocks=2, kv_cache_tensors=[], kv_cache_groups=[])
    for bk, pat in (
        ({"use_kvpp": True}, "KVPP"),
        ({"pcp_size": 2}, "PCP"),
        ({"external_slot_release_waiter": 1}, "external slot"),
    ):
        R(ValueError, pat, _init, _mw(_extra_config=ex_on, kv_cache_config=empty_kc, **bk))
    with monkeypatch.context() as mp_c:
        mp_c.setattr(torch.npu, "is_available", lambda: True, raising=False)
        mp_c.setattr(ascend_utils, "enable_custom_op", lambda: False, raising=False)
        mp_c.setattr(
            did,
            "discover_layer_sparse_columns",
            lambda *_a, **_k: (ct.idx_entry(0, 128, 1, (_z(2, 128, 1, 128),), (0,), (128,), (16384,), (0,)),),
        )
        R(
            RuntimeError,
            "custom ops",
            _init,
            _mw(_extra_config=ex_on, kv_cache_config=empty_kc),
            exporter=lambda g, *_a: g,
        )

    nb, pr_sfa, pr_c4 = 4, 128, 32
    sfa_m, sfa_i, dsv_m, dsv_i = _ml(0, "attn"), _ml(0), _ml(1, "attn"), _ml(1)
    dsv_s, mamba_n, draft_i = _ml(1, "swa_cache"), "model.layers.2.linear_attn.mamba_state", _ml(3)
    d4_kw, _ms, _is = dict(tokens_per_state=4, model_version="deepseek_v4"), skv_ct.mla_spec, skv_ct.idx_spec
    sg = {sfa_m: _ms(128, 656, i8, cache_sparse_sfa_c8=True), dsv_m: _ms(128, 608, f8, **d4_kw)}
    sg[sfa_i] = _is(128, 128, i8, scale_dim=1, scale_dtype=torch.float16, cache_sparse_li_c8=True)
    sg[dsv_i] = _ms(128, 128, f8, scale_dim=1, scale_dtype=torch.float32, **d4_kw)
    sg[dsv_s] = skv_ct.swa_spec(32, 608, f8, 128, model_version="deepseek_v4")
    sg[draft_i] = _is(128, 128, i8, scale_dim=1, scale_dtype=torch.float16, is_draft=True)
    mb_sp = skv_ct.mamba_spec(128)
    kcfg = skv_ct.make_kcfg(nb, sg, 128, (KVCacheGroupSpec([mamba_n], mb_sp),))
    s_sh = [(pr_sfa, 656, i8), (pr_sfa, 128, i8), (pr_sfa, 2, i8), (pr_c4, 608, f8), (pr_c4, 128, f8)]
    s_sh += [(pr_c4, 4, u8), (32, 608, f8), (pr_sfa, 128, i8), (pr_sfa, 2, i8)]
    ts, t_mb = [_z(nb, r, 1, c, dt=dt) for r, c, dt in s_sh], _z(nb, 2, 4, dt=torch.float32)
    kv_c = {sfa_m: ts[0], sfa_i: (ts[1], ts[2]), dsv_m: ts[3], dsv_i: [ts[4], ts[5]], dsv_s: ts[6]}
    kv_c |= {mamba_n: (t_mb,), draft_i: (ts[7], ts[8])}
    bl_t, ad_t = [t.shape[1] * t.shape[-1] for t in ts], [t.data_ptr() for t in ts]
    bld = skv_ct.make_bld(bl_t, ad_t, [0, 3, 7, 9], layer_byte_offset=2048)
    w = ct.make_worker_stub(nb, 3, ct.make_shared(_a64([1]), _a64([1])))
    w.__dict__.update(_extra_config=ex_on, kv_cache_config=kcfg, cacheable_group_ids={0, 1}, kv_caches=kv_c)
    _wire(w, {0: 0, 1: 1, 2: 2, 3: 3}, lambda lid: [(0, 2 if lid == 3 else lid)] if lid in (0, 1, 3) else [(1, 0)])
    w.kv_recv_thread.group_builders, w.kv_recv_thread.layer_batch_builder = [bld, object()], bld
    ops_stub, _ex = MagicMock(), lambda g, *_a: g
    loader = _init(w, exporter=_ex, ops=ops_stub)
    assert loader is not None and w.ddr_indexer_loader is loader and loader in w._direct_step_hooks
    assert _init(w) is loader and [e.role for e in loader.entries] == [SR.SPARSE_INDEXER] * 2
    assert [e.layer_name for e in loader.entries] == [sfa_i, dsv_i]
    assert (loader.entry_by_layer[0].block_scale, loader.entry_by_layer[0].page_bytes) == (1, (16384, 256))
    assert (loader.entry_by_layer[1].block_scale, loader.entry_by_layer[1].page_bytes) == (1, (4096, 128))
    loader.close()
    assert len(loader._ring) == 0

    sc4, pb4_k, pb4_s = 4, pr_c4 * 128, pr_c4 * 4
    seg_ik, seg_is = _z(nb * sc4, pr_c4, 1, 128, dt=f8), _z(nb * sc4, pr_c4, 1, 4, dt=u8)
    bl4, st4 = [*([pb4_k] * sc4), *([pb4_s] * sc4)], [*([sc4 * pb4_k] * sc4), *([sc4 * pb4_s] * sc4)]
    ad4 = [*([seg_ik.data_ptr() + s * pb4_k for s in range(sc4)]), *(seg_is.data_ptr() + s * pb4_s for s in range(sc4))]
    tok_seg = ns(
        group_block_len={0: bl4},
        group_kv_caches_base_addr={0: ad4},
        group_block_stride={0: st4},
        group_layer_cache_entry_offsets={0: [0, 2 * sc4]},
    )
    bld_seg = lkt.LayerBatchBuilder(tok_seg, sc4 * (pb4_k + pb4_s), 1, group_id=0, layer_byte_offset=0)
    w_seg = ct.make_worker_stub(nb, 1, ct.make_shared(_a64([1]), _a64([1024])), sched_block_size=512)
    w_seg.__dict__.update(
        _extra_config=ex_on,
        kv_caches={dsv_i: (seg_ik, seg_is)},
        kv_cache_config=skv_ct.make_kcfg(nb, {dsv_i: sg[dsv_i]}, 512),
    )
    _wire(w_seg, {1: 0}, (lambda _l: [(0, 0)]), (lambda _n: 1))
    w_seg._step_leased_gva_meta = {1024: sc4 * (pb4_k + pb4_s)}
    w_seg.kv_recv_thread.group_builders, w_seg.kv_recv_thread.layer_batch_builder = [bld_seg], bld_seg
    ldr_seg = _init(w_seg, exporter=_ex, ops=ops_stub)
    assert ldr_seg is not None and ldr_seg.entry_by_layer[0].block_scale == 4
    assert ldr_seg.entry_by_layer[0].page_bytes == (4096, 128) and ldr_seg.on_after_prepare_step(ns()) is True
    assert bld_seg.build_addrs(w_seg.layer_load_tasks[0][0].shared_block_data, 0).addr_array.size == 0
    ldr_seg.close()

    kcfg_mb = KVCacheConfig(num_blocks=nb, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec([mamba_n], mb_sp)])
    w_no = _mw(_extra_config=ex_on, kv_cache_config=kcfg_mb, cacheable_group_ids={0}, kv_caches={mamba_n: (t_mb,)})
    w_no.num_blocks, w_no.kv_recv_thread = nb, ns(group_builders=[bld], layer_batch_builder=bld)
    _wire(w_no, {}, (lambda _l: [(0, 0)]), (lambda _n: 0))
    R(ValueError, "no cacheable SPARSE_INDEXER", _init, w_no, exporter=_ex, ops=ops_stub)
    assert scl.discover_layer_sparse_columns(w_no, kcfg_mb, roles=frozenset({SR.SPARSE_INDEXER})) == ()


def test_worker_init_hook_and_2d_omission_preserves_sparse_main(sim_env, monkeypatch):
    ops, lib, _ = sim_env
    calls = []
    monkeypatch.setattr(did, "maybe_init_ddr_indexer_direct", lambda self: calls.append(self))
    hk = dict(use_layerwise_transfer=True, kv_cache_config=None, use_kvpp=False, is_kv_consumer=False)
    w_hook = _reg_pw(**hk, is_eagle=False, pp_rank=0, pp_size=1, _dspark_prefix_keys=None)
    w_hook.register_kv_caches({"l0": torch.empty(1)})
    assert calls == [w_hook]

    tk = _z(2, 2048, dt=torch.int32)
    mk_i = lambda r, p, tw=None: ns(
        sparse_kv_spec=lambda: SS(reuses_prev_topk=r, topk_buffer_ptr=p, use_index_cache=True, topk_width=tw)
    )
    io, ifl, ibd = mk_i(False, tk.data_ptr(), 2048), mk_i(True, tk.data_ptr()), mk_i(True, tk.data_ptr() + 64)
    l0, l1 = "model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"
    assert scl.resolve_sparse_topk_owners({l0: ns(impl=io), l1: ns(impl=ifl)}, [l0, l1]) == ({l0: l0, l1: l0}, 2048)
    R(ValueError, "requires an earlier TopK owner", scl.resolve_sparse_topk_owners, {l1: ns(impl=ifl)}, [l1])
    R(
        ValueError,
        "share topk_indices_buffer",
        scl.resolve_sparse_topk_owners,
        {l0: ns(impl=io), l1: ns(impl=ibd)},
        [l0, l1],
    )
    R(RuntimeError, "MemcacheBackend", scl.hybm_candidate_paths, ns(m_store=None))
    assert scl.hybm_candidate_paths(ns(m_store=ns(store=object()))) == []
    assert isinstance(scl.hybm_candidate_paths(None), list)

    idx_n = _ml(0)
    w_col = ct.make_worker_stub(4, 1, None, cols_per_layer=1, sched_block_size=128)
    w_col.__dict__.update(use_layerwise_transfer=True, use_block_key_layerwise=False, load_async=False)
    _wire(w_col, {0: 0}, (lambda _l: [(0, 0)]), (lambda _n: 0))
    for hs, cache, pat in ((128, _z(4 * 128 * 128), "at least 2 dimensions"), (2049, _z(4, 128, 1, 2049), "262144")):
        sp = skv_ct.idx_spec(128, hs, i8, scale_dim=int(hs == 128), scale_dtype=torch.float16 if hs == 128 else i8)
        w_col.kv_caches = {idx_n: cache}
        R(ValueError, pat, scl.discover_layer_sparse_columns, w_col, skv_ct.make_kcfg(4, {idx_n: sp}))

    nb, pr, m_rb, ik_rb, is_rb, m_off = 6, 128, 656, 128, 2, 1024
    main_b, ik_b, is_b = pr * m_rb, pr * ik_rb, pr * is_rb
    p_str = m_off + main_b + ik_b + is_b + 64
    pool_np, gvas, exporter, sh, w = _sim_w(ops, lib, nb, 1, p_str, [1, 2], cols=3, seed=61, mapped=[1, 2])
    c_main, c_ik, c_is = _z(nb, pr, 1, m_rb), _z(nb, pr, 1, ik_rb), _z(nb, pr, 1, is_rb)
    bld = _attach_rot(w, [c_main, c_ik, c_is], p_str, m_off, ik_b, is_b, blen=[main_b, ik_b, is_b])
    e0 = ct.idx_entry(
        0, pr, 1, (c_ik, c_is), (m_off + main_b, m_off + main_b + ik_b), (ik_rb, is_rb), (ik_b, is_b), (1, 2)
    )

    loader = did.DdrIndexerDirectLoader(w, entries=[e0], device="cpu", exporter=exporter, ops=ops)
    assert loader.on_after_prepare_step(ns()) is True and len(sh.omitted_entries) == 1
    om_idx = sh.omitted_entries[-1]
    assert isinstance(om_idx, OmittedColumns) and om_idx.block_mask.tolist() == [True, True]
    assert om_idx.column_mask_by_group_layer[0].tolist() == [False, True, True]
    meta = bld.build_addrs(sh, 0)
    assert meta.addr_array.tolist() == [c_main[1].data_ptr(), c_main[2].data_ptr()]
    assert meta.size_array.tolist() == [main_b, main_b] and meta.gvas_array.tolist() == [
        int(gvas[1]) + m_off,
        int(gvas[2]) + m_off,
    ]

    bld_io = _bld2([c_ik, c_is], p_str, m_off + main_b, ik_b, is_b)
    sh_only = ct.make_shared(_a64([1, 2]), _a64([int(gvas[1]), int(gvas[2])]), req_ids=["r"], is_last_chunks=[True])
    sh_only.omitted_entries.append(OmittedColumns(np.array([True, True]), {0: np.array([True, True])}))
    rec: Any = object.__new__(lkt.KVCacheStoreLayerRecvingThread)
    finished: list[str] = []
    rc = skv_ct._spec(
        "F:use_block_key_layerwise,use_key_major_layerwise;N:group_builders,external_slot_release_waiter;0:final_layer_id;E:load_disabled,_step_drain_abort"
    )
    rc |= dict(
        layerwise_backend=MagicMock(), layer_batch_builder=bld_io, layer_load_finished_events=[threading.Event()]
    )
    rec.__dict__.update(
        rc,
        _wait_for_reuse_saves=lambda _d: True,
        set_finished_request=finished.append,
        _wait_for_event=MagicMock(),
        _stagger_h2d_submit=MagicMock(),
    )
    assert rec._copy_gva_layers(lkt.LayerLoadTask((), [ct.make_task(0, sh_only, ["r"])], 0, object())) is True
    rec._wait_for_event.assert_not_called()
    rec.layerwise_backend.get_layer_kv.assert_not_called()
    assert finished == ["r"]

    loader.on_layer_load_ready(0)
    assert loader.take_step_fence()[0] is True
    for p in (1, 2):
        _chk2((c_ik, c_is), pool_np, p, (m_off + main_b, m_off + main_b + ik_b), (ik_b, is_b))
    loader.close()
    assert len(loader._ring) == 0


def test_partial_remote_unmapped_gva_hybrid_batch_e2e(sim_env):
    ops, lib, _ = sim_env
    nb, pr, m_off, pb_k, pb_s = 6, 128, 512, 128 * 128, 128 * 2
    p_str = m_off + pb_k + pb_s + 64
    pool_np, gvas, exporter, sh, w = _sim_w(ops, lib, nb, 1, p_str, [1, 2, 3], mapped=[1, 3])
    c_k, c_s = _z(nb, pr, 1, 128), _z(nb, pr, 1, 2)
    bld = _attach_rot(w, [c_k, c_s], p_str, m_off, pb_k, pb_s)
    e0 = ct.idx_entry(0, pr, 1, (c_k, c_s), (m_off, m_off + pb_k), (128, 2), (pb_k, pb_s))

    loader = did.DdrIndexerDirectLoader(w, entries=[e0], device="cpu", exporter=exporter, ops=ops)
    assert loader.on_after_prepare_step(ns()) is True
    om_h = sh.omitted_entries[-1]
    assert isinstance(om_h, OmittedColumns) and om_h.block_mask.tolist() == [True, False, True]
    assert om_h.column_mask_by_group_layer[0].tolist() == [True, True]
    meta = bld.build_addrs(sh, 0)
    assert meta.addr_array.tolist() == [c_k[2].data_ptr(), c_s[2].data_ptr()]
    assert meta.gvas_array.tolist() == [int(gvas[2]) + m_off, int(gvas[2]) + m_off + pb_k]
    loader.on_layer_load_ready(0)
    assert loader.take_step_fence()[0] is True
    for p in (1, 3):
        _chk2((c_k, c_s), pool_np, p, (m_off, m_off + pb_k), (pb_k, pb_s))
    assert not c_k[2].any() and not c_s[2].any()

    sh_rem = ct.make_shared(_a64([2]), _a64([int(gvas[2])]))
    w.layer_load_tasks = [[ct.make_task(0, sh_rem, ["r"])]]
    assert loader.on_after_prepare_step(ns()) is False and sh_rem.omitted_entries == []

    w.layer_load_tasks = [[ct.make_task(0, sh, ["r"])]]
    for bad_m in ({int(gvas[1]): 128, int(gvas[2]): p_str, int(gvas[3]): p_str}, {}):
        w._step_leased_gva_meta = bad_m
        assert loader.on_after_prepare_step(ns()) is False
    w._step_leased_gva_meta = {int(gvas[p]): p_str for p in (1, 2, 3)}
    with w._invalid_block_ids_lock:
        w._invalid_block_ids = {1}
    assert loader.on_after_prepare_step(ns()) is False
    loader.close()
    assert len(loader._ring) == 0


def test_rotating_shared_buffers_alias_fence_and_prefetch_ceiling(sim_env):
    ops, lib, env = sim_env
    nb, pr, sc, m_off = 6, 32, 4, 256
    pb_k, pb_s = pr * 128, pr * 4
    csk, css = sc * pb_k, sc * pb_s
    l_span = csk + css
    p_str = m_off + 4 * l_span + 64
    kw_r = dict(seed=83, sched_block_size=128, num_prefetch_layers=4, prefetch_layer_map={2: (0,), 3: (1,)})
    pool_np, _, exporter, _, w = _sim_w(ops, lib, nb, 4, p_str, [1, 3], **kw_r)
    sk, ss = [_z(nb * sc, pr, 1, 128, dt=u8) for _ in range(2)], [_z(nb * sc, pr, 1, 4, dt=u8) for _ in range(2)]
    _o = lambda i: (m_off + i * l_span, m_off + i * l_span + csk)
    entries = [ct.idx_entry(i, pr, sc, (sk[i % 2], ss[i % 2]), _o(i), (128, 4), (pb_k, pb_s), tpr=4) for i in range(4)]
    loader = did.DdrIndexerDirectLoader(w, entries=entries, device="cpu", exporter=exporter, ops=ops)
    assert loader.prefetch_depth == 2 and loader._alias_preds == {2: (0,), 3: (1,)}
    assert loader._followers_by_pred == {0: [2], 1: [3]}

    assert loader.on_after_prepare_step(ns()) is True and (step := loader.step) is not None
    loader.on_layer_load_ready(0)
    assert step.launched == {0, 1} and 2 not in step.launched and loader._can_launch_layer(step, 2) is False
    w.next_layer_to_submit = 3
    w.layer_load_finished_events[2].set()
    assert loader._can_launch_layer(step, 2) is False

    env.event_log.clear()
    loader.on_layer_compute_done(0)
    assert 0 in step.consumed and 2 in step.launched and 3 not in step.launched
    assert (loader._idx_stream.npu_stream, "wait", step.ring.consumed_evs[0]) in env.event_log
    for p in (1, 3):
        for sub in range(sc):
            o_l = m_off + 2 * l_span
            _chk2((sk[0], ss[0]), pool_np, p * sc + sub, (o_l + sub * pb_k, o_l + csk + sub * pb_s), (pb_k, pb_s), p)

    w.next_layer_to_submit = 4
    w.layer_load_finished_events[3].set()
    w._save_disabled.set()
    assert loader._is_recv_layer_ready(3) is False
    w._save_disabled.clear()
    assert loader._is_recv_layer_ready(3) is True
    loader.on_layer_load_ready(1)
    assert 3 not in step.launched
    loader.on_layer_load_ready(2)
    assert 1 in step.consumed and 3 in step.launched
    loader.on_layer_load_ready(3)
    assert loader.take_step_fence() == StepFenceHandoff(True, step.ring.ddr_done)
    for p in (1, 3):
        for sub in range(sc):
            o_l = m_off + 3 * l_span
            _chk2((sk[1], ss[1]), pool_np, p * sc + sub, (o_l + sub * pb_k, o_l + csk + sub * pb_s), (pb_k, pb_s), p)
    loader.close()
    assert len(loader._ring) == 0

    sh_orig = w.layer_load_tasks[0][0].shared_block_data
    sh_sv = ct.make_shared(sh_orig.block_ids_arr, sh_orig.block_gvas_arr)
    pw_sv = skv_ct.make_pool_worker(
        num_layers=4,
        num_blocks=nb,
        num_prefetch_layers=4,
        prefetch_layer_map={2: (0,), 3: (1,)},
        current_layer=0,
        _attention_saved_layers=set(),
        sync_save_events=[ct.FakeEvent() for _ in range(4)],
        layer_save_tasks=[[], [], [], []],
        layer_load_tasks=[[ct.make_task(i, sh_sv, ["r"])] for i in range(4)],
        _step_leased_gva_meta=w._step_leased_gva_meta,
        kv_recv_thread=skv_ct.make_recv_thread(w.kv_recv_thread.layer_batch_builder),
        kv_send_thread=skv_ct.make_recv_thread(),
    )
    loader_sv = did.DdrIndexerDirectLoader(pw_sv, entries=entries, device="cpu", exporter=exporter, ops=ops)
    pw_sv.attach_direct_step_hook(loader_sv)
    assert loader_sv.on_after_prepare_step(ns()) is True and (step_sv := loader_sv.step) is not None
    pw_sv.next_layer_to_submit = 4
    for ev in pw_sv.layer_load_finished_events:
        ev.set()
    loader_sv.on_layer_load_ready(0)
    pw_sv.save_kv_layer(ns())
    assert 0 in step_sv.consumed and pw_sv.current_layer == 1 and not pw_sv._layer_load_aborted.is_set()
    R(RuntimeError, "completed before load ready", pw_sv.save_kv_layer, ns())
    assert pw_sv._layer_load_aborted.is_set() and loader_sv._state == HookState.ABORTED
    loader_sv.close()


def test_deferred_lease_refcounting_abort_recovery_and_selftest(sim_env, monkeypatch):
    ops, lib, env = sim_env
    nb, pr, pb_k, pb_s = 4, 128, 128 * 128, 128 * 2
    c_k, c_s = _z(nb, pr, 1, 128), _z(nb, pr, 1, 2)
    e0 = ct.idx_entry(0, pr, 1, (c_k, c_s), (0, pb_k), (128, 2), (pb_k, pb_s))
    w = ct.make_worker_stub(nb, 1, ct.make_shared(_a64([1]), _a64([1])), cols_per_layer=2)
    loader = did.DdrIndexerDirectLoader(w, entries=[e0], device="cpu", exporter=lambda g, *_a: g, ops=ops)

    rm_spy, recv_stop, send_stop = MagicMock(return_value=0), MagicMock(), MagicMock()
    monkeypatch.setattr(pool_worker.BaseKVPoolWorker, "get_finished", lambda _s, f, _m: (f, set()))
    mk_t = lambda st: skv_ct.make_recv_thread(request_queue=queue.Queue(), stop=st)
    tkw = dict(rm=rm_spy, kv_recv_thread=mk_t(recv_stop), kv_send_thread=mk_t(send_stop), _direct_step_hooks=[loader])
    pw_real = skv_ct.make_pool_worker(**tkw)
    loader.worker = pw_real

    def _run_fin(keys, ev=None):
        pw_real._step_load_keys, loader.take_step_fence = set(keys), lambda: (True, ev)
        pw_real.get_finished(set(), ns(preempted_req_ids=set()))
        pw_real.wait_for_previous_save()
        return [tuple(sorted(c.args[0])) for c in rm_spy.call_args_list]

    ev1, ev2 = ct.FakeEvent(False, _log=env.event_log), ct.FakeEvent(False, _log=env.event_log)
    assert _run_fin({"k_shared"}, ev1) == [] and _run_fin({"k_shared"}, ev2) == []
    assert ev1.synchronized == 1 and rm_spy.call_count == 0
    ev2.ready = True
    assert _run_fin({"k_done"}) == [("k_shared",), ("k_shared",), ("k_done",)]

    loader.take_step_fence = did.DdrIndexerDirectLoader.take_step_fence.__get__(loader, did.DdrIndexerDirectLoader)
    prev_ev = ct.FakeEvent(False, _log=env.event_log)
    loader._prev_compute_done = prev_ev
    loader.fence_before_initial_recv_submit()
    assert prev_ev.synchronized == 1 and loader._prev_compute_done is None

    _, gvas, exporter = skv_ct.register_sim_pool(ops, lib, nb, 64 + pb_k + pb_s, seed=91)
    loader.exporter = exporter
    pw_real.layer_load_tasks = [[ct.make_task(0, ct.make_shared(_a64([1]), _a64([int(gvas[1])])), ["r"])]]
    pw_real._step_leased_gva_meta = {int(gvas[1]): 64 + pb_k + pb_s}
    assert loader.on_after_prepare_step(ns()) is True
    pw_real.next_layer_to_submit = 1
    rm_spy.reset_mock()
    pw_real._step_load_keys = {"k_poison"}
    assert loader.take_step_fence() == (False, None) and loader._state == HookState.STOPPED_SYNCED
    assert loader.is_poisoned is True and loader.is_unsynced is False
    assert recv_stop.call_count == 1 and send_stop.call_count == 1
    pw_real.reclaim_aborted_step_leases()
    assert pw_real._step_load_keys == set() and rm_spy.call_count == 1
    rm_spy.reset_mock()
    pw_real._step_load_keys = {"k_poison"}
    loader.fail_handoff()
    pw_real.reclaim_aborted_step_leases()
    assert pw_real._step_load_keys == {"k_poison"} and rm_spy.call_count == 0
    R(RuntimeError, "poisoned", loader.on_before_prepare_step, ns())
    R(RuntimeError, "poisoned", loader.on_after_prepare_step, ns())
    loader.close(), loader.close()
    assert loader.is_unsynced is True and len(loader._ring) == 2
    R(RuntimeError, "closed", loader.on_before_prepare_step, ns())
    pw_real.shutdown()
    assert pw_real._any_hook_unsynced() is True and pw_real._step_load_keys == {"k_poison"}
    assert rm_spy.call_count == 0 and pw_real.m_store.close.call_count == 0
    assert len(loader._ring) == 2


def test_tail_abort_after_all_layers_waited_stops_threads_before_lease_release(sim_env, monkeypatch):
    ops, lib, env = sim_env
    nb, pr, pb_k, pb_s = 4, 8, 1024, 16
    ck, cs = _z(nb, pr, 1, 128), _z(nb, pr, 1, 2)
    e0 = ct.idx_entry(0, pr, 1, (ck, cs), (64, 64 + pb_k), (128, 2), (pb_k, pb_s))
    _, gvas, exporter, sh_t, w_stub = _sim_w(ops, lib, nb, 1, 64 + pb_k + pb_s, [1], seed=92)
    order: list[str] = []

    def _rec_ord(msg: str, val: Any) -> Any:
        order.append(msg)
        return val

    rm_spy = MagicMock(side_effect=lambda ks: _rec_ord(f"rm:{tuple(ks)}", 0))
    mk_t = lambda lbl: skv_ct.make_recv_thread(request_queue=queue.Queue(), stop=lambda: order.append(lbl))
    rt_t = mk_t("recv_stop")
    rt_t.layer_batch_builder = w_stub.kv_recv_thread.layer_batch_builder
    pw_d = dict(num_blocks=nb, num_layers=1, num_prefetch_layers=1, rm=rm_spy, kv_recv_thread=rt_t)
    pw_real = skv_ct.make_pool_worker(**pw_d, kv_send_thread=mk_t("send_stop"))
    loader = did.DdrIndexerDirectLoader(pw_real, entries=[e0], device="cpu", exporter=exporter, ops=ops)
    pw_real.attach_direct_step_hook(loader)
    pw_real.layer_load_tasks, pw_real._step_load_keys = [[ct.make_task(0, sh_t, ["r"])]], {"k_tail_abort"}
    pw_real._step_leased_gva_meta = {int(gvas[1]): 64 + pb_k + pb_s}

    assert loader.on_after_prepare_step(ns()) is True
    loader.step.ring.ddr_done = ct.FakeEvent(False, _log=env.event_log)
    loader.on_layer_load_ready(0)
    assert loader.step is not None and len(loader.step.waited) == len(loader.step.active_layers) == 1
    pw_real.next_layer_to_submit = 1

    orig_sync = torch.npu.synchronize
    monkeypatch.setattr(torch.npu, "synchronize", lambda: _rec_ord("npu_sync", orig_sync()))
    pw_real.wait_for_previous_save()
    assert "rm:('k_tail_abort',)" in order
    rm_i, si = order.index("rm:('k_tail_abort',)"), order.index("npu_sync")
    assert order.index("recv_stop") < si < rm_i and order.index("send_stop") < si < rm_i
    assert loader._state == HookState.STOPPED_SYNCED and not loader.is_unsynced and loader.step is None
    assert pw_real._step_load_keys == set()


def test_six_layer_rotation_step_alternation_live_gate_and_rereg_cleanup(sim_env, monkeypatch):
    """Verify six-layer ring rotation, live gate abort, and re-registration cleanup."""
    ops, lib, env = sim_env
    nb, pr = 6, 32
    pb_k, pb_s = pr * 128, pr * 2
    pad_k, pad_s, l_span = pb_k + 64, pb_s + 32, pb_k + pb_s
    p_str = 128 + 6 * l_span + 64
    pf6 = {2: (0,), 3: (1,), 4: (0, 2), 5: (1, 3)}
    pf_k = dict(seed=101, num_prefetch_layers=2, prefetch_layer_map=pf6)
    pool_np, gvas, exporter, sh6, w6 = _sim_w(ops, lib, nb, 6, p_str, [1, 2], **pf_k)
    raw_k, raw_s = [_z(nb + 3, pad_k, dt=u8) for _ in range(2)], [_z(nb + 3, pad_s, dt=u8) for _ in range(2)]
    vk_f = lambda i: torch.as_strided(raw_k[i % 2][i // 2 : i // 2 + nb], (nb, pr, 1, 128), (pad_k, 128, 128, 1))
    vs_f = lambda i: torch.as_strided(raw_s[i % 2][i // 2 : i // 2 + nb], (nb, pr, 1, 2), (pad_s, 2, 2, 1))
    _eo = lambda i: (128 + i * l_span, 128 + i * l_span + pb_k)
    entries_6 = [
        ct.idx_entry(i, pr, 1, (vk_f(i), vs_f(i)), _o, (128, 2), (pad_k, pad_s)) for i in range(6) for _o in [_eo(i)]
    ]

    a_n0 = "model.layers.0.self_attn.attn"
    w6.kv_cache_config = KVCacheConfig(nb, [], [KVCacheGroupSpec([a_n0, entries_6[0].layer_name], ns(block_size=pr))])
    cases_x: list[tuple[str, list[Any], Any]] = [
        (a_n0, entries_6, None),
        (a_n0, [entries_6[2]], True),
        ("model.layers.2.self_attn.attn", [entries_6[2]], None),
        ("model.layers.1.self_attn.attn", [entries_6[0]], None),
        ("model.layers.1.self_attn.attn", [entries_6[0]], {**pf6, 1: (0,)}),
    ]
    for attn_n, ents, ok_pf in cases_x:
        w6.kv_caches = {attn_n: raw_k[0], ents[0].layer_name: ents[0].caches}
        if isinstance(ok_pf, dict):
            w6.prefetch_layer_map = ok_pf
        kw_d = dict(entries=ents, device="cpu", exporter=exporter, ops=ops)
        if ok_pf:
            did.DdrIndexerDirectLoader(w6, **kw_d).close()
        else:
            R(ValueError, "prefetch_layer_map fence", did.DdrIndexerDirectLoader, w6, **kw_d)
    w6.prefetch_layer_map, w6.kv_caches = pf6, {}

    loader6 = did.DdrIndexerDirectLoader(w6, entries=entries_6, device="cpu", exporter=exporter, ops=ops)
    assert loader6._alias_preds[4] == (0, 2) and loader6._alias_preds[5] == (1, 3)

    ev_sync0 = ct.FakeEvent(False, _log=env.event_log)
    w6.sync_save_events, w6.layer_save_tasks = [ev_sync0, *[ct.FakeEvent() for _ in range(5)]], [object()]
    w6.layer_save_finished_events[0].clear()
    bg = threading.Thread(target=lambda: (threading.Event().wait(0.02), w6.layer_save_finished_events[0].set()))
    bg.start()
    try:
        loader6._wait_pred_saves_ready((0,))
    finally:
        bg.join(timeout=2.0)
    assert ev_sync0.synchronized == 1 and ev_sync0.ready is True
    w6.layer_save_finished_events[0].set()
    w6.kv_send_thread = ns(raise_if_failed=MagicMock(side_effect=RuntimeError("send_save_boom")))
    R(RuntimeError, "send_save_boom", loader6._wait_pred_saves_ready, (0,))
    w6.kv_send_thread, w6.layer_save_tasks = None, []

    w6.layer_load_tasks[2] = []
    assert loader6.on_after_prepare_step(ns()) is True and (step := loader6.step) is not None
    assert 2 not in step.slices_by_layer and 2 in loader6._aliased_layers
    w6.next_layer_to_submit = 6
    for ev in w6.layer_load_finished_events:
        ev.set()
    for i in range(3):
        loader6.on_layer_load_ready(i)
    assert 4 not in step.launched
    loader6.on_layer_compute_done(0)
    assert 4 not in step.launched
    loader6.on_layer_compute_done(2)
    assert 4 in step.launched
    loader6.on_layer_compute_done(1)
    for i in (3, 4, 5):
        loader6.on_layer_load_ready(i)
    assert loader6.take_step_fence()[0] is True
    for blk in (1, 2):
        for li in (4, 5):
            _chk2(entries_6[li].caches, pool_np, blk, (128 + li * l_span, 128 + li * l_span + pb_k), (pb_k, pb_s))

    w6.layer_load_tasks[2] = [ct.make_task(2, sh6, ["r"])]
    saved_meta, w6._step_leased_gva_meta = dict(w6._step_leased_gva_meta), {}
    loader6.on_before_prepare_step(ns())
    assert loader6.on_after_prepare_step(ns()) is False and loader6.take_step_fence() == (True, None)
    assert loader6.step is None and loader6._completed_fence is None
    w6._step_leased_gva_meta = saved_meta
    env.event_log.clear()
    loader6.on_before_prepare_step(ns())
    assert loader6.on_after_prepare_step(ns()) is True and (step3 := loader6.step) is not None
    loader6.on_layer_load_ready(0)
    sid = loader6._idx_stream.npu_stream
    assert (sid, "wait", step3.ring.entry_ev) in env.event_log and (
        sid,
        "wait",
        step3.prev_compute_done,
    ) in env.event_log
    for lid in range(1, 6):
        loader6.on_layer_load_ready(lid)
    assert loader6.take_step_fence()[0] is True
    loader6.close()

    ready_ev, load_abort_ev = threading.Event(), threading.Event()
    load_evs, save_evs = [threading.Event() for _ in range(2)], [threading.Event() for _ in range(2)]
    sync_evs, addrs_l = [ct.FakeEvent(), ct.FakeEvent()], [raw_k[0].data_ptr(), raw_k[1].data_ptr()]
    tok_l = ns(group_block_len={0: [16, 16]}, group_kv_caches_base_addr={0: addrs_l}, group_block_stride={0: [16, 16]})
    tok_l.group_layer_cache_entry_offsets = {0: [0, 1, 2]}
    r_args = (MagicMock(), tok_l, 128, 0, 1, 1, 16, ready_ev, load_evs, save_evs, sync_evs, 2)
    recv_live = lkt.KVCacheStoreLayerRecvingThread(*r_args, load_abort_event=load_abort_ev)
    assert recv_live._load_abort_event is load_abort_ev and recv_live.h2d_stagger_us == 0
    recv_live.start()
    assert ready_ev.wait(timeout=2.0) and recv_live.is_alive()
    nh_s = "F:is_unsynced;Z:fail_handoff,fence_aborted_step,fence_before_initial_recv_submit,"
    nh_s += "on_before_prepare_step,on_layer_load_ready,on_layer_compute_done,close"
    noop_h = ns(
        **skv_ct._spec(nh_s, {"Z": _nop}), on_after_prepare_step=lambda _m: False, take_step_fence=lambda: (True, None)
    )
    lv = dict(kv_recv_thread=recv_live, kv_send_thread=skv_ct.make_recv_thread(request_queue=queue.Queue()))
    lv |= dict(layer_load_finished_events=load_evs, layer_save_finished_events=save_evs, sync_save_events=sync_evs)
    lv |= dict(_layer_load_aborted=load_abort_ev, num_layers=2, current_layer=1, next_layer_to_submit=2)
    lv |= dict(_step_load_keys={"k_parked"}, _direct_step_hooks=[noop_h], process_layer_data=_nop)
    pw_live = skv_ct.make_pool_worker(**lv)
    copy_spy = MagicMock(return_value=0)
    monkeypatch.setattr(recv_live, "_batch_copy_with_limits", copy_spy)
    live_gate = reset_attention_load_gate()
    gate_entered, orig_wait = threading.Event(), live_gate.wait
    live_gate.wait = lambda timeout=10.0: (gate_entered.set(), orig_wait(timeout))[1]
    sh_park = ct.make_shared(_a64([1]), _a64([int(gvas[1])]))
    mk_req_r = lambda rid: ns(req_id=rid, block_ids_by_group=[[1]], block_ids=[1], load_keys=[], is_last_chunk=True)
    for lid, rid, g in ((0, "r0", live_gate), (1, "r1", None)):
        tk_r = ct.make_task(lid, sh_park, [rid])
        tk_r.block_ranges = [lkt.LayerBlockRange(request=mk_req_r(rid), start_block=0, end_block=1)]
        recv_live.add_request(lkt.LayerLoadTask((), [tk_r], lid, g))
    assert gate_entered.wait(timeout=2.0)
    load_abort_ev.set(), pw_live._save_disabled.set(), pw_live.wait_for_previous_save()
    assert recv_live.request_queue.unfinished_tasks == 0 and recv_live.is_alive() and copy_spy.call_count == 0
    assert pw_live._invalid_block_ids == set() and recv_live.failed_requests == set()
    assert not recv_live.load_disabled.is_set() and pw_live._step_load_keys == set()
    pw_live.prepare_layerwise_step(ns(requests=[]))
    assert not load_abort_ev.is_set() and not recv_live.load_disabled.is_set() and copy_spy.call_count == 0
    assert not recv_live._step_drain_abort.is_set() and recv_live.failed_requests == set()
    assert pw_live._invalid_block_ids == set() and not any(e.is_set() for e in load_evs)
    assert pw_live.next_layer_to_submit == 0
    recv_live.stop(), recv_live.join(timeout=2.0)

    closed_flags, created, send_alive, recv_alive = [], [], [True], [True]

    def _fake_init(wk):
        if getattr(wk, "_fail_init", False):
            raise RuntimeError("init_boom")
        idx = len(created)
        h = ns(
            close=lambda i=idx: (closed_flags.append(True), recv_alive.__setitem__(0, False) if i == 0 else None),
            is_unsynced=False,
        )
        created.append(h), wk.attach_direct_step_hook(h)
        wk.ddr_indexer_loader = h
        return h

    monkeypatch.setattr(did, "maybe_init_ddr_indexer_direct", _fake_init)
    send_stop, recv_stop = MagicMock(), MagicMock()
    pw_reg = _reg_pw(
        _transfer_threads_started=True,
        kv_send_thread=skv_ct.make_recv_thread(
            stop=lambda: (send_stop(), send_alive.__setitem__(0, False)),
            is_alive=lambda: send_alive[0],
            group_builders=["old"],
        ),
        kv_recv_thread=skv_ct.make_recv_thread(stop=recv_stop, is_alive=lambda: recv_alive[0], group_builders=["old"]),
    )
    pw_reg.register_kv_caches({"l0": torch.empty(1)})
    assert len(created) == 1 and pw_reg.ddr_indexer_loader is created[0]
    pw_reg.register_kv_caches({"l0": torch.empty(1)})
    assert closed_flags == [True] and created[0] not in pw_reg._direct_step_hooks
    assert pw_reg.ddr_indexer_loader is created[1] and send_stop.call_count == 1
    assert pw_reg._transfer_threads_started is False and pw_reg.kv_send_thread is None and pw_reg.kv_recv_thread is None

    th_alive = [True]
    pw_reg._transfer_threads_started, pw_reg.use_layerwise_transfer, pw_reg.num_layers = True, True, 1
    pw_reg.layer_load_tasks, pw_reg.layer_save_tasks = [[]], [[]]
    pw_reg.kv_send_thread = skv_ct.make_recv_thread(stop=send_stop, group_builders=["old"], request_queue=queue.Queue())
    pw_reg.kv_recv_thread = skv_ct.make_recv_thread(
        stop=lambda: (recv_stop(), th_alive.__setitem__(0, False)),
        is_alive=lambda: th_alive[0],
        group_builders=["old"],
        request_queue=queue.Queue(),
    )
    pw_reg._build_group_layer_builders = lambda: [object()]
    pw_reg.m_store.ensure_initialized = _nop
    pw_reg._start_kv_transfer_threads()
    assert pw_reg.kv_send_thread.group_builders[0] is not pw_reg.kv_recv_thread.group_builders[0]
    assert pw_reg.kv_send_thread.layer_batch_builder is pw_reg.kv_send_thread.group_builders[0]
    assert pw_reg.kv_recv_thread.layer_batch_builder is pw_reg.kv_recv_thread.group_builders[0]

    pw_reg._fail_init = True
    R(RuntimeError, "init_boom", pw_reg.register_kv_caches, {"l0": torch.empty(1)})
    assert send_stop.call_count == 2 and recv_stop.call_count == 2 and pw_reg._transfer_threads_started is False
    assert pw_reg.kv_send_thread is None and pw_reg.kv_recv_thread is None
    pw_reg._fail_init = False
    t_keep = torch.empty(1)
    pw_reg.register_kv_caches({"l0": t_keep})
    assert len(created) == 3 and pw_reg.ddr_indexer_loader is created[2] and created[2].is_unsynced is False
    pw_reg.kv_caches, pw_reg.selected_kv_runtime, n_closed = {"l0": t_keep}, ns(_closed=False), len(closed_flags)
    R(RuntimeError, "binds KV cache tensors once", pw_reg.register_kv_caches, {"l0": torch.empty(1)})
    assert (
        pw_reg.ddr_indexer_loader is created[2] and len(closed_flags) == n_closed and pw_reg.kv_caches["l0"] is t_keep
    )
    pw_reg.selected_kv_runtime = None
    created[2].is_unsynced = True
    pw_reg._step_load_keys = {"k_rereg"}
    pw_reg.register_kv_caches({"l0": torch.empty(1)})
    assert len(created) == 4 and pw_reg.ddr_indexer_loader is created[3] and created[3].is_unsynced is False
    pw_reg.shutdown()
    assert pw_reg._any_hook_unsynced() is True and pw_reg._step_load_keys == {"k_rereg"}
    assert pw_reg.m_store.batch_remove_lease.call_count == 0 and pw_reg.m_store.close.call_count == 0

    rm_dual = MagicMock(return_value=0)
    h_st, h_un = (
        ns(is_unsynced=False, fence_aborted_step=_nop, close=_nop),
        ns(is_unsynced=True, fence_aborted_step=_nop, close=_nop),
    )
    ms_d = ns(batch_remove_lease=rm_dual, close=MagicMock())
    pw_dual = skv_ct.make_pool_worker(m_store=ms_d, _step_load_keys={"k_dual"}, _direct_step_hooks=[h_st, h_un])
    pw_dual.reclaim_aborted_step_leases()
    assert pw_dual._step_load_keys == {"k_dual"} and rm_dual.call_count == 0
    h_un.is_unsynced = False
    pw_dual.reclaim_aborted_step_leases()
    assert pw_dual._step_load_keys == set() and rm_dual.call_count == 1
    pw_dual.shutdown()
    assert ms_d.close.call_count == 1


def test_standalone_pr2_maybe_init_binds_hybm_and_hits_direct_uva(sim_env, monkeypatch, tmp_path):
    monkeypatch.setattr(did, "get_ascend_device_type", lambda: did.AscendDeviceType.A3)
    nb, pr, pb_k, pb_s = 4, 128, 128 * 128, 128 * 2
    stride, gva_base = pb_k + pb_s, 0x100000000
    pool_np = np.random.default_rng(77).integers(-120, 120, size=(nb, stride), dtype=np.int8)
    cpp_stub = '#include <cstdint>\nextern "C" int32_t hybm_gva_to_va(uint64_t g, uint32_t, uint64_t* o) '
    cpp_stub += f"{{ *o = (g - {gva_base}ULL) + {pool_np.ctypes.data}ULL; return 0; }}\n"
    so_path = skv_ct.compile_hybm_so(tmp_path, "pr2_stub", cpp_stub)
    _hybm_handle = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
    mod_name = "fake_pr2_standalone_hybm_store"
    fake_mod = types.ModuleType(mod_name)
    fake_mod.__file__ = so_path
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)
    _FakeStore = type("_FakeStore", (), {"__module__": mod_name})

    idx_n = _ml(0)
    idx_sp = skv_ct.idx_spec(128, 128, i8, scale_dim=1, scale_dtype=torch.float16, cache_sparse_li_c8=True)
    kcfg = skv_ct.make_kcfg(nb, {idx_n: idx_sp})
    c_k, c_s = _z(nb, pr, 1, 128), _z(nb, pr, 1, 2)
    bld = _bld2([c_k, c_s], stride, 0, pb_k, pb_s)
    gva1 = gva_base + stride
    w = ct.make_worker_stub(nb, 1, ct.make_shared(_a64([1]), _a64([gva1])), cols_per_layer=2)
    ms = ns(store=_FakeStore(), batch_remove_lease=MagicMock(return_value=0), close=MagicMock())
    w.__dict__.update(
        use_layerwise_transfer=True, num_prefetch_layers=1, kv_cache_config=kcfg, kv_caches={idx_n: (c_k, c_s)}
    )
    w.__dict__.update(m_store=ms, _step_leased_gva_meta={gva1: stride})
    _wire(w, {0: 0}, (lambda _l: [(0, 0)]))
    w.kv_recv_thread.group_builders, w.kv_recv_thread.layer_batch_builder = None, bld

    loader = did.maybe_init_ddr_indexer_direct(w, force_enable=True)
    assert loader is not None and loader.on_after_prepare_step(ns()) is True
    assert w.layer_load_tasks[0][0].block_ranges == []
    assert bld.build_addrs(w.layer_load_tasks[0][0].shared_block_data, 0).gvas_array.size == 0
    loader.on_layer_load_ready(0)
    assert loader.take_step_fence()[0] is True
    _chk2((c_k, c_s), pool_np.view(np.uint8), 1, (0, pb_k), (pb_k, pb_s))
    loader.close()
    assert len(loader._ring) == 0
    del _hybm_handle


def test_ensure_ring_capacity_growth_and_partial_oom_heal(sim_env):
    ops, lib, _ = sim_env
    nb, pr, pb_k, pb_s = 16, 16, 16 * 128, 16 * 2
    p_str, pages = 64 + pb_k + pb_s + 32, list(range(1, 11))
    pool_np, gvas, exporter, sh0, w = _sim_w(ops, lib, nb, 2, p_str, pages, seed=113, num_groups=2)
    sh1 = ct.make_shared(_a64(pages), _a64([int(gvas[p]) for p in pages]))
    w.layer_load_tasks = [[ct.make_task(0, sh0, ["r"], group_id=0)], [ct.make_task(1, sh1, ["r"], group_id=1)]]
    c_k0, c_s0, c_k1, c_s1 = _z(nb, pr, 1, 128), _z(nb, pr, 1, 2), _z(nb, pr, 1, 128), _z(nb, pr, 1, 2)
    bld0 = _bld2([c_k0, c_s0], p_str, 64, pb_k, pb_s)
    tok1 = ns(group_block_len={1: [pb_k, pb_s]}, group_kv_caches_base_addr={1: [c_k1.data_ptr(), c_s1.data_ptr()]})
    tok1.group_block_stride, tok1.group_layer_cache_entry_offsets = {1: [pb_k, pb_s]}, {1: [0, 2]}
    bld1 = lkt.LayerBatchBuilder(tok1, p_str, 1, group_id=1, layer_byte_offset=64)
    w.kv_recv_thread.group_builders = {0: bld0, 1: bld1}
    e0 = ct.idx_entry(0, pr, 1, (c_k0, c_s0), (64, 64 + pb_k), (128, 2), (pb_k, pb_s))
    e1 = ct.make_idx_descriptor(_ml(1), 1, 1, 0, pr, pr, (c_k1, c_s1), (64, 64 + pb_k), (128, 2), (pb_k, pb_s), (0, 1))
    loader = did.DdrIndexerDirectLoader(w, entries=[e0, e1], device="cpu", exporter=exporter, ops=ops)
    assert loader._ring[0].dev_bases.numel() == 16
    assert loader.on_after_prepare_step(ns()) is True and loader._ring[0].dev_bases.numel() == 32
    loader.on_layer_load_ready(0), loader.on_layer_load_ready(1)
    assert loader.take_step_fence()[0] is True
    for p in (1, 10):
        _chk2((c_k0, c_s0), pool_np, p, (64, 64 + pb_k), (pb_k, pb_s))
        _chk2((c_k1, c_s1), pool_np, p, (64, 64 + pb_k), (pb_k, pb_s))
    r0 = loader._ring[0]
    r0.host_ids = torch.empty(32, dtype=torch.int32)
    r0.dev_bases = torch.empty(0, dtype=torch.uint64)
    loader._ensure_ring_capacity(r0, 20)
    assert r0.dev_bases.numel() >= 20 and r0.host_ids.numel() >= 20
    loader.close()
