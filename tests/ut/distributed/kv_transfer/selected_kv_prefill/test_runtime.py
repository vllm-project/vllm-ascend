# SPDX-License-Identifier: Apache-2.0
import queue
import threading
from typing import Any
from unittest.mock import MagicMock, create_autospec

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata
from vllm.v1.worker.gpu import kv_connector as gpu_kvc

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as ct
from vllm_ascend.attention import dsa_v1, sfa_v1
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.direct_gva_step_controller import (
    HookState,
    StepFenceHandoff,
)
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan, runtime

R, np, torch, ns = ct.raises, ct.np, ct.torch, ct.ns
_a64, _z = (lambda v: np.array(v, np.int64)), (lambda *s, dt=torch.int8: torch.zeros(s, dtype=dt))
_t = lambda v, dt=torch.int32: torch.tensor(v, dtype=dt)
_sh = lambda a, b, **k: ct.make_shared(_a64(a), _a64(b), **k)
i8, i32, f32 = torch.int8, torch.int32, torch.float32
_rm_set = lambda spy: {k for c in spy.call_args_list for k in c.args[0]}
_ml = ct.ml


def _bind_r(rt, *specs):
    reqs, sched, ids = [s[0] for s in specs], {s[0].req_id: s[1] for s in specs}, [s[0].req_id for s in specs]
    qs, bh = [0], [s[2] for s in specs]
    for _, q, _ in specs:
        qs.append(qs[-1] + q)
    so = ns(kv_connector_metadata=ns(requests=reqs), num_scheduled_tokens=sched)
    ib = ns(req_ids=ids, query_start_loc_np=np.array(qs, np.int32), num_computed_tokens_np=np.array(bh, np.int32))
    return rt.bind(so, ib)


def _ba(rt, ln, tk, caches, tbl, n_tok, pr):
    rt.before_attention(ln, tk, caches, block_table=tbl, num_actual_tokens=n_tok, page_rows=pr)
    rt.after_attention(ln)


def _chk(cache, pool, dp, row, off, rb, spg=None, msg=None):
    exp = torch.from_numpy(pool[dp if spg is None else spg, off : off + rb].view(np.int8).copy())
    assert torch.equal(cache[dp, row, 0].view(i8), exp), msg


def _e2e_run(rt, w, nl, specs, lns_caches, tk, tbl, pr):
    rt.begin_step()
    assert _bind_r(rt, *specs) is True
    w.next_layer_to_submit = nl
    for ev in w.layer_load_finished_events[:nl]:
        ev.set()
    for ln, cs in lns_caches:
        _ba(rt, ln, tk, cs, tbl, sum(s[1] for s in specs), pr)
    rt.finish()


def _sim_rt(ops, lib, nb, pr, sc, rb, m_off, pages_ok, **kw):
    p_str = kw.pop("p_str", m_off + pr * sc * rb + 128)
    sd, mp_p = kw.pop("seed", 19), kw.pop("mapped", None)
    pool_np, gvas, exp = ct.register_sim_pool(ops, lib, nb, p_str, seed=sd, mapped_pages=mp_p)
    nl, sbs, wkw = kw.pop("nl", 1), kw.pop("sbs", pr * sc), kw.pop("wkw", {})
    w = ct.sh_worker(nb, nl, gvas, p_str, pages_ok, sched_block_size=sbs, **wkw)
    caches, ekw = kw.pop("caches", None) or (_z(nb * sc, pr, 1, rb),), kw.pop("ekw", {})
    o_a, r_a, d_a = ekw.pop("offs", (m_off,)), ekw.pop("rbs", (rb,)), ekw.pop("dstr", None)
    entries = kw.pop("entries", None) or [ct.entry(kw.pop("ln", _ml(0)), pr, sc, caches, o_a, r_a, d_a, **ekw)]
    return pool_np, gvas, exp, caches, entries, w, ct.make_rt(w, entries, kw.pop("owners", None), exporter=exp, **kw)


def _timed(fn, cb):
    t = threading.Timer(0.01, cb)
    t.start()
    try:
        fn()
    finally:
        t.join(timeout=1.0)


def test_runtime_e2e_sfa_glm53_glm52_prefetch_and_heterogeneous_batch(sim_env):
    """Verify end-to-end runtime prefetch, layer rotation, and batch validation."""
    ops, lib, env = sim_env
    nb, sched_r, kern_r, rb, m_off = 14, 512, 128, 528, 2048
    sc, d_str, p_str = sched_r // kern_r, kern_r * (528 + 64), m_off + 512 * 528 + 256
    bk0, bk_d = _z(nb * sc, d_str), _z(nb * sc, d_str)
    c0, c_d = [torch.as_strided(b, (nb * sc, kern_r, 1, rb), (d_str, rb, rb, 1)) for b in (bk0, bk_d)]
    bk0.view(i8)[10 * sc * d_str : 11 * sc * d_str], bk0.view(i8)[8 * sc * d_str : 9 * sc * d_str] = 0x2B, 0x2C

    pages_sel, sh_e = [1, 2, 3, 4, 5, 6, 7, 9, 8], _sh([], [])
    rk = dict(
        max_num_batched_tokens=32, max_num_seqs=4, max_model_len=8192, max_topk_width=2051, min_history_tokens=512
    )
    sk = dict(p_str=p_str, nl=2, sbs=sched_r, wkw=dict(save_shared=sh_e, num_groups=2), caches=(c0,))
    kw_s = sk | rk | {"ekw": dict(dstr=(d_str,))}
    pool_np, gvas, sim_exp, _, [e0], w, rt = _sim_rt(ops, lib, nb, kern_r, sc, rb, m_off, [*pages_sel[:8], 10], **kw_s)
    mamba_t = ct.make_task(0, _sh([12], [int(gvas[12])]), ["m"], group_id=1)
    w.layer_load_tasks[0].append(mamba_t)
    g_s = [int(gvas[p]) for p in pages_sel[:8]]
    r_sel = ct.make_req("r_sel", 4096, 2, pages_sel, g_s, num_groups=2, block_ids_by_group=[pages_sel, [12]])
    r_den = ct.make_req("r_dense", 256, 2, [10, 11], [int(gvas[10])], num_groups=2, block_ids_by_group=[[10, 11], [13]])

    tk = torch.full((4, 2051), -1, dtype=i32)
    tbl_r: Any = np.zeros((2, 10 * sc), dtype=np.int32)
    tk[0, :3], tk[1, 2050] = _t([5, 513, 3585]), 4095
    tbl_r[0, : 9 * sc] = [p * sc + s for p in pages_sel for s in range(sc)]
    tbl_r[1, : 2 * sc] = [p * sc + s for p in (10, 11) for s in range(sc)]
    tbl = torch.from_numpy(tbl_r)
    _e2e_run(rt, w, 0, [(r_sel, 2, 4096), (r_den, 2, 256)], [(e0.layer_name, (c0,))], tk, tbl, kern_r)
    assert w.layer_load_tasks[0][0].shared_block_data.omitted_entries[-1].block_mask.tolist() == [True] * 8 + [False]
    assert w.layer_load_tasks[0][1] is mamba_t
    for tok in (5, 513, 3585, 4095):
        dp = int(tbl[0, tok // kern_r])
        _chk(c0, pool_np, dp, tok % kern_r, m_off + (dp % sc) * kern_r * rb + (tok % kern_r) * rb, rb, dp // sc)
    assert (bk0.view(i8)[10 * sc * d_str : 11 * sc * d_str] == 0x2B).all()
    assert (bk0.view(i8)[8 * sc * d_str : 9 * sc * d_str] == 0x2C).all()
    sf0 = rt.take_step_fence()
    assert isinstance(sf0, StepFenceHandoff) and sf0.step_committed is True and sf0.ddr_done_fence is not None
    rt.close()

    slots, l_ns = [_z(nb, kern_r, 1, rb) for _ in range(2)], [_ml(i) for i in range(3)]
    e_rot = [ct.entry(l_ns[i], kern_r, 1, (slots[i % 2],), (m_off,), (rb,), lid=i) for i in range(3)]
    req2, tk2, tbl2 = (
        ct.make_req("r2", 256, 2, [1, 2, 3], [int(gvas[1]), int(gvas[2])]),
        torch.full((2, 2048), -1, dtype=i32),
        _t([[1, 2]]),
    )
    tk2[0, 0] = 5

    def _start_rot(ents=e_rot, **kw):
        wi = ct.sh_worker(nb, 3, gvas, p_str, [1, 2])
        rti = ct.make_rt(wi, ents, {n: l_ns[0] for n in l_ns} if len(ents) > 1 else None, exporter=sim_exp, **kw)
        rti.begin_step()
        return wi, rti, _bind_r(rti, (req2, 2, 256))

    w2, rt2, ok2 = _start_rot()
    assert ok2 is True
    fences: list[Any] = []
    for step_idx in range(3):
        if step_idx > 0:
            sh_r = _sh([1, 2], [int(gvas[1]), int(gvas[2])])
            w2.next_layer_to_submit = 0
            w2.layer_load_tasks = [[ct.make_task(i, sh_r, ["r"])] for i in range(3)]
            for ev in w2.layer_load_finished_events:
                ev.clear()
            rt2.begin_step()
            assert _bind_r(rt2, (req2, 2, 256)) is True
            if step_idx == 2:
                assert rt2.step.ring is rt2._ring[0] and fences[0].synchronized == 1
                assert rt2.step.prev_compute_done is not None
        w2.next_layer_to_submit = 3
        w2.layer_load_finished_events[0].set(), w2.layer_load_finished_events[1].set()
        if step_idx == 2:
            env.event_log.clear()
            prev_cd = rt2.step.prev_compute_done
        tk_step = tk2.unsqueeze(1) if step_idx == 1 else tk2
        if step_idx == 1:
            tk_step[0, 0, 1] = 135
        _ba(rt2, l_ns[0], tk_step, (slots[0],), tbl2, 2, kern_r)
        assert rt2.step.prefetched[l_ns[1]] is not None
        _ba(rt2, l_ns[1], tk_step, (slots[1],), tbl2, 2, kern_r)
        if step_idx == 0:
            assert rt2.step.prefetched[l_ns[2]] is None and 2 in rt2.step.pending_main
        rt2.on_layer_load_ready(2)
        assert rt2.step.prefetched[l_ns[2]] is not None and 2 not in rt2.step.pending_main
        _ba(rt2, l_ns[2], tk_step, (slots[0],), tbl2, 2, kern_r)
        if step_idx == 2:
            assert any(op == "wait" and ev is prev_cd for _s, op, ev in env.event_log)
        rt2.finish()
        sf = rt2.take_step_fence()
        assert isinstance(sf, StepFenceHandoff) and sf.step_committed is True
        fe = sf.ddr_done_fence
        if step_idx == 1:
            for sl in slots:
                _chk(sl, pool_np, 2, 7, m_off + 7 * rb, rb)
            tk2[0, 1] = -1
        fences.append(fe)
    for sl in slots:
        _chk(sl, pool_np, 1, 5, m_off + 5 * rb, rb)
    rt2.close()

    e_pc = ct.entry(l_ns[0], kern_r, 1, (c_d,), (m_off,), (rb,), (d_str,), is_eph=False)
    _, rt_pc, ok_pc = _start_rot([e_pc], enable_prefix_caching=True)
    assert ok_pc is False
    rt_pc.close()

    for mode in ("topk_width", "topk_heads", "unstable_tbl"):
        wg, rtg, ok_g = _start_rot()
        assert ok_g is True
        wg.layer_load_finished_events[0].set()
        wg.next_layer_to_submit, raw_t = 3, _t([[1, 2, 0, 0]])
        tbl_a = raw_t[:, :2]
        if mode == "topk_width":
            tk_w = torch.full((2, rtg.max_topk_width + 1), -1, dtype=i32)
            assert rtg.max_topk_width < tk_w.shape[-1] <= 16384
            R(
                ValueError,
                "max_topk_width",
                rtg.load_layer,
                l_ns[0],
                tk_w,
                (slots[0],),
                block_table=tbl_a,
                num_actual_tokens=2,
                page_rows=kern_r,
            )
        elif mode == "topk_heads":
            R(
                ValueError,
                r"\[T, K\] or \[T, 1, K\]",
                rtg.load_layer,
                l_ns[0],
                torch.full((2, 2, 16), -1, dtype=i32),
                (slots[0],),
                block_table=tbl_a,
                num_actual_tokens=2,
                page_rows=kern_r,
            )
        else:
            _ba(rtg, l_ns[0], tk2, (slots[0],), tbl_a, 2, kern_r)
            tbl_b = raw_t.view(2, 2)
            assert tbl_b.data_ptr() == tbl_a.data_ptr() and (tbl_b.shape, tbl_b.stride()) != (
                tbl_a.shape,
                tbl_a.stride(),
            )
            R(
                ValueError,
                "stable block_table",
                rtg.load_layer,
                l_ns[1],
                tk2,
                (slots[1],),
                block_table=tbl_b,
                num_actual_tokens=2,
                page_rows=kern_r,
            )
        rtg.close()


def test_dsv4_c4_runtime_e2e_aligned_and_unaligned_tail(sim_env):
    ops, lib, _ = sim_env
    nb, c4_pr, rb, m_off = 520, 32, 608, 1024
    c_own, c_fol, ln0, ln1 = _z(nb, c4_pr, 1, rb), _z(nb, c4_pr, 1, rb), _ml(2), _ml(4)
    e0 = ct.entry(ln0, c4_pr, 1, (c_own,), (m_off,), (rb,), tokens_per_row=4)
    e1 = ct.entry(ln1, c4_pr, 1, (c_fol,), (m_off,), (rb,), lid=1, tokens_per_row=4)
    rk = dict(
        seed=41,
        nl=2,
        sbs=128,
        entries=[e0, e1],
        owners={ln0: ln0, ln1: ln0},
        max_num_batched_tokens=8,
        max_model_len=131072,
        min_history_tokens=32768,
    )

    for h_tok, tag in ((65536, "aligned"), (65538, "unaligned_2"), (65540, "unaligned_4")):
        c_own.zero_(), c_fol.zero_()
        has_p, pages, full_b = h_tok % 128 != 0, list(range(1, 514)), list(range(1, 513))
        pool_np, gvas, _, _, _, w, rt = _sim_rt(ops, lib, nb, c4_pr, 1, rb, m_off, pages if has_p else full_b, **rk)
        if has_p:
            c_own[513].fill_(0x3A), c_fol[513].fill_(0x3A)
        req = ct.make_req(
            f"dsv4_{tag}",
            h_tok,
            2,
            pages,
            [int(gvas[b]) for b in full_b] + [0],
            partial=[int(gvas[513])] if has_p else None,
        )
        tk, tbl = torch.full((2, 2048), -1, dtype=i32), _t([pages])
        tk[0, :4] = _t([3, 31, 16380, 16383])
        tk_in = tk.unsqueeze(1) if tag == "unaligned_2" else tk
        _e2e_run(rt, w, 2, [(req, 2, h_tok)], [(ln0, (c_own,)), (ln1, (c_fol,))], tk_in, tbl, c4_pr)
        for ct_i in (c_own, c_fol):
            for rid in (3, 31, 16380, 16383):
                _chk(
                    ct_i,
                    pool_np,
                    int(tbl[0, rid // c4_pr]),
                    rid % c4_pr,
                    m_off + (rid % c4_pr) * rb,
                    rb,
                    msg=(tag, rid),
                )
            assert not has_p or (ct_i[513] == 0x3A).all(), tag
        sf_d = rt.take_step_fence()
        assert isinstance(sf_d, StepFenceHandoff) and sf_d.step_committed is True and sf_d.ddr_done_fence is not None
        rt.close()


def test_sfa_v1_and_dsa_v1_attention_hook_wiring(sim_env, monkeypatch):
    """Verify SFA and DSA attention forward hooks wire into runtime loading."""
    ops, lib, _ = sim_env
    events: list[tuple[str, Any]] = []
    z, mp = (lambda *_a, **_k: None), monkeypatch.setattr

    def _rec_ev(tag: str, val: Any, ret: Any) -> Any:
        events.append((tag, val))
        return ret

    ba = lambda ln, tk, c, **kw: events.append(("before", (ln, tk, len(c), kw)))
    hook_stub = ns(before_attention=ba, after_attention=lambda ln: events.append(("after", ln)))
    sfa_op = lambda *_a, **_k: _rec_ev("sfa_op", None, _z(2, 64, dt=f32))
    topk_buf = _z(4, 16, dt=i32)
    topk_buf[0, 0] = 5
    im_sfa = ct.make_sfa_impl(skip_topk=True, topk_buf=topk_buf)
    s_f = "F:pcp_enabled,is_pcp_decode_sharded,has_indexer,_decode_o_proj_out;"
    s_f += "N:layerwise_kv_cache_hook,g_proj,begin_gate,_parallel_o_proj;"
    s_f += "Z:_start_o_proj_weight_gather,_on_query_ready,_store_packed_kv_cache,_on_kv_cache_written"
    s_kw = dict(
        layer_name=_ml(0),
        enable_sparse_sfa_c8=True,
        qk_rope_head_dim=64,
        q_lora_rank=8,
        kv_lora_rank=8,
        preprocess_type=sfa_v1.PreprocessType.NATIVE,
    )
    s_kw |= dict(
        skip_indexer_pre_process=True,
        selected_kv_cache_hook=hook_stub,
        fused_qkv_a_proj=lambda x: (_z(x.shape[0], 80, dt=f32),),
        q_a_layernorm=lambda x: x,
    )
    s_kw |= dict(
        _q_proj_and_k_up_proj=lambda x: (x, x),
        rope_single=lambda q, c, s: q,
        _v_up_proj=lambda x: x,
        exec_kv=lambda *_a, **_k: (torch.empty(1), torch.empty(1)),
    )
    s_kw |= dict(o_proj=lambda x: (_z(x.shape[0], 64, dt=f32),))
    im_sfa.__dict__.update(ct._spec(s_f, {"Z": z}) | s_kw, _execute_sparse_flash_attention_process=sfa_op)
    for fn in ("wait_for_kv_layer_from_connector", "notify_kv_cache_written", "maybe_save_kv_layer_to_connector"):
        mp(sfa_v1, fn, z)
    kv_sfa = (torch.empty((2, 128, 1, 656), dtype=i8), torch.empty((2, 128, 1, 16), dtype=i8))
    m_d = dict(
        num_input_tokens=2,
        num_actual_tokens=2,
        block_size=128,
        block_table=torch.ones((1, 2), dtype=i32),
        cum_query_lens=[0, 2],
        seq_lens=[130],
        slot_mapping=_z(2, dt=torch.int64),
    )
    meta_sfa = ns(**m_d, cos=torch.empty(1), sin=torch.empty(1))
    im_sfa._forward_impl(im_sfa.layer_name, _z(2, 64, dt=f32), kv_sfa, meta_sfa, output=_z(2, 64, dt=f32))
    sfa_tk = events[0][1][1]
    assert (
        events[0][0] == "before"
        and sfa_tk.shape == (2, 1, 16)
        and events[0][1][2] == 1
        and events[1][0] == "sfa_op"
        and events[2] == ("after", im_sfa.layer_name)
    )
    events.clear()
    im_sfa.selected_kv_cache_hook = None
    im_sfa._forward_impl(im_sfa.layer_name, _z(2, 64, dt=f32), kv_sfa, meta_sfa, output=_z(2, 64, dt=f32))
    assert [e[0] for e in events] == ["sfa_op"]

    events.clear()
    for fn in (
        "notify_kv_cache_written",
        "wait_for_device_metadata",
        "_dsa_layout_kv",
    ):
        mp(dsa_v1, fn, z)
    mp(dsa_v1.DeviceOperator, "unpack_dsa_forward_kv_cache", lambda kv, _r: (*kv[:3], None, None, None))
    op_fn = lambda *_a, **_k: _rec_ev("dsa_op", None, (_z(2, 16, dt=f32),))
    kv_plan = ns(
        get_dsa_sparse_attn_op=lambda: op_fn,
        get_dsa_sparse_attn_base_kwargs=lambda: {},
        add_dsa_sparse_attn_extra_kwargs=lambda kw, **_e: kw,
    )
    im_dsa, ln_dsa = ct.make_dsa_impl(), _ml(2)
    d_kw = dict(
        multistream_dsv4_dsa_overlap=False,
        window_size=128,
        softmax_scale=0.1,
        attn_sink=None,
        vllm_config=ct.make_vllm_config(),
        get_kv_plan=lambda: kv_plan,
    )
    d_kw |= dict(
        selected_kv_cache_hook=hook_stub,
        _mla_prolog_single_stream=lambda *_a, **_k: (_z(2, 16, dt=f32), torch.empty(1), torch.empty(1)),
    )
    dsa_in = _z(2, 1, 2048, dt=i32)
    dsa_in[0, 0, 0] = 3
    im_dsa.__dict__.update(d_kw, _maybe_update_compressed_caches_and_select_topk=lambda **_k: dsa_in)
    cm_d = ct._spec("N:ori_win_left,ori_win_right,vision_swa_indices,dspark_swa_indices")
    cm_d |= dict(
        cos={ln_dsa: _z(4, 16, dt=f32)},
        sin={ln_dsa: _z(4, 16, dt=f32)},
        query_start_loc=_t([0, 2]),
        seq_lens=_t([130]),
        sas_metadata=object(),
    )
    cm_dsa = ns(
        **cm_d,
        cu_cmp_seqlen_list=_t([0, 32]),
        storage_block_size=32,
        block_table=torch.ones((1, 4), dtype=i32),
        slot_mapping=_z(2, dt=torch.int64),
    )
    p_m = ns(num_prefills=1, num_actual_tokens=2, req_metadata=cm_dsa)
    lm_dsa = dsa_v1.AscendDSALayerMetadata(p_m, ns(num_actual_tokens=2, req_metadata=cm_dsa), ns())
    kv_dsa = (_z(4, 32, 1, 608), _z(4, 32, 1, 608), _z(4, 2, 1, 512, dt=f32))
    im_dsa._forward_attention(ln_dsa, _z(2, 16, dt=f32), kv_dsa, lm_dsa)
    dsa_tk = events[0][1][1]
    assert (
        events[0][0] == "before"
        and dsa_tk is dsa_in
        and dsa_tk.shape == (2, 1, 2048)
        and events[0][1][2] == 1
        and events[0][1][3]["page_rows"] == 32
        and events[1][0] == "dsa_op"
        and events[2] == ("after", ln_dsa)
    )
    events.clear()
    im_dsa.compress_ratio = 128
    im_dsa._forward_attention(ln_dsa, _z(2, 16, dt=f32), kv_dsa, lm_dsa)
    assert [e[0] for e in events] == ["dsa_op"]

    p_s, g_s, _, cs_s, [e_s], w_s, rt_s = _sim_rt(ops, lib, 4, 128, 1, 656, 1024, [1, 2], max_model_len=1024)
    _e2e_run(
        rt_s,
        w_s,
        0,
        [(ct.make_req("r_sfa_w", 256, 2, [1, 2, 3], [int(g_s[1]), int(g_s[2])]), 2, 256)],
        [(e_s.layer_name, cs_s)],
        sfa_tk,
        _t([[1, 2]]),
        128,
    )
    _chk(cs_s[0], p_s, 1, 5, 1024 + 5 * 656, 656)
    rt_s.close()

    lib.selected_kv_sim_reset()
    p_d, g_d, _, cs_d, [e_d], w_d, rt_d = _sim_rt(
        ops,
        lib,
        4,
        32,
        1,
        608,
        1024,
        [1, 2],
        sbs=128,
        min_history_tokens=64,
        max_model_len=1024,
        ekw=dict(tokens_per_row=4),
    )
    _e2e_run(
        rt_d,
        w_d,
        0,
        [(ct.make_req("r_dsa_w", 256, 2, [1, 2, 3], [int(g_d[1]), int(g_d[2])]), 2, 256)],
        [(e_d.layer_name, cs_d)],
        dsa_tk,
        _t([[1, 2]]),
        32,
    )
    _chk(cs_d[0], p_d, 1, 3, 1024 + 3 * 608, 608)
    rt_d.close()


def test_rope_sfa_compose_execute_and_multi_component_load(sim_env):
    ops, lib, _ = sim_env
    for mode, n_main, n_idx in (("c8_1_2", 1, 2), ("bf16_2_1", 2, 1), ("bf16_2_2", 2, 2)):
        lib.selected_kv_sim_reset()
        nb, rows, m_off = 4, 128, 1024
        rbs, m_dt, dims = ((656,), i8, (656,)) if n_main == 1 else ((1024, 128), torch.bfloat16, (512, 64))
        cb = [rows * rb for rb in rbs]
        m_caches, i_caches = (
            tuple(_z(nb, rows, 1, cd, dt=m_dt) for cd in dims),
            tuple(_z(nb, rows, 1, 16) for _ in range(n_idx)),
        )
        offs = tuple(m_off + sum(cb[:i]) for i in range(n_main))
        ekw = dict(offs=offs, rbs=rbs, dstr=tuple(cb))
        kw_m = dict(p_str=m_off + sum(cb), seed=70 + n_main + n_idx, caches=m_caches, ekw=ekw, max_model_len=1024)
        pool_np, gvas, _, _, [e0], w, rt = _sim_rt(ops, lib, nb, rows, 1, 0, m_off, [1, 2], **kw_m)
        im = ct.make_sfa_impl()
        im.__dict__.update(
            enable_sparse_sfa_c8=n_main == 1, qk_rope_head_dim=64, has_indexer=True, skip_indexer_pre_process=False
        )
        im.indexer = ns(k_cache=ns(kv_cache=i_caches), num_cache_tensors=n_idx)
        composed = im._compose_sfa_kv_cache(m_caches)
        assert composed is not None and len(composed) == n_main + n_idx, mode
        req = ct.make_req(f"r_{mode}", 256, 1, [1, 2, 3], [int(gvas[1]), int(gvas[2])])
        tk, tbl = torch.full((1, 2048), -1, dtype=i32), _t([[1, 2]])
        tk[0, 0] = 3
        _e2e_run(rt, w, 0, [(req, 1, 256)], [(e0.layer_name, composed[:n_main])], tk, tbl, rows)
        for ci, c_t in enumerate(m_caches):
            _chk(c_t, pool_np, 1, 3, offs[ci] + 3 * rbs[ci], rbs[ci])
        rt.close()


def test_pool_worker_deferred_leases_fences_and_abort_cleanup(patched_npu_env, monkeypatch):
    rm_spy = MagicMock(return_value=0)
    calls: list[str] = []

    def _super_fin(_s, f, _m):
        calls.append("super")
        return f, set()

    monkeypatch.setattr(pool_worker.BaseKVPoolWorker, "get_finished", _super_fin)
    ev_d = ct.FakeEvent(ready=False, _log=patched_npu_env.event_log)
    rt_s = "fail_handoff,abort_step,close,fence_aborted_step,fence_before_initial_recv_submit,"
    rt_s += "on_before_prepare_step,on_after_prepare_step,on_layer_load_ready"
    rt_a = ns(is_unsynced=False, take_step_fence=None, **{k: MagicMock() for k in rt_s.split(",")})
    w_a = ct.make_pool_worker(
        rt=rt_a,
        rm=rm_spy,
        kv_recv_thread=ct.make_recv_thread(request_queue=queue.Queue()),
        _drain_transfer_queues=lambda: calls.append("drain"),
    )
    assert ct.run_fin_keys(w_a, rt_a, {"k_1", "k_2"}, rm_spy, ev_d) == [] and len(w_a._deferred_leases) == 1
    assert set(w_a._lease_refs.elements()) == {"k_1", "k_2"} and "drain" in calls

    rm_spy.reset_mock()
    ev_d.ready = True
    assert ct.run_fin_keys(w_a, rt_a, {"k_3"}, rm_spy) == [("k_1", "k_2"), ("k_3",)]

    rm_spy.reset_mock()
    ev1, ev2 = ct.FakeEvent(False, _log=patched_npu_env.event_log), ct.FakeEvent(False, _log=patched_npu_env.event_log)
    assert (
        ct.run_fin_keys(w_a, rt_a, {"k_shared"}, rm_spy, ev1) == []
        and ct.run_fin_keys(w_a, rt_a, {"k_shared"}, rm_spy, ev2) == []
    )
    assert ev1.synchronized == 1 and rm_spy.call_count == 0
    ev2.ready = True
    assert ct.run_fin_keys(w_a, rt_a, {"k_done"}, rm_spy) == [("k_shared",), ("k_shared",), ("k_done",)]

    rm_spy.reset_mock()
    ev_s = ct.FakeEvent(False, _log=patched_npu_env.event_log)
    w_sync = ct.make_pool_worker(rt=rt_a, rm=rm_spy, async_scheduling=False)
    assert ct.run_fin_keys(w_sync, rt_a, {"k_sync"}, rm_spy, ev_s) == [("k_sync",)] and ev_s.synchronized == 1

    pending_ev = ct.FakeEvent(False, _log=patched_npu_env.event_log)
    sync_at_rm: list[int] = []

    def _rm_mix(_ks):
        sync_at_rm.append(pending_ev.synchronized)
        return 0

    rm_mix = MagicMock(side_effect=_rm_mix)
    h_fail = ns(
        is_unsynced=False,
        take_step_fence=lambda: StepFenceHandoff(False, None),
        fence_aborted_step=lambda: None,
        fail_handoff=MagicMock(),
    )
    h_ok = ns(
        is_unsynced=False,
        take_step_fence=lambda: StepFenceHandoff(True, pending_ev),
        fence_aborted_step=lambda: None,
        fail_handoff=MagicMock(),
    )
    pw_mix = ct.make_pool_worker(
        rm=rm_mix,
        _direct_step_hooks=[h_fail, h_ok],
        _step_load_keys={"k_mix"},
        kv_recv_thread=ct.make_recv_thread(request_queue=queue.Queue()),
    )
    pw_mix.get_finished(set(), ns(preempted_req_ids=set()))
    assert pending_ev.synchronized == 1 and pw_mix._step_load_keys == set()
    pw_mix.wait_for_previous_save()
    assert sync_at_rm == [1] and _rm_set(rm_mix) == {"k_mix"}

    inner, rt_c = (
        create_autospec(gpu_kvc.KVConnector, instance=True),
        create_autospec(runtime.SelectedKVRuntime, instance=True, step=None),
    )
    conn, so_b = (
        runtime.SelectedKVConnector(inner, rt_c),
        ns(kv_connector_metadata=MultiKVConnectorMetadata(metadata=(object(), object()))),
    )
    conn.pre_forward(so_b, "batch")
    (
        rt_c.begin_step.assert_called_once(),
        inner.pre_forward.assert_called_once_with(so_b, "batch"),
        rt_c.bind.assert_called_once_with(so_b, "batch"),
    )
    conn.finish_forward(), rt_c.finish.assert_called_once(), inner.finish_forward.assert_called_once()
    conn.no_forward(so_b), rt_c.abort_step.assert_called_once(), inner.no_forward.assert_called_once_with(so_b)
    conn.close(), rt_c.close.assert_called_once()


def test_real_drain_transfer_queues_abort_and_prepare_step(patched_npu_env, monkeypatch):
    monkeypatch.setattr(pool_worker, "reset_attention_load_gate", lambda: None)
    rm_spy = MagicMock(return_value=0)
    rq: Any = queue.Queue()
    sq: Any = queue.Queue()
    rc, stopped = {"recv": 0, "send": 0}, [False, False]
    _rf, _st = (lambda k: lambda: rc.__setitem__(k, rc[k] + 1)), (lambda idx: lambda: stopped.__setitem__(idx, True))
    _mt = lambda q_x, k, i: ct.make_recv_thread(
        request_queue=q_x, raise_if_failed=_rf(k), stop=_st(i), is_alive=lambda: not stopped[i]
    )
    pw_r = ct.make_pool_worker(rm=rm_spy, kv_recv_thread=_mt(rq, "recv", 0), kv_send_thread=_mt(sq, "send", 1))
    rt_r = ct.make_rt_stub(pw_r)
    pw_r.__dict__.update(
        _direct_step_hooks=[rt_r],
        selected_kv_runtime=rt_r,
        _step_load_keys={"k_q1", "k_q2"},
        _step_leased_gva_meta={1: 64},
    )
    pw_r._layer_load_aborted.set()
    rq.put_nowait("r")
    sq.put_nowait("s")

    def _drain_qs():
        rq.get_nowait()
        rq.task_done()
        sq.get_nowait()
        sq.task_done()

    _timed(rt_r.abort_step, _drain_qs)
    assert rq.unfinished_tasks == 0 and sq.unfinished_tasks == 0 and rc["recv"] >= 1 and rc["send"] >= 1
    assert pw_r._step_load_keys == set() and pw_r._step_leased_gva_meta == {} and _rm_set(rm_spy) == {"k_q1", "k_q2"}

    rm_spy.reset_mock()
    pw_r._step_load_keys = {"k_poison"}
    rt_r.fail_handoff(), pw_r.reclaim_aborted_step_leases()
    assert pw_r._step_load_keys == {"k_poison"} and rm_spy.call_count == 0

    stopped[:], rt_r._state, rt_r._unsynced = [False, False], HookState.READY, False
    rt_r._needs_abort_fence = pw_r._direct_hook_unsynced = False
    stale = [threading.Event(), threading.Event()]
    stale[0].set()
    pw_r.__dict__.update(layer_load_finished_events=stale, next_layer_to_submit=1, current_layer=1)
    for ev_s in (pw_r._layer_load_aborted, pw_r._save_disabled, pw_r.kv_recv_thread.load_disabled):
        ev_s.set()
    seen: list[list[Any]] = []
    pw_r.process_layer_data = lambda reqs, **_kw: seen.append(list(reqs))
    rq.put_nowait("pending_prep")

    def _drain_rq():
        rq.get_nowait()
        rq.task_done()

    _timed(lambda: pw_r.prepare_layerwise_step(ns(requests=["req_next"])), _drain_rq)
    assert not any(ev.is_set() for ev in stale) and not pw_r._layer_load_aborted.is_set()
    assert pw_r.current_layer == 0 and pw_r.next_layer_to_submit == 0 and seen == [["req_next"]]

    pw_r._transfer_threads_started, pw_r.use_layerwise_transfer, pw_r.num_layers = True, True, 2
    pw_r.layer_load_tasks, pw_r.layer_save_tasks = [[], []], [[], []]
    pw_r.m_store.ensure_initialized = lambda: None
    pw_r._build_group_layer_builders = lambda: [object()]
    pw_r._start_kv_transfer_threads()
    assert pw_r.kv_send_thread.group_builders[0] is not pw_r.kv_recv_thread.group_builders[0]
    assert pw_r.kv_send_thread.layer_batch_builder is pw_r.kv_send_thread.group_builders[0]
    assert pw_r.kv_recv_thread.layer_batch_builder is pw_r.kv_recv_thread.group_builders[0]

    seen_done: list[int] = []
    h_done = ns(on_layer_compute_done=seen_done.append)
    pw_sv = ct.make_pool_worker(
        num_layers=2,
        current_layer=0,
        _attention_saved_layers=set(),
        sync_save_events=[ct.FakeEvent(), ct.FakeEvent()],
        layer_save_tasks=[[], []],
        kv_send_thread=ct.make_recv_thread(),
        _direct_step_hooks=[h_done],
    )
    pw_sv.save_kv_layer(ns())
    assert seen_done == [0] and pw_sv.current_layer == 1 and not pw_sv._layer_load_aborted.is_set()
    h_done.on_layer_compute_done = MagicMock(side_effect=RuntimeError("compute_done_boom"))
    R(RuntimeError, "compute_done_boom", pw_sv.save_kv_layer, ns())
    assert pw_sv._layer_load_aborted.is_set()


def test_start_and_stop_selected_kv_lifecycle(patched_npu_env, monkeypatch):
    ln, ix, sz_m, sz_i = _ml(0), _ml(0, "indexer.k_cache"), 4 * 128 * 656, 4 * 128 * 130
    raw_shared = _z(sz_m + sz_i)
    c_m, c_i = raw_shared[:sz_m].view(4, 128, 1, 656), raw_shared[sz_m:].view(4, 128, 1, 130)
    assert c_m.untyped_storage().data_ptr() == c_i.untyped_storage().data_ptr()
    ms, ls = (
        ct.mla_spec(128, 656, i8, cache_sparse_sfa_c8=True),
        ct.idx_spec(128, 128, i8, scale_dim=1, scale_dtype=torch.float16),
    )
    kcfg, impl, inner_c = (
        ct.make_kcfg(4, {ln: ms, ix: ls}),
        ct.make_sfa_impl(),
        create_autospec(gpu_kvc.KVConnector, instance=True),
    )
    impl.layer_name, impl.selected_kv_cache_hook = ln, None
    bld = ct.make_bld([128 * 656, 128 * 130], [c_m.data_ptr(), c_i.data_ptr()], [0, 2])
    pw_l = ct.make_pool_worker(
        num_layers=1,
        num_blocks=4,
        kv_recv_thread=ct.make_recv_thread(bld, group_builders=[bld]),
        kv_caches={ln: c_m, ix: c_i},
    )
    pw_l.__dict__.update(
        _extract_physical_layer_index=lambda _n: 0,
        _groups_for_layerwise_transfer=lambda _l: [(0, 0)],
        _layerwise_reuse_layout=None,
        dspark_prefix_cache=None,
        use_recoverssm=False,
        _dspark_draft_layer_names=set(),
        _set_num_blocks=lambda *_: None,
        _register_kv_caches=lambda tc, *_: pw_l.__dict__.update(kv_caches=tc),
        load_async=False,
    )
    monkeypatch.setattr(runtime, "get_kv_transfer_group", lambda: ns(connector_worker=pw_l))
    monkeypatch.setattr(plan, "load_default_exporter", lambda _w=None: lambda g, *_a: g)
    monkeypatch.setattr("torch.ops._C_ascend", MagicMock(), raising=False)
    bud = plan.SelectedKVBudget.reserve(
        raw_shared.untyped_storage().nbytes() + (1 << 20) + 1024, 128 * 656, 1 << 20, 64, 0
    )
    sfc = {ln: ns(impl=impl, kv_cache=(c_m,)), ix: ns(impl=object(), kv_cache=(c_i,))}
    vc_l, sk_c = (
        ct.make_vllm_config(**{"model_config.max_model_len": 1024}),
        ns(enabled=True, max_query_ratio=0.5, min_history_tokens=128),
    )
    rn_d = dict(
        device="cpu",
        vllm_config=vc_l,
        ascend_config=ns(selected_kv_config=sk_c),
        selected_kv_budget=bud,
        kv_connector=inner_c,
    )
    runner = ns(
        **rn_d,
        compilation_config=ns(static_forward_context=sfc),
        kernel_block_sizes=[128],
        attn_groups=[[ns(layer_names=[ln, ix], kernel_block_size=128, kv_cache_group_id=0)]],
    )
    runtime.start_selected_kv(runner, kcfg)
    rt: Any = runner._selected_kv_runtime
    assert rt is not None and isinstance(runner.kv_connector, runtime.SelectedKVConnector)
    assert impl.selected_kv_cache_hook is rt and pw_l.selected_kv_runtime is rt and rt in pw_l._direct_step_hooks
    pw_l.register_kv_caches({ln: c_m, ix: c_i})
    c_m_new = _z(4, 128, 1, 656)
    R(RuntimeError, "binds KV cache tensors once", pw_l.register_kv_caches, {ln: c_m})
    R(RuntimeError, "binds KV cache tensors once", pw_l.register_kv_caches, {ln: c_m_new, ix: c_i})
    assert pw_l.kv_caches[ln] is c_m and pw_l.kv_caches[ix] is c_i
    runtime.stop_selected_kv(runner)
    assert (
        runner._selected_kv_runtime is None and runner.kv_connector is inner_c and impl.selected_kv_cache_hook is None
    )
    assert pw_l.selected_kv_runtime is None and rt not in pw_l._direct_step_hooks
    assert getattr(rt, "_closed", False) is True
    pw_l.register_kv_caches({ln: c_m_new, ix: c_i})
    assert pw_l.kv_caches[ln] is c_m_new
    runner.kv_connector.pre_forward("s_post_stop", "b_post_stop")
    inner_c.pre_forward.assert_called_once_with("s_post_stop", "b_post_stop")


def test_partial_domain_trim_succeeds_with_explicit_block_scale(sim_env):
    ops, lib, _ = sim_env
    c4_t = [p * 4 + sp for p in range(1, 7) for sp in range(4)]
    c1, c4 = (
        (91, 5, 1, 656, 1024, 3, [5, 133], [1, 2, 3], (2, 5, 0, 5 * 656)),
        (92, 12, 4, 528, 2048, 6, [17, 2559], c4_t, (23, 127, 3, 127 * 528)),
    )
    for seed, nb, sc, rb, m_off, dom_end, tk_i, tbl_r, check_pos in (c1, c4):
        lib.selected_kv_sim_reset()
        pr, sched, dst_s = 128, 128 * sc, 128 * (rb + (64 if sc == 4 else 0))
        raw = _z(nb * sc, dst_s)
        cache = torch.as_strided(raw, (nb * sc, pr, 1, rb), (dst_s, rb, rb, 1)) if sc == 4 else raw.view(nb, pr, 1, rb)
        rk, om_p = (
            dict(seed=seed, max_num_batched_tokens=8, max_model_len=8192, min_history_tokens=sched),
            list(range(1, dom_end)),
        )
        pool_p, gvas, _, _, [e], w, rt = _sim_rt(
            ops, lib, nb, pr, sc, rb, m_off, om_p, caches=(cache,), ekw=dict(dstr=(dst_s,)), **rk
        )
        q_cnt, h_tok = (1, 256) if sc == 1 else (2, 5 * sched)
        req = ct.make_req(f"r_{sc}", h_tok, q_cnt, list(range(1, dom_end + 2)), [int(gvas[p]) for p in om_p])
        tk = torch.full((q_cnt, 2048), -1, dtype=i32)
        tk[0, :2] = _t(tk_i)
        _e2e_run(rt, w, 0, [(req, q_cnt, h_tok)], [(e.layer_name, (cache,))], tk, _t([tbl_r]), pr)
        dp, r_idx, sub, r_off = check_pos
        _chk(cache, pool_p, dp, r_idx, m_off + sub * pr * rb + r_off, rb, 2 if sc == 1 else 5)
        rt.close()


def test_runtime_bind_heterogeneous_va_probe_and_overflow_guards(sim_env, monkeypatch):
    ops, lib, _ = sim_env
    nb, pr, rb, m_off = 10, 128, 656, 1024
    pool_np, gvas, _, [cache], [e0], w, rt = _sim_rt(
        ops, lib, nb, pr, 1, rb, m_off, [1, 2, 3, 4], seed=107, mapped=[1, 2, 3], max_num_seqs=4
    )
    r_loc, r_rem = (
        ct.make_req("r_loc", 256, 2, [1, 2, 5], [int(gvas[1]), int(gvas[2])]),
        ct.make_req("r_rem", 256, 2, [3, 4, 6], [int(gvas[3]), int(gvas[4])]),
    )
    tk_h, tbl_h = torch.full((4, 2), -1, dtype=i32), _t([[1, 2], [3, 4]])
    tk_h[0, :2] = _t([0, 128])
    _e2e_run(rt, w, 0, [(r_loc, 2, 256), (r_rem, 2, 256)], [(e0.layer_name, (cache,))], tk_h, tbl_h, pr)
    assert (
        w.layer_load_tasks[0][0].shared_block_data.omitted_entries[-1].block_mask.tolist() == [True, True, False, False]
        and not cache[3:5].any()
    )
    for b in (1, 2):
        _chk(cache, pool_np, b, 0, m_off, rb)

    rt.exporter = lambda gvas_np, *_a: np.zeros_like(gvas_np)
    w.layer_load_tasks[0][0].shared_block_data = _sh([1, 2], [int(gvas[1]), int(gvas[2])])
    rt.begin_step()
    assert _bind_r(rt, (r_loc, 2, 256)) is False
    fake_tr = plan.TrimmedPlan(_a64([1, 2]), np.zeros(2, np.uint64), {}, {"r_loc"}, 4)
    monkeypatch.setattr(plan, "trim_load_plan", lambda *_a, **_k: fake_tr)
    rt._ring[rt._step_seq % plan.RING_DEPTH].host_bases.fill_(0x99)
    assert _bind_r(rt, (r_loc, 2, 256)) is False and (rt._ring[rt._step_seq % plan.RING_DEPTH].host_bases == 0x99).all()

    fake_tr_ok = plan.TrimmedPlan(_a64([1, 2]), _a64([int(gvas[1]), int(gvas[2])]), {}, {"r_loc"}, 4)
    monkeypatch.setattr(plan, "trim_load_plan", lambda *_a, **_k: fake_tr_ok)
    ring_prep = rt._ring[rt._step_seq % plan.RING_DEPTH]
    monkeypatch.setattr(ring_prep.h2d_ev, "record", MagicMock(side_effect=RuntimeError("mid_setup_boom")))
    R(RuntimeError, "mid_setup_boom", _bind_r, rt, (r_loc, 2, 256))
    assert rt._state == HookState.PREPARING and rt.step is None
    R(RuntimeError, "step has failed", rt.on_layer_load_ready, 0)
    R(RuntimeError, "step has failed", rt.finish)
    sf_prep = rt.take_step_fence()
    assert isinstance(sf_prep, StepFenceHandoff) and sf_prep.step_committed is False and sf_prep.ddr_done_fence is None
    assert rt._state == HookState.READY
    rt.close()

    lib.selected_kv_sim_reset()
    w32 = ct.make_worker_stub(4, 1, _sh([1], [int(gvas[1])]), sched_block_size=32)
    rt32 = ct.make_rt(w32, [ct.entry(_ml(0), 32, 1, (_z(4, 32, 1, rb),), (m_off,), (rb,))], max_model_len=1048576)
    rt32.begin_step()
    assert _bind_r(rt32, (ct.make_req("r_huge", 600_000, 1, [1, 2], [int(gvas[1])]), 1, 600_000)) is False
    assert lib.selected_kv_sim_trap_count() == 0
    rt32.close()


def test_connector_pre_forward_exception_and_unsynced_lease_safety(patched_npu_env, monkeypatch):
    rm_spy = MagicMock(return_value=0)
    pw_w = ct.make_pool_worker(rm=rm_spy, _step_load_keys={"k_bind_1", "k_bind_2"}, _step_leased_gva_meta={1: 64})
    rt_r = ct.make_rt_stub(pw_w, record_scheduler_requests=lambda _so: None, begin_step=lambda: None)
    pw_w._direct_step_hooks = [rt_r]
    conn = runtime.SelectedKVConnector(create_autospec(gpu_kvc.KVConnector, instance=True), rt_r)

    rt_r.bind = MagicMock(side_effect=RuntimeError("h2d_boom"))
    R(RuntimeError, "h2d_boom", conn.pre_forward, ns(kv_connector_metadata=None), "batch")
    assert rt_r.is_unsynced is False and pw_w._step_load_keys == set() and _rm_set(rm_spy) == {"k_bind_1", "k_bind_2"}

    rm_spy.reset_mock()
    pw_w._step_load_keys = {"k_fence_hold"}

    def _fail_sync(*_a, **_k):
        rt_r._state = HookState.POISONED_UNSYNCED
        raise RuntimeError("fence_sync_boom")

    rt_r.bind = MagicMock(side_effect=_fail_sync)
    R(RuntimeError, "fence_sync_boom", conn.pre_forward, ns(kv_connector_metadata=None), "batch")
    assert rt_r.is_unsynced is True and pw_w._step_load_keys == {"k_fence_hold"} and rm_spy.call_count == 0

    monkeypatch.setattr(pool_worker.BaseKVPoolWorker, "get_finished", lambda _s, f, _m: (f, set()))
    pw_w._held_removes.update(["k_held_prev"])
    pw_w.get_finished(set(), ns(preempted_req_ids=set()))
    assert rm_spy.call_count == 0 and pw_w._step_load_keys == {"k_fence_hold"} and "k_held_prev" in pw_w._held_removes

    rt_r._state = HookState.STOPPED_SYNCED
    assert rt_r.is_poisoned is True and rt_r.is_unsynced is False
    pw_w.reclaim_aborted_step_leases()
    assert pw_w._step_load_keys == set() and _rm_set(rm_spy) >= {"k_fence_hold", "k_held_prev"}

    rm_spy.reset_mock()
    rt_r._state, rt_r._unsynced, rt_r._needs_abort_fence, pw_w._direct_hook_unsynced = (
        HookState.READY,
        False,
        False,
        False,
    )
    rt_r.begin_step = runtime.SelectedKVRuntime.begin_step.__get__(rt_r, runtime.SelectedKVRuntime)
    rt_r.bind = MagicMock(return_value=False)
    rt_r.step = ns(
        lock=threading.RLock(), failed=False, pending_main={}, ring=ns(ddr_fence=None, ddr_done=None, compute_done=None)
    )
    pw_w._step_load_keys = {"k_step_n_mid_fwd"}
    conn.pre_forward(ns(kv_connector_metadata=None), "batch")
    assert pw_w._step_load_keys == set() and _rm_set(rm_spy) == {"k_step_n_mid_fwd"}

    rm_spy.reset_mock()
    rt_r._ring = [ns(ddr_fence=None), ns(ddr_fence=None)]
    rt_r._acquire_ring_slot()
    assert rt_r._state == HookState.PREPARING and rt_r.step is None
    pw_w._step_load_keys = {"k_prep_abort"}
    rt_r.abort_step()
    assert rt_r._state == HookState.READY and pw_w._step_load_keys == set() and _rm_set(rm_spy) == {"k_prep_abort"}

    rm_spy.reset_mock()
    rt_r._acquire_ring_slot()
    assert rt_r._state == HookState.PREPARING
    pw_w._step_load_keys = {"k_prep_begin"}
    rt_r.begin_step()
    assert rt_r._state == HookState.READY and pw_w._step_load_keys == set() and _rm_set(rm_spy) == {"k_prep_begin"}

    rm_spy.reset_mock()
    pw_w._step_load_keys, rt_r._state = {"k_begin_boom"}, HookState.ABORTED
    rt_r.begin_step = MagicMock(side_effect=RuntimeError("begin_step_boom"))
    R(RuntimeError, "begin_step_boom", conn.pre_forward, ns(kv_connector_metadata=None), "batch")
    assert pw_w._step_load_keys == set() and _rm_set(rm_spy) == {"k_begin_boom"}

    order: list[str] = []
    rm_s = MagicMock(side_effect=lambda ks: (order.append(f"rm:{tuple(ks)}"), 0)[1])
    pw_sib = ct.make_pool_worker(rm=rm_s, _step_load_keys={"k_sib"})
    rt_sib = ct.make_rt_stub(pw_sib)
    sib_fns = dict(fence_aborted_step=lambda: order.append("sibling_fence"), on_layer_load_ready=lambda *_a: None)
    pw_sib._direct_step_hooks = [rt_sib, ns(**sib_fns, is_unsynced=False)]
    rt_sib.abort_step()
    assert order == ["sibling_fence", "rm:('k_sib',)"]

    rt_w, base_c = ct.make_rt_stub(pw_sib), create_autospec(gpu_kvc.KVConnector, instance=True)
    outer_c = ns(_connector=runtime.SelectedKVConnector(base_c, rt_w))
    rn_w = ns(_selected_kv_runtime=rt_w, kv_connector=outer_c, compilation_config=ns(static_forward_context={}))
    runtime.stop_selected_kv(rn_w)
    assert rn_w.kv_connector is outer_c and outer_c._connector is base_c and rt_w._closed is True


def test_sticky_unsynced_across_close_stop_and_shutdown(patched_npu_env, monkeypatch):
    for case in ("fail_handoff", "thread_timeout", "npu_sync"):
        rm_spy, alive = MagicMock(return_value=0), [case == "thread_timeout"]
        pw = ct.make_pool_worker(rm=rm_spy, _step_load_keys={f"k_{case}"}, _step_leased_gva_meta={1: 64})
        pw.kv_recv_thread = ct.make_recv_thread(request_queue=queue.Queue(), is_alive=lambda a=alive: a[0])
        rt = ct.make_rt_stub(pw, _ring=[ns(ddr_fence=None)], scratch=[1], outputs=[1])
        pw._direct_step_hooks = [rt]
        rn = ns(_selected_kv_runtime=rt, kv_connector=None, compilation_config=ns(static_forward_context={}))
        if case == "fail_handoff":
            rt.fail_handoff()
        else:
            pw.next_layer_to_submit = int(case == "thread_timeout")
            r_evs = ns(ddr_fence=ct.FakeEvent(True), ddr_done=ct.FakeEvent(True), compute_done=ct.FakeEvent(True))
            rt.step = ns(lock=threading.RLock(), failed=False, pending_main={}, ring=r_evs)
            if case == "thread_timeout":
                R(RuntimeError, "KV transfer thread did not exit", rt.abort_step)
                alive[0] = False
            else:
                with monkeypatch.context() as mp:
                    mp.setattr(torch.npu, "synchronize", MagicMock(side_effect=RuntimeError("npu_sync_boom")))
                    R(RuntimeError, "npu_sync_boom", rt.abort_step)
        assert rt.is_unsynced is True
        rt.close()
        assert rt.is_unsynced is True and len(rt._ring) == len(rt.scratch) == len(rt.outputs) == 1
        runtime.stop_selected_kv(rn)
        assert rt.is_unsynced is True and pw._any_hook_unsynced() is True
        pw.shutdown(join_timeout=0.01)
        assert rt.is_unsynced is True and pw._any_hook_unsynced() is True and rm_spy.call_count == 0
        assert pw.m_store.close.call_count == 0
        assert len(rt._ring) == len(rt.scratch) == len(rt.outputs) == 1 and pw._step_load_keys == {f"k_{case}"}

    pw_clean = ct.make_pool_worker()
    rt_clean = ct.make_rt_stub(pw_clean, _ring=[ns(ddr_fence=None)], scratch=[1], outputs=[1])
    pw_clean._direct_step_hooks = [rt_clean]
    rt_clean.close()
    assert len(rt_clean._ring) == len(rt_clean.scratch) == len(rt_clean.outputs) == 0
    pw_clean.shutdown(join_timeout=0.01)
    assert pw_clean.m_store.close.call_count == 1
