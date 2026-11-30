# SPDX-License-Identifier: Apache-2.0
import ctypes
from typing import Any

import pytest

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as ct
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.plan import SCRATCH_SHAPES

np, torch, _wm = ct.np, ct.torch, ct.with_mapper
ae, u64, i8, bf16 = np.testing.assert_array_equal, torch.uint64, torch.int8, torch.bfloat16
_z = lambda *s, dt=torch.int32, d="cpu": torch.zeros(s, dtype=dt, device=d)
_t, _r = (lambda v, dt=torch.int32: torch.tensor(v, dtype=dt)), (lambda p, f, *a: ct.raises(RuntimeError, p, f, *a))
_cln = lambda t, s=0: (lambda c: (c.untyped_storage().resize_(s), c)[1])(t.clone())
_mk_m = lambda seen, fn=None: ct.MAPPER_CB(
    lambda g, m, ov: (seen.append(fn[0](g, m) if fn else m), ov.__setitem__(0, fn[1](g) if fn else g), 0)[2]
)


class GA:
    def __init__(self, shape, dtype, fill=0):
        self.storage = np.full(int(np.prod(shape)) + 16, 0x5A, dtype=dtype)
        self.value = self.storage[8:-8].reshape(shape)
        self.value.fill(fill)
        self.addr, self.tensor = int(self.value.ctypes.data), torch.from_numpy(self.value)

    @staticmethod
    def assert_all(*items) -> None:
        for g in items:
            gd = np.full(8, 0x5A, g.storage.dtype)
            assert (g.storage[:8] == gd).all() and (g.storage[-8:] == gd).all()


@pytest.fixture(scope="module")
def sim():
    return ct.load_host_sim()


def _args(d="cpu"):
    st, sc = _t([[0, 1, 1, 0, 0, 0, 0, 0]] * 2).to(d), [_z(*s, d=d) for s in SCRATCH_SHAPES]
    u = (_z(4, 1, 2048, d=d), sc, [_z(2, 1024, d=d), _z(2, 8, d=d)], [16384], [0], [4], 1024, 128)
    mt, tbl, k = _t([[0, 128, 0, 1], [1, 128, 1, 1]]).to(d), _z(4, 8, d=d)[:, :6] + 1, [_z(8, 128, 1, 656, dt=i8, d=d)]
    return u, (_z(2, 256, d=d), st, _z(8, dt=u64, d=d), mt, tbl, k, [4096], [656], [83968], 128, 1)


def _pool_bases(ops, lib, npages: int, stride: int, seed: int, pages: set[int], span: int):
    seen: list[int] = []
    pool, ord_p = GA((npages, stride), np.uint8), sorted(pages)
    pool.value[:] = np.random.default_rng(seed).integers(1, 250, size=pool.value.shape, dtype=np.uint8)
    bases, gvas = _z(npages, dt=u64), _t([pool.addr + p * stride for p in ord_p], u64)
    sz = torch.full((len(pages),), stride, dtype=u64)
    bases.numpy()[ord_p] = _wm(lib, _mk_m(seen), lambda: ops.selected_kv_export_bases(gvas, sz, span).numpy())
    assert set(seen) == {1}
    return pool, bases


def _union(ops, tk, h, s, q, cap: int, exp=None, pr: int = 128, tpr: int = 1):
    ids, st = GA((len(h), cap), np.int32, -7), GA((len(h), 8), np.int32)
    ops.selected_kv_union_plan(tk, [_z(*sh) for sh in SCRATCH_SHAPES], [ids.tensor, st.tensor], h, s, q, cap, pr, tpr)
    GA.assert_all(ids, st)
    if exp is not None:
        for row, e in enumerate(exp):
            n = len(e)
            assert st.value[row, :5].tolist() == [n, q[row], n + q[row], 0, 0] and np.all(ids.value[row, n:] == -7)
            ae(ids.value[row, :n], e)
    return ids.value.copy(), st.value.copy()


def _copy_run(ops, pool, bases, caches, tbl_r, sels, omitted, cap: int, h: int, q: int, geom):
    offs, rbs, dstr, pr, scale = geom
    reqs, cols = len(sels), tbl_r.shape[1]
    ids, st = GA((reqs, cap), np.int32, -1), GA((reqs, 8), np.int32)
    meta, tbl = GA((reqs, 4), np.int32), GA((reqs, cols + 1), np.int32)
    tbl.value[:, :cols] = tbl_r
    cts = [c.tensor if isinstance(c, GA) else c for c in caches]
    exps = [c.cpu().view(torch.uint8).numpy().copy() for c in cts]
    for r_i, sel in enumerate(sels):
        ids.value[r_i, : len(sel)], st.value[r_i, :2], meta.value[r_i] = sel, [len(sel), q], [r_i, h, r_i * q, q]
        for tok in sel:
            src_pg, sub_pg = (dst_pg := int(tbl.value[r_i, tok // pr])) // scale, dst_pg % scale
            if src_pg in omitted:
                for ci, (off, rb) in enumerate(zip(offs, rbs)):
                    s0 = off + sub_pg * pr * rb + (tok % pr) * rb
                    exps[ci][dst_pg, tok % pr, 0, :] = pool.value[src_pg, s0 : s0 + rb]
    ar = (ids.tensor, st.tensor, bases, meta.tensor, tbl.tensor[:, :cols])
    ops.selected_kv_inplace_copy(*ar, cts, offs, rbs, dstr, pr, scale)
    for c_t, exp in zip(cts, exps):
        ae(c_t.view(torch.uint8).numpy(), exp)
    GA.assert_all(pool, tbl, ids, st, meta)


def _strided_case(ops, lib, npages, dom, pr, scale, rbs, m_off, seed, om, sels, cap, q, **kw):
    fill, dt, t_dt = kw.get("fill", 0x33), kw.get("dt", np.int8), kw.get("t_dt")
    dp, pad_cols, esz, offs = npages * scale, kw.get("pad_cols", (64, 32)), np.dtype(dt).itemsize, [m_off]
    for rb in rbs[:-1]:
        offs.append(offs[-1] + scale * pr * rb + 512)
    span, raw_list, views, dstrs = offs[-1] + scale * pr * rbs[-1], [], [], []
    for ci, rb in enumerate(rbs):
        dstr = pr * (rb + (pad_cols[ci] if ci < len(pad_cols) else 0))
        raw = GA((dp, dstr // esz), dt, fill)
        tv = raw.tensor.view(t_dt) if t_dt else raw.tensor
        vw = torch.as_strided(tv, (dp, pr, 1, rb // esz), (dstr // esz, rb // esz, rb // esz, 1))
        raw_list.append(raw)
        views.append(vw)
        dstrs.append(dstr)
    pool, bases = _pool_bases(ops, lib, npages, span + kw.get("tail_pad", 512), seed, om, span)
    tbl = kw.get("tbl", np.arange(dom * scale, dtype=np.int32).reshape(1, dom * scale))
    _copy_run(
        ops,
        pool,
        bases[:dom].contiguous(),
        views,
        tbl,
        sels,
        om,
        cap,
        dom * scale * pr,
        q,
        (offs, rbs, dstrs, pr, scale),
    )
    assert all((r.value[:, (pr * rb) // esz :] == fill).all() for r, rb in zip(raw_list, rbs))
    assert not (unt := kw.get("untouch")) or (views[0][unt[0] : unt[1]].numpy() == fill).all()
    GA.assert_all(*raw_list)


def test_ops_contracts_exporter_and_union_plan(sim_env):
    ops, lib, _ = sim_env
    assert not hasattr(ops, "selected_kv_li_gather")
    idx: Any = np.arange(2048, dtype=np.int32)
    for dev in ("cpu", "meta"):
        u, c = _args(dev)
        ops.selected_kv_union_plan(*u), ops.selected_kv_inplace_copy(*c)
        for au in (False, True):
            assert ops.selected_kv_export_bases(_z(0, dt=u64, d=dev), _z(0, dt=u64, d=dev), 4096, au).device.type == dev
    mtypes: list[int] = []
    seen_gvas: list[int] = []
    unmap_seen: list[int] = []
    split = [False]
    va_fn = lambda g: g + 0x50000000 + (0x1000 if split[0] and g == 0x100000 + (2 << 20) else 0)
    fk, span, ev = _mk_m(mtypes, (lambda _g, mt: mt, va_fn)), 5 << 20, ops.selected_kv_export_bases
    gvas, sz = _t([0x100000, 0x900000], u64), _t([span + 4096] * 2, u64)
    _r("requires an initialized HyBM mapper", ev, gvas, sz, span)
    ct.raises((RuntimeError, TypeError), None, ev, gvas, sz, 0)
    lib.selected_kv_sim_set_mapper(ctypes.cast(fk, ctypes.c_void_p).value)
    assert ev(gvas, sz, span).tolist() == [0x50100000, 0x50900000] and set(mtypes) == {1}
    _r("exceeds", ev, gvas, _t([span - 1, span + 4096], u64), span)
    split[0] = True
    _r("non-contiguous", ev, gvas[:1], _t([span], u64), span)
    assert ev(_t([0x900000, 0x100000], u64), sz, span, True).tolist() == [0x50900000, 0]
    split[0] = False

    def _um(g, _m, ov):
        unmap_seen.append(int(g))
        bad = 0x200000 <= g < 0x300000
        ov[0] = 0 if bad else g + 0x50000000
        return -2 if bad else 0

    cb_u, mix_g, mix_s = ct.MAPPER_CB(_um), _t([0x100000, 0x200000, 0x900000, 0x200000], u64), _t([4096] * 4, u64)
    lib.selected_kv_sim_set_mapper(ctypes.cast(cb_u, ctypes.c_void_p).value)
    _r("No live device mapping", ev, mix_g, mix_s, 4096, False)
    unmap_seen.clear()
    assert ev(mix_g, mix_s, 4096, True).tolist() == [0x50100000, 0, 0x50900000, 0] and unmap_seen.count(0x200000) == 1

    cb_seen = _mk_m(seen_gvas, (lambda g, _mt: g, va_fn))
    lib.selected_kv_sim_set_mapper(ctypes.cast(cb_seen, ctypes.c_void_p).value)
    sm = 1 << 20
    dup_g, bad_sz = _t([0x100000, 0x900000, 0x100000], u64), _t([sm + 4096, sm - 1], u64)
    assert (
        ev(dup_g, _t([sm + 4096] * 3, u64), sm).tolist() == [0x50100000, 0x50900000, 0x50100000] and len(seen_gvas) == 4
    )
    for pair in (dup_g[:2], _t([0x100000, 0x100000], u64)):
        _r("Component at index 1 exceeds its leased allocation", ev, pair, bad_sz, sm)

    for h, q, md in [(16384, 8, "full"), (524288, 3, "sp"), (1048576, 3, "sp")]:
        r: Any = np.arange(q, dtype=np.int32)[:, None]
        b = ((idx * 17 + (r % 4) * 31) if md == "sp" else (idx + r * 2048)) % h
        if md != "full":
            b[:, -3:] = np.stack([np.full(q, -1, np.int32), h + r[:, 0], np.full(q, h - 1, np.int32)], 1)
        exp = np.unique(b[:, None][(b[:, None] >= 0) & (b[:, None] < h)])
        _union(ops, torch.from_numpy(b[:, None]), [h], [0], [q], max(128, ((len(exp) + 127) // 128) * 128), [exp])

    dual = GA((6, 1, 2048), np.int32, -1)
    dual.value[:2, 0, :5] = [[10, 20, 20, -1, 100], [100, 30, 10, -1, 16384]]
    dual.value[2:, 0, :4] = [
        [20000, 20001, -1, 32768],
        [20001, 20002, 20003, -1],
        [20004, 20000, -1, -1],
        [20005, -1, -1, -1],
    ]
    exp_d = [np.array([10, 20, 30, 100], np.int32), np.arange(20000, 20006, dtype=np.int32)]
    _union(ops, dual.tensor, [16384, 32768], [0, 2], [2, 4], 1024, exp_d)
    GA.assert_all(dual)

    o_i, o_s = _union(ops, torch.from_numpy(np.stack([idx, idx + 2048])[:, None]), [32768], [0], [2], 2048)
    assert (o_s[0, 0], o_s[0, 4]) == (4096, 1) and np.all(o_i == -7)
    for pos, val, h_v in (((2, 0, 99), 65540, 65536), ((1, 0, 5), -2, 65536), ((3, 0, 17), 1048580, 1048576)):
        arr = _z(4, 1, 2048).numpy()
        arr[pos] = val
        ids_o, st_o = _union(ops, torch.from_numpy(arr), [h_v], [0], [4], 1024)
        assert st_o[0, 3] != 0 and np.all(ids_o == -7)
    u_bad = _args()[0]
    for pat, tail in (("Invalid selected H/Q span", (1048577, 1024)), ("Invalid union geometry", (1048576, 1048704))):
        _r(pat, ops.selected_kv_union_plan, *u_bad[:3], [tail[0]], [0], [4], tail[1], 128)

    tk_c4: Any = np.full((8, 1, 2048), -1, dtype=np.int32)
    tk_c4[:, 0, :3] = [10, 4096, 4097]
    _union(ops, torch.from_numpy(tk_c4), [4096], [0], [8], 128, [np.array([10], np.int32)], 32, tpr=4)
    tk_c4[7, 0, 5] = 4098
    ids_oob, st_oob = _union(ops, torch.from_numpy(tk_c4), [4096], [0], [8], 128, pr=32, tpr=4)
    assert st_oob[0, 3] != 0 and np.all(ids_oob == -7)


def test_torch_check_input_contracts(sim):
    ops = sim[0]
    u, c = _args()
    up, ic = ops.selected_kv_union_plan, ops.selected_kv_inplace_copy
    raw, raw_s = _z(8, 128 * 656 + 64, dt=i8), _z(9, 128, 1, 656, dt=i8)
    c_ov0 = torch.as_strided(raw[:, : 128 * 656], (8, 128, 1, 656), (128 * 656 + 64, 656, 656, 1))
    c_ov1 = torch.as_strided(raw[:, 32 : 32 + 128 * 64], (8, 128, 1, 64), (128 * 656 + 64, 64, 64, 1))
    c3 = [c[5][0], _z(8, 128, 1, 656, dt=i8), _z(8, 128, 1, 128, dt=i8)]
    for bad_tk in (u[0].to(torch.int64), _z(4, 2, 2048), _z(4, 1, 4096)[:, :, ::2]):
        _r("Invalid selected TopK", up, bad_tk, *u[1:])
    _r("Invalid selected H/Q span", up, *u[:3], [256, 256], [2, 1], [2, 2], 1024, 128)
    OV, BS, B4 = "must not overlap", "Invalid selected block_scale", (5, 6, 7, 8)
    ic_cases: tuple[tuple[str, int | tuple[int, ...], Any], ...] = (
        ("unit column stride", 4, _z(4, 8)[:, ::2]),
        ("1 or 2 cache components", B4, (c3, [0] * 3, [656, 656, 128], [83968] * 3)),
        (OV, B4, ([c[5][0], c[5][0]], [0, 0], [656, 656], [83968] * 2)),
        (OV, B4, ([c_ov0, c_ov1], [0, 0], [656, 64], [128 * 656 + 64] * 2)),
        (OV, B4, ([raw_s[0:8], raw_s[1:9]], [0, 0], [656, 656], [83968] * 2)),
        ("geometry mismatch", 8, [83967]),
        ("destination page count", 5, [_z(8, dt=i8)]),
        ("contiguous intra-page rows", 5, [_z(8, 128, 1, 1312, dt=i8)[..., ::2]]),
        ("contiguous intra-page rows", 5, [_z(8, 64, 1, 656, dt=i8)]),
        ("page_rows", 9, 4097),
        (BS, 10, 0),
        (BS, 10, 3),
        ("Invalid selected source page domain", (2, 10), (_z(5, dt=u64), 2)),
    )
    for pat, idx, val in ic_cases:
        a = list(c)
        for ix, vl in zip(idx, val) if isinstance(idx, tuple) else ((idx, val),):
            a[ix] = vl
        _r(pat, ic, *a)

    for sz, pat in ((83968, "storage too small"), (0, "out of bounds")):
        _r(pat, ic, *c[:5], [_cln(_z(8, 128, 1, 656, dt=i8), sz)], *c[6:])
    for i in range(2):
        es, o_tr = [_t([0x100000], u64), _t([4096], u64)], [t.clone() for t in u[2]]
        es[i].untyped_storage().resize_(0), o_tr[i].untyped_storage().resize_(0)
        _r("uint64 vectors", ops.selected_kv_export_bases, *es, 4096)
        _r("Union buffers", up, u[0], u[1], o_tr, *u[3:])
    _r("storage too small", up, _cln(u[0]), *u[1:])
    for i in range(5):
        ct.raises(RuntimeError, None, ic, *c[:i], _cln(c[i]), *c[i + 1 :])


def test_rope_c8_dsv4_c4_32row_and_glm53_odd_strided_copy(sim_env):
    ops, lib, _ = sim_env
    om = set(range(548))
    tbl_rows: Any = np.full((1, 8192), 549, dtype=np.int32)
    tbl_rows[0, :547], tbl_rows[0, 8191] = np.arange(547, dtype=np.int32), 547
    sel = np.concatenate([np.arange(1, 70000, dtype=np.int32), np.array([1048575], dtype=np.int32)])
    cache = GA((550, 128, 1, 656), np.int8, 0x2A)
    pool, bases = _pool_bases(ops, lib, 550, 2048 + 128 * 656 + 512, 13, om, 2048 + 128 * 656)
    _copy_run(ops, pool, bases, [cache], tbl_rows, [sel], om, 131072, 1048576, 4, ([2048], [656], [83968], 128, 1))
    assert (lib.selected_kv_sim_peak_queue(), lib.selected_kv_sim_trap_count()) == (2, 0)

    lib.selected_kv_sim_reset()
    bk_tk = GA((3, 2064), np.int32, -99)
    chosen = np.array([512, 639, 640, 769, 902, 1023, 1037, 1324, 1543, 2048, 2177, 2558], np.int32)
    tk_s = bk_tk.tensor[:, :2051]
    tk_s.fill_(-1)
    tk_s[0, :6], tk_s[1, :5] = torch.from_numpy(chosen[:6]), torch.from_numpy(chosen[6:11])
    tk_s[2, 2050], tk_s[2, 100] = int(chosen[11]), 3072
    exp_u = np.sort(chosen)
    _union(ops, tk_s, [3072], [0], [3], 512, [exp_u], pr=128)
    GA.assert_all(bk_tk)
    _strided_case(ops, lib, 6, 6, 128, 4, [528], 4096, 77, {1, 2, 4}, [exp_u], 512, 3, tail_pad=1024, untouch=(12, 16))

    lib.selected_kv_sim_reset()
    c4_sel = np.array([b * 32 + r for b in range(216) for r in range(0, 32, 2)], dtype=np.int32)
    kw_c4 = dict(fill=0x4E, pad_cols=(0,), tail_pad=64)
    _strided_case(ops, lib, 220, 220, 32, 1, [608], 1536, 55, set(range(200)), [c4_sel], 4096, 2, **kw_c4)
    assert (lib.selected_kv_sim_peak_queue(), lib.selected_kv_sim_trap_count()) == (2, 0)


def test_bf16_two_components_page_rows_64_large_q_and_traps(sim_env):
    ops, lib, _ = sim_env
    sel_b, kw_b = [np.array([0, 64, 129, 195, 255, 384, 447], np.int32)], dict(fill=0x1234, dt=np.uint16, t_dt=bf16)
    for rb0, rb1 in ((1024, 128), (520, 132)):
        lib.selected_kv_sim_reset()
        _strided_case(ops, lib, 5, 5, 64, 2, [rb0, rb1], 256, 91, {1, 3}, sel_b, 256, 4, tail_pad=256, **kw_b)

    tk_big = GA((10000, 1, 64), np.int32, -1)
    tk_big.value[:, 0, 0], tk_big.value[9999, 0, 1] = np.arange(10000, dtype=np.int32) % 256, 1024
    _union(ops, tk_big.tensor, [16384], [0], [10000], 512, [np.array([*range(256), 1024], np.int32)], pr=64)
    GA.assert_all(tk_big)

    lib.selected_kv_sim_reset()
    cache_t = GA((6, 128, 1, 528), np.int8, 0x2A)
    _, bases_t = _pool_bases(ops, lib, 6, 2048 + 128 * 528, 7, {3}, 2048 + 128 * 528)
    snap, ids_t, ids_one = cache_t.value.copy(), _z(1, 128) - 1, _z(1, 128) - 1
    ids_t[0, :3], ids_one[0, 0] = _t([5, 7, 260]), 5
    ov_hi, ov_lo = _t([0, 0, 0, (1 << 64) - 4096, 0, 0], u64), _t([0, 0, 0, (1 << 64) - 1024, 0, 0], u64)
    mt_t, ic, st1, tbl3 = (
        _t([[0, 512, 0, 16]]),
        ops.selected_kv_inplace_copy,
        _t([[1, 16, 2, 0, 0, 0, 0, 0]]),
        _t([[3] * 4]),
    )
    for idx, (pat, ids_i, st_i, bs_i, tbl_i) in enumerate(
        (
            ("destination domain", ids_t, _t([[3, 16, 19, 0, 0, 0, 0, 0]]), bases_t, _t([[3, 3, 99, 3]])),
            ("outside history", _t([[512] + [-1] * 127]), _t([[1, 16, 17, 0, 0, 0, 0, 0]]), bases_t, tbl3),
            ("Invalid original-page copy metadata", ids_t, _t([[1, 16, 17, 1, 0, 0, 0, 0]]), bases_t, tbl3),
            ("Invalid selected row address", ids_one, st1, ov_hi, tbl3),
            ("overflows", ids_one, st1, ov_lo, tbl3),
        )
    ):
        before = lib.selected_kv_sim_trap_count()
        _r(pat, ic, ids_i, st_i, bs_i, mt_t, tbl_i, [cache_t.tensor], [2048], [528], [128 * 528], 128)
        assert lib.selected_kv_sim_trap_count() > before
        if idx == 0:
            cache_t.value[:] = 0x2A
        else:
            ae(cache_t.value, snap)


def test_bind_hybm_dlopen_lifecycle(sim_env, tmp_path):
    ops, lib, _ = sim_env
    h_ty = '#include <cstdint>\nextern "C" int32_t hybm_gva_to_va(uint64_t g, uint32_t, uint64_t* o)'
    so_a = ct.compile_hybm_so(tmp_path, "a", f"{h_ty} {{ *o = g + 0x10000000ULL; return 0; }}\n")
    so_b = ct.compile_hybm_so(tmp_path, "b", f"{h_ty} {{ *o = g + 0x20000000ULL; return 0; }}\n")
    so_e = ct.compile_hybm_so(tmp_path, "empty", 'extern "C" int unused_hybm_stub() { return 0; }\n')
    _r("candidate HyBM library paths", ops.selected_kv_bind_hybm, [])
    _r("already initialized native HyBM SDK", ops.selected_kv_bind_hybm, [so_a])
    _h_e, _h_a = ctypes.CDLL(so_e), ctypes.CDLL(so_a)
    ops.selected_kv_bind_hybm(["", so_e, so_a]), ops.selected_kv_bind_hybm([so_a])
    gvas, sz = _t([0x100000, 0x900000], u64), _t([4096, 4096], u64)
    exp_b = lambda: ops.selected_kv_export_bases(gvas, sz, 4096).tolist()
    assert exp_b() == [0x10100000, 0x10900000]
    _h_b = ctypes.CDLL(so_b)
    _r("conflicts with an already bound SDK instance", ops.selected_kv_bind_hybm, [so_b])
    assert exp_b() == [0x10100000, 0x10900000]
    lib.selected_kv_sim_reset()
    _r("requires an initialized HyBM mapper", exp_b)


def test_partial_domain_with_explicit_block_scale(sim_env):
    ops, lib, _ = sim_env
    sel = np.array([512, 643, 902, 1553, 1796, 2047, 2092, 2565, 2818, 3069], dtype=np.int32)
    _strided_case(ops, lib, 12, 6, 128, 4, [528], 2048, 105, {1, 3, 5}, [sel], 256, 2, fill=0x3C, untouch=(16, 20))
    lib.selected_kv_sim_reset()
    kw_b, sel_b = dict(fill=0x1F, pad_cols=(0,), tail_pad=0), [np.array([128, 133, 256, 383], np.int32)]
    _strided_case(ops, lib, 5, 3, 128, 1, [656], 2048, 207, {1, 2}, sel_b, 256, 1, **kw_b)
    c_ovf = _args()[1]
    _r("geometry mismatch", ops.selected_kv_inplace_copy, *c_ovf[:7], [1 << 60], *c_ovf[8:])


def test_selftest_strided_view_union_plan_and_inplace_copy(sim_env):
    ops, lib, _ = sim_env
    rows, rb0, rb1, pad = 128, 528, 128, 64
    o0, o1, idx = pad, pad + rows * rb0, torch.arange(rows)
    c0_ref = ((torch.arange(rb0) % 61) + 1).expand(rows, rb0).clone().to(i8)
    c1_ref = (-((torch.arange(rb1) % 53) + 1)).expand(rows, rb1).clone().to(i8)
    c0_ref[idx % rows, idx % rb0], c1_ref[idx % rows, idx % rb1] = 109, -97
    src = torch.full((pad + rows * (rb0 + rb1),), -0x33, dtype=i8)
    src[o0:o1], src[o1:] = c0_ref.reshape(-1), c1_ref.reshape(-1)
    sg, ss = _t([int(src.data_ptr())], u64), _t([int(src.numel())], u64)
    bases = _wm(lib, _mk_m([]), lambda: ops.selected_kv_export_bases(sg, ss, int(src.numel())))
    tk = torch.full((2, 2064), -99, dtype=torch.int32)[:, :2051].unsqueeze(1)
    tk.fill_(-1)
    tk[0, 0, :2], tk[1, 0, 2050] = 3, 5
    ids, st = _union(ops, tk, [rows], [0], [2], rows, [np.array([3, 5], np.int32)], pr=rows)
    ds0, ds1 = rows * (rb0 + 64), rows * (rb1 + 32)
    d0 = torch.as_strided(_z(2, ds0, dt=i8), (2, rows, 1, rb0), (ds0, rb0, rb0, 1))
    d1 = torch.as_strided(_z(2, ds1, dt=i8), (2, rows, 1, rb1), (ds1, rb1, rb1, 1))
    ar = (torch.from_numpy(ids), torch.from_numpy(st), bases, _t([[0, rows, 0, 2]]), _z(1, 2))
    ops.selected_kv_inplace_copy(*ar, [d0, d1], [o0, o1], [rb0, rb1], [ds0, ds1], rows)
    assert all(torch.equal(d0[0, r, 0], c0_ref[r]) and torch.equal(d1[0, r, 0], c1_ref[r]) for r in (3, 5))
    assert all(not d0[0, r, 0].any() and not d1[0, r, 0].any() for r in range(rows) if r not in (3, 5))
    assert not d0[1].any() and not d1[1].any()


def test_union_layout_cpp_python_coupling(sim):
    ops = sim[0]
    expected = (32, 32, 2048, 64, 8, 1048576, 32768, 512)
    assert tuple(ops.selected_kv_union_layout()) == plan.EXPECTED_UNION_LAYOUT == expected
    plan.verify_union_layout(ops)
    bad_ops = ct.ns(selected_kv_union_layout=lambda: (32, 32, 2048, 64, 8, 1048576, 32768, 511))
    _r("Selected KV union bitmap layout mismatch", plan.verify_union_layout, bad_ops)
