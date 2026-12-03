# SPDX-License-Identifier: Apache-2.0
import ctypes
from typing import Any

import numpy as np
import torch

from tests.ut.distributed.kv_transfer.ddr_indexer_direct import _helpers as ct
from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as skv_ct

GVA, R, _as = ct.HI_GVA, ct.raises, torch.as_strided
u64, u8, i8, i32 = torch.uint64, torch.uint8, torch.int8, torch.int32
_z, _t = (lambda *s, dt=i8: torch.zeros(s, dtype=dt)), (lambda v, dt=i32: torch.tensor(v, dtype=dt))
_sv = lambda raw, n, r, c, st: _as(raw, (n, r, 1, c), (st, c, c, 1))
_zsv = lambda n, r, c, st, dt=i8: _sv(_z(n, st, dt=dt), n, r, c, st)


def _mapped(lib, cb, fn):
    lib.selected_kv_sim_set_mapper(ctypes.cast(cb, ctypes.c_void_p).value)
    try:
        return fn()
    finally:
        lib.selected_kv_sim_set_mapper(None)


def _export_ok(ops, lib, gvas_all, pages: list[int], span_bytes: int):
    cb = skv_ct.MAPPER_CB(lambda g, _mt, ov: (ov.__setitem__(0, g), 0)[1])
    sp, g = int(span_bytes), _t([int(gvas_all[p]) for p in pages], u64)
    sz = torch.full((len(pages),), sp, dtype=u64)
    return _mapped(lib, cb, lambda: ops.selected_kv_export_bases(g, sz, sp, False))


def _chk_load(ops, lib, gvas, pool_np, blks, cs, offs, pbs, dss, sc, p_str, unused=()):
    ops.ddr_indexer_load(_t(blks), _export_ok(ops, lib, gvas, blks, p_str), cs, offs, pbs, dss, sc)
    for p in blks:
        for sub in range(sc):
            for c, off, pb in zip(cs, offs, pbs):
                s0 = off + sub * pb
                ref = torch.from_numpy(pool_np[p, s0 : s0 + pb].copy())
                assert torch.equal(c[p * sc + sub].view(u8).reshape(-1), ref)
    for u in unused:
        for sub in range(sc):
            assert not any(c[u * sc + sub].any() for c in cs)


def test_ddr_indexer_ops_torch_check_input_contracts(sim_env):
    ops, _, _ = sim_env
    ids, bases = _t([0]), _t([4096], u64)
    c0, c1, pb0, pb1 = _z(2, 32, 1, 128), _z(2, 32, 1, 2), 32 * 128, 32 * 2
    ld, o1, p1, p2 = ops.ddr_indexer_load, [0], [pb0], [pb0, pb1]
    c3, p3 = [c0, c1, torch.empty_like(c1)], [pb0, pb1, pb1]
    ids_tr, bases_tr = ids.clone(), bases.clone()
    ids_tr.untyped_storage().resize_(0)
    bases_tr.untyped_storage().resize_(0)
    ov_ds, raw_sh, raw_ov = pb0 + 64, _z(3, 32, 1, 128), _z(2, pb0 + 64)
    ov0, ov1 = _sv(raw_ov[:, :pb0], 2, 32, 128, ov_ds), _sv(raw_ov[:, 32 : 32 + pb1], 2, 32, 2, ov_ds)
    OV, GM = "must not overlap", "geometry mismatch"
    bad = [
        ("int32", 0, ids.to(torch.int64)),
        ("1D int32", 0, ids.view(1, 1)),
        ("1D int32", (0, 1), (torch.arange(4, dtype=i32)[::2], bases[:2])),
        ("block count", (0, 1), (_z(0, dt=i32), torch.empty(0, dtype=u64))),
        ("src_bases", 1, bases.to(torch.int64)),
        ("src_bases", 1, _t([1, 2], u64)),
        ("1 or 2 cache components", (2, 3, 4, 5), ([], [], [], [])),
        ("1 or 2 cache components", (2, 3, 4, 5), (c3, [0, 0, 0], p3, p3)),
        ("matching offset", (2, 4, 5), ([c0, c1], p2, p2)),
        (OV, (2, 3, 4, 5), ([c0, c0], [0, 0], p1 * 2, p1 * 2)),
        (OV, (2, 3, 4, 5), ([ov0, ov1], [0, 0], p2, [ov_ds, ov_ds])),
        (OV, (2, 3, 4, 5), ([raw_sh[0:2], raw_sh[1:3]], [0, 0], p1 * 2, p1 * 2)),
        ("block_scale", 6, 0),
        ("block_scale", 6, 3),
        ("destination page count", (2, 4, 5), ([_z(2)], [1], [1])),
        ("contiguous pages", (2, 4, 5), ([_z(2, 4, 4)[:, ::2]], [8], [8])),
        (GM, 3, [-1]),
        (GM, 4, [pb0 - 4]),
        (GM, 5, [pb0 - 1]),
        (GM, 5, [pb0 + 64]),
        (GM, (2, 4, 5), ([_z(2, 262145)], [262145], [262145])),
        ("block_ids", 0, ids_tr),
        ("src_bases", 1, bases_tr),
    ]
    base_a = [ids, bases, [c0], o1, p1, p1, 1]
    for pat, idx, val in bad:
        a = list(base_a)
        for ix, vl in zip(idx, val) if isinstance(idx, tuple) else ((idx, val),):
            a[ix] = vl
        R(RuntimeError, pat, ld, *a)

    c_tr = _z(2, 32, 1, 128)
    for sz, pat in ((pb0, "storage too small"), (0, "out of bounds")):
        c_tr.untyped_storage().resize_(sz)
        R(RuntimeError, pat, ld, ids, bases, [c_tr], o1, p1, p1, 1)
    c_off_bk = _z(4, 32, 1, 128)
    c_off_bad = _as(c_off_bk, (2, 32, 1, 128), (pb0, 128, 128, 1), storage_offset=8192)
    c_off_bk.untyped_storage().resize_(1024)
    R(RuntimeError, "out of bounds", ld, ids, bases, [c_off_bad], o1, p1, p1, 1)
    R(RuntimeError, "Negative strides", lambda: _as(c0, (2, 32, 1, 128), (-pb0, 128, 128, 1), pb0))


def test_ddr_indexer_load_sfa_bf16_and_lic8(sim_env):
    ops, lib, _ = sim_env
    nb, rows, hdim, m_off = 6, 128, 128, 512
    pb_bf16 = rows * hdim * 2
    p_str, dst_str = m_off + pb_bf16 + 128, pb_bf16 + 256
    pool_np, gvas_all, _ = skv_ct.register_sim_pool(ops, lib, nb, p_str, seed=21)
    c_bf16 = _zsv(nb, rows, hdim, dst_str // 2, dt=torch.bfloat16)
    _chk_load(ops, lib, gvas_all, pool_np, [1, 3, 4], [c_bf16], [m_off], [pb_bf16], [dst_str], 1, p_str, (0, 2, 5))

    pb_max = 262144
    src_max = np.random.default_rng(25).integers(1, 240, size=pb_max, dtype=np.uint8)
    s_ptr = int(src_max.ctypes.data)
    ct.register_sim_region(ops, lib, s_ptr, pb_max)
    dst_max = _z(1, pb_max)
    ops.ddr_indexer_load(_t([0]), _t([s_ptr], u64), [dst_max], [0], [pb_max], [(1 << 32) + pb_max], 1)
    assert torch.equal(dst_max[0].view(u8), torch.from_numpy(src_max.copy()))

    for sc in (1, 2):
        lib.selected_kv_sim_reset()
        nb_c8, pr_c8, pb_k, pb_s = 6, 128, 128 * 128, 128 * 2
        off0, off1 = 13, 13 + sc * pb_k + 7
        p_stride = off1 + sc * pb_s + 64
        p_np, gvas_c8, _ = skv_ct.register_sim_pool(ops, lib, nb_c8, p_stride, seed=30 + sc)
        dp, dk_s, ds_s = nb_c8 * sc, pb_k + 64, pb_s + 32
        c_k, c_s, offs_c8 = _zsv(dp, pr_c8, 128, dk_s), _zsv(dp, pr_c8, 2, ds_s), [off0, off1]
        _chk_load(ops, lib, gvas_c8, p_np, [1, 4, 2], [c_k, c_s], offs_c8, [pb_k, pb_s], [dk_s, ds_s], sc, p_stride)


def test_ddr_indexer_load_dsv4_c4_and_unaligned_datacopypad(sim_env):
    ops, lib, _ = sim_env
    nb, pr, sc, pb0, pb1, o0 = 40, 32, 4, 32 * 128, 32 * 4, 19
    o1 = o0 + sc * pb0 + 13
    p_stride = o1 + sc * pb1 + 37
    pool_np, gvas_all, _ = skv_ct.register_sim_pool(ops, lib, nb, p_stride, seed=41)
    dp, d0_s, d1_s = nb * sc, pb0 + 64, pb1 + 32
    raw0, raw1 = _z(dp, d0_s, dt=u8), _z(dp, d1_s, dt=u8)
    c0, c1 = _sv(raw0, dp, pr, 128, d0_s), _sv(raw1, dp, pr, 4, d1_s)

    un1 = [0, 38, 39] + [p for p in range(1, 38) if p % 3 == 0]
    offs, pbs, dss = [o0, o1], [pb0, pb1], [d0_s, d1_s]
    for blks, unused in (([p for p in range(1, 38) if p % 3 != 0], un1), (list(range(1, 40)), [0])):
        raw0.zero_(), raw1.zero_()
        _chk_load(ops, lib, gvas_all, pool_np, blks, [c0, c1], offs, pbs, dss, sc, p_stride, unused)

    lib.selected_kv_sim_reset()
    odd_pb0, odd_pb1, odd_o0 = 4109, 67, 5
    odd_o1 = odd_o0 + odd_pb0 + 3
    odd_str = odd_o1 + odd_pb1 + 9
    pool_w, gvas_w, _ = skv_ct.register_sim_pool(ops, lib, 2100, odd_str, seed=99)
    addrs_w = _export_ok(ops, lib, gvas_w, list(range(2100)), odd_str)
    v0, v1 = _zsv(2100, 1, odd_pb0, odd_pb0 + 11, dt=u8), _zsv(2100, 1, odd_pb1, odd_pb1 + 7, dt=u8)
    ds_o = [odd_pb0 + 11, odd_pb1 + 7]
    ops.ddr_indexer_load(
        torch.arange(2100, dtype=i32), addrs_w, [v0, v1], [odd_o0, odd_o1], [odd_pb0, odd_pb1], ds_o, 1
    )
    assert lib.selected_kv_sim_peak_queue() <= 2
    for idx in (0, 1, 2047, 2048, 2099):
        assert torch.equal(v0[idx].reshape(-1), torch.from_numpy(pool_w[idx, odd_o0 : odd_o0 + odd_pb0].copy()))
        assert torch.equal(v1[idx].reshape(-1), torch.from_numpy(pool_w[idx, odd_o1 : odd_o1 + odd_pb1].copy()))


def test_ddr_indexer_kernel_traps_and_hybm_dlopen_lifecycle(sim_env):
    ops, lib, _ = sim_env
    c0, pb = _z(4, 32, 1, 128), 32 * 128
    src: Any = np.zeros(pb, dtype=np.uint8)
    src_ptr = int(src.ctypes.data)
    ct.register_sim_region(ops, lib, src_ptr, pb)

    before, inv = lib.selected_kv_sim_trap_count(), "Invalid DDR indexer block ID"
    for pat, blk, base, sc in (
        (inv, -1, src_ptr, 1),
        (inv, 2, src_ptr, 2),
        (inv, 0, 0, 1),
        ("source address overflow", 0, (1 << 64) - 8, 1),
    ):
        R(RuntimeError, pat, ops.ddr_indexer_load, _t([blk]), _t([base], u64), [c0], [0], [pb], [pb], sc)
    assert lib.selected_kv_sim_trap_count() == before + 4

    buf: Any = np.arange(3 << 20, dtype=np.uint8)
    bd = int(buf.ctypes.data)
    _m = lambda g, mt, ov: -1 if mt != 1 or g < GVA or g >= GVA + (3 << 20) else (ov.__setitem__(0, bd + g - GVA), 0)[1]
    cb = skv_ct.MAPPER_CB(_m)
    g_mix, s_mix = _t([GVA, GVA + (64 << 10), GVA + (10 << 20), GVA], u64), torch.full((4,), 4 << 10, dtype=u64)

    def _chk_mix():
        R(RuntimeError, "No live device mapping", ops.selected_kv_export_bases, g_mix, s_mix, 4096, False)
        assert ops.selected_kv_export_bases(g_mix, s_mix, 4096, True).tolist() == [bd, bd + (64 << 10), 0, bd]

    _mapped(lib, cb, _chk_mix)

    pk_ds = pb + 64
    raw_pk = _z(2, pk_ds)
    pk_c0, pk_c1 = _sv(raw_pk[:, :pb], 2, 32, 128, pk_ds), _sv(raw_pk[:, pb:], 2, 32, 2, pk_ds)
    src_pk = np.random.default_rng(7).integers(1, 200, size=pb + 64, dtype=np.uint8)
    sp = int(src_pk.ctypes.data)
    ct.register_sim_region(ops, lib, sp, pb + 64)
    ops.ddr_indexer_load(_t([1]), _t([sp], u64), [pk_c0, pk_c1], [0, pb], [pb, 64], [pk_ds, pk_ds], 1)
    assert torch.equal(pk_c0[1].view(u8).reshape(-1), torch.from_numpy(src_pk[:pb].copy()))
    assert torch.equal(pk_c1[1].view(u8).reshape(-1), torch.from_numpy(src_pk[pb : pb + 64].copy()))


def test_ddr_indexer_selftest_strided_view_two_component(sim_env):
    ops, _, _ = sim_env
    pb0, pb1, pad = 4096, 64, 64
    o0, o1 = pad, pad + pb0
    c0_ref = ((torch.arange(pb0) % 59) + 3).to(i8).clone()
    c1_ref = (-((torch.arange(pb1) % 47) + 5).to(i8)).clone()
    src_cpu = torch.full((pad + pb0 + pb1,), -0x25, dtype=i8)
    src_cpu[o0 : o0 + pb0], src_cpu[o1 : o1 + pb1] = c0_ref, c1_ref
    sp = int(src_cpu.data_ptr())
    ct.register_sim_region(ops, sim_env[1], sp, int(src_cpu.numel()))

    d0, d1 = _zsv(3, 32, pb0 // 32, pb0 + 64), _zsv(3, 32, pb1 // 32, pb1 + 32)
    ops.ddr_indexer_load(_t([1]), _t([sp], u64), [d0, d1], [o0, o1], [pb0, pb1], [pb0 + 64, pb1 + 32], 1)
    assert torch.equal(d0[1].reshape(-1), c0_ref) and torch.equal(d1[1].reshape(-1), c1_ref)
    assert all(not bool(d0[p].any()) and not bool(d1[p].any()) for p in (0, 2))
