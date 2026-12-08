# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Paged FP8 sparse attention for quant_mode=2.

Adapted from ZYY-ing/vllm_study solution.py at
c0a23d1dda5c9427e64929c5a32e8a5aecbc24c2 (CANN Open Software License 2.0).
The HY4 adapter uses 64-token pages and CATLASS 2.3.0.
"""

import builtins
from dataclasses import dataclass

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack

from .sparse_catlass_compile import compile_kernel


def _vector_layout(count, stride):
    return tla.make_layout(tla.make_shape(count), tla.make_stride(stride))


def _matrix_layout(rows, cols, row_stride, col_stride, tag=None):
    shape = tla.make_shape(rows, cols)
    stride = tla.make_stride(row_stride, col_stride)
    if tag is None:
        return tla.make_layout(shape, stride)
    return tla.make_layout(shape, stride, layoutTag=tag)


def _vector_tensor(ptr, count, stride):
    return tla.make_tensor(ptr, _vector_layout(count, stride))


def _matrix_tensor(ptr, rows, cols, row_stride, col_stride, tag=None):
    return tla.make_tensor(ptr, _matrix_layout(rows, cols, row_stride, col_stride, tag))


def _vector_view(tensor, start, count):
    return tla.tile_view(tensor, tla.make_shape(count), tla.make_coord(start))


def _matrix_view(tensor, row, col, rows, cols):
    return tla.tile_view(tensor, tla.make_shape(rows, cols), tla.make_coord(row, col))


def _matrix_tile(tensor, row, col, rows, cols):
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(rows, cols))


@tla.jit
def _clamp_row_count(count, limit):
    if count < 0:
        count = tla.as_numeric(0)
    if count > limit:
        count = tla.as_numeric(limit)
    return count


@tla.jit
def _wait_both_aiv(flag, pipe):
    tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
    tla.cross_core_wait_flag(flag, pipe, aiv_id=1)


@tla.jit
def _set_both_aiv(flag, pipe):
    tla.cross_core_set_flag(flag, pipe, aiv_id=0)
    tla.cross_core_set_flag(flag, pipe, aiv_id=1)


@tla.jit
def _signal_pipe(flag):
    tla.set_flag(flag)
    tla.wait_flag(flag)


@tla.jit
def _mode2_finish_values(
    previous,
    current,
    output,
    decay,
    sums,
    peaks,
    scratch,
    part,
    width: tla.Constexpr[int],
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
    emit_lse: tla.Constexpr[bool],
    compact_current: tla.Constexpr[bool] = False,
):
    rows = Q_ROWS // 2
    column = part * width
    tag = tla.arch.RowMajor
    previous_tile = _matrix_tensor(previous + column, rows, width, HEAD_DIM, 1, tag)
    pitch = width if add_previous or compact_current else HEAD_DIM
    first_col = 0 if add_previous or compact_current else column
    value_tile = _matrix_tensor(current + first_col, rows, width, pitch, 1, tag)
    out_tile = _matrix_tensor(output + column, rows, width, HEAD_DIM, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    sum_tile = _vector_tensor(sums, rows, 1)
    peak_tile = _vector_tensor(peaks, rows, 1)
    inverse_tile = _vector_tensor(scratch, rows, 1)
    lse_tile = _vector_tensor(scratch + VL, rows, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        bf16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        if tla.const_expr(write_output and part == 0):
            denom = sum_tile.load()
            inverse = tla.div(tla.full(1.0, dtype=tla.Float32), denom, mask=active)
            inverse_tile.store(inverse, mask=active)
            if tla.const_expr(emit_lse):
                lse = tla.add(tla.log(denom, mask=active), peak_tile.load(), mask=active)
                lse_tile.store(lse, mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        for row in tla.range(rows):
            if tla.const_expr(add_previous):
                factor = _vector_view(decay_tile, row, 1).load(params=brc)
            if tla.const_expr(write_output):
                inv = _vector_view(inverse_tile, row, 1).load(params=brc)
            for group in static_range(width // VL):
                col = group * VL
                src = _matrix_tile(value_tile, row, col, 1, VL)
                value = src.load()
                if tla.const_expr(add_previous):
                    prev = _matrix_tile(previous_tile, row, col, 1, VL).load()
                    value = tla.add(value, tla.mul(prev, factor))
                if tla.const_expr(write_output):
                    value = tla.mul(value, inv)
                    result = value.to(tla.BFloat16, bf16_cast, mask=full)
                    _matrix_tile(out_tile, row, col, 1, VL).store(result, params=pack, mask=bf16)
                else:
                    _matrix_tile(previous_tile, row, col, 1, VL).store(value)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


def static_range(start, stop=None):
    if stop is None:
        return tuple(builtins.range(int(start)))
    return tuple(builtins.range(int(start), int(stop)))


HEAD_DIM = 512
Q_ROWS = 32
KV_BLOCK = 128
D_CHUNK = 128
NUM_D_CHUNKS = 4
V_SEGS = 4
Q_HALF = 256
KV_SLOTS = 3
KV_UNIT = 16
IDX_RING_SLOTS = 2
IDX_RING_STRIDE = 72
MIN_F = -3.4028234663852886e38
INIT_POP_ELE = 512


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    q_vector_ready: object
    q_vector_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_second_free: object
    q_second_ready: object
    q_l0a_free: object
    k_l1_ready0: object
    k_l1_ready1: object
    k_l1_ready2: object
    k_l0b_free0: object
    k_l0b_free1: object
    k_l0b_free2: object
    s_mm_ready: object
    s_mm_ready1: object
    s_fix_done: object
    s_fix_done1: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    o_fix_done1: object
    p_data_ready: object
    lse_v_mte3: object
    lse_mte3_v: object
    kv_mte2_mte3_0: object
    kv_mte2_mte3_1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    init_mte3_v: object
    init_v_mte3: object
    phy_m2v: object
    phy_s2v: object
    phy_v_mte3: object
    phy_m3v: object
    phy_m3s: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    m_dq_out1: object
    idx_m2s0: object
    idx_m2s1: object
    idx_s2m0: object
    idx_s2m1: object
    bc_m3m2: object
    bc_m3v: object
    bc_m2v: object
    bc_v2m: object
    bc_v3m: object
    p_free: object
    m_l0a0: object
    m_l0a1: object
    m_l0b0: object
    m_l0b1: object
    m_o16: object
    m_p: object
    m_sink: object
    m_l0c_o0: object
    m_l0c_o1: object
    ab_ready0: object
    ab_ready1: object
    ab_free0: object
    ab_free1: object
    s2_mte2: object
    s2_rendezvous: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
    l1_ori: object
    l0a0: object
    l0a1: object
    l0b0: object
    l0b1: object
    l0c_s: object
    l0c_o: object
    ub_s: object
    ub_p: object
    ub_otmp_full: object
    ub_o: object
    ub_o16: object
    ub_sink: object
    ub_max: object
    ub_sum: object
    ub_dm: object
    ub_kv0: object
    ub_kv1: object
    ub_init: object
    ub_pv_stats: object
    ub_init_lse: object
    ub_phy_idx: object
    ub_phy_bt: object
    ub_phy_addr: object
    ub_idx_ring: object
    ub_bc_prev: object
    ub_bc_max: object
    ub_bc_sum: object
    ub_bc_w: object


@tla.jit
def declare_sync(
    need_rendezvous: bool = False,
    need_idx_ring: bool = False,
    need_lse_war: bool = False,
    need_fused_dequant: bool = False,
    two_q_slots: bool = False,
    direct_kv: bool = False,
    vector_query: bool = False,
) -> Sync:

    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"),
        s_free=cross("smla_s_free"),
        p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"),
        o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free") if direct_kv else None,
        q_vector_ready=cross("smla_q_vector_ready") if vector_query else None,
        q_vector_free=cross("smla_q_vector_free") if vector_query else None,
        s2_rendezvous=cross("smla_s2_rendezvous", mode=0) if need_rendezvous else None,
        q_second_free=tla.flag("q_second_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if two_q_slots else None,
        q_second_ready=tla.flag("q_second_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if two_q_slots else None,
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        k_l1_ready0=tla.flag("smla_k_l1_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=1),
        k_l1_ready1=tla.flag("smla_k_l1_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=2),
        k_l1_ready2=tla.flag("smla_k_l1_ready2", tla.pipes.MTE2, tla.pipes.MTE1, id=3),
        k_l0b_free0=tla.flag("smla_k_l0b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        k_l0b_free1=tla.flag("smla_k_l0b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        k_l0b_free2=tla.flag("smla_k_l0b_free2", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.pipes.CUBE, tla.pipes.FIX, id=0),
        s_mm_ready1=tla.flag("smla_s_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=3),
        s_fix_done=tla.flag("smla_s_fix_done", tla.pipes.FIX, tla.pipes.CUBE, id=0),
        s_fix_done1=tla.flag("smla_s_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=3),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.pipes.CUBE, tla.pipes.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=1),
        o_fix_done1=tla.flag("smla_o_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=2),
        p_data_ready=tla.flag("smla_p_data_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
        lse_v_mte3=tla.flag("smla_lse_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=3),
        lse_mte3_v=tla.flag("smla_lse_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=6) if need_lse_war else None,
        kv_mte2_mte3_0=tla.flag("smla_kv_m2m3_0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
        kv_mte2_mte3_1=tla.flag("smla_kv_m2m3_1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        init_mte3_v=tla.flag("smla_init_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
        init_v_mte3=tla.flag("smla_init_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=4),
        phy_m2v=tla.flag("smla_phy_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        phy_s2v=tla.flag("smla_phy_s2v", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
        phy_v_mte3=tla.flag("smla_phy_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=5),
        phy_m3v=tla.flag("smla_phy_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=4),
        phy_m3s=tla.flag("smla_phy_m3s", tla.pipes.MTE3, tla.pipes.SCALAR, id=0),
        phy_vs=tla.flag("smla_phy_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=1),
        idx_m2s0=tla.flag("smla_idx_m2s0", tla.pipes.MTE2, tla.pipes.SCALAR, id=2) if need_idx_ring else None,
        idx_m2s1=tla.flag("smla_idx_m2s1", tla.pipes.MTE2, tla.pipes.SCALAR, id=3) if need_idx_ring else None,
        idx_s2m0=tla.flag("smla_idx_s2m0", tla.pipes.SCALAR, tla.pipes.MTE2, id=6) if need_idx_ring else None,
        idx_s2m1=tla.flag("smla_idx_s2m1", tla.pipes.SCALAR, tla.pipes.MTE2, id=7) if need_idx_ring else None,
        bc_m3m2=tla.flag("smla_bc_m3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=6),
        bc_m3v=tla.flag("smla_bc_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=5),
        bc_m2v=tla.flag("smla_bc_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
        bc_v2m=tla.flag("smla_bc_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=7),
        p_free=cross("smla_p_free"),
        bc_v3m=tla.flag("smla_bc_v3m", tla.pipes.VECTOR, tla.pipes.MTE3, id=6),
        ab_ready0=tla.flag("smla_ab_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=5),
        ab_free0=tla.flag("smla_ab_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=5),
        s2_mte2=cross("smla_s2_mte2", mode=0),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9) if need_fused_dequant else None,
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10) if need_fused_dequant else None,
        m_dq_out0=tla.mutex("smla_dq_out0", id=11) if need_fused_dequant else None,
        m_dq_out1=tla.mutex("smla_dq_out1", id=12) if need_fused_dequant else None,
        m_l0a0=tla.mutex("smla_l0a0", id=0),
        m_l0a1=tla.mutex("smla_l0a1", id=1),
        m_l0b0=tla.mutex("smla_l0b0", id=2),
        m_l0b1=tla.mutex("smla_l0b1", id=3),
        m_o16=tla.mutex("smla_o16", id=4),
        m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6),
        m_l0c_o0=tla.mutex("smla_l0c_o0", id=7),
        m_l0c_o1=tla.mutex("smla_l0c_o1", id=8),
    )


@tla.jit
def init_sync(
    sync: Sync,
    defer_ofree: bool = False,
    pre_phy_vs: bool = False,
    pre_bc: bool = False,
    pre_l0c2: bool = False,
    pre_idx_ring: bool = False,
) -> None:
    with tla.cube():
        tla.set_flag(sync.q_l0a_free)
        tla.set_flag(sync.k_l0b_free0)
        tla.set_flag(sync.k_l0b_free1)
        tla.set_flag(sync.k_l0b_free2)
        tla.set_flag(sync.ab_free0)
        tla.set_flag(sync.ab_free1)
        tla.set_flag(sync.s_fix_done)
        tla.set_flag(sync.s_fix_done1)
        tla.set_flag(sync.o_fix_done0)
        tla.set_flag(sync.o_fix_done1)
    with tla.vector():
        tla.set_flag(sync.kv_mte3_mte2_0)
        tla.set_flag(sync.kv_mte3_mte2_1)
        if pre_phy_vs:
            tla.set_flag(sync.phy_vs)
        if pre_idx_ring:
            tla.set_flag(sync.idx_s2m0)
            tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


def _take_ub(arena, count, dtype, alignment):
    if arena is None:
        return tla.allocate(count, dtype, tla.AddressSpace.ub, alignment)
    return arena.take(count, dtype, alignment)


@tla.jit
def alloc_buffers(
    dtype_in,
    row_cap=None,
    sink_cap=None,
    phy=0,
    phy_bt=0,
    bc=0,
    preload=False,
    idx_ring=False,
    rolling=False,
    kv_pad=0,
    kv_raw_pad=0,
    stat_pad=0,
    keep_q=False,
    gather32=False,
    cache_ori: tla.Constexpr[bool] = False,
    ub_arena=None,
    reuse_initial_window: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False,
    split_decode_k: tla.Constexpr[bool] = False,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    alias_query: tla.Constexpr[bool] = False,
    query_columns: tla.Constexpr[int] = 0,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
) -> Bufs:
    l1_p = tla.allocate(Q_ROWS * KV_BLOCK * (1 if single_p_l1 else 2), dtype_in, tla.AddressSpace.l1, 512)
    q_columns = query_columns or (D_CHUNK if alias_query else (2 if cache_ori else 4 if rolling else 3) * Q_HALF)
    l1_q = tla.allocate(Q_ROWS * q_columns, dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate((2 if rolling else KV_SLOTS) * key_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l1_ori = tla.allocate(cached_ori_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512) if cache_ori else None
    l0a_size = Q_ROWS * D_CHUNK * (2 if keep_q else 1)
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(Q_ROWS * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(Q_ROWS * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    half = Q_ROWS // 2 if row_cap is None else row_cap
    ub_s = _take_ub(ub_arena, half * KV_BLOCK * (1 if one_ub_score else 2), tla.Float32, 256)
    ub_p = _take_ub(ub_arena, half * KV_BLOCK, dtype_in, 256)
    output_elements = half * HEAD_DIM
    if tla.const_expr(reuse_initial_window):
        # Retain one Vector subblock's padded half of the initial KV window.
        output_elements = (KV_BLOCK // 2 + 1) * HEAD_DIM // 2
    # The fixed pass holds raw KV across the whole allocation. Replay uses
    # the front for PV and the tail for one raw-record chunk.
    raw_tail_words = _DECODE_RAW_ROWS * HEAD_DIM // 2 if split_decode_k else 0
    ub_otmp_full = _take_ub(ub_arena, output_elements + raw_tail_words, tla.Float32, 256)
    ub_o = _take_ub(ub_arena, half * HEAD_DIM, tla.Float32, 256)  # noqa: F841 - retain CATLASS register/buffer allocation
    # Adjacent packed buffers use odd row strides.
    pack_rows = 2 * half + 1 if split_decode_k else (half if half >= 20 else 20)
    ub_o16 = _take_ub(ub_arena, pack_rows * HEAD_DIM, dtype_in, 256)
    sink_len = half if sink_cap is None else sink_cap
    ub_sink = _take_ub(ub_arena, sink_len, tla.Float32, 256)
    ub_max = _take_ub(ub_arena, half * 2 + stat_pad, tla.Float32, 256)
    sum_pad = VL if cache_ori else stat_pad
    ub_sum = _take_ub(ub_arena, half * 2 + sum_pad, tla.Float32, 256)
    ub_dm = _take_ub(ub_arena, half * 2, tla.Float32, 256)
    raw_rows = 2 * KV_UNIT if gather32 else KV_UNIT + kv_raw_pad
    if tla.const_expr(split_decode_k):
        ub_kv0 = tla.recast_ptr(ub_otmp_full + output_elements, dtype=dtype_in)
        ub_kv1 = ub_o16 + half * HEAD_DIM
    else:
        ub_kv0 = _take_ub(ub_arena, raw_rows * HEAD_DIM, dtype_in, 256)
        ub_kv1 = ub_o16 if gather32 else _take_ub(ub_arena, (KV_UNIT + kv_pad) * HEAD_DIM, dtype_in, 256)
    ub_init = _take_ub(ub_arena, INIT_POP_ELE, dtype_in, 256)
    ub_init_lse = _take_ub(ub_arena, INIT_POP_ELE, tla.Float32, 256)
    ub_pv_stats = _take_ub(ub_arena, 128, tla.Float32, 256) if stat_pad else None
    phy_cap = phy if phy > 0 else 1
    bt_cap = phy_bt if phy_bt > 0 else 1
    bt_cap = (bt_cap + 63) // 64 * 64
    ub_phy_idx = _take_ub(ub_arena, phy_cap, tla.Int32, 256)
    ub_phy_bt = _take_ub(ub_arena, bt_cap, tla.Int32, 256)
    ub_phy_addr = _take_ub(ub_arena, phy_cap * 2, tla.Int32, 256)
    ub_idx_ring = _take_ub(ub_arena, IDX_RING_SLOTS * IDX_RING_STRIDE, tla.Int32, 32) if idx_ring else None
    bc_cap = 1
    bc_cap8 = 1
    ub_bc_prev = _take_ub(ub_arena, bc_cap * D_CHUNK, tla.Float32, 256)
    ub_bc_max = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_sum = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_w = _take_ub(ub_arena, bc_cap8 * 2, tla.Float32, 256)
    return Bufs(
        l1_p=l1_p,
        l1_q=l1_q,
        l1_k=l1_k,
        l1_ori=l1_ori,
        l0a0=l0a0,
        l0a1=l0a1,
        l0b0=l0b0,
        l0b1=l0b1,
        l0c_s=l0c_s,
        l0c_o=l0c_o,
        ub_s=ub_s,
        ub_p=ub_p,
        ub_otmp_full=ub_otmp_full,
        ub_o=ub_o,
        ub_o16=ub_o16,
        ub_sink=ub_sink,
        ub_max=ub_max,
        ub_sum=ub_sum,
        ub_dm=ub_dm,
        ub_kv0=ub_kv0,
        ub_kv1=ub_kv1,
        ub_init=ub_init,
        ub_init_lse=ub_init_lse,
        ub_pv_stats=ub_pv_stats,
        ub_phy_idx=ub_phy_idx,
        ub_phy_bt=ub_phy_bt,
        ub_phy_addr=ub_phy_addr,
        ub_idx_ring=ub_idx_ring,
        ub_bc_prev=ub_bc_prev,
        ub_bc_max=ub_bc_max,
        ub_bc_sum=ub_bc_sum,
        ub_bc_w=ub_bc_w,
    )


ROPE_DIM = 64


REC_BYTES = 608


@tla.jit
def l1_v_seg_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((KV_BLOCK, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def l1_p_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, KV_BLOCK), dtype, tla.arch.zN))


@tla.jit
def _k_slot_ptr(bufs, slot, columns: tla.Constexpr[int] = HEAD_DIM):
    return bufs.l1_k + slot * columns * KV_BLOCK


@tla.jit
def wait_p_ready(sync):
    with tla.cube():
        _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)


@tla.jit
def _csa_copy_value_pieces(bufs, target, main, slot, segment, dtype, split_rows, columns: tla.Constexpr[int]):
    if split_rows:
        # The next original tile leaves this area of its slot free.
        private = _k_slot_ptr(bufs, (slot + 1) % KV_SLOTS) + 3 * Q_ROWS * D_CHUNK
        address = private + segment * columns * 16
        extra = tla.make_tensor(address, tla.make_layout_with_tag((16, columns), dtype, tla.arch.zN))
        tla.copy(_matrix_tile(target, 0, 0, 112, columns), _matrix_tile(main, 0, 0, 112, columns))
        tla.copy(_matrix_tile(target, 112, 0, 16, columns), extra)
    else:
        tla.copy(target, main)


@tla.jit
def iterate_bmm2_seg(
    sync,
    bufs,
    seg,
    slot_k,
    m,
    dtype,
    slot_p=0,
    n_k=KV_BLOCK,
    compact=False,
    preload_v=False,
    cached_ori=False,
    ori_free=None,
    split_fix: tla.Constexpr[bool] = False,
    single_p_free=None,
    columns: tla.Constexpr[int] = D_CHUNK,
    first_v_loaded=False,
    wait_single_p=True,
    signal_single_p=True,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    split_rows=False,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
):
    c0 = 0  # noqa: F841 - retain CATLASS register/buffer allocation
    with tla.cube():
        l1p = l1_p_tensor(bufs.l1_p + (0 if single_p_l1 else slot_p) * (Q_ROWS * KV_BLOCK), dtype, m)
        head = _k_slot_ptr(bufs, slot_k, key_columns)
        if seg * columns < cached_ori_columns and cached_ori:
            head = bufs.l1_ori
        v_seg_full = tla.make_tensor(
            head + seg * (KV_BLOCK * columns), tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN)
        )
        p_tile = _matrix_view(l1p, c0, c0, m, n_k)
        v_seg = _matrix_view(v_seg_full, c0, c0, n_k, columns)
        slot = seg % 2
        l0a_ptr = bufs.l0a0 if slot == 0 else bufs.l0a1
        l0b_ptr = bufs.l0b0 if slot == 0 else bufs.l0b1
        l0_p = tla.make_tensor_like(bufs.l0a0 if single_p_free is not None else l0a_ptr, p_tile)
        l0_v = tla.make_tensor_like(l0b_ptr, v_seg)
        if compact or n_k != KV_BLOCK:
            l0_v = tla.make_tensor(l0b_ptr, tla.make_layout_with_tag((n_k, columns), dtype, tla.arch.nZ))
        m_f = (m + 15) // 16 * 16
        l0c_seg = tla.make_tensor(
            bufs.l0c_o + seg * (m_f * columns),
            tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
        )
        if seg == 0:
            tla.wait_flag(sync.o_fix_done0)
        elif seg == HEAD_DIM // (2 * columns) and split_fix:
            tla.wait_flag(sync.o_fix_done1)
        if seg < 2:
            if slot == 0:
                if not first_v_loaded:
                    tla.wait_flag(sync.ab_free0)
                if preload_v:
                    if not first_v_loaded:
                        _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                        if cached_ori and cached_ori_columns == columns:
                            tla.set_flag(ori_free)
                    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                    if single_p_free is not None and wait_single_p:
                        tla.wait_flag(single_p_free)
                    tla.copy(l0_p, p_tile)
                    if tla.const_expr(single_p_l1):
                        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
                else:
                    tla.copy(l0_p, p_tile)
                    _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_free1)
                if single_p_free is None:
                    tla.copy(l0_p, p_tile)
                _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready1)
        elif slot == 0:
            tla.wait_flag(sync.ab_free0)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_free1)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready1)
        if tla.const_expr(seg > 0 and (seg + 1) * columns == cached_ori_columns):
            if cached_ori:
                tla.set_flag(ori_free)
        if slot == 0:
            tla.wait_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_ready1)
        tla.mmad(l0c_seg, l0_p, l0_v, init_c=True, unit_flag=3 if split_fix else 0)
        if slot == 0:
            tla.set_flag(sync.ab_free0)
        else:
            tla.set_flag(sync.ab_free1)
        if seg == HEAD_DIM // columns - 1 and single_p_free is not None and signal_single_p:
            tla.set_flag(single_p_free)


@tla.jit
def iterate_bmm2_fixpipe(sync, bufs, m, start_output=False):
    c0 = 0  # noqa: F841 - retain CATLASS register/buffer allocation
    with tla.cube():
        ub_full = _matrix_tensor(
            bufs.ub_o if start_output else bufs.ub_otmp_full, m, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor
        )
        l0c_full = tla.make_tensor(bufs.l0c_o, tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout))
        _signal_pipe(sync.o_mm_ready0)
        _wait_both_aiv(sync.o_free, tla.pipes.FIX)
        tla.copy(ub_full, l0c_full, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        tla.set_flag(sync.o_fix_done0)
        _set_both_aiv(sync.o_ready, tla.pipes.FIX)


VL = 64


@tla.jit
def _ub_p(bufs, rows):
    ub_rm = _matrix_tensor(bufs.ub_p, rows, KV_BLOCK, KV_BLOCK, 1)
    return tla.make_tensor_like(bufs.ub_p, ub_rm, tla.arch.zN)


@tla.jit
def _dm(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_dm + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _sum(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_sum + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _max(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_max + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _stats(ptr, rows):
    return _vector_tensor(ptr, rows, 1)


@tla.jit
def vec_init_from_sinks(
    sync,
    bufs,
    sinks,
    task,
    m,
    rows,
    dtype_in,
    sink_off=0,
    has_sinks=1,
    sink_cap=0,
    slot_sum=0,
    slot_max=0,
    clear_o: tla.Constexpr[int] = 1,
):
    c0 = 0  # noqa: F841 - retain CATLASS register/buffer allocation
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        sink_len = sink_cap if sink_cap > 0 else rows
        ub_sink = _stats(bufs.ub_sink, sink_len)
        gm_sink_all = _vector_tensor(sinks.ptr, sink_len, 1)
        if has_sinks == 1:
            sync.m_sink.lock(pipe=tla.pipes.MTE2)
            if sink_cap == 0:
                s_off = sink_off + sub * rows
                if sub * rows >= m:
                    s_off = sink_off
                gm_sink = _vector_tensor(sinks.ptr + s_off, rows, 1)
                tla.copy(ub_sink, gm_sink)
            else:
                tla.copy(ub_sink, gm_sink_all)
            sync.m_sink.unlock(pipe=tla.pipes.MTE2)
        sync.m_sink.lock(pipe=tla.pipes.VECTOR)
        ub_max = _max(bufs, rows, slot_max)
        ub_sum = _sum(bufs, rows, slot_sum)
        ub_o = _matrix_tensor(bufs.ub_o, rows, HEAD_DIM, HEAD_DIM, 1)  # noqa: F841 - retain CATLASS register/buffer allocation
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)  # noqa: F841 - retain CATLASS register/buffer allocation
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            zero = tla.full(0.0, dtype=tla.Float32)
            one = tla.full(1.0, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            for r in tla.range(rows):
                ub_max_r = _vector_view(ub_max, r, 1)
                ub_sum_r = _vector_view(ub_sum, r, 1)
                if has_sinks == 1:
                    sink_row = sink_off + sub * rows + r if sink_cap > 0 else r
                    ub_sink_r = _vector_view(ub_sink, sink_row, 1)
                    ub_max_r.store(ub_sink_r.load(params=brc), params=tla.params.UnalignStoreParams())
                    ub_sum_r.store(one, params=tla.params.UnalignStoreParams())
                else:
                    ub_max_r.store(minreg, params=tla.params.UnalignStoreParams())
                    ub_sum_r.store(zero, params=tla.params.UnalignStoreParams())
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_sink.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _mode2_online_softmax(scores, probs, max_read, sum_read, max_write, sum_write, decay, weights, scale):
    rows = Q_ROWS // 2
    scores = _matrix_tensor(scores, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(probs, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    max_read = _vector_tensor(max_read, rows, 1)
    sum_read = _vector_tensor(sum_read, rows, 1)
    max_write = _vector_tensor(max_write, rows, 1)
    sum_write = _vector_tensor(sum_write, rows, 1)
    decay = _vector_tensor(decay, rows, 1)
    weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        first, _ = tla.update_mask(1, dtype=tla.Float32)
        weight0 = _vector_view(weights, 0, VL).load()
        weight1 = _vector_view(weights, 1, VL).load()
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        stat_store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        max_out = _vector_view(max_write, 0, 1)
        sum_out = _vector_view(sum_write, 0, 1)
        decay_out = _vector_view(decay, 0, 1)
        for row in tla.range(rows):
            prev_max = _vector_view(max_read, row, 1).load(params=brc)
            prev_sum = _vector_view(sum_read, row, 1).load(params=brc)
            logits0 = tla.add(tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale), weight0)
            logits1 = tla.add(tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale), weight1)
            peak = tla.max(logits0, logits1).reduce(tla.ReductionOp.MAX, mask=full)
            new_peak = tla.max(tla.full(peak, dtype=tla.Float32), prev_max)
            old_weight = tla.exp(tla.sub(prev_max, new_peak), mask=first)
            a = tla.exp(tla.sub(logits0, new_peak))
            b = tla.exp(tla.sub(logits1, new_peak))
            denom = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            denom = tla.add(denom, tla.mul(prev_sum, old_weight, mask=first), mask=first)
            pa = a.to(tla.BFloat16, bf16_cast, mask=full)
            pb = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(pa, pb)
            _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
            max_out = max_out.store(new_peak, params=stat_store)
            sum_out = sum_out.store(denom, params=stat_store)
            decay_out = decay_out.store(old_weight, params=stat_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _csa_pv_rows(
    bufs,
    source,
    rows,
    slot,
    dtype,
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
    emit_lse: tla.Constexpr[bool] = False,
):
    _mode2_finish_values(
        bufs.ub_o,
        source,
        bufs.ub_o16,
        _dm(bufs, rows, slot).ptr,
        _sum(bufs, rows, slot).ptr,
        _max(bufs, rows, slot).ptr,
        bufs.ub_pv_stats,
        0,
        HEAD_DIM,
        add_previous,
        write_output,
        emit_lse,
    )


@tla.jit
def _csa_pv_update(
    sync,
    bufs,
    out,
    lse,
    task,
    m,
    rows,
    slot,
    dtype,
    first_tile,
    write_output,
    bypass_cache,
    emit_lse: tla.Constexpr[bool],
):
    with tla.vector():
        output_lock = sync.m_o16
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        if write_output:
            output_lock.lock(pipe=tla.pipes.VECTOR)
            if first_tile:
                _csa_pv_rows(bufs, bufs.ub_o, rows, slot, dtype, False, True, emit_lse)
            else:
                _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, dtype, True, True, emit_lse)
            output_lock.unlock(pipe=tla.pipes.VECTOR)
        elif not first_tile:
            _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, dtype, True, False)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        if write_output:
            sub = tla.arch.sub_block_idx()
            row = task * m + sub * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), dtype, tla.arch.RowMajor)
            gm = tla.make_tensor(out.ptr + row * HEAD_DIM, layout)
            ub = tla.make_tensor(bufs.ub_o16, layout)
            output_lock.lock(pipe=tla.pipes.MTE3)
            if bypass_cache:
                tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.DISABLE)
            else:
                tla.copy(gm, ub)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                gm_lse = tla.make_tensor(lse.ptr + row, ld)
                tla.copy(gm_lse, _stats(bufs.ub_pv_stats + VL, rows))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mode2_write_output_half(
    sync,
    bufs,
    out,
    lse,
    task,
    part,
    emit_lse: tla.Constexpr[bool],
    free_flag,
    ready_flag,
):
    rows = Q_ROWS // 2
    with tla.vector():
        lock = sync.m_o16
        _wait_both_aiv(ready_flag, tla.pipes.VECTOR)
        if part == 0:
            lock.lock(pipe=tla.pipes.VECTOR)
        _mode2_finish_values(
            bufs.ub_o,
            bufs.ub_o,
            bufs.ub_o16,
            _dm(bufs, rows).ptr,
            _sum(bufs, rows).ptr,
            _max(bufs, rows).ptr,
            bufs.ub_pv_stats,
            part,
            HEAD_DIM // 2,
            False,
            True,
            emit_lse,
        )
        if part == 1:
            lock.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(free_flag, tla.pipes.VECTOR)
        row = task * Q_ROWS + tla.arch.sub_block_idx() * rows
        width = HEAD_DIM // 2
        layout = _matrix_layout(rows, width, HEAD_DIM, 1)
        gm = tla.make_tensor(out.ptr + row * HEAD_DIM + part * width, layout)
        ub = tla.make_tensor(bufs.ub_o16 + part * width, layout)
        if part == 0:
            _signal_pipe(sync.lse_v_mte3)
            tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.NORMAL)
        else:
            lock.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.NORMAL)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                tla.copy(tla.make_tensor(lse.ptr + row, ld), _stats(bufs.ub_pv_stats + VL, rows))
            lock.unlock(pipe=tla.pipes.MTE3)


def _bc_rows8(rows):
    return (rows + 7) // 8 * 8


@tla.jit
def _store_decode_guard(guard, shared, from_vector):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        view = _vector_layout(8, 1)
        out = tla.recast_ptr(shared + 8 * sub, dtype=tla.Int32)
        ready = tla.flag("decode_guard_stored", tla.pipes.VECTOR, tla.pipes.MTE3, id=7)
        _signal_pipe(ready)
        tla.copy(tla.make_tensor(out, view), tla.make_tensor(guard, view))
        _set_both_aiv(from_vector, tla.pipes.MTE3)


@tla.jit
def _wait_decode_guard(from_vector, to_vector):
    # Both Vector writes complete before either core reads the guard.
    # The generated kernel epilogue invalidates the scalar cache between launches.
    with tla.cube():
        _wait_both_aiv(from_vector, tla.pipes.SCALAR)
        _set_both_aiv(to_vector, tla.pipes.SCALAR)
    with tla.vector():
        _wait_both_aiv(to_vector, tla.pipes.SCALAR)


@tla.jit
def _csa_init_fixed_decode(sync, bufs, sinks, rows, slot, has_sinks, guard):
    with tla.vector():
        ub_sinks = _vector_tensor(bufs.ub_sink, rows, 1)
        if has_sinks:
            head = tla.arch.sub_block_idx() * rows
            tla.copy(ub_sinks, _vector_tensor(sinks.ptr + head, rows, 1))
            _signal_pipe(sync.phy_m2v)
        sums = _sum(bufs, rows, slot)
        maxima = _max(bufs, rows, slot)
        status = _vector_tensor(guard, VL, 1)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            anchor = tla.full(_MODE2_SOFTMAX_ANCHOR, dtype=tla.Float32)
            zero = tla.full(0.0, dtype=tla.Float32)
            if has_sinks:
                values = ub_sinks.load()
                signless = tla.full(0x7FFFFFFF, dtype=tla.Int32)
                bits = tla.bitwise_and(values.bitcast(tla.Int32), signless)
                upper = bits.reduce(tla.ReductionOp.MAX, mask=active)
                one_lane, _ = tla.update_mask(1, dtype=tla.Int32)
                limit = tla.full(_MODE2_SOFTMAX_BOUND, dtype=tla.Int32)
                outside = tla.cmp(upper, limit, mode="gt", mask=one_lane)
                bad = tla.where(outside, tla.full(1, dtype=tla.Int32), tla.full(0, dtype=tla.Int32))
                status.store(tla.max(status.load(), bad, mask=one_lane), mask=one_lane)
                sums.store(tla.exp(tla.sub(values, anchor), mask=active), mask=active)
            else:
                sums.store(zero, mask=active)
            maxima.store(anchor, mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _single_query_insert_nz(dst, src, rows, dst_rows, src_rows, cols):
    c0 = 16  # noqa: F841 - retain CATLASS register/buffer allocation
    width = cols // c0
    origin = tla.make_shape(rows, cols)
    src_stride = src_rows * c0
    src_layout = tla.make_layout(
        tla.make_shape((src_rows, 1), (c0, width)),
        tla.make_stride((c0, src_stride), (1, src_stride)),
        origin_shape=origin,
        layoutTag=tla.arch.zNUnAlign,
    )
    dst_layout = tla.make_layout(
        tla.make_shape((c0, dst_rows // c0), (c0, width)),
        tla.make_stride((c0, c0 * c0), (1, dst_rows * c0)),
        origin_shape=origin,
        layoutTag=tla.arch.zN,
    )
    source = tla.make_tensor(tla.recast_ptr(src, dtype=tla.BFloat16), src_layout)
    target = tla.make_tensor(tla.recast_ptr(dst, dtype=tla.BFloat16), dst_layout)
    tla.copy(target, source)


_DECODE_CHUNK_ROWS = 16
_DECODE_RAW_ROWS = (2 * _DECODE_CHUNK_ROWS * REC_BYTES + 2 * HEAD_DIM - 1) // (2 * HEAD_DIM)
NPU_ARCH = "--npu-arch 3510"
_ZERO_LEN = {}
_EXECUTOR_CACHE = {}
_EXECUTOR_CACHE_LIMIT = 16
_DUMMY_CACHE = {}
_DEV_PROP = {}


def _zero_len(device):
    key = str(device)
    cached = _ZERO_LEN.get(key)
    if cached is None:
        cached = torch.empty((0,), dtype=torch.float32, device=device)
        _ZERO_LEN[key] = cached
    return cached


def _cube_cores(device):
    key = str(device)
    cores = _DEV_PROP.get(key)
    if cores is None:
        cores = int(torch_npu.npu.get_device_properties(device).cube_core_num)
        if cores < 1:
            raise RuntimeError("NPU device reports no available Cube cores")
        _DEV_PROP[key] = cores
    return cores


def _dummy(device, dtype):
    key = (str(device), str(dtype))
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        cached = torch.zeros(1, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = cached
    return cached


def _check_tensor(name, value, dtype, ndim=None):
    if value is None:
        raise ValueError(f"{name} is required")
    if value.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D")


_CU_CACHE = {}


def _metadata_cache_key(value):
    version = value._version if isinstance(value, torch.Tensor) and (not value.is_inference()) else None
    return (id(value), version)


def _build_cu(cu, seqused, batch, per_batch, device):
    key = (_metadata_cache_key(cu), _metadata_cache_key(seqused), batch, per_batch, str(device))
    hit = _CU_CACHE.get(key)
    if hit is not None and hit[0] is cu and (hit[1] is seqused):
        return hit[2]
    result = _build_cu_impl(cu, seqused, batch, per_batch, device)
    if len(_CU_CACHE) >= 64:
        _CU_CACHE.clear()
    _CU_CACHE[key] = (cu, seqused, result)
    return result


def _build_cu_impl(cu, seqused, batch, per_batch, device):
    i32 = torch.int32
    if cu is not None:
        _check_tensor("cu_seqlens", cu, i32, 1)
        t = cu.to(i32).contiguous()
        return (t, [int(v) for v in t.reshape(-1).tolist()])
    if seqused is not None:
        _check_tensor("seqused", seqused, i32, 1)
        vals = [int(v) for v in seqused.reshape(-1).tolist()]
        acc = [0]
        for v in vals:
            acc.append(acc[-1] + v)
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if per_batch is not None:
        n, step = (int(per_batch[0]), int(per_batch[1]))
        acc = [i * step for i in range(n + 1)]
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if batch is None:
        raise ValueError("cannot derive cu_seqlens: pass cu_seqlens_* or seqused_*")
    acc = [0] * (int(batch) + 1)
    return (torch.tensor(acc, dtype=i32, device=device), acc)


_MODE2_QUERY_DIM = HEAD_DIM + ROPE_DIM
_MODE2_RECORD_BYTES = HEAD_DIM + 2 * ROPE_DIM + 4 * 4
_MODE2_TOPK = 2048
_MODE2_PAGE_SIZE = 64
_MODE2_MAX_PAGES_PER_SEQ = 4096
_MODE2_GATHER_ROWS = 16
_MODE2_FP8_GROUP = 128
_MODE2_SCALE_OFFSET = HEAD_DIM + 2 * ROPE_DIM
_MODE2_INVALID_ROW = -1
_MODE2_PAIR_TAG = 1 << 31
_MODE2_PAIR_MAX_DELTA = 1 << 27

# MTE2 pads each 656-byte GM record to a 32-byte boundary in UB.
_MODE2_UB_RECORD_BYTES = 672


@tla.jit
def _mode2_resolve_records(ids, table, resolved, weights, count, visible, pages, width, pair_descriptors):
    table_length = (visible + _MODE2_PAGE_SIZE - 1) // _MODE2_PAGE_SIZE
    block_table = _vector_tensor(table, table_length, 1)
    logical_ids = _vector_tensor(ids, width, 1)
    descriptors = _vector_tensor(resolved, width, 1)
    if tla.const_expr(weights is not None):
        tile_weights = _vector_tensor(weights, width, 1)
    with tla.vec.func(mode="simd"):
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        page_limit = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32)
        page_mask = tla.full(_MODE2_PAGE_SIZE - 1, dtype=tla.Int32)
        if tla.const_expr(weights is not None):
            zero = tla.full(0.0, dtype=tla.Float32)
            masked = tla.full(float("-inf"), dtype=tla.Float32)
        if tla.const_expr(pair_descriptors):
            lanes = tla.arange(dtype=tla.Int32)
            one = tla.full(1, dtype=tla.Int32)
            zero_i = tla.full(0, dtype=tla.Int32)
            peer_lanes = tla.bitwise_xor(lanes, one)
            odd_lanes = tla.cmp(tla.bitwise_and(lanes, one), zero_i, mode="ne")
            pair_tag = tla.full(-_MODE2_PAIR_TAG, dtype=tla.Int32)
            max_delta = tla.full(_MODE2_PAIR_MAX_DELTA, dtype=tla.Int32).bitcast(tla.UInt32)
        lanes = tla.arange(dtype=tla.Int32)
        remaining = count if tla.const_expr(count is not None) else tla.as_numeric(0)
        requested = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt32)
        # A full tile uses all lanes. A supplied TopK count bounds the final tile.
        for chunk in tla.range(width // VL):
            if tla.const_expr(count is not None):
                requested = tla.cmp(lanes, remaining, mode="lt")
                remaining = remaining - VL
            logical = _vector_view(logical_ids, chunk, VL).load()
            live = tla.cmp(logical.bitcast(tla.UInt32), limit, mode="lt", mask=requested)
            logical_page = tla.shift_right(logical, 6)
            physical_page = tla.gather(block_table, logical_page, mask=live)
            valid = tla.cmp(physical_page.bitcast(tla.UInt32), page_limit, mode="lt", mask=live)
            in_page = tla.bitwise_and(logical, page_mask)
            row = in_page + tla.shift_left(physical_page, 6)
            if tla.const_expr(pair_descriptors):
                row = tla.mul(row, _MODE2_RECORD_BYTES // 16)
            row = tla.where(valid, row, invalid)
            if tla.const_expr(pair_descriptors):
                peer = tla.gather(row, peer_lanes)
                row_u = row.bitcast(tla.UInt32)
                peer_u = peer.bitcast(tla.UInt32)
                low = tla.min(row_u, peer_u).bitcast(tla.Int32)
                high = tla.max(row_u, peer_u).bitcast(tla.Int32)
                delta = high - low
                both = tla.cmp(high, zero_i, mode="ge")
                near = tla.cmp(delta.bitcast(tla.UInt32), max_delta, mode="lt", mask=both)
                first = tla.where(odd_lanes, peer, row)
                second = tla.where(odd_lanes, row, peer)
                ascending = tla.cmp(first, second, mode="lt", mask=near)
                pair = tla.cmp(delta, zero_i, mode="ne", mask=ascending)
                # Only ascending pairs are merged; logical sparse order is preserved.
                pair_entry = tla.where(odd_lanes, tla.bitwise_or(delta, pair_tag), low)
                row = tla.where(pair, pair_entry, row)
            _vector_view(descriptors, chunk, VL).store(row.bitcast(tla.UInt32))
            if tla.const_expr(weights is not None):
                _vector_view(tile_weights, chunk, VL).store(tla.where(valid, zero, masked))


@tla.jit
def _mode2_tile_weights(resolved, weights):
    descriptors = _vector_tensor(resolved, KV_BLOCK, 1)
    tile_weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32).bitcast(tla.UInt32)
        zero = tla.full(0.0, dtype=tla.Float32)
        masked = tla.full(float("-inf"), dtype=tla.Float32)
        for chunk in tla.range(KV_BLOCK // VL):
            descriptor = _vector_view(descriptors, chunk, VL).load()
            live = tla.cmp(descriptor, invalid, mode="ne")
            _vector_view(tile_weights, chunk, VL).store(tla.where(live, zero, masked))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


def _mode2_fp8_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.UNKNOWN,
        round_mode=tla.params.RoundMode.CAST_NONE,
    )


def _mode2_bf16_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )


@tla.jit
def _mode2_unpack_group(fp8, row, column, scale, byte_mask, cast_mask, interleaved: tla.Constexpr[bool]):
    slot0 = tla.params.RegSlot.ZERO
    slot1 = tla.params.RegSlot.ONE
    expand0 = _mode2_fp8_cast(slot0)
    narrow0 = _mode2_bf16_cast(slot0)
    if tla.const_expr(interleaved):
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        values = _matrix_tile(fp8, row, column // 2, 1, 64).load(params=unpack).bitcast(tla.Float8E4M3FN)
        lo = values.to(tla.Float32, expand0, mask=byte_mask)
        hi = values.to(tla.Float32, _mode2_fp8_cast(slot1), mask=byte_mask)
        even = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        odd = tla.mul(hi, scale).to(tla.BFloat16, _mode2_bf16_cast(slot1), mask=cast_mask)
        packed = tla.bitwise_or(even.bitcast(tla.UInt16), odd.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
    else:
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8)
        src0 = _matrix_tile(fp8, row, column, 1, VL).load(params=unpack)
        src1 = _matrix_tile(fp8, row, column + VL, 1, VL).load(params=unpack)
        lo = src0.to(tla.Float32, expand0, mask=byte_mask)
        hi = src1.to(tla.Float32, expand0, mask=byte_mask)
        lo_bf = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        hi_bf = tla.mul(hi, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        packed, _ = tla.deinterleave(lo_bf, hi_bf)
    return packed


@tla.jit
def _mode2_pack_records(
    raw,
    out,
    weights,
    interleaved: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    suffix=None,
):
    rows = _MODE2_GATHER_ROWS if suffix is None else KV_BLOCK // 2
    pitch = rows + 1
    tag = tla.arch.RowMajor
    if tla.const_expr(interleaved):
        fp8 = _matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.UInt16), rows, HEAD_DIM // 2, _MODE2_UB_RECORD_BYTES // 2, 1, tag
        )
    else:
        fp8 = _matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.Float8E4M3FN), rows, HEAD_DIM, _MODE2_UB_RECORD_BYTES, 1, tag
        )
    scales = _matrix_tensor(
        tla.recast_ptr(raw + _MODE2_SCALE_OFFSET, dtype=tla.Float32), rows, 4, _MODE2_UB_RECORD_BYTES // 4, 1, tag
    )
    rope = _matrix_tensor(
        tla.recast_ptr(raw + HEAD_DIM, dtype=tla.BFloat16), rows, ROPE_DIM, _MODE2_UB_RECORD_BYTES // 2, 1, tag
    )
    weights_i32 = _vector_tensor(tla.recast_ptr(weights, dtype=tla.Int32), rows, 1)
    weight_high = _matrix_tensor(tla.recast_ptr(weights, dtype=tla.UInt16), rows, 2, 2, 1, tag)
    # Each row starts inside one C0 block. The block store advances by pitch blocks.
    out_cols = _MODE2_QUERY_DIM if suffix is None else _MODE2_FP8_GROUP
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, out_cols * pitch, 16, 1, tag)
    if tla.const_expr(suffix is not None):
        suffix_tile = _matrix_tensor(
            tla.recast_ptr(suffix, dtype=tla.BFloat16),
            rows,
            (_MODE2_QUERY_DIM - _MODE2_FP8_GROUP) * pitch,
            16,
            1,
            tag,
        )
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        zero = tla.full(0, dtype=tla.BFloat16)
        invalid = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int32)
        invalid16 = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int16).bitcast(tla.UInt16)
        cmp_mode = "ne" if descriptor_mask else "eq"
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        for row in tla.range(rows):
            wt16 = _matrix_tile(weight_high, row, 1, 1, 1).load(params=brc16)
            live16 = tla.cmp(wt16, invalid16, mode=cmp_mode)
            if tla.const_expr(interleaved or masked_cast):
                wt = _vector_view(weights_i32, row, 1).load(params=brc32)
                live32 = tla.cmp(wt, invalid, mode=cmp_mode)
            else:
                live32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for group in static_range(HEAD_DIM // _MODE2_FP8_GROUP):
                scale = _matrix_tile(scales, row, group, 1, 1).load(params=brc32)
                values = _mode2_unpack_group(fp8, row, group * _MODE2_FP8_GROUP, scale, fp8_mask, live32, interleaved)
                if tla.const_expr(not interleaved and not masked_cast):
                    values = tla.where(live16, values, zero)
                if tla.const_expr(suffix is not None and group > 0):
                    start = (group - 1) * _MODE2_FP8_GROUP * pitch
                    output = _matrix_tile(suffix_tile, row, start, 1, _MODE2_FP8_GROUP)
                else:
                    start = group * _MODE2_FP8_GROUP * pitch
                    output = _matrix_tile(out_tile, row, start, 1, _MODE2_FP8_GROUP)
                output.store(values, params=block_store, mask=bf16_mask)
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            if tla.const_expr(suffix is not None):
                out_rope = _matrix_tile(suffix_tile, row, (HEAD_DIM - _MODE2_FP8_GROUP) * pitch, 1, ROPE_DIM)
            else:
                out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(tla.where(live16, rope_data, zero), params=block_store, mask=rope_mask)


@tla.jit
def _mode2_pack_records_for_cache(raw, packed, weights, cache_mode, descriptor_mask: tla.Constexpr[bool]):
    if cache_mode == 4:
        _mode2_pack_records(raw, packed, weights, True, descriptor_mask=descriptor_mask)
    else:
        _mode2_pack_records(raw, packed, weights, False, descriptor_mask=descriptor_mask)


@tla.jit
def _mode2_pack_records_with_masked_cast(raw, packed, weights, interleaved):
    if interleaved != 0:
        _mode2_pack_records(raw, packed, weights, True)
    else:
        _mode2_pack_records(raw, packed, weights, False, masked_cast=True)


@tla.jit
def _mode2_pack_initial_tile(raw, prefix, suffix, weights):
    _mode2_pack_records(raw, prefix, weights, True, suffix=suffix)


@tla.jit
def _mode2_guard_empty_rows(sums, maxima):
    sum_tensor = _vector_tensor(sums, VL, 1)
    max_tensor = _vector_tensor(maxima, VL, 1)
    with tla.vec.func(mode="simd"):
        rows = Q_ROWS // 2
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        total = sum_tensor.load()
        peak = max_tensor.load()
        nonempty = tla.cmp(total, 0.0, mode="gt", mask=active)
        one = tla.full(1.0, dtype=tla.Float32)
        masked = tla.full(float("-inf"), dtype=tla.Float32)
        sum_tensor.store(tla.where(nonempty, total, one), mask=active)
        max_tensor.store(tla.where(nonempty, peak, masked), mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_stage_tile(
    sync,
    bufs,
    kv,
    indices,
    ids,
    table,
    resolved,
    weights,
    first,
    count,
    visible,
    pages,
    slot,
    cache_mode,
):
    with tla.vector():
        index_layout = _vector_layout(KV_BLOCK, 1)
        tla.copy(tla.make_tensor(ids, index_layout), tla.make_tensor(indices.ptr + first, index_layout))
        _signal_pipe(sync.phy_m2v)
        _mode2_resolve_records(ids, table, resolved, weights, count, visible, pages, KV_BLOCK, False)
        _signal_pipe(sync.phy_vs)
        start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        raw_first = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_second = raw_first + _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
        packed_first = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
        packed_second = tla.recast_ptr(bufs.ub_o16, dtype=tla.UInt16)
        key_l1 = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16)
        first_record = sync.m_dq_rec0
        second_record = sync.m_dq_rec1
        first_packed = sync.m_dq_out0
        second_packed = sync.m_o16
        first_record.lock(pipe=tla.pipes.MTE2)
        _mode2_read_records(raw_first, kv.ptr, resolved + start, tla.Int32(_MODE2_GATHER_ROWS), cache_mode, False)
        first_record.unlock(pipe=tla.pipes.MTE2)
        chunks = KV_BLOCK // (2 * _MODE2_GATHER_ROWS)
        for chunk in static_range(chunks):
            row = start + chunk * _MODE2_GATHER_ROWS
            first = chunk % 2 == 0
            record_lock = first_record if first else second_record
            packed_lock = first_packed if first else second_packed
            raw = raw_first if first else raw_second
            packed = packed_first if first else packed_second
            if chunk + 1 < chunks:
                next_lock = second_record if first else first_record
                next_raw = raw_second if first else raw_first
                next_lock.lock(pipe=tla.pipes.MTE2)
                _mode2_read_records(
                    next_raw,
                    kv.ptr,
                    resolved + row + _MODE2_GATHER_ROWS,
                    tla.Int32(_MODE2_GATHER_ROWS),
                    cache_mode,
                    False,
                )
                next_lock.unlock(pipe=tla.pipes.MTE2)
            record_lock.lock(pipe=tla.pipes.VECTOR)
            packed_lock.lock(pipe=tla.pipes.VECTOR)
            _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, False)
            record_lock.unlock(pipe=tla.pipes.VECTOR)
            packed_lock.unlock(pipe=tla.pipes.VECTOR)
            packed_lock.lock(pipe=tla.pipes.MTE3)
            pitch = _MODE2_GATHER_ROWS + 1
            _single_query_insert_nz(
                key_l1 + row * 16,
                packed,
                _MODE2_GATHER_ROWS,
                KV_BLOCK,
                pitch,
                _MODE2_QUERY_DIM,
            )
            packed_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _mode2_load_prob(sync, bufs, prob_l0_free):
    tla.wait_flag(prob_l0_free)
    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
    probs = l1_p_tensor(bufs.l1_p, tla.BFloat16, Q_ROWS)
    p_l0 = tla.make_tensor(
        bufs.l0a1 + Q_ROWS * D_CHUNK,
        tla.make_layout_with_tag((Q_ROWS, KV_BLOCK), tla.BFloat16, tla.arch.zN),
    )
    tla.copy(p_l0, probs)
    _set_both_aiv(sync.p_free, tla.pipes.MTE1)


@tla.jit
def _mode2_qk(
    sync,
    bufs,
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
    prob_l0_free=None,
    has_value=False,
    first_depth_ready=None,
):
    with tla.cube():
        dt = tla.BFloat16
        m = Q_ROWS
        scores = tla.make_tensor(
            bufs.l0c_s,
            tla.make_layout_with_tag((m, KV_BLOCK), tla.Float32, tla.arch.L0Clayout),
        )
        score_layout = _matrix_layout(m, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
        tla.wait_flag(sync.s_fix_done)
        for panel in static_range(NUM_D_CHUNKS + 1):
            depth = ROPE_DIM if panel == NUM_D_CHUNKS else D_CHUNK
            ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM) + panel * D_CHUNK * KV_BLOCK
            k_panel = tla.make_tensor(ptr, tla.make_layout_with_tag((depth, KV_BLOCK), dt, tla.arch.nZ))
            bank = (panel + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
            if panel == 0:
                q_ptr = bufs.l0a0 + Q_ROWS * D_CHUNK
            a = tla.make_tensor(q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN))
            b = tla.make_tensor_like(bufs.l0b0 if bank == 0 else bufs.l0b1, k_panel)
            tla.wait_flag(free)
            if panel != 0:
                tla.copy(a, _matrix_tile(q_l1, 0, (panel - 1) * D_CHUNK, m, depth))
            if panel == 0:
                _wait_both_aiv(
                    sync.kv_stage_ready if first_depth_ready is None else first_depth_ready,
                    tla.pipes.MTE1,
                )
            if tla.const_expr(panel == 1 and first_depth_ready is not None):
                _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
            tla.copy(b, k_panel)
            _signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=panel == 0)
            tla.set_flag(free)
            if tla.const_expr(prob_l0_free is not None and panel == 3):
                if has_value:
                    _mode2_load_prob(sync, bufs, prob_l0_free)
        _signal_pipe(sync.s_mm_ready)
        _wait_both_aiv(sync.s_free, tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(bufs.ub_s, score_layout),
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(sync.s_fix_done)
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)


_MODE2_SOFTMAX_ANCHOR = 44.36141956
_MODE2_SOFTMAX_BOUND = 0x42000000  # FP32 bits for 32.0


@tla.jit
def _mode2_fixed_softmax(
    scores,
    probs,
    sums,
    peaks,
    weights,
    scale,
    guard,
    descriptor_mask: tla.Constexpr[bool],
    columns=None,
    first: tla.Constexpr[bool] = False,
    last: tla.Constexpr[bool] = True,
):
    rows = Q_ROWS // 2
    tag = tla.arch.RowMajor
    cols = _matrix_tensor(scores, rows, KV_BLOCK, KV_BLOCK, 1, tag)
    packed = _matrix_tensor(probs, rows, rows * KV_BLOCK, 16, 1, tag)
    totals = _vector_tensor(sums, rows, 1)
    maxima = _vector_tensor(peaks, VL, 1)
    status = _vector_tensor(guard, VL, 1)
    weights = tla.recast_ptr(weights, dtype=tla.Int32)
    masks = _vector_tensor(weights, KV_BLOCK, 1)
    if tla.const_expr(columns is not None):
        columns = _matrix_tensor(columns, rows, VL, VL, 1, tag)
    with tla.vec.func(mode="simd"):
        f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        one, _ = tla.update_mask(1, dtype=tla.Int32)
        active_rows, _ = tla.update_mask(rows, dtype=tla.Float32)
        anchor = tla.full(_MODE2_SOFTMAX_ANCHOR, dtype=tla.Float32)
        zero = tla.full(0, dtype=tla.Int32)
        signless = tla.full(0x7FFFFFFF, dtype=tla.Int32)
        limit = tla.full(_MODE2_SOFTMAX_BOUND, dtype=tla.Int32)
        invalid = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int32)
        cmp_mode = "ne" if descriptor_mask else "eq"
        mask0 = tla.cmp(_vector_view(masks, 0, VL).load(), invalid, mode=cmp_mode)
        mask1 = tla.cmp(_vector_view(masks, 1, VL).load(), invalid, mode=cmp_mode)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        narrow = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        write_sum = tla.const_expr(columns is None or last)
        sum_out = _vector_view(totals, 0, 1)
        sum_store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        magnitude = zero
        for row in tla.range(rows):
            if tla.const_expr(write_sum):
                previous = _vector_view(totals, row, 1).load(params=brc)
            s0 = tla.mul(_matrix_tile(cols, row, 0, 1, VL).load(), scale, mask=f32)
            s1 = tla.mul(_matrix_tile(cols, row, VL, 1, VL).load(), scale, mask=f32)
            m0 = tla.bitwise_and(s0.bitcast(tla.Int32), signless)
            m1 = tla.bitwise_and(s1.bitcast(tla.Int32), signless)
            magnitude = tla.max(magnitude, tla.where(mask0, m0, zero))
            magnitude = tla.max(magnitude, tla.where(mask1, m1, zero))
            p0 = tla.exp(tla.sub(s0, anchor, mask=f32), mask=mask0)
            p1 = tla.exp(tla.sub(s1, anchor, mask=f32), mask=mask1)
            a = p0.to(tla.BFloat16, narrow, mask=f32)
            b = p1.to(tla.BFloat16, narrow, mask=f32)
            total = p0 + p1
            if tla.const_expr(columns is not None and not first):
                total = total + _matrix_tile(columns, row, 0, 1, VL).load()
            if tla.const_expr(write_sum):
                denom = total.reduce(tla.ReductionOp.ADD, mask=f32)
                denom = tla.add(denom, previous, mask=one)
            else:
                _matrix_tile(columns, row, 0, 1, VL).store(total)
            bf16, _ = tla.deinterleave(a, b)
            _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(bf16, params=block_store)
            if tla.const_expr(write_sum):
                sum_out = sum_out.store(denom, params=sum_store)
        if tla.const_expr(write_sum):
            maxima.store(anchor, mask=active_rows)
        upper = magnitude.reduce(tla.ReductionOp.MAX, mask=f32)
        outside = tla.cmp(upper, limit, mode="gt", mask=one)
        bad = tla.where(outside, tla.full(1, dtype=tla.Int32), zero)
        status.store(tla.max(status.load(), bad, mask=one), mask=one)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_accumulate_columns(
    scores,
    probs,
    sums,
    peaks,
    weights,
    columns,
    scale,
    guard,
    first,
    last,
    descriptor_mask: tla.Constexpr[bool],
):
    if last != 0:
        if first != 0:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, True, True
            )
        else:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, False, True
            )
    else:
        if first != 0:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, True, False
            )
        else:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, False, False
            )


@tla.jit
def _mode2_softmax(
    sync,
    bufs,
    weights,
    scale,
    last,
    guard,
    fixed: tla.Constexpr[bool],
    first=False,
    column_sums: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    decay_slot=0,
    pipeline_p: tla.Constexpr[bool] = False,
):
    with tla.vector():
        rows = Q_ROWS // 2
        dt = tla.BFloat16
        sub = tla.arch.sub_block_idx()
        peak = _max(bufs, rows).ptr
        total = _sum(bufs, rows).ptr
        prob = _ub_p(bufs, rows)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        if fixed:
            if tla.const_expr(column_sums):
                # PV stays in L0C while Vector accumulates sums in the unused output buffer.
                _mode2_accumulate_columns(
                    bufs.ub_s,
                    prob.ptr,
                    total,
                    peak,
                    weights,
                    bufs.ub_o,
                    scale,
                    guard,
                    tla.Int32(1 if first else 0),
                    tla.Int32(1 if last else 0),
                    descriptor_mask,
                )
            else:
                _mode2_fixed_softmax(
                    bufs.ub_s,
                    prob.ptr,
                    total,
                    peak,
                    weights,
                    scale,
                    guard,
                    descriptor_mask,
                )
        else:
            _mode2_online_softmax(
                bufs.ub_s,
                prob.ptr,
                peak,
                total,
                peak,
                total,
                _dm(bufs, rows, decay_slot).ptr,
                weights,
                scale,
            )
        if last:
            _mode2_guard_empty_rows(total, peak)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        if fixed or pipeline_p:
            _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        p_l1 = l1_p_tensor(bufs.l1_p, dt, Q_ROWS)
        tla.copy(_matrix_view(p_l1, sub, 0, rows, KV_BLOCK), prob)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _mode2_resolve_query(
    sync,
    input_banks,
    indices,
    table,
    resolved,
    first,
    count,
    tiles,
    visible,
    pages,
    pair_descriptors: tla.Constexpr[bool],
):
    with tla.vector():
        raw = tla.recast_ptr(input_banks[0], dtype=tla.Int32)
        record_lock = sync.m_dq_rec0
        width = tiles * KV_BLOCK
        layout = _vector_layout(width, 1)
        record_lock.lock(pipe=tla.pipes.MTE2)
        tla.copy(tla.make_tensor(raw, layout), tla.make_tensor(indices.ptr + first, layout))
        record_lock.unlock(pipe=tla.pipes.MTE2)
        record_lock.lock(pipe=tla.pipes.VECTOR)
        _mode2_resolve_records(raw, table, resolved, None, count, visible, pages, width, pair_descriptors)
        record_lock.unlock(pipe=tla.pipes.VECTOR)
        _signal_pipe(sync.phy_vs)


@tla.jit
def _mode2_copy_records(dst, src, rows, gm_pitch, cache_policy):
    dst_words = tla.recast_ptr(dst, dtype=tla.UInt32)
    src_words = tla.recast_ptr(src, dtype=tla.UInt32)
    width = _MODE2_RECORD_BYTES // 4
    ub_pitch = _MODE2_UB_RECORD_BYTES // 4
    if tla.const_expr(isinstance(gm_pitch, int)):
        gm_stride = gm_pitch // 4
    else:
        gm_stride = gm_pitch.to(tla.Int64) // tla.Int64(4)
    dst_rows = _matrix_tensor(dst_words, rows, width, ub_pitch, 1, tla.arch.RowMajor)
    src_rows = _matrix_tensor(src_words, rows, width, gm_stride, 1, tla.arch.RowMajor)
    tla.copy(dst_rows, src_rows, cache_policy=cache_policy)


@tla.jit
def _mode2_copy_singles(dst, src, a, b, offset_a, offset_b, cache_policy):
    if a != tla.Int32(_MODE2_INVALID_ROW):
        _mode2_copy_records(dst, src + offset_a, 1, _MODE2_RECORD_BYTES, cache_policy)
    if b != tla.Int32(_MODE2_INVALID_ROW):
        _mode2_copy_records(dst + _MODE2_UB_RECORD_BYTES, src + offset_b, 1, _MODE2_RECORD_BYTES, cache_policy)


@tla.jit
def _mode2_gather(dst, src, resolved, rows, pair_descriptors, cache_policy):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    invalid = tla.Int32(_MODE2_INVALID_ROW)
    zero = tla.Int64(0)
    max_delta = tla.Int64(1 << 31)
    full_word = tla.Int64(0xFFFFFFFF)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        if tla.const_expr(pair_descriptors):
            offset_a = a.to(tla.Int64) * tla.Int64(16)
            if b < tla.Int32(_MODE2_PAIR_MAX_DELTA - _MODE2_PAIR_TAG):
                stride = (b - tla.Int32(-_MODE2_PAIR_TAG)) * 16
                _mode2_copy_records(output, src + offset_a, 2, stride, cache_policy)
            else:
                offset_b = b.to(tla.Int64) * tla.Int64(16)
                _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)
        else:
            offset_a = (a.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
            offset_b = (b.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
            # Physical page allocation must not reorder the sparse reduction.
            # Descending pairs use individual copies to keep (a, b) intact.
            delta = offset_b - offset_a
            if a != invalid and b != invalid and delta > zero and delta < max_delta:
                _mode2_copy_records(output, src + offset_a, 2, delta, cache_policy)
            else:
                _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)


@tla.jit
def _mode2_read_records(dst, src, resolved, rows, cache_mode, pair_descriptors: tla.Constexpr[bool]):
    if cache_mode == 4:
        _mode2_gather(dst, src, resolved, rows, pair_descriptors, tla.params.CachePolicy.NORMAL)
    else:
        _mode2_gather(dst, src, resolved, rows, pair_descriptors, tla.params.CachePolicy.NORMAL)


@tla.jit
def _mode2_prefetch_half(
    kv,
    resolved,
    raw_left,
    raw_right,
    left_lock,
    right_lock,
    cache_mode,
    pair_descriptors: tla.Constexpr[bool],
):
    start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    half = KV_BLOCK // 4
    left_lock.lock(pipe=tla.pipes.MTE2)
    _mode2_read_records(raw_left, kv.ptr, resolved + start, tla.Int32(half), cache_mode, pair_descriptors)
    left_lock.unlock(pipe=tla.pipes.MTE2)
    right_lock.lock(pipe=tla.pipes.MTE2)
    _mode2_read_records(raw_right, kv.ptr, resolved + start + half, tla.Int32(half), cache_mode, pair_descriptors)
    right_lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _mode2_prefetch_tile(
    sync, kv, resolved, input_banks, bank, right_locks, cache_mode, pair_descriptors: tla.Constexpr[bool]
):
    with tla.vector():
        if bank == 0:
            _mode2_prefetch_half(
                kv,
                resolved,
                input_banks[0],
                input_banks[1],
                sync.m_dq_rec0,
                right_locks[0],
                cache_mode,
                pair_descriptors,
            )
        else:
            _mode2_prefetch_half(
                kv,
                resolved,
                input_banks[2],
                input_banks[3],
                sync.m_dq_rec1,
                right_locks[1],
                cache_mode,
                pair_descriptors,
            )


@tla.jit
def _mode2_pack_half(
    sync,
    bufs,
    raw_left,
    raw_right,
    left_lock,
    right_lock,
    weights,
    slot,
    cache_mode,
    kv=None,
    resolved=None,
    interleaved_cast=None,
    pair_descriptors: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
):
    start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    dst_key = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16)
    pitch = _MODE2_GATHER_ROWS + 1
    chunks = KV_BLOCK // (2 * _MODE2_GATHER_ROWS)
    quarter = KV_BLOCK // 4
    if tla.const_expr(kv is not None):
        left_lock.lock(pipe=tla.pipes.MTE2)
        _mode2_read_records(raw_left, kv.ptr, resolved + start, tla.Int32(quarter), cache_mode, pair_descriptors)
        left_lock.unlock(pipe=tla.pipes.MTE2)
    for chunk in static_range(chunks):
        if tla.const_expr(kv is not None and chunk == chunks // 2):
            right_lock.lock(pipe=tla.pipes.MTE2)
            _mode2_read_records(
                raw_right, kv.ptr, resolved + start + quarter, tla.Int32(quarter), cache_mode, pair_descriptors
            )
            right_lock.unlock(pipe=tla.pipes.MTE2)
        left = chunk < chunks // 2
        raw = raw_left if left else raw_right
        record_lock = left_lock if left else right_lock
        if chunk % (chunks // 2) == 0:
            record_lock.lock(pipe=tla.pipes.VECTOR)
        raw = raw + (chunk % (chunks // 2)) * _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
        row = start + chunk * _MODE2_GATHER_ROWS
        packed_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
        packed_ptr = bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16
        packed = tla.recast_ptr(packed_ptr, dtype=tla.UInt16)
        packed_lock.lock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(interleaved_cast is not None):
            _mode2_pack_records_with_masked_cast(raw, packed, weights + row, interleaved_cast)
        else:
            _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, descriptor_mask)
        if chunk % (chunks // 2) == chunks // 2 - 1:
            record_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.MTE3)
        if chunk == 0:
            _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(
            dst_key + row * 16,
            packed,
            _MODE2_GATHER_ROWS,
            KV_BLOCK,
            pitch,
            _MODE2_QUERY_DIM,
        )
        packed_lock.unlock(pipe=tla.pipes.MTE3)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _mode2_prime_high_wave(
    sync,
    bufs,
    kv,
    banks,
    locks,
    resolved,
    weights,
    slot,
    cache_mode,
    depth_ready,
    pair_descriptors: tla.Constexpr[bool],
):
    # The first two raw banks are contiguous, so one VF can cover all 64 rows.
    with tla.vector():
        start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        # Bank 0 is contiguous. Both this write and the first VF read
        # use its left lock. Later MTE2 sequences acquire that lock first.
        sync.m_dq_rec0.lock(pipe=tla.pipes.MTE2)
        _mode2_read_records(banks[0], kv.ptr, resolved + start, tla.Int32(KV_BLOCK // 2), cache_mode, pair_descriptors)
        sync.m_dq_rec0.unlock(pipe=tla.pipes.MTE2)

    with tla.vector():
        sub_start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        dst = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16) + sub_start * 16
        left = sync.m_dq_rec0
        left.lock(pipe=tla.pipes.VECTOR)
        prefix = tla.recast_ptr(bufs.ub_o16, dtype=tla.UInt16)
        # This wave does not write PV output before all QK tiles
        # have consumed the key ring. The prefix lock also orders the
        # suffix's vector stores before both MTE3 copies.
        suffix = tla.recast_ptr(bufs.ub_o, dtype=tla.UInt16)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        _mode2_pack_initial_tile(banks[0], prefix, suffix, weights + sub_start)
        left.unlock(pipe=tla.pipes.VECTOR)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(dst, prefix, 64, KV_BLOCK, 65, 128)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(depth_ready, tla.pipes.MTE3)
        _single_query_insert_nz(dst + 128 * KV_BLOCK, suffix, 64, KV_BLOCK, 65, _MODE2_QUERY_DIM - 128)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
    _mode2_prefetch_tile(sync, kv, resolved + KV_BLOCK, banks, 1, locks, cache_mode, pair_descriptors)


@tla.jit
def _mode2_pack_tile(
    sync,
    bufs,
    input_banks,
    weights,
    bank,
    slot,
    right_locks,
    cache_mode,
    interleaved_cast,
    descriptor_mask: tla.Constexpr[bool] = False,
):
    with tla.vector():
        if bank == 0:
            _mode2_pack_half(
                sync,
                bufs,
                input_banks[0],
                input_banks[1],
                sync.m_dq_rec0,
                right_locks[0],
                weights,
                slot,
                cache_mode,
                interleaved_cast=interleaved_cast,
                descriptor_mask=descriptor_mask,
            )
        else:
            _mode2_pack_half(
                sync,
                bufs,
                input_banks[2],
                input_banks[3],
                sync.m_dq_rec1,
                right_locks[1],
                weights,
                slot,
                cache_mode,
                interleaved_cast=interleaved_cast,
                descriptor_mask=descriptor_mask,
            )


@tla.jit
def _mode2_query_bounds(
    task,
    cu_q,
    used_kv,
    batch,
    q_span,
    table_width,
    causal: tla.Constexpr[bool],
    infer_bounds: tla.Constexpr[bool],
):
    seq = tla.as_numeric(0)
    if q_span > 0:
        seq = task // q_span
    # Positive q_span means the host checked equally spaced offsets.
    if q_span == 0 or (not infer_bounds and (task < cu_q[seq] or task >= cu_q[seq + 1])):
        for b in tla.range(1, batch):
            if task >= cu_q[b]:
                seq = b
    visible = used_kv[seq]
    if causal:
        end = (seq + 1) * q_span if infer_bounds and q_span > 0 else cu_q[seq + 1]
        visible = visible - (end - task - 1)
    visible = _clamp_row_count(visible, table_width * _MODE2_PAGE_SIZE)
    return seq, visible


@tla.jit
def _mode2_load_table(table, block_table, seq, table_width):
    with tla.vector():
        layout = _vector_layout(table_width, 1)
        tla.copy(tla.make_tensor(table, layout), tla.make_tensor(block_table.ptr + seq * table_width, layout))


@tla.jit
def _mode2_fix_output_half(sync, bufs, ready, free, part: tla.Constexpr[int]):
    m = Q_ROWS
    width = HEAD_DIM // 2
    src = tla.make_tensor(
        bufs.l0c_o + part * m * width,
        tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
    )
    dst = _matrix_tensor(
        bufs.ub_o + part * width,
        m,
        width,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
    _wait_both_aiv(free, tla.pipes.FIX)
    params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    tla.copy(dst, src, params)
    if tla.const_expr(part == 1):
        # The stable replay may reuse L0C only after both halves reach UB.
        tla.set_flag(sync.o_fix_done0)
    _set_both_aiv(ready, tla.pipes.FIX)


@tla.jit
def _mode2_value_tiles(
    sync,
    bufs,
    k_slot,
    first,
    swap_l0: tla.Constexpr[bool],
    prob_l0_free,
    preload,
    right_ready=None,
    right_free=None,
):
    with tla.cube():
        dtype = tla.BFloat16
        m = Q_ROWS
        p_l0 = tla.make_tensor(
            bufs.l0a1 + m * D_CHUNK,
            tla.make_layout_with_tag((m, KV_BLOCK), dtype, tla.arch.zN),
        )
        if first:
            tla.wait_flag(sync.o_fix_done0)
        v_base = _k_slot_ptr(bufs, k_slot, _MODE2_QUERY_DIM)
        for seg in static_range(V_SEGS):
            bank = (seg + int(swap_l0)) % 2
            b = bufs.l0b0 if bank == 0 else bufs.l0b1
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            values = l1_v_seg_tensor(v_base + seg * KV_BLOCK * D_CHUNK, dtype)
            v_l0 = tla.make_tensor_like(b, values)
            output = tla.make_tensor(
                bufs.l0c_o + seg * m * D_CHUNK,
                tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
            )
            tla.wait_flag(free)
            tla.copy(v_l0, values)
            if tla.const_expr(seg == 0):
                if preload:
                    _mode2_load_prob(sync, bufs, prob_l0_free)
            _signal_pipe(ready)
            tla.mmad(output, p_l0, v_l0, init_c=first)
            tla.set_flag(free)
            if tla.const_expr(right_ready is not None):
                if seg == 1:
                    _mode2_fix_output_half(sync, bufs, sync.o_ready, sync.o_free, 0)
                elif seg == 3:
                    _mode2_fix_output_half(sync, bufs, right_ready, right_free, 1)
        tla.set_flag(prob_l0_free)


@tla.jit
def _mode2_query_prefix(bufs, slot, reuse_rope):
    dtype = tla.BFloat16
    ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM)
    if reuse_rope:
        ptr = ptr + HEAD_DIM * KV_BLOCK
    return tla.make_tensor(ptr, tla.make_layout_with_tag((Q_ROWS, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def _mode2_fetch_query(sync, q_l1, prefix, q, task):
    with tla.cube():
        m = Q_ROWS
        gm = _matrix_tensor(
            q.ptr + task * m * _MODE2_QUERY_DIM,
            m,
            _MODE2_QUERY_DIM,
            _MODE2_QUERY_DIM,
            1,
            tla.arch.RowMajor,
        )
        tla.wait_flag(sync.q_l0a_free)
        tla.copy(prefix, _matrix_tile(gm, 0, 0, m, D_CHUNK))
        tla.copy(q_l1, _matrix_tile(gm, 0, D_CHUNK, m, _MODE2_QUERY_DIM - D_CHUNK))
        tla.set_flag(sync.q_l1_ready)


@tla.jit
def _mode2_install_query(sync, bufs, prefix):
    with tla.cube():
        resident = tla.make_tensor_like(bufs.l0a0 + Q_ROWS * D_CHUNK, prefix)
        tla.wait_flag(sync.q_l1_ready)
        tla.copy(resident, prefix)


@tla.jit
def _mode2_consume_output_halves(sync, bufs, out, lse, task, right_ready, right_free, want_lse: tla.Constexpr[bool]):
    for part in static_range(2):
        ready = sync.o_ready if part == 0 else right_ready
        free = sync.o_free if part == 0 else right_free
        _mode2_write_output_half(sync, bufs, out, lse, task, part, want_lse, free, ready)


@tla.jit
def _mode2_fixed_tiles(
    sync,
    bufs,
    q,
    q_l1,
    kv,
    resolved,
    weights,
    out,
    lse,
    guard,
    scale,
    task,
    tiles,
    input_banks,
    want_lse: tla.Constexpr[bool],
    indices,
    table,
    block_table,
    cu_q,
    used_kv,
    batch,
    q_span,
    table_width,
    pages,
    carried,
    carry_next,
    next_task,
    slot_base,
    cache_mode,
    causal: tla.Constexpr[bool],
    right_locks,
    guard_data,
    guard_written,
    prob_l0_free,
    right_ready,
    right_free,
    early_guard: tla.Constexpr[bool],
    stream_tiles: tla.Constexpr[bool],
    column_sums: tla.Constexpr[bool],
    split_startup: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool],
    split_output: tla.Constexpr[bool],
    pair_descriptors: tla.Constexpr[bool],
    depth_ready=None,
    descriptor_mask: tla.Constexpr[bool] = False,
):
    split_first = split_startup
    if tla.const_expr(stream_tiles and masked_cast):
        # Light two-wave grids can unpack the first half during the second DMA.
        split_first = not carried
    if tla.const_expr(depth_ready is None):
        if not carried and not split_first:
            _mode2_prefetch_tile(sync, kv, resolved, input_banks, 0, right_locks, cache_mode, pair_descriptors)
            if tiles > 1:
                _mode2_prefetch_tile(
                    sync, kv, resolved + KV_BLOCK, input_banks, 1, right_locks, cache_mode, pair_descriptors
                )
    next_visible = tla.as_numeric(0)
    for step in tla.range(tiles + (1 if early_guard else 2)):
        bank = step % 2
        if (step < tiles and (step >= 2 or not carried)) or (step >= tiles and carry_next):
            tile = step if step < tiles else step - tiles
            descriptors = resolved + tile * KV_BLOCK
            if tla.const_expr(descriptor_mask):
                pack_weights = tla.recast_ptr(descriptors, dtype=tla.Float32)
            else:
                pack_weights = weights + bank * KV_BLOCK
                with tla.vector():
                    _mode2_tile_weights(descriptors, pack_weights)
            interleaved_cast = None
            if tla.const_expr(masked_cast):
                if tla.const_expr(stream_tiles):
                    interleaved_cast = tla.Int32(1 if split_first and step < 2 else 0)
                else:
                    interleaved_cast = tla.Int32(1 if early_guard and step < 2 else 0)
            if tla.const_expr(depth_ready is not None):
                if step == 0:
                    _mode2_prime_high_wave(
                        sync,
                        bufs,
                        kv,
                        input_banks,
                        right_locks,
                        resolved,
                        weights,
                        slot_base,
                        cache_mode,
                        depth_ready,
                        pair_descriptors,
                    )
                else:
                    _mode2_pack_tile(
                        sync,
                        bufs,
                        input_banks,
                        pack_weights,
                        bank,
                        (slot_base + step) % KV_SLOTS,
                        right_locks,
                        cache_mode,
                        interleaved_cast,
                        descriptor_mask,
                    )
            else:
                if split_first and step == 0:
                    # Queue the left half's unpacking before gathering the right half.
                    with tla.vector():
                        _mode2_pack_half(
                            sync,
                            bufs,
                            input_banks[0],
                            input_banks[1],
                            sync.m_dq_rec0,
                            right_locks[0],
                            weights,
                            slot_base,
                            cache_mode,
                            kv,
                            resolved,
                            interleaved_cast,
                            pair_descriptors,
                        )
                else:
                    _mode2_pack_tile(
                        sync,
                        bufs,
                        input_banks,
                        pack_weights,
                        bank,
                        (slot_base + step) % KV_SLOTS,
                        right_locks,
                        cache_mode,
                        interleaved_cast,
                        descriptor_mask,
                    )
        if tla.const_expr(depth_ready is None):
            if split_first:
                if step == 0 and tiles > 1:
                    _mode2_prefetch_tile(
                        sync, kv, resolved + KV_BLOCK, input_banks, 1, right_locks, cache_mode, pair_descriptors
                    )
        if step + 2 < tiles:
            _mode2_prefetch_tile(
                sync, kv, resolved + (step + 2) * KV_BLOCK, input_banks, bank, right_locks, cache_mode, pair_descriptors
            )
        if stream_tiles:
            if carry_next and step + 2 == tiles:
                # The last current raw tile is already queued. Prepare the first
                # two tiles of the next query before the current pipeline drains.
                nseq, next_visible = _mode2_query_bounds(
                    next_task, cu_q, used_kv, batch, q_span, table_width, causal, split_output
                )
                _mode2_load_table(table, block_table, nseq, table_width)
                _mode2_resolve_query(
                    sync,
                    input_banks,
                    indices,
                    table,
                    resolved,
                    next_task * _MODE2_TOPK,
                    None,
                    2,
                    next_visible,
                    pages,
                    pair_descriptors,
                )
                _mode2_prefetch_tile(sync, kv, resolved, input_banks, 0, right_locks, cache_mode, pair_descriptors)
            if carry_next and step + 1 == tiles:
                _mode2_prefetch_tile(
                    sync, kv, resolved + KV_BLOCK, input_banks, 1, right_locks, cache_mode, pair_descriptors
                )
        if step >= 1 and step <= tiles:
            if tla.const_expr(descriptor_mask):
                score_weights = tla.recast_ptr(resolved + (step - 1) * KV_BLOCK, dtype=tla.Float32)
            else:
                score_weights = weights + ((step - 1) % 2) * KV_BLOCK
            key_slot = (slot_base + step - 1) % KV_SLOTS
            if not column_sums or not carried or step != 1:
                if step % 2 == 0:
                    _mode2_qk(sync, bufs, q_l1, key_slot, True, prob_l0_free, step >= 2)
                else:
                    if tla.const_expr(depth_ready is not None):
                        if step == 1:
                            _mode2_qk(sync, bufs, q_l1, key_slot, first_depth_ready=depth_ready)
                        else:
                            _mode2_qk(sync, bufs, q_l1, key_slot, False, prob_l0_free, step >= 2)
                    else:
                        _mode2_qk(sync, bufs, q_l1, key_slot, False, prob_l0_free, step >= 2)
            _mode2_softmax(
                sync,
                bufs,
                score_weights,
                scale,
                step == tiles,
                guard,
                True,
                first=step == 1,
                column_sums=column_sums,
                descriptor_mask=descriptor_mask,
            )
            if early_guard:
                if step == tiles:
                    # With one query per core, the guard is final before the last PV.
                    _store_decode_guard(guard, guard_data, guard_written)
        if stream_tiles:
            if carry_next and step == tiles:
                # The last V tile leaves its RoPE panel free once QK has read it.
                # Stage the next query there while the final value tiles run.
                with tla.cube():
                    tla.set_flag(sync.q_l0a_free)
                prefix = _mode2_query_prefix(bufs, (slot_base + tiles - 1) % KV_SLOTS, True)
                _mode2_fetch_query(sync, q_l1, prefix, q, next_task)
                _mode2_resolve_query(
                    sync,
                    input_banks,
                    indices,
                    table,
                    resolved + 2 * KV_BLOCK,
                    next_task * _MODE2_TOPK + 2 * KV_BLOCK,
                    None,
                    _MODE2_TOPK // KV_BLOCK - 2,
                    next_visible,
                    pages,
                    pair_descriptors,
                )
        if step >= 2:
            value_key_slot = (slot_base + step - 2) % KV_SLOTS
            final_step = step == tiles + 1 if not early_guard else False
            if split_output and final_step:
                # A streamed query always visits all TOPK tiles.
                swap_last_bank = (_MODE2_TOPK // KV_BLOCK) % 2 != 0
                _mode2_value_tiles(
                    sync,
                    bufs,
                    value_key_slot,
                    False,
                    swap_last_bank,
                    prob_l0_free,
                    True,
                    right_ready,
                    right_free,
                )
            elif (step % 2 != 0) != final_step:
                _mode2_value_tiles(sync, bufs, value_key_slot, step == 2, True, prob_l0_free, final_step)
            else:
                _mode2_value_tiles(sync, bufs, value_key_slot, step == 2, False, prob_l0_free, final_step)
            with tla.cube():
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
            if not early_guard:
                if final_step:
                    if tla.const_expr(not split_output):
                        iterate_bmm2_fixpipe(sync, bufs, Q_ROWS, start_output=True)
                    if column_sums and carry_next:
                        next_score_prefix = _mode2_query_prefix(bufs, (slot_base + tiles - 1) % KV_SLOTS, True)
                        _mode2_install_query(sync, bufs, next_score_prefix)
                        _mode2_qk(sync, bufs, q_l1, (slot_base + tiles) % KV_SLOTS)
                    if tla.const_expr(split_output):
                        _mode2_consume_output_halves(sync, bufs, out, lse, task, right_ready, right_free, want_lse)
                    else:
                        _csa_pv_update(
                            sync,
                            bufs,
                            out,
                            lse,
                            task,
                            Q_ROWS,
                            Q_ROWS // 2,
                            0,
                            tla.BFloat16,
                            True,
                            True,
                            False,
                            emit_lse=want_lse,
                        )

    if early_guard:
        # Normalize and store the left half while Cube finishes the right half.
        last_slot = (slot_base + tiles - 1) % KV_SLOTS
        if tiles % 2 != 0:
            _mode2_value_tiles(
                sync,
                bufs,
                last_slot,
                tiles == 1,
                True,
                prob_l0_free,
                True,
                right_ready,
                right_free,
            )
        else:
            _mode2_value_tiles(
                sync,
                bufs,
                last_slot,
                tiles == 1,
                False,
                prob_l0_free,
                True,
                right_ready,
                right_free,
            )
        with tla.cube():
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
        _mode2_consume_output_halves(sync, bufs, out, lse, task, right_ready, right_free, want_lse)


@tla.jit
def _online_fix_pv_half(sync, bufs, part: tla.Constexpr[int], right_ready, right_free):
    with tla.cube():
        width = HEAD_DIM // 2
        rows = Q_ROWS // 2
        source = tla.make_tensor(
            bufs.l0c_o + part * Q_ROWS * width,
            tla.make_layout_with_tag((Q_ROWS, width), tla.Float32, tla.arch.L0Clayout),
        )
        target = _matrix_tensor(bufs.ub_otmp_full + part * rows * width, Q_ROWS, width, width, 1, tla.arch.RowMajor)
        ready = sync.o_ready if part == 0 else right_ready
        free = sync.o_free if part == 0 else right_free
        _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
        _wait_both_aiv(free, tla.pipes.FIX)
        tla.copy(target, source, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        if tla.const_expr(part == 1):
            tla.set_flag(sync.o_fix_done0)
        _set_both_aiv(ready, tla.pipes.FIX)


@tla.jit
def _online_finish_pv_half(bufs, part: tla.Constexpr[int], first, last, want_lse: tla.Constexpr[bool], decay_slot=0):
    rows = Q_ROWS // 2
    current = bufs.ub_otmp_full + part * rows * (HEAD_DIM // 2)
    if last:
        if first:
            _mode2_finish_values(
                bufs.ub_o,
                current,
                bufs.ub_o16,
                _dm(bufs, rows, decay_slot).ptr,
                _sum(bufs, rows).ptr,
                _max(bufs, rows).ptr,
                bufs.ub_pv_stats,
                part,
                HEAD_DIM // 2,
                False,
                True,
                want_lse,
                True,
            )
        else:
            _mode2_finish_values(
                bufs.ub_o,
                current,
                bufs.ub_o16,
                _dm(bufs, rows, decay_slot).ptr,
                _sum(bufs, rows).ptr,
                _max(bufs, rows).ptr,
                bufs.ub_pv_stats,
                part,
                HEAD_DIM // 2,
                True,
                True,
                want_lse,
                True,
            )
    else:
        if first:
            _mode2_finish_values(
                bufs.ub_o,
                current,
                bufs.ub_o16,
                _dm(bufs, rows, decay_slot).ptr,
                _sum(bufs, rows).ptr,
                _max(bufs, rows).ptr,
                bufs.ub_pv_stats,
                part,
                HEAD_DIM // 2,
                False,
                False,
                False,
                True,
            )
        else:
            _mode2_finish_values(
                bufs.ub_o,
                current,
                bufs.ub_o16,
                _dm(bufs, rows, decay_slot).ptr,
                _sum(bufs, rows).ptr,
                _max(bufs, rows).ptr,
                bufs.ub_pv_stats,
                part,
                HEAD_DIM // 2,
                True,
                False,
                False,
                True,
            )


@tla.jit
def _online_split_value_tiles(
    sync, bufs, slot, out, lse, task, first, last, right_ready, right_free, want_lse: tla.Constexpr[bool]
):
    for seg in static_range(V_SEGS):
        iterate_bmm2_seg(sync, bufs, seg, slot, Q_ROWS, tla.BFloat16, single_p_l1=True, key_columns=_MODE2_QUERY_DIM)
        if tla.const_expr(seg == 1):
            _online_fix_pv_half(sync, bufs, 0, right_ready, right_free)
        elif tla.const_expr(seg == 3):
            _online_fix_pv_half(sync, bufs, 1, right_ready, right_free)
    with tla.vector():
        output_lock = sync.m_o16
        if last:
            output_lock.lock(pipe=tla.pipes.VECTOR)
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        _online_finish_pv_half(bufs, 0, first, last, want_lse)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        _wait_both_aiv(right_ready, tla.pipes.VECTOR)
        _online_finish_pv_half(bufs, 1, first, last, want_lse)
        _set_both_aiv(right_free, tla.pipes.VECTOR)
        if last:
            output_lock.unlock(pipe=tla.pipes.VECTOR)
            output_lock.lock(pipe=tla.pipes.MTE3)
            rows = Q_ROWS // 2
            row = task * Q_ROWS + tla.arch.sub_block_idx() * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor)
            tla.copy(tla.make_tensor(out.ptr + row * HEAD_DIM, layout), tla.make_tensor(bufs.ub_o16, layout))
            if tla.const_expr(want_lse):
                tla.copy(_vector_tensor(lse.ptr + row, rows, 1), _stats(bufs.ub_pv_stats + VL, rows))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _online_pipeline_fix_half(sync, bufs, part: tla.Constexpr[int], right_ready, right_free):
    width = HEAD_DIM // 2
    rows = Q_ROWS // 2
    source = tla.make_tensor(
        bufs.l0c_o + part * Q_ROWS * width, tla.make_layout_with_tag((Q_ROWS, width), tla.Float32, tla.arch.L0Clayout)
    )
    target = _matrix_tensor(bufs.ub_otmp_full + part * rows * width, Q_ROWS, width, width, 1, tla.arch.RowMajor)
    ready = sync.o_ready if part == 0 else right_ready
    free = sync.o_free if part == 0 else right_free
    _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
    _wait_both_aiv(free, tla.pipes.FIX)
    tla.copy(target, source, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
    if tla.const_expr(part == 1):
        tla.set_flag(sync.o_fix_done0)
    _set_both_aiv(ready, tla.pipes.FIX)


@tla.jit
def _online_pipeline_pv(sync, bufs, k_slot, prob_l0_free, preload, right_ready, right_free):
    # The original kernel reserves this L0A bank for the preceding tile's P.
    # Every PV is a fresh FP32 tile; online rescaling remains in Vector.
    with tla.cube():
        dt = tla.BFloat16
        m = Q_ROWS
        p_l0 = tla.make_tensor(bufs.l0a1 + m * D_CHUNK, tla.make_layout_with_tag((m, KV_BLOCK), dt, tla.arch.zN))
        tla.wait_flag(sync.o_fix_done0)
        v_base = _k_slot_ptr(bufs, k_slot, _MODE2_QUERY_DIM)
        for seg in static_range(V_SEGS):
            bank = seg % 2
            b = bufs.l0b0 if bank == 0 else bufs.l0b1
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            values = l1_v_seg_tensor(v_base + seg * KV_BLOCK * D_CHUNK, dt)
            v_l0 = tla.make_tensor_like(b, values)
            output = tla.make_tensor(
                bufs.l0c_o + seg * m * D_CHUNK, tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout)
            )
            tla.wait_flag(free)
            tla.copy(v_l0, values)
            if tla.const_expr(seg == 0):
                if preload:
                    _mode2_load_prob(sync, bufs, prob_l0_free)
            _signal_pipe(ready)
            tla.mmad(output, p_l0, v_l0, init_c=True)
            tla.set_flag(free)
            if tla.const_expr(seg == 1):
                _online_pipeline_fix_half(sync, bufs, 0, right_ready, right_free)
            elif tla.const_expr(seg == 3):
                _online_pipeline_fix_half(sync, bufs, 1, right_ready, right_free)
        tla.set_flag(prob_l0_free)
        _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)


@tla.jit
def _online_pipeline_consume(
    sync, bufs, out, lse, task, first, last, decay_slot, right_ready, right_free, want_lse: tla.Constexpr[bool]
):
    with tla.vector():
        output_lock = sync.m_o16
        if last:
            output_lock.lock(pipe=tla.pipes.VECTOR)
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        _online_finish_pv_half(bufs, 0, first, last, want_lse, decay_slot)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        _wait_both_aiv(right_ready, tla.pipes.VECTOR)
        _online_finish_pv_half(bufs, 1, first, last, want_lse, decay_slot)
        _set_both_aiv(right_free, tla.pipes.VECTOR)
        if last:
            output_lock.unlock(pipe=tla.pipes.VECTOR)
            output_lock.lock(pipe=tla.pipes.MTE3)
            rows = Q_ROWS // 2
            row = task * Q_ROWS + tla.arch.sub_block_idx() * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor)
            tla.copy(tla.make_tensor(out.ptr + row * HEAD_DIM, layout), tla.make_tensor(bufs.ub_o16, layout))
            if tla.const_expr(want_lse):
                tla.copy(_vector_tensor(lse.ptr + row, rows, 1), _stats(bufs.ub_pv_stats + VL, rows))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mode2_last_resolved_key(bufs, resolved):
    # Resolved descriptors have already applied logical/page/causal validity.
    # Only whole trailing empty tiles are removed; surviving tile boundaries
    # and every online/BF16 rounding operation remain unchanged.
    descriptors = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), 2048, 1)
    output = _vector_tensor(tla.recast_ptr(bufs.ub_pv_stats, dtype=tla.Int32), 8, 1)
    with tla.vec.func(mode="simd"):
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
        eight, _ = tla.update_mask(8, dtype=tla.Int32)
        zero = tla.full(0, dtype=tla.Int32)
        output.store(zero, mask=eight)
        lanes = tla.arange(dtype=tla.Int32)
        latest = tla.full(0, dtype=tla.Int32)
        invalid = tla.full(-1, dtype=tla.Int32)
        for chunk in tla.range(32):
            values = _vector_view(descriptors, chunk, 64).load()
            live = tla.cmp(values, invalid, mode="ne")
            positions = tla.add(lanes, chunk * 64 + 1)
            latest = tla.max(latest, tla.where(live, positions, zero))
        last = latest.reduce(tla.ReductionOp.MAX, mask=full)
        _vector_view(output, 0, 1).store(last, params=tla.params.UnalignStoreParams())
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_query_range(
    sync,
    bufs,
    table,
    ids,
    resolved,
    weights,
    q_l1,
    guard,
    right_locks,
    guard_data,
    guard_written,
    prob_l0_free,
    right_ready,
    right_free,
    q,
    kv,
    indices,
    block_table,
    cu_q,
    used_kv,
    topk,
    sinks,
    out,
    lse,
    softmax_scale,
    query_rows,
    batch,
    q_span,
    pages,
    table_width,
    causal: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    has_topk_length: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    fixed: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool],
    early_guard: tla.Constexpr[bool],
    bypass_kv_cache: tla.Constexpr[bool],
    column_sums: tla.Constexpr[bool],
    split_startup: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool],
    mixed_kv_cache: tla.Constexpr[bool],
    pair_descriptors: tla.Constexpr[bool],
    depth_ready=None,
    descriptor_mask: tla.Constexpr[bool] = False,
    trim_counts=None,
    trim_ready=None,
    trim_visible=None,
):
    dt = tla.BFloat16
    m = Q_ROWS
    rows = m // 2
    cache_mode = tla.Int32(4 if bypass_kv_cache else 0)
    if tla.const_expr(mixed_kv_cache):
        # Keep L2 available to one in four blocks and reduce cache pressure
        # from the others' sparse reads.
        if tla.arch.block_idx() % 4 < 3:
            cache_mode = tla.Int32(4)
    raw_stride = KV_BLOCK // 4 * _MODE2_UB_RECORD_BYTES
    prefetch_raw = tla.allocate(3 * raw_stride, tla.UInt8, tla.AddressSpace.ub, 256)
    online_banks = (
        prefetch_raw,
        prefetch_raw + raw_stride,
        prefetch_raw + 2 * raw_stride,
        tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8),
    )
    # Slot 2's RoPE panel is dead after the final QK. Next-query pack can
    # overwrite slot 2 only after QK0/softmax0, which orders the Q install.
    online_prefix_slot = tla.Int32(2)
    for task in tla.range(tla.arch.block_idx(), query_rows, tla.arch.block_num()):
        seq, visible = _mode2_query_bounds(
            task,
            cu_q,
            used_kv,
            batch,
            q_span,
            table_width,
            causal,
            split_startup or (stream_queries and not mixed_kv_cache),
        )
        stream_tiles = fixed and stream_queries
        first_task = tla.arch.block_idx()
        core_count = tla.arch.block_num()
        query_pipeline = stream_queries and not fixed
        carried = task != first_task if stream_tiles or query_pipeline else False
        carry_next = task + core_count < query_rows if stream_tiles or query_pipeline else False
        slot_base = ((task - first_task) // core_count * (_MODE2_TOPK // KV_BLOCK)) % KV_SLOTS if stream_tiles else 0
        count = tla.as_numeric(_MODE2_TOPK)
        if has_topk_length:
            count = _clamp_row_count(topk[task], _MODE2_TOPK)
        tiles = (count + KV_BLOCK - 1) // KV_BLOCK
        tiles = tiles if tiles > 0 else tla.as_numeric(1)
        prefix_slot = (slot_base + 2) % KV_SLOTS
        if query_pipeline and carried:
            prefix_slot = online_prefix_slot
        prefix = _mode2_query_prefix(bufs, prefix_slot, carried)
        if not carried:
            _mode2_fetch_query(sync, q_l1, prefix, q, task)
        if not column_sums or not carried:
            _mode2_install_query(sync, bufs, prefix)
        if not carried:
            _mode2_load_table(table, block_table, seq, table_width)
        if fixed:
            # Replay uses this FP32 tile buffer only after all prefetch banks drain.
            raw = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
            stride = KV_BLOCK // 4 * _MODE2_UB_RECORD_BYTES
            banks = (raw, raw + stride, raw + 2 * stride, tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8))
            if not carried:
                _mode2_resolve_query(
                    sync,
                    banks,
                    indices,
                    table,
                    resolved,
                    task * _MODE2_TOPK,
                    count if has_topk_length else None,
                    tiles,
                    visible,
                    pages,
                    pair_descriptors,
                )
            _csa_init_fixed_decode(sync, bufs, sinks, rows, 0, tla.as_numeric(int(has_sinks)) == 1, guard)
            _mode2_fixed_tiles(
                sync,
                bufs,
                q,
                q_l1,
                kv,
                resolved,
                weights,
                out,
                lse,
                guard,
                softmax_scale,
                task,
                tiles,
                banks,
                want_lse,
                indices,
                table,
                block_table,
                cu_q,
                used_kv,
                batch,
                q_span,
                table_width,
                pages,
                carried,
                carry_next,
                task + core_count,
                slot_base,
                cache_mode,
                causal,
                right_locks,
                guard_data,
                guard_written,
                prob_l0_free,
                right_ready,
                right_free,
                early_guard,
                stream_tiles,
                column_sums,
                split_startup,
                masked_cast,
                stream_tiles and not mixed_kv_cache,
                pair_descriptors,
                depth_ready,
                descriptor_mask,
            )
        else:
            # The resolver and gather helpers are the ordered original kernels.
            if not carried:
                _mode2_resolve_query(
                    sync,
                    online_banks,
                    indices,
                    table,
                    resolved,
                    task * _MODE2_TOPK,
                    count if has_topk_length else None,
                    tiles,
                    visible,
                    pages,
                    False,
                )
            if tla.const_expr(trim_counts is not None):
                with tla.vector():
                    _mode2_last_resolved_key(bufs, resolved)
                shared_counts = _vector_tensor(tla.recast_ptr(trim_counts.ptr, dtype=tla.Int32), query_rows * 16, 1)
                # A distinct 64-byte slot for every query prevents same-launch
                # scalar-cache reuse. Each AIV publishes an aligned 32B record.
                _store_decode_guard(
                    tla.recast_ptr(bufs.ub_pv_stats, dtype=tla.Int32), shared_counts.ptr + task * 16, trim_ready
                )
                _wait_decode_guard(trim_ready, trim_visible)
                count = _clamp_row_count(shared_counts[task * 16], _MODE2_TOPK)
                tiles = (count + KV_BLOCK - 1) // KV_BLOCK
                tiles = tiles if tiles > 0 else tla.as_numeric(1)
            vec_init_from_sinks(sync, bufs, sinks, task, m, rows, dt, has_sinks=int(has_sinks))
            _mode2_prefetch_tile(sync, kv, resolved, online_banks, 0, right_locks, cache_mode, False)
            if tiles > 1:
                _mode2_prefetch_tile(sync, kv, resolved + KV_BLOCK, online_banks, 1, right_locks, cache_mode, False)
            with tla.vector():
                _mode2_tile_weights(resolved, weights)
            _mode2_pack_tile(sync, bufs, online_banks, weights, 0, 0, right_locks, cache_mode, None)
            if tiles > 2:
                _mode2_prefetch_tile(sync, kv, resolved + 2 * KV_BLOCK, online_banks, 0, right_locks, cache_mode, False)
            for step in tla.range(tiles + 1):
                if step < tiles:
                    _mode2_qk(sync, bufs, q_l1, step % KV_SLOTS, prob_l0_free=prob_l0_free, has_value=step > 0)
                    if step + 1 < tiles:
                        next_step = step + 1
                        next_weights = weights + (next_step % 2) * KV_BLOCK
                        with tla.vector():
                            _mode2_tile_weights(resolved + next_step * KV_BLOCK, next_weights)
                        _mode2_pack_tile(
                            sync,
                            bufs,
                            online_banks,
                            next_weights,
                            next_step % 2,
                            next_step % KV_SLOTS,
                            right_locks,
                            cache_mode,
                            None,
                        )
                        if next_step + 2 < tiles:
                            _mode2_prefetch_tile(
                                sync,
                                kv,
                                resolved + (next_step + 2) * KV_BLOCK,
                                online_banks,
                                next_step % 2,
                                right_locks,
                                cache_mode,
                                False,
                            )
                    _mode2_softmax(
                        sync,
                        bufs,
                        weights + (step % 2) * KV_BLOCK,
                        softmax_scale,
                        step + 1 == tiles,
                        guard,
                        False,
                        decay_slot=step % 2,
                        pipeline_p=True,
                    )
                if query_pipeline and carry_next and step == tiles:
                    # All current QK and KV gathers have finished. PV never
                    # reads any K tile's RoPE panel [512,576), so slot 2 can
                    # hold the next Q prefix while current PV consumes V.
                    with tla.cube():
                        tla.set_flag(sync.q_l0a_free)
                    next_prefix = _mode2_query_prefix(bufs, online_prefix_slot, True)
                    _mode2_fetch_query(sync, q_l1, next_prefix, q, task + core_count)
                    next_seq, next_visible = _mode2_query_bounds(
                        task + core_count,
                        cu_q,
                        used_kv,
                        batch,
                        q_span,
                        table_width,
                        causal,
                        stream_queries and not mixed_kv_cache,
                    )
                    _mode2_load_table(table, block_table, next_seq, table_width)
                    _mode2_resolve_query(
                        sync,
                        online_banks,
                        indices,
                        table,
                        resolved,
                        (task + core_count) * _MODE2_TOPK,
                        None,
                        _MODE2_TOPK // KV_BLOCK,
                        next_visible,
                        pages,
                        False,
                    )
                if step >= 1:
                    _online_pipeline_pv(
                        sync, bufs, (step - 1) % KV_SLOTS, prob_l0_free, step == tiles, right_ready, right_free
                    )
                    _online_pipeline_consume(
                        sync,
                        bufs,
                        out,
                        lse,
                        task,
                        step == 1,
                        step == tiles,
                        (step - 1) % 2,
                        right_ready,
                        right_free,
                        want_lse,
                    )
        if not carry_next:
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)


@tla.kernel
def sparse_flash_mla_quant_mode2_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    indices: tla.Tensor,
    block_table: tla.Tensor,
    cu_q: tla.Tensor,
    used_kv: tla.Tensor,
    topk: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    guard_ws: tla.Tensor,
    softmax_scale: tla.Float32,
    query_rows: tla.Int32,
    batch: tla.Int32,
    q_span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Int32,
    causal: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    has_topk_length: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool] = False,
    early_guard: tla.Constexpr[bool] = False,
    bypass_kv_cache: tla.Constexpr[bool] = False,
    column_sums: tla.Constexpr[bool] = False,
    split_startup: tla.Constexpr[bool] = False,
    masked_cast: tla.Constexpr[bool] = False,
    mixed_kv_cache: tla.Constexpr[bool] = False,
    pair_descriptors: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    trim_empty_tail: tla.Constexpr[bool] = False,
):
    # Fixed entry-point configuration is local to the decorated kernel.
    Q_ROWS = 32
    D_CHUNK = 128
    VL = 64
    KV_SLOTS = 3
    _MODE2_QUERY_DIM = 576
    _MODE2_MAX_PAGES_PER_SEQ = 4096
    _MODE2_TOPK = 2048
    dt = tla.BFloat16
    m = Q_ROWS
    bufs = alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=True,
        query_columns=_MODE2_QUERY_DIM - D_CHUNK,
        key_columns=_MODE2_QUERY_DIM,
        row_cap=Q_ROWS // 2,
    )
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    table = tla.allocate(_MODE2_MAX_PAGES_PER_SEQ, tla.Int32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(KV_BLOCK, tla.Int32, tla.AddressSpace.ub, 256)
    resolved = tla.allocate(_MODE2_TOPK, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(2 * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(
        bufs.l1_q,
        tla.make_layout_with_tag((m, _MODE2_QUERY_DIM - D_CHUNK), dt, tla.arch.zN),
    )
    init_sync(sync)
    # No fixed-exponent pass or guard replay: run the stable online path once.
    guard = None
    right_locks = (tla.mutex("online_raw_right_even", id=13), tla.mutex("online_raw_right_odd", id=14))
    guard_data = None
    guard_written = None
    prob_l0_free = tla.flag("mode2_prob_l0_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6)
    with tla.cube():
        tla.set_flag(prob_l0_free)
        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
        for _ in static_range(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    trim_ready = tla.cross_flag("online_trim_ready", mode=4) if trim_empty_tail else None
    trim_visible = tla.cross_flag("online_trim_visible", mode=4) if trim_empty_tail else None
    right_ready = tla.cross_flag("online_right_ready", mode=4)
    right_free = tla.cross_flag("online_right_free", mode=4)
    with tla.vector():
        _set_both_aiv(right_free, tla.pipes.VECTOR)
    _mode2_query_range(
        sync,
        bufs,
        table,
        ids,
        resolved,
        weights,
        q_l1,
        guard,
        right_locks,
        guard_data,
        guard_written,
        prob_l0_free,
        right_ready,
        right_free,
        q,
        kv,
        indices,
        block_table,
        cu_q,
        used_kv,
        topk,
        sinks,
        out,
        lse,
        softmax_scale,
        query_rows,
        batch,
        q_span,
        pages,
        table_width,
        causal,
        has_sinks,
        has_topk_length,
        want_lse,
        False,
        stream_queries,
        False,
        bypass_kv_cache,
        False,
        False,
        False,
        False,
        False,
        trim_counts=guard_ws if trim_empty_tail else None,
        trim_ready=trim_ready,
        trim_visible=trim_visible,
    )


# Bounded host metadata cache: one live input set, never output/workspace buffers.
_RUNTIME_INPUT_WRAPPERS = None


def _wrap_mode2_inputs(tensors):
    global _RUNTIME_INPUT_WRAPPERS
    signature = tuple((id(t), t.data_ptr(), t.numel(), t.dtype, str(t.device)) for t in tensors)
    previous = _RUNTIME_INPUT_WRAPPERS
    if previous is not None and previous[0] == signature:
        return previous[2]
    wrappers = tuple(
        from_dlpack(
            t.view(torch.uint8) if i == 1 else t, layout_tag=tla.arch.RowMajor, origin_shape=(t.numel(),)
        ).mark_layout_dynamic()
        for i, t in enumerate(tensors)
    )
    # Retain owners so a freed allocation cannot be mistaken for a cache hit.
    # Replacing this single entry releases the previous set; mutable data is reread on device.
    _RUNTIME_INPUT_WRAPPERS = (signature, tensors, wrappers)
    return wrappers


def _run_quant_mode2(
    q, kv, indices, table, cu_q, q_lengths, kv_lengths, topk, sinks, scale, mask, want_lse, host_query_offsets=None
):
    _check_tensor("q", q, torch.bfloat16, 3)
    if tuple(q.shape[1:]) != (Q_ROWS, _MODE2_QUERY_DIM):
        raise ValueError("quant_mode=2 requires BF16 q [T, 32, 576]")
    if (
        kv is None
        or kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or kv.ndim != 4
        or tuple(kv.shape[1:]) != (_MODE2_PAGE_SIZE, 1, _MODE2_RECORD_BYTES)
        or not kv.is_contiguous()
        or not 0 < kv.shape[0] < (1 << 32) // _MODE2_PAGE_SIZE
    ):
        raise ValueError("quant_mode=2 requires contiguous FP8/uint8 ori_kv [pages, 64, 1, 656]")
    _check_tensor("ori_block_table", table, torch.int32, 2)
    batch, width = table.shape
    if not 0 < width <= _MODE2_MAX_PAGES_PER_SEQ:
        raise ValueError("quant_mode=2 requires 1–4096 page-table columns")
    _check_tensor("seqused_ori_kv", kv_lengths, torch.int32, 1)
    if kv_lengths.numel() != batch:
        raise ValueError("seqused_ori_kv must have one length per sequence")
    rows = q.shape[0]
    _check_tensor("ori_sparse_indices", indices, torch.int32)
    if tuple(indices.shape) not in ((rows, _MODE2_TOPK), (rows, 1, _MODE2_TOPK)):
        raise ValueError("quant_mode=2 requires ori_sparse_indices [T, 2048] or [T, 1, 2048]")
    if topk is not None:
        _check_tensor("ori_topk_length", topk, torch.int32)
        if tuple(topk.shape) not in ((rows,), (rows, 1)):
            raise ValueError("ori_topk_length must have one length per query")
    if sinks is not None:
        _check_tensor("sinks", sinks, torch.float32, 1)
        if sinks.numel() != Q_ROWS:
            raise ValueError("sinks must have one value per query head")
    if cu_q is not None:
        _check_tensor("cu_seqlens_q", cu_q, torch.int32, 1)
        if cu_q.numel() != batch + 1:
            raise ValueError("cu_seqlens_q must have B+1 offsets, starting at zero")
    else:
        _check_tensor("seqused_q", q_lengths, torch.int32, 1)
        if q_lengths.numel() != batch:
            raise ValueError("seqused_q must have one length per sequence")
    device = q.device
    if device.type != "npu" or any(
        tensor is not None and tensor.device != device
        for tensor in (kv, indices, table, cu_q, q_lengths, kv_lengths, topk, sinks)
    ):
        raise ValueError("quant_mode=2 inputs must be on the same NPU device")
    if host_query_offsets is not None:
        offsets = host_query_offsets
    elif cu_q is None:
        cu_q, offsets = _build_cu_impl(None, q_lengths, batch, None, device)
    else:
        cu_q, offsets = _build_cu(cu_q, None, batch, None, device)
    if offsets[0] != 0 or offsets[-1] != rows or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("query offsets must be nondecreasing and span all T rows")
    q_span = offsets[1] if batch and all(offset == i * offsets[1] for i, offset in enumerate(offsets)) else 0
    out = torch.empty((rows, Q_ROWS, HEAD_DIM), dtype=q.dtype, device=device)
    lse = torch.empty((1, rows, Q_ROWS), dtype=torch.float32, device=device) if want_lse else _zero_len(device)
    if rows == 0:
        return out, lse
    scale = HEAD_DIM**-0.5 if scale is None else float(scale)
    # The kernel uses flat pointers and receives the live extents at launch.
    # Changing batch size, KV pool size or page-table width reuses the executable.
    dummy = _dummy(device, torch.float32) if sinks is None or not want_lse else None
    cores = _cube_cores(device)
    blocks = min(cores, rows)
    waves = (rows + blocks - 1) // blocks
    stream_queries = topk is None and waves >= 2
    # Start dequantization sooner on lightly occupied single waves.
    split_startup = waves == 1 and rows < cores
    # Two waves reuse cached KV. Longer streams bypass L2 for the sparse gathers.
    bypass_kv_cache = stream_queries and waves >= 3
    if stream_queries:
        # Use the fewest cores that can finish in the same number of waves.
        blocks = (rows + waves - 1) // waves
    # Shorten the initial decode for single waves with the full TOPK.
    # Two waves benefit from predicated casts while the Cube grid has spare capacity.
    full_topk_single_wave = topk is None and waves == 1
    light_two_wave = stream_queries and waves == 2 and 4 * blocks <= 3 * cores
    masked_cast = full_topk_single_wave or light_two_wave
    mixed_kv_cache = stream_queries and waves == 2 and not light_two_wave
    # Moving address arithmetic to Vector helps when the sparse read is
    # latency-bound. A fuller grid benefits more from the shorter resolver.
    pair_descriptors = (
        topk is None
        and (split_startup or (light_two_wave and 3 * blocks <= 2 * cores))
        and kv.shape[0] * _MODE2_PAGE_SIZE * (_MODE2_RECORD_BYTES // 16) <= (1 << 31)
    )
    # All bytes of the invalid descriptor are 0xff. The record pack can
    # test its highest byte directly when live physical rows stay below it.
    descriptor_mask = (mixed_kv_cache or bypass_kv_cache) and kv.shape[0] * _MODE2_PAGE_SIZE <= 0xFF000000
    trim_empty_tail = topk is None and rows >= 128
    guard_ws = torch.empty((rows if trim_empty_tail else blocks, 16), dtype=torch.float32, device=device)
    input_wrappers = _wrap_mode2_inputs(
        (
            q,
            kv,
            indices,
            table,
            cu_q,
            kv_lengths,
            topk if topk is not None else kv_lengths,
            sinks if sinks is not None else dummy,
        )
    )
    args = (
        input_wrappers
        + tuple(
            from_dlpack(tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)).mark_layout_dynamic()
            for tensor in (out, lse if want_lse else dummy, guard_ws)
        )
        + (
            tla.Float32(scale),
            tla.Int32(rows),
            tla.Int32(batch),
            tla.Int32(q_span),
            tla.Int32(kv.shape[0]),
            tla.Int32(width),
        )
    )
    constants = (
        mask == 3,
        sinks is not None,
        topk is not None,
        bool(want_lse),
        stream_queries,
        waves == 1,
        bypass_kv_cache,
        stream_queries and waves <= 2,
        split_startup,
        masked_cast,
        mixed_kv_cache,
        pair_descriptors,
        descriptor_mask,
        trim_empty_tail,
    )
    key = (id(sparse_flash_mla_quant_mode2_kernel), str(device), constants)
    executor = _EXECUTOR_CACHE.get(key)
    if executor is None:
        executor = compile_kernel(tla.compile, sparse_flash_mla_quant_mode2_kernel, *args, *constants, options=NPU_ARCH)
        if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _EXECUTOR_CACHE.clear()
        _EXECUTOR_CACHE[key] = executor
    executor(*args, block_num=blocks)
    return out, lse


def _legacy_run(
    q,
    quant_mode,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
):
    """Run quant_mode=2 on the current NPU stream.

    Mode 2 takes TND BF16 queries of width 576 and one paged FP8 KV head.
    Each 64-token page contains 656-byte records with 512 E4M3FN NoPE
    bytes, 64 BF16 RoPE values and four FP32 scales for 128 NoPE values each.
    Only the 512 NoPE values contribute to the output. The logical top-k
    indices may be padded with -1. TND query offsets include the initial zero.
    """
    if int(quant_mode) == 2:
        if layout_q != "TND" or layout_kv not in ("PA_BBND", "PA_BSND"):
            raise NotImplementedError("quant_mode=2 requires TND query and paged KV")
        if (
            any(
                tensor is not None
                for tensor in (
                    cmp_kv,
                    cmp_sparse_indices,
                    cmp_block_table,
                    cu_seqlens_cmp_kv,
                    seqused_cmp_kv,
                    cmp_residual_kv,
                    cmp_topk_length,
                )
            )
            or int(cmp_ratio) != 1
            or int(cmp_mask_mode) != 0
        ):
            raise NotImplementedError("quant_mode=2 supports one original sparse KV input")
        if int(ori_mask_mode) not in (0, 3) or int(topk_value_mode) != 1:
            raise NotImplementedError("quant_mode=2 requires logical top-k and mask mode 0 or 3")
        if rope_head_dim is not None and int(rope_head_dim) != ROPE_DIM:
            raise NotImplementedError("only rope_head_dim=64 is implemented")
        return _run_quant_mode2(
            q,
            ori_kv,
            ori_sparse_indices,
            ori_block_table,
            cu_seqlens_q,
            seqused_q,
            seqused_ori_kv,
            ori_topk_length,
            sinks,
            softmax_scale,
            int(ori_mask_mode),
            bool(return_softmax_lse),
        )
    raise NotImplementedError("this kernel implements quant_mode=2")


def __getattr__(name):
    # Keep the original dispatcher's entry points and loader probe available.
    if name == "_run_pass1":
        return _run_quant_mode2
    if name == "sparse_flash_mla_pass1_kernel":
        return sparse_flash_mla_quant_mode2_kernel
    if name == "_shared":
        return None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run(q, kv, indices, table, cu_q, lengths, topk, sinks, scale, mask, want_lse):
    # O(T * topk * H * D), one launch; no host preprocessing of device values.
    return _legacy_run(
        q,
        2,
        ori_kv=kv,
        ori_sparse_indices=indices,
        ori_block_table=table,
        cu_seqlens_q=cu_q,
        seqused_ori_kv=lengths,
        ori_topk_length=topk,
        sinks=sinks,
        softmax_scale=scale,
        ori_mask_mode=mask,
        return_softmax_lse=want_lse,
        layout_q="TND",
        layout_kv="PA_BSND",
    )
