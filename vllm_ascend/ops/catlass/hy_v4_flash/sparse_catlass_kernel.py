# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

# Online-only port of ZYY-ing/vllm_study solution.py, revision c0a23d1.
# Only sparse record addressing changes; BF16/FP32 arithmetic order is preserved.
# Full-history flag is supplied only by the guarded HY4 producer path.
"""Paged FP8 sparse attention for quant_mode=2."""

import builtins
from dataclasses import dataclass
from typing import Any

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack

from vllm_ascend.ops.catlass.hy_v4_flash.sparse_catlass_compile import compile_kernel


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
    scratch,
    part,
    width: tla.Constexpr[int],
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
):
    rows = Q_ROWS // 2
    column = part * width
    tag = tla.arch.RowMajor
    previous_tile = _matrix_tensor(previous + column, rows, width, HEAD_DIM, 1, tag)
    pitch = width
    first_col = 0
    value_tile = _matrix_tensor(current + first_col, rows, width, pitch, 1, tag)
    out_tile = _matrix_tensor(output + column, rows, width, HEAD_DIM, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    sum_tile = _vector_tensor(sums, rows, 1)
    inverse_tile = _vector_tensor(scratch, rows, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        bf16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT
        )
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        if tla.const_expr(write_output and part == 0):
            denom = sum_tile.load()
            inverse = tla.div(tla.full(1.0, dtype=tla.Float32), denom, mask=active)
            inverse_tile.store(inverse, mask=active)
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
KV_SLOTS = 3
KV_UNIT = 16
MIN_F = -3.4028234663852886e38


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_l0a_free: object
    k_l0b_free0: object
    k_l0b_free1: object
    k_l0b_free2: object
    s_mm_ready: object
    s_fix_done: object
    s_fix_done1: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    o_fix_done1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    idx_s2m0: object
    idx_s2m1: object
    p_free: object
    m_o16: object
    m_p: object
    m_sink: object
    ab_ready0: object
    ab_ready1: object
    ab_free0: object
    ab_free1: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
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
    ub_pv_stats: object


@tla.jit
def declare_sync() -> Sync:
    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"),
        s_free=cross("smla_s_free"),
        p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"),
        o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free"),
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        k_l0b_free0=tla.flag("smla_k_l0b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        k_l0b_free1=tla.flag("smla_k_l0b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        k_l0b_free2=tla.flag("smla_k_l0b_free2", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.pipes.CUBE, tla.pipes.FIX, id=0),
        s_fix_done=tla.flag("smla_s_fix_done", tla.pipes.FIX, tla.pipes.CUBE, id=0),
        s_fix_done1=tla.flag("smla_s_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=3),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.pipes.CUBE, tla.pipes.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=1),
        o_fix_done1=tla.flag("smla_o_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=2),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        phy_vs=tla.flag("smla_phy_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=1),
        idx_s2m0=None,
        idx_s2m1=None,
        p_free=cross("smla_p_free"),
        ab_ready0=tla.flag("smla_ab_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=5),
        ab_free0=tla.flag("smla_ab_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=5),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9),
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10),
        m_dq_out0=tla.mutex("smla_dq_out0", id=11),
        m_o16=tla.mutex("smla_o16", id=4),
        m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6),
    )


@tla.jit
def init_sync(
    sync: Sync,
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
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


@tla.jit
def alloc_buffers(dtype_in):
    l1_p = tla.allocate(Q_ROWS * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l1_q = tla.allocate(Q_ROWS * (_MODE2_QUERY_DIM - D_CHUNK), dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate(KV_SLOTS * _MODE2_QUERY_DIM * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l0a_size = Q_ROWS * D_CHUNK * 2
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(Q_ROWS * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(Q_ROWS * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    half = Q_ROWS // 2
    ub_s = tla.allocate(half * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    ub_p = tla.allocate(half * KV_BLOCK, dtype_in, tla.AddressSpace.ub, 256)
    ub_otmp_full = tla.allocate(half * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_o = tla.allocate(half * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_o16 = tla.allocate(20 * HEAD_DIM, dtype_in, tla.AddressSpace.ub, 256)
    ub_sink = tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256)
    ub_max = tla.allocate(half * 2 + VL, tla.Float32, tla.AddressSpace.ub, 256)
    ub_sum = tla.allocate(half * 2 + VL, tla.Float32, tla.AddressSpace.ub, 256)
    ub_dm = tla.allocate(half * 2, tla.Float32, tla.AddressSpace.ub, 256)
    ub_kv0 = tla.allocate((KV_UNIT + 5) * HEAD_DIM, dtype_in, tla.AddressSpace.ub, 256)
    ub_kv1 = tla.allocate((KV_UNIT + 4) * HEAD_DIM, dtype_in, tla.AddressSpace.ub, 256)
    ub_pv_stats = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
    return Bufs(
        l1_p=l1_p,
        l1_q=l1_q,
        l1_k=l1_k,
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
        ub_pv_stats=ub_pv_stats,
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
    m,
    rows,
    sink_off=0,
    has_sinks=1,
    sink_cap=0,
    slot_sum=0,
    slot_max=0,
):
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
        with tla.vec.func(mode="simd"):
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
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT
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
    with tla.cube():
        _wait_both_aiv(from_vector, tla.pipes.SCALAR)
        _set_both_aiv(to_vector, tla.pipes.SCALAR)
    with tla.vector():
        _wait_both_aiv(to_vector, tla.pipes.SCALAR)


@tla.jit
def _single_query_insert_nz(dst, src, rows, dst_rows, src_rows, cols):
    c0 = 16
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
NPU_ARCH = "--npu-arch 3510"
_EXECUTOR_CACHE: dict[tuple[Any, ...], Any] = {}
_EXECUTOR_CACHE_LIMIT = 16
_DEV_PROP: dict[str, int] = {}


def _cube_cores(device):
    key = str(device)
    cores = _DEV_PROP.get(key)
    if cores is None:
        cores = int(torch_npu.npu.get_device_properties(device).cube_core_num)
        if cores < 1:
            raise RuntimeError("NPU device reports no available Cube cores")
        _DEV_PROP[key] = cores
    return cores


def _check_tensor(name, value, dtype, ndim=None):
    if value is None:
        raise ValueError(f"{name} is required")
    if value.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D")


_MODE2_QUERY_DIM = HEAD_DIM + ROPE_DIM
_MODE2_RECORD_BYTES = HEAD_DIM + 2 * ROPE_DIM + 4 * 4
_MODE2_TOPK = 2048
_MODE2_PAGE_SIZE = 64
_MODE2_MAX_PAGES_PER_SEQ = 4096
_MODE2_GATHER_ROWS = 16
_MODE2_FP8_GROUP = 128
_MODE2_SCALE_OFFSET = HEAD_DIM + 2 * ROPE_DIM
_MODE2_INVALID_ROW = -1
_MODE2_UB_RECORD_BYTES = 672


@tla.jit
def _mode2_resolve_records(
    ids,
    table,
    resolved,
    visible,
    pages,
    width,
):
    table_length = (visible + _MODE2_PAGE_SIZE - 1) // _MODE2_PAGE_SIZE
    block_table = _vector_tensor(table, table_length, 1)
    logical_ids = _vector_tensor(ids, width, 1)
    descriptors = _vector_tensor(resolved, width, 1)
    with tla.vec.func(mode="simd"):
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        page_limit = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32)
        page_mask = tla.full(_MODE2_PAGE_SIZE - 1, dtype=tla.Int32)
        requested = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt32)
        for chunk in tla.range(width // VL):
            logical = _vector_view(logical_ids, chunk, VL).load()
            live = tla.cmp(logical.bitcast(tla.UInt32), limit, mode="lt", mask=requested)
            logical_page = tla.shift_right(logical, 6)
            physical_page = tla.gather(block_table, logical_page, mask=live)
            valid = tla.cmp(physical_page.bitcast(tla.UInt32), page_limit, mode="lt", mask=live)
            in_page = tla.bitwise_and(logical, page_mask)
            row = in_page + tla.shift_left(physical_page, 6)
            row = tla.where(valid, row, invalid)
            _vector_view(descriptors, chunk, VL).store(row.bitcast(tla.UInt32))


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
        reg_slot=slot, sat_mode=tla.params.SatMode.UNKNOWN, round_mode=tla.params.RoundMode.CAST_NONE
    )


def _mode2_bf16_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT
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
    all_valid: tla.Constexpr[bool] = False,
):
    rows = _MODE2_GATHER_ROWS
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
    out_cols = _MODE2_QUERY_DIM
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, out_cols * pitch, 16, 1, tag)
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        zero = tla.full(0, dtype=tla.BFloat16)
        invalid = tla.full(0, dtype=tla.Int32)
        invalid16 = tla.full(0, dtype=tla.Int16).bitcast(tla.UInt16)
        cmp_mode = "eq"
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        for row in tla.range(rows):
            if tla.const_expr(all_valid):
                live16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
                live32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            else:
                wt16 = _matrix_tile(weight_high, row, 1, 1, 1).load(params=brc16)
                live16 = tla.cmp(wt16, invalid16, mode=cmp_mode)
                if tla.const_expr(interleaved):
                    wt = _vector_view(weights_i32, row, 1).load(params=brc32)
                    live32 = tla.cmp(wt, invalid, mode=cmp_mode)
                else:
                    live32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for group in static_range(HEAD_DIM // _MODE2_FP8_GROUP):
                scale = _matrix_tile(scales, row, group, 1, 1).load(params=brc32)
                values = _mode2_unpack_group(fp8, row, group * _MODE2_FP8_GROUP, scale, fp8_mask, live32, interleaved)
                if tla.const_expr(not interleaved):
                    values = tla.where(live16, values, zero)
                start = group * _MODE2_FP8_GROUP * pitch
                output = _matrix_tile(out_tile, row, start, 1, _MODE2_FP8_GROUP)
                output.store(values, params=block_store, mask=bf16_mask)
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(tla.where(live16, rope_data, zero), params=block_store, mask=rope_mask)


@tla.jit
def _mode2_pack_records_for_cache(raw, packed, weights, cache_mode, all_valid: tla.Constexpr[bool] = False):
    if cache_mode == 4:
        _mode2_pack_records(raw, packed, weights, True, all_valid=all_valid)
    else:
        _mode2_pack_records(raw, packed, weights, False, all_valid=all_valid)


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
def _mode2_load_prob(sync, bufs, prob_l0_free):
    tla.wait_flag(prob_l0_free)
    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
    probs = l1_p_tensor(bufs.l1_p, tla.BFloat16, Q_ROWS)
    p_l0 = tla.make_tensor(
        bufs.l0a1 + Q_ROWS * D_CHUNK, tla.make_layout_with_tag((Q_ROWS, KV_BLOCK), tla.BFloat16, tla.arch.zN)
    )
    tla.copy(p_l0, probs)
    _set_both_aiv(sync.p_free, tla.pipes.MTE1)


@tla.jit
def _mode2_qk(
    sync,
    bufs,
    q_l1,
    slot,
    prob_l0_free=None,
    has_value=False,
):
    with tla.cube():
        dt = tla.BFloat16
        m = Q_ROWS
        scores = tla.make_tensor(bufs.l0c_s, tla.make_layout_with_tag((m, KV_BLOCK), tla.Float32, tla.arch.L0Clayout))
        score_layout = _matrix_layout(m, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
        tla.wait_flag(sync.s_fix_done)
        for panel in static_range(NUM_D_CHUNKS + 1):
            depth = ROPE_DIM if panel == NUM_D_CHUNKS else D_CHUNK
            ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM) + panel * D_CHUNK * KV_BLOCK
            k_panel = tla.make_tensor(ptr, tla.make_layout_with_tag((depth, KV_BLOCK), dt, tla.arch.nZ))
            bank = (panel + int(False)) % 2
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


@tla.jit
def _mode2_softmax(
    sync,
    bufs,
    weights,
    scale,
    last,
    decay_slot=0,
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
        _mode2_online_softmax(
            bufs.ub_s, prob.ptr, peak, total, peak, total, _dm(bufs, rows, decay_slot).ptr, weights, scale
        )
        if last:
            _mode2_guard_empty_rows(total, peak)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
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
    tiles,
    visible,
    pages,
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
        _mode2_resolve_records(
            raw,
            table,
            resolved,
            visible,
            pages,
            width,
        )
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
def _mode2_gather(dst, src, resolved, rows, cache_policy, record_stride=656):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    invalid = tla.Int32(_MODE2_INVALID_ROW)
    zero = tla.Int64(0)
    max_delta = tla.Int64(1 << 31)
    full_word = tla.Int64(4294967295)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        offset_a = (a.to(tla.Int64) & full_word) * record_stride.to(tla.Int64)
        offset_b = (b.to(tla.Int64) & full_word) * record_stride.to(tla.Int64)
        delta = offset_b - offset_a
        if a != invalid and b != invalid and (delta > zero) and (delta < max_delta):
            _mode2_copy_records(output, src + offset_a, 2, delta, cache_policy)
        else:
            _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)


@tla.jit
def _mode2_prefetch_half(
    kv,
    resolved,
    raw_left,
    raw_right,
    left_lock,
    right_lock,
    record_stride=656,
):
    start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    half = KV_BLOCK // 4
    left_lock.lock(pipe=tla.pipes.MTE2)
    _mode2_gather(
        raw_left, kv.ptr, resolved + start, tla.Int32(half), tla.params.CachePolicy.NORMAL, record_stride=record_stride
    )
    left_lock.unlock(pipe=tla.pipes.MTE2)
    right_lock.lock(pipe=tla.pipes.MTE2)
    _mode2_gather(
        raw_right,
        kv.ptr,
        resolved + start + half,
        tla.Int32(half),
        tla.params.CachePolicy.NORMAL,
        record_stride=record_stride,
    )
    right_lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _mode2_prefetch_tile(
    sync,
    kv,
    resolved,
    input_banks,
    bank,
    right_locks,
    record_stride=656,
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
                record_stride=record_stride,
            )
        else:
            _mode2_prefetch_half(
                kv,
                resolved,
                input_banks[2],
                input_banks[3],
                sync.m_dq_rec1,
                right_locks[1],
                record_stride=record_stride,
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
    full_history: tla.Constexpr[bool] = False,
    tile_index=0,
):
    start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    dst_key = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16)
    pitch = _MODE2_GATHER_ROWS + 1
    chunks = KV_BLOCK // (2 * _MODE2_GATHER_ROWS)
    for chunk in static_range(chunks):
        left = chunk < chunks // 2
        raw = raw_left if left else raw_right
        record_lock = left_lock if left else right_lock
        if chunk % (chunks // 2) == 0:
            record_lock.lock(pipe=tla.pipes.VECTOR)
        raw = raw + chunk % (chunks // 2) * _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
        row = start + chunk * _MODE2_GATHER_ROWS
        packed_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
        packed_ptr = bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16
        packed = tla.recast_ptr(packed_ptr, dtype=tla.UInt16)
        packed_lock.lock(pipe=tla.pipes.VECTOR)
        if full_history and tile_index < 15:
            _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, all_valid=True)
        else:
            _mode2_pack_records_for_cache(
                raw,
                packed,
                weights + row,
                cache_mode,
            )
        if chunk % (chunks // 2) == chunks // 2 - 1:
            record_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.MTE3)
        if chunk == 0:
            _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(dst_key + row * 16, packed, _MODE2_GATHER_ROWS, KV_BLOCK, pitch, _MODE2_QUERY_DIM)
        packed_lock.unlock(pipe=tla.pipes.MTE3)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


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
    full_history: tla.Constexpr[bool] = False,
    tile_index=0,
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
                full_history=full_history,
                tile_index=tile_index,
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
                full_history=full_history,
                tile_index=tile_index,
            )


@tla.jit
def _mode2_query_bounds(
    task,
    used_kv,
    q_span,
    table_width,
    causal: tla.Constexpr[bool],
):
    seq = task // q_span
    visible = used_kv[seq]
    if causal:
        visible = visible - ((seq + 1) * q_span - task - 1)
    visible = _clamp_row_count(visible, table_width * _MODE2_PAGE_SIZE)
    return (seq, visible)


@tla.jit
def _mode2_load_table(table, block_table, seq, table_width):
    with tla.vector():
        layout = _vector_layout(table_width, 1)
        tla.copy(tla.make_tensor(table, layout), tla.make_tensor(block_table.ptr + seq * table_width, layout))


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
            q.ptr + task * m * _MODE2_QUERY_DIM, m, _MODE2_QUERY_DIM, _MODE2_QUERY_DIM, 1, tla.arch.RowMajor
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
def _online_finish_pv_half(bufs, part: tla.Constexpr[int], first, last, decay_slot=0):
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
                bufs.ub_pv_stats,
                part,
                HEAD_DIM // 2,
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
                bufs.ub_pv_stats,
                part,
                HEAD_DIM // 2,
                True,
                True,
            )
    elif first:
        _mode2_finish_values(
            bufs.ub_o,
            current,
            bufs.ub_o16,
            _dm(bufs, rows, decay_slot).ptr,
            _sum(bufs, rows).ptr,
            bufs.ub_pv_stats,
            part,
            HEAD_DIM // 2,
            False,
            False,
        )
    else:
        _mode2_finish_values(
            bufs.ub_o,
            current,
            bufs.ub_o16,
            _dm(bufs, rows, decay_slot).ptr,
            _sum(bufs, rows).ptr,
            bufs.ub_pv_stats,
            part,
            HEAD_DIM // 2,
            True,
            False,
        )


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
    sync,
    bufs,
    out,
    task,
    first,
    last,
    decay_slot,
    right_ready,
    right_free,
):
    with tla.vector():
        output_lock = sync.m_o16
        if last:
            output_lock.lock(pipe=tla.pipes.VECTOR)
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        _online_finish_pv_half(bufs, 0, first, last, decay_slot)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        _wait_both_aiv(right_ready, tla.pipes.VECTOR)
        _online_finish_pv_half(bufs, 1, first, last, decay_slot)
        _set_both_aiv(right_free, tla.pipes.VECTOR)
        if last:
            output_lock.unlock(pipe=tla.pipes.VECTOR)
            output_lock.lock(pipe=tla.pipes.MTE3)
            rows = Q_ROWS // 2
            row = task * Q_ROWS + tla.arch.sub_block_idx() * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor)
            tla.copy(tla.make_tensor(out.ptr + row * HEAD_DIM, layout), tla.make_tensor(bufs.ub_o16, layout))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mode2_last_resolved_key(bufs, resolved):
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
    resolved,
    weights,
    q_l1,
    right_locks,
    prob_l0_free,
    right_ready,
    right_free,
    q,
    kv,
    indices,
    block_table,
    used_kv,
    sinks,
    out,
    softmax_scale,
    query_rows,
    q_span,
    pages,
    table_width,
    record_stride,
    causal: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool],
    bypass_kv_cache: tla.Constexpr[bool],
    trim_counts=None,
    trim_ready=None,
    trim_visible=None,
    full_history: tla.Constexpr[bool] = False,
):
    # Keep query traversal, record prefetch and the online QK/softmax/PV pipeline together.
    m = Q_ROWS
    rows = m // 2
    cache_mode = tla.Int32(4 if bypass_kv_cache else 0)
    raw_stride = KV_BLOCK // 4 * _MODE2_UB_RECORD_BYTES
    prefetch_raw = tla.allocate(3 * raw_stride, tla.UInt8, tla.AddressSpace.ub, 256)
    online_banks = (
        prefetch_raw,
        prefetch_raw + raw_stride,
        prefetch_raw + 2 * raw_stride,
        tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8),
    )
    online_prefix_slot = tla.Int32(2)
    for task in tla.range(tla.arch.block_idx(), query_rows, tla.arch.block_num()):
        seq, visible = _mode2_query_bounds(
            task,
            used_kv,
            q_span,
            table_width,
            causal,
        )
        first_task = tla.arch.block_idx()
        core_count = tla.arch.block_num()
        carried = task != first_task if stream_queries else False
        carry_next = task + core_count < query_rows if stream_queries else False
        tiles = tla.as_numeric(_MODE2_TOPK // KV_BLOCK)
        prefix_slot = 2
        if stream_queries and carried:
            prefix_slot = online_prefix_slot
        prefix = _mode2_query_prefix(bufs, prefix_slot, carried)
        if not carried:
            _mode2_fetch_query(sync, q_l1, prefix, q, task)
        _mode2_install_query(sync, bufs, prefix)
        if not carried:
            _mode2_load_table(table, block_table, seq, table_width)
        if not carried:
            _mode2_resolve_query(
                sync,
                online_banks,
                indices,
                table,
                resolved,
                task * _MODE2_TOPK,
                tiles,
                visible,
                pages,
            )
        if tla.const_expr(trim_counts is not None):
            with tla.vector():
                _mode2_last_resolved_key(bufs, resolved)
            shared_counts = _vector_tensor(tla.recast_ptr(trim_counts.ptr, dtype=tla.Int32), query_rows * 16, 1)
            _store_decode_guard(
                tla.recast_ptr(bufs.ub_pv_stats, dtype=tla.Int32), shared_counts.ptr + task * 16, trim_ready
            )
            _wait_decode_guard(trim_ready, trim_visible)
            count = _clamp_row_count(shared_counts[task * 16], _MODE2_TOPK)
            tiles = (count + KV_BLOCK - 1) // KV_BLOCK
            tiles = tiles if tiles > 0 else tla.as_numeric(1)
        vec_init_from_sinks(sync, bufs, sinks, m, rows, has_sinks=int(True))
        _mode2_prefetch_tile(sync, kv, resolved, online_banks, 0, right_locks, record_stride=record_stride)
        if tiles > 1:
            _mode2_prefetch_tile(
                sync,
                kv,
                resolved + KV_BLOCK,
                online_banks,
                1,
                right_locks,
                record_stride=record_stride,
            )
        with tla.vector():
            _mode2_tile_weights(resolved, weights)
        _mode2_pack_tile(
            sync,
            bufs,
            online_banks,
            weights,
            0,
            0,
            right_locks,
            cache_mode,
            full_history=full_history,
            tile_index=0,
        )
        if tiles > 2:
            _mode2_prefetch_tile(
                sync,
                kv,
                resolved + 2 * KV_BLOCK,
                online_banks,
                0,
                right_locks,
                record_stride=record_stride,
            )
        for step in tla.range(tiles + 1):
            if step < tiles:
                _mode2_qk(sync, bufs, q_l1, step % KV_SLOTS, prob_l0_free=prob_l0_free, has_value=step > 0)
                if step + 1 < tiles:
                    next_step = step + 1
                    next_weights = weights + next_step % 2 * KV_BLOCK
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
                        full_history=full_history,
                        tile_index=next_step,
                    )
                    if next_step + 2 < tiles:
                        _mode2_prefetch_tile(
                            sync,
                            kv,
                            resolved + (next_step + 2) * KV_BLOCK,
                            online_banks,
                            next_step % 2,
                            right_locks,
                            record_stride=record_stride,
                        )
                _mode2_softmax(
                    sync,
                    bufs,
                    weights + step % 2 * KV_BLOCK,
                    softmax_scale,
                    step + 1 == tiles,
                    decay_slot=step % 2,
                )
            if stream_queries and carry_next and (step == tiles):
                with tla.cube():
                    tla.set_flag(sync.q_l0a_free)
                next_prefix = _mode2_query_prefix(bufs, online_prefix_slot, True)
                _mode2_fetch_query(sync, q_l1, next_prefix, q, task + core_count)
                next_seq, next_visible = _mode2_query_bounds(
                    task + core_count,
                    used_kv,
                    q_span,
                    table_width,
                    causal,
                )
                _mode2_load_table(table, block_table, next_seq, table_width)
                _mode2_resolve_query(
                    sync,
                    online_banks,
                    indices,
                    table,
                    resolved,
                    (task + core_count) * _MODE2_TOPK,
                    _MODE2_TOPK // KV_BLOCK,
                    next_visible,
                    pages,
                )
            if step >= 1:
                _online_pipeline_pv(
                    sync, bufs, (step - 1) % KV_SLOTS, prob_l0_free, step == tiles, right_ready, right_free
                )
                _online_pipeline_consume(
                    sync,
                    bufs,
                    out,
                    task,
                    step == 1,
                    step == tiles,
                    (step - 1) % 2,
                    right_ready,
                    right_free,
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
    used_kv: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    guard_ws: tla.Tensor,
    softmax_scale: tla.Float32,
    query_rows: tla.Int32,
    q_span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Int32,
    record_stride: tla.Int32,
    causal: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool] = False,
    bypass_kv_cache: tla.Constexpr[bool] = False,
    trim_empty_tail: tla.Constexpr[bool] = False,
    full_history: tla.Constexpr[bool] = False,
):
    Q_ROWS = 32
    D_CHUNK = 128
    KV_SLOTS = 3
    _MODE2_QUERY_DIM = 576
    _MODE2_MAX_PAGES_PER_SEQ = 4096
    _MODE2_TOPK = 2048
    dt = tla.BFloat16
    m = Q_ROWS
    bufs = alloc_buffers(dt)
    sync = declare_sync()
    table = tla.allocate(_MODE2_MAX_PAGES_PER_SEQ, tla.Int32, tla.AddressSpace.ub, 256)
    resolved = tla.allocate(_MODE2_TOPK, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(2 * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((m, _MODE2_QUERY_DIM - D_CHUNK), dt, tla.arch.zN))
    init_sync(sync)
    right_locks = (tla.mutex("online_raw_right_even", id=13), tla.mutex("online_raw_right_odd", id=14))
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
        resolved,
        weights,
        q_l1,
        right_locks,
        prob_l0_free,
        right_ready,
        right_free,
        q,
        kv,
        indices,
        block_table,
        used_kv,
        sinks,
        out,
        softmax_scale,
        query_rows,
        q_span,
        pages,
        table_width,
        record_stride,
        causal,
        stream_queries,
        bypass_kv_cache,
        trim_counts=guard_ws if trim_empty_tail else None,
        trim_ready=trim_ready,
        trim_visible=trim_visible,
        full_history=full_history,
    )


_RUNTIME_INPUT_WRAPPERS = None


def _wrap_mode2_inputs(tensors):
    global _RUNTIME_INPUT_WRAPPERS
    signature = tuple((id(t), t.data_ptr(), t.numel(), t.dtype, str(t.device)) for t in tensors)
    previous = _RUNTIME_INPUT_WRAPPERS
    if previous is not None and previous[0] == signature:
        return previous[2]
    wrappers = tuple(
        (
            from_dlpack(
                t.view(torch.uint8) if i == 1 else t, layout_tag=tla.arch.RowMajor, origin_shape=(t.numel(),)
            ).mark_layout_dynamic()
            for i, t in enumerate(tensors)
        )
    )
    _RUNTIME_INPUT_WRAPPERS = (signature, tensors, wrappers)
    return wrappers


def paged_sparse_attention(
    q, kv, indices, table, kv_lengths, sinks, scale, queries_per_request, *, causal, full_history
):
    """HY4 supplies equal query widths, one sink per head, and a fixed TopK."""
    _check_tensor("q", q, torch.bfloat16, 3)
    if tuple(q.shape[1:]) != (Q_ROWS, _MODE2_QUERY_DIM):
        raise ValueError("quant_mode=2 requires BF16 q [T, 32, 576]")
    if (
        kv is None
        or kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or kv.ndim != 4
        or (kv.shape[1] != 64 or kv.shape[2] != 1 or kv.shape[3] < 656 or (kv.shape[3] % 4 != 0))
        or (not kv.is_contiguous())
        or (not 0 < kv.shape[0] < (1 << 32) // _MODE2_PAGE_SIZE)
    ):
        raise ValueError("quant_mode=2 requires contiguous FP8/uint8 ori_kv [pages, 64, 1, record_stride>=656]")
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
    _check_tensor("sinks", sinks, torch.float32, 1)
    if sinks.numel() != Q_ROWS:
        raise ValueError("sinks must have one value per query head")
    device = q.device
    if device.type != "npu" or any(t.device != device for t in (kv, indices, table, kv_lengths, sinks)):
        raise ValueError("quant_mode=2 inputs must be on the same NPU device")
    if queries_per_request < 0 or rows != batch * queries_per_request:
        raise ValueError("HY4 paged attention needs equal query counts per request")
    out = torch.empty((rows, Q_ROWS, HEAD_DIM), dtype=q.dtype, device=device)
    if rows == 0:
        return out
    cores = _cube_cores(device)
    blocks = min(cores, rows)
    waves = (rows + blocks - 1) // blocks
    stream_queries = waves >= 2
    bypass_kv_cache = stream_queries and waves >= 3
    if stream_queries:
        blocks = (rows + waves - 1) // waves
    trim_empty_tail = not full_history and rows >= 128
    guard_ws = torch.empty((rows if trim_empty_tail else blocks, 16), dtype=torch.float32, device=device)
    input_wrappers = _wrap_mode2_inputs((q, kv, indices, table, kv_lengths, sinks))
    args = (
        input_wrappers
        + tuple(
            from_dlpack(tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)).mark_layout_dynamic()
            for tensor in (out, guard_ws)
        )
        + (
            tla.Float32(HEAD_DIM**-0.5 if scale is None else float(scale)),
            tla.Int32(rows),
            tla.Int32(queries_per_request),
            tla.Int32(kv.shape[0]),
            tla.Int32(width),
            tla.Int32(kv.shape[3]),
        )
    )
    constants = (causal, stream_queries, bypass_kv_cache, trim_empty_tail, full_history)
    key = (id(sparse_flash_mla_quant_mode2_kernel), str(device), constants)
    executor = _EXECUTOR_CACHE.get(key)
    if executor is None:
        executor = compile_kernel(tla.compile, sparse_flash_mla_quant_mode2_kernel, *args, *constants, options=NPU_ARCH)
        if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _EXECUTOR_CACHE.clear()
        _EXECUTOR_CACHE[key] = executor
    executor(*args, block_num=blocks)
    return out
