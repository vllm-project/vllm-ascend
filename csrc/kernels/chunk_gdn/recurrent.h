// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prepare.h"

namespace chunk_gdn {
__aicore__ inline void Prefetch(LocalTensor<bfloat16_t> wl, LocalTensor<bfloat16_t> ql,
    LocalTensor<bfloat16_t> kl, GlobalTensor<bfloat16_t> w, GlobalTensor<bfloat16_t> q,
    GlobalTensor<bfloat16_t> k, int h, int chunks, int c) {
    Load<bfloat16_t, 64, 128>(wl, w[(int64_t(h) * chunks + c) * 8192]);
    Load<bfloat16_t, 64, 128>(ql, q[(int64_t(h / 3) * chunks + c) * 8192]);
    Load<bfloat16_t, 64, 128>(kl, k[(int64_t(h / 3) * chunks + c) * 8192]);
}
__aicore__ inline void Recurrent(GM_ADDR initial, GM_ADDR z, GM_ADDR weight, GM_ADDR output,
                                 GM_ADDR final, GM_ADDR workspace, const Params& p) {
    TPipe pipe;
    Workspace ws(p.chunks);
    int owner = GetBlockIdx() / GetTaskRation();
    auto qp = Global<bfloat16_t>(workspace, ws.qp), kp = Global<bfloat16_t>(workspace, ws.kp);
    auto u = Global<bfloat16_t>(workspace, ws.u), w = Global<bfloat16_t>(workspace, ws.w);
    auto sh = Global<bfloat16_t>(workspace, ws.shalf), nv = Global<bfloat16_t>(workspace, ws.nv);
    auto decay = Global<bfloat16_t>(workspace, ws.decay), coef = Global<bfloat16_t>(workspace, ws.attention);
    auto proj = Global<float>(workspace, ws.proj), delta_gm = Global<float>(workspace, ws.delta);
    auto inter = Global<float>(workspace, ws.inter), qk_gm = Global<float>(workspace, ws.qk);
    auto intra = Global<float>(workspace, ws.intra);
    if ASCEND_IS_AIC {
        TBuf<TPosition::A1> l1;
        TBuf<TPosition::A2> la;
        TBuf<TPosition::B2> lb;
        TBuf<TPosition::CO1> lc;
        pipe.InitBuffer(l1, 122880); pipe.InitBuffer(lc, 114688);
        pipe.InitBuffer(la, 65536); pipe.InitBuffer(lb, 65536);
        auto sl = l1.GetWithOffset<bfloat16_t>(16384, 0), wl = l1.GetWithOffset<bfloat16_t>(8192, 32768);
        auto kl = l1.GetWithOffset<bfloat16_t>(8192, 49152), vl = l1.GetWithOffset<bfloat16_t>(8192, 65536);
        auto ql = l1.GetWithOffset<bfloat16_t>(8192, 81920), kpl = l1.GetWithOffset<bfloat16_t>(8192, 98304);
        auto al = l1.GetWithOffset<bfloat16_t>(4096, 114688);
        auto large = lc.GetWithOffset<float>(16384, 0), small = lc.GetWithOffset<float>(8192, 65536);
        auto gram = lc.GetWithOffset<float>(4096, 98304);
        for (int task = owner; task < p.sequences * VH; task += CORES) {
            int seq = task / VH, h = task % VH;
            if (p.offsets[seq] < p.offsets[seq + 1]) Prefetch(wl, ql, kpl, w, qp, kp, h, p.chunks, p.offsets[seq]);
            for (int c = p.offsets[seq]; c < p.offsets[seq + 1]; ++c) {
                CrossCoreWaitFlag(0);
                Load<bfloat16_t, 128, 128>(sl, sh[owner * 16384]);
                Gemm<bfloat16_t, 64, 128, 128, false, true>(wl, sl, small, la, lb);
                Store<float, 64, 128>(proj[owner * 8192], small);
                CrossCoreSetFlag<0x2, PIPE_FIX>(1); Fence<HardEvent::FIX_M>();
                Gemm<bfloat16_t, 64, 128, 128, false, true>(ql, sl, small, la, lb);
                Store<float, 64, 128>(inter[(owner * 2 + c % 2) * 8192], small);
                // The following GEMM writes gram, disjoint from small. small is
                // fenced before its later reuse by the intra GEMM below.
                Gemm<bfloat16_t, 64, 64, 128, false, true>(ql, kpl, gram, la, lb);
                Store<float, 64, 64>(qk_gm[owner * 4096], gram);
                CrossCoreSetFlag<0x2, PIPE_FIX>(2); Fence<HardEvent::MTE1_MTE2>();
                CrossCoreWaitFlag(3);
                Load<bfloat16_t, 64, 128>(vl, nv[owner * 8192]);
                Load<bfloat16_t, 64, 128>(kl, decay[owner * 8192]);
                // FLA rounds the decayed FP32 value residual before multiplying by K.
                Gemm<bfloat16_t, 128, 128, 64, true, false>(kl, kpl, large, la, lb);
                Store<float, 128, 128>(delta_gm[owner * 16384], large);
                CrossCoreSetFlag<0x2, PIPE_FIX>(5);
                Fence<HardEvent::MTE1_MTE2>();  // release the current K panel before prefetch
                if (c + 1 < p.offsets[seq + 1]) Prefetch(wl, ql, kpl, w, qp, kp, h, p.chunks, c + 1);
                CrossCoreWaitFlag(6);  // coef readiness is independent of nv/decay (flag 3).
                Load<bfloat16_t, 64, 64>(al, coef[owner * 4096]);
                Fence<HardEvent::FIX_M>();  // small's earlier inter store is complete.
                Gemm<bfloat16_t, 64, 128, 64>(al, vl, small, la, lb);
                Store<float, 64, 128>(intra[owner * 8192], small);
                CrossCoreSetFlag<0x2, PIPE_FIX>(4); Fence<HardEvent::FIX_M>();
            }
        }
    }
    if ASCEND_IS_AIV {
        Arena arena(pipe);
        auto state = arena.Take<float>(8192), delta = arena.Take<float>(8192);
        auto x = arena.Take<float>(4096), y = arena.Take<float>(4096);
        auto bf = arena.Take<bfloat16_t>(4096), kb = arena.Take<bfloat16_t>(4096);
        auto sb = arena.Take<bfloat16_t>(8192);
        auto qk = arena.Take<float>(2048);
        auto ab = arena.Take<bfloat16_t>(2048);
        auto gates = arena.Take<float>(64), eg = arena.Take<float>(64);
        auto zf = arena.Take<float>(4096), wf = arena.Take<float>(128);
        auto wb = arena.Take<bfloat16_t>(128);
        auto row = arena.Take<float>(32), mask = arena.Take<float>(2048);
        int vid = GetSubBlockIdx();
        Duplicate(mask, 0.0f, 2048);
        for (int r = 0; r < 32; ++r) Duplicate(mask[r * 64], 1.0f, vid * 32 + r + 1);
        if (p.norm) {
            Read(wb, Global<bfloat16_t>(weight), 1, DIM, DIM);
            Cast(wf, wb, RoundMode::CAST_NONE, DIM); PipeBarrier<PIPE_V>();
        }
        for (int task = owner; task < p.sequences * VH; task += CORES) {
            int seq = task / VH, h = task % VH;
            Read(state, Global<float>(initial)[task * 16384 + vid * 8192], 64, DIM, DIM);
            if (p.offsets[seq] < p.offsets[seq + 1]) {
                Cast(sb, state, RoundMode::CAST_RINT, 8192);
                Write(sh[owner * 16384 + vid * 8192], sb, 64, DIM, DIM);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
            }
            for (int c = p.offsets[seq]; c < p.offsets[seq + 1]; ++c) {
                // Two independent destinations share one MTE2 completion.
                Fence<HardEvent::V_MTE2>();
                ReadAsync(gates, Global<float>(workspace, ws.gc)[(int64_t(h) * p.chunks + c) * 64], 1, 64, 64);
                ReadAsync(bf, u[(int64_t(h) * p.chunks + c) * 8192 + vid * 4096], 32, DIM, DIM);
                Fence<HardEvent::MTE2_V>();
                Cast(x, bf, RoundMode::CAST_NONE, 4096);
                CrossCoreWaitFlag(1);
                Read(y, proj[owner * 8192 + vid * 4096], 32, DIM, DIM);
                Sub(x, x, y, 4096); PipeBarrier<PIPE_V>();
                Cast(bf, x, RoundMode::CAST_RINT, 4096);
                Fence<HardEvent::V_MTE3>();
                WriteAsync(nv[owner * 8192 + vid * 4096], bf, 32, DIM, DIM);
                // bf stays unchanged through Write(decay), which drains MTE3.
                // Keep the FP32 residual in x for decay before the independent BF16 rounding.
                Fence<HardEvent::V_S>();
                Muls(eg, gates, -1.0f, 64); PipeBarrier<PIPE_V>();
                Adds(eg, eg, gates.GetValue(63), 64); PipeBarrier<PIPE_V>();
                Exp(eg, eg, 64); Fence<HardEvent::V_S>();
                Rows<DIM>(x, eg[vid * 32], delta, 32);
                PipeBarrier<PIPE_V>(); Cast(kb, x, RoundMode::CAST_RINT, 4096);
                Write(decay[owner * 8192 + vid * 4096], kb, 32, DIM, DIM);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(3);  // delta may start now.
                CrossCoreWaitFlag(2);
                Read(qk, qk_gm[owner * 4096 + vid * 2048], 32, 64, 64);
                Copy(y, gates, 64, 32, {1, 1, 8, 0}); PipeBarrier<PIPE_V>();
                Rows<64, true>(y, gates[vid * 32], delta, 32);
                Muls(y, y, -1.0f, 2048);
                PipeBarrier<PIPE_V>(); Mul(y, y, mask, 2048); PipeBarrier<PIPE_V>();
                Exp(y, y, 2048); PipeBarrier<PIPE_V>(); Mul(qk, qk, y, 2048); PipeBarrier<PIPE_V>();
                Mul(qk, qk, mask, 2048); PipeBarrier<PIPE_V>(); Cast(ab, qk, RoundMode::CAST_RINT, 2048);
                Fence<HardEvent::V_MTE3>();
                WriteAsync(coef[owner * 4096 + vid * 2048], ab, 32, 64, 64);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(6);
                // ab is not reused before the blocking output Write drains MTE3.
                int start, valid;
                Bounds(p, c, start, valid);
                int count = Max(0, Min(32, valid - vid * 32));
                if (p.norm) {
                    if (count < 32) Duplicate(kb.ReinterpretCast<uint16_t>(), uint16_t(0), 4096);
                    if (count) Read(kb, Global<bfloat16_t>(z)[(start + vid * 32) * p.stride[10] + h * p.stride[11]],
                                    count, DIM, p.stride[10]);
                    Cast(zf, kb, RoundMode::CAST_NONE, 4096); PipeBarrier<PIPE_V>();
                    // Preserve the original Exp/Add/Div arithmetic. zf owns the
                    // gate until the final multiply; y is free for intra later.
                    Muls(zf, zf, -1.0f, 4096); PipeBarrier<PIPE_V>();
                    Exp(zf, zf, 4096); PipeBarrier<PIPE_V>(); Adds(zf, zf, 1.0f, 4096); PipeBarrier<PIPE_V>();
                    Duplicate(y, 1.0f, 4096); PipeBarrier<PIPE_V>(); Div(zf, y, zf, 4096); PipeBarrier<PIPE_V>();
                }
                CrossCoreWaitFlag(5);
                Read(delta, delta_gm[owner * 16384 + vid * 8192], 64, DIM, DIM);
                Exp(eg, gates, 64); Fence<HardEvent::V_S>();
                // FLA carries the chunk input state in BF16 for both projection and decay.
                Cast(state, sb, RoundMode::CAST_NONE, 8192); PipeBarrier<PIPE_V>();
                Muls(state, state, eg.GetValue(63), 8192); PipeBarrier<PIPE_V>();
                Add(state, state, delta, 8192); PipeBarrier<PIPE_V>();
                if (c + 1 < p.offsets[seq + 1]) {
                    Cast(sb, state, RoundMode::CAST_RINT, 8192);
                    Fence<HardEvent::V_MTE3>();
                    WriteAsync(sh[owner * 16384 + vid * 8192], sb, 64, DIM, DIM);
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                }
                CrossCoreWaitFlag(4);
                Fence<HardEvent::V_MTE2>();
                ReadAsync(x, inter[(owner * 2 + c % 2) * 8192 + vid * 4096], 32, DIM, DIM);
                ReadAsync(y, intra[owner * 8192 + vid * 4096], 32, DIM, DIM);
                Fence<HardEvent::MTE2_V>();
                Rows<DIM>(x, eg[vid * 32], delta, 32);
                // FLA scales the accumulated intra + inter result after the BF16 attention GEMM.
                Add(x, x, y, 4096); PipeBarrier<PIPE_V>();
                Muls(x, x, 0.08838834764831845f, 4096); PipeBarrier<PIPE_V>(); Cast(bf, x, RoundMode::CAST_RINT, 4096);
                if (p.norm) {
                    PipeBarrier<PIPE_V>(); Cast(x, bf, RoundMode::CAST_NONE, 4096); PipeBarrier<PIPE_V>();
                    Normalize(x, delta, row, 32, 1.0f / DIM);
                    for (int col = 0; col < DIM; col += 64) Mul(x[col], x[col], wf[col], 64, 32, {1, 1, 1, 16, 16, 0});
                    Mul(x, x, zf, 4096); PipeBarrier<PIPE_V>(); Cast(bf, x, RoundMode::CAST_RINT, 4096);
                }
                if (count) Write(Global<bfloat16_t>(output)[(start + vid * 32) * VH * DIM + h * DIM],
                                 bf, count, DIM, VH * DIM);
                else Fence<HardEvent::MTE3_V>();
            }
            Write(Global<float>(final)[task * 16384 + vid * 8192], state, 64, DIM, DIM);
        }
    }
}
}  // namespace chunk_gdn
