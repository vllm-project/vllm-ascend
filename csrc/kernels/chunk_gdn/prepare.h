// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prepare_cube.h"

namespace chunk_gdn {
struct Arena {
    TBuf<TPosition::VECCALC> storage;
    int offset = 0;
    __aicore__ explicit Arena(TPipe& pipe) { pipe.InitBuffer(storage, 188 * 1024); }
    template <typename T> __aicore__ LocalTensor<T> Take(int count) {
        auto result = storage.GetWithOffset<T>(count, offset);
        offset += (count * sizeof(T) + 31) / 32 * 32;
        return result;
    }
};
__aicore__ inline void Bounds(const Params& p, int chunk, int& start, int& valid) {
    int seq = 0;
    while (p.offsets[seq + 1] <= chunk) ++seq;
    start = p.ends[seq] + (chunk - p.offsets[seq]) * CHUNK;
    valid = Min(CHUNK, p.ends[seq + 1] - start);
}
class Prepare {
public:
    // Keep architecture-specific bodies in their AIC/AIV entry points: a weak
    // out-of-line method can be coalesced when the two device objects are linked.
    __aicore__ __attribute__((always_inline)) inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
                        GM_ADDR workspace, const Params& p) {
        TPipe pipe;
        Workspace ws(p.chunks);
        auto qp = Global<bfloat16_t>(workspace, ws.qp), kp = Global<bfloat16_t>(workspace, ws.kp);
        auto u = Global<bfloat16_t>(workspace, ws.u), w = Global<bfloat16_t>(workspace, ws.w);
        auto gram = Global<float>(workspace, ws.gram), lower = Global<float>(workspace, ws.lower);
        auto inv = Global<float>(workspace, ws.inv), cross = Global<float>(workspace, ws.cross);
        auto coef = Global<bfloat16_t>(workspace, ws.coef);
        auto uraw = Global<bfloat16_t>(workspace, ws.uraw), wraw = Global<bfloat16_t>(workspace, ws.wraw);
        int block = GetBlockIdx() / GetTaskRation();
        if ASCEND_IS_AIC {
            TBuf<TPosition::A1> l1;
            TBuf<TPosition::A2> la;
            TBuf<TPosition::B2> lb;
            TBuf<TPosition::CO1> lc;
            pipe.InitBuffer(l1, 180224); pipe.InitBuffer(lc, 98304);
            pipe.InitBuffer(la, 65536); pipe.InitBuffer(lb, 65536);
            for (int work = 0; block + work * CORES < p.chunks * 4; ++work)
                gdn_prefetch::cube(block, work, p.chunks, kp, gram, inv, lower, cross, coef,
                                   u, w, uraw, wraw, l1, lc, la, lb);
        }
        if ASCEND_IS_AIV {
            Arena arena(pipe);
            auto bf = arena.Take<bfloat16_t>(4096), ah = arena.Take<bfloat16_t>(4096);
            auto x = arena.Take<float>(4096), tmp = arena.Take<float>(4096), row = arena.Take<float>(32);
            auto matrix = arena.Take<float>(4096), kg = arena.Take<float>(4096), mask = arena.Take<float>(4096);
            auto gates = arena.Take<float>(3 * 64), betas = arena.Take<float>(3 * 64);
            auto padded = arena.Take<float>(64 * 8);
            auto bp = arena.Take<bfloat16_t>(64 * 16);
            auto bfp = arena.Take<float>(64 * 16);
            auto idx = arena.Take<uint32_t>(128);
            auto leaves = arena.Take<float>(3072), selected = arena.Take<float>(192);
            auto product = arena.Take<float>(3072), gs = arena.Take<float>(64), bs = arena.Take<float>(64);
            Duplicate(mask, 0.0f, 4096);
            for (int r = 1; r < CHUNK; ++r) Duplicate(mask[r * CHUNK], 1.0f, r);
            for (int r = 0; r < CHUNK; ++r) { idx.SetValue(r, r * 32); idx.SetValue(64 + r, r * 64); }
            Fence<HardEvent::S_V>();
            int vid = GetSubBlockIdx();
            for (int task = block; task < p.chunks * 4; task += CORES) {
                int c = task / 4, kh = task % 4 * 2 + vid, first = kh * 3, start, valid;
                Bounds(p, c, start, valid);
                // Normalize once per Q/K head, reused by its three V heads.
                for (int which = 0; which < 2; ++which) {
                    auto source = Global<bfloat16_t>(which ? k : q);
                    auto dest = which ? kp : qp;
                    for (int half = 0; half < 2; ++half) {
                        int count = Max(0, Min(32, valid - half * 32));
                        if (count < 32) Duplicate(bf.ReinterpretCast<uint16_t>(), uint16_t(0), 4096);
                        if (count) Read(bf, source[(start + half * 32) * p.stride[which * 2] + kh * p.stride[which * 2 + 1]],
                                        count, DIM, p.stride[which * 2]);
                        Cast(x, bf, RoundMode::CAST_NONE, 4096);
                        PipeBarrier<PIPE_V>();
                        Normalize(x, tmp, row, 32);
                        Cast(bf, x, RoundMode::CAST_RINT, 4096);
                        Write(dest[(int64_t(kh) * p.chunks + c) * 8192 + half * 4096], bf, 32, DIM, DIM);
                    }
                }
                CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
                bool packed = p.stride[7] == 1 && p.stride[9] == 1;
                for (int h = 0; h < 3; ++h) {
                    if (h == 0 || !packed) {
                        Duplicate(padded, 0.0f, 512);
                        Duplicate(bp.ReinterpretCast<uint16_t>(), uint16_t(0), 1024);
                        int head = first + (packed ? 0 : h), cols = packed ? 3 : 1;
                        Read(padded, Global<float>(g)[start * p.stride[6] + head * p.stride[7]], valid, cols, p.stride[6]);
                        Read(bp, Global<bfloat16_t>(beta)[start * p.stride[8] + head * p.stride[9]], valid, cols, p.stride[8]);
                        Cast(bfp, bp, RoundMode::CAST_NONE, 1024);
                        gdn_prefix_row8(padded);
                    }
                    Gather(gates[h * 64], padded, idx, packed ? h * 4 : 0, 64);
                    Gather(betas[h * 64], bfp, idx[64], packed ? h * 4 : 0, 64);
                    Write(Global<float>(workspace, ws.gc)[(int64_t(first + h) * p.chunks + c) * 64], gates[h * 64], 1, 64, 64);
                }
                CrossCoreWaitFlag(1);
                Read(kg, gram[(block * 2 + vid) * 4096], 64, 64, 64);
                for (int h = 0; h < 3; ++h) {
                    Copy(matrix, gates[h * 64], 64, 64, {1, 1, 8, 0}); PipeBarrier<PIPE_V>();
                    Rows<64, true>(matrix, gates[h * 64], tmp, 64);
                    Muls(matrix, matrix, -1.0f, 4096); PipeBarrier<PIPE_V>();
                    Mul(matrix, matrix, mask, 4096); PipeBarrier<PIPE_V>();
                    Exp(matrix, matrix, 4096); PipeBarrier<PIPE_V>();
                    Rows<64>(matrix, betas[h * 64], tmp, 64);
                    Mul(matrix, matrix, mask, 4096); PipeBarrier<PIPE_V>();
                    Mul(matrix, matrix, kg, 4096); PipeBarrier<PIPE_V>();
                    Cast(ah, matrix, RoundMode::CAST_RINT, 4096); PipeBarrier<PIPE_V>();
                    Cast(matrix, ah, RoundMode::CAST_NONE, 4096); PipeBarrier<PIPE_V>();
                    for (int tile = 0; tile < 4; ++tile)
                        DataCopy(leaves[(h * 4 + tile) * 256], matrix[tile * 1040], {16, 2, 6, 0});
                    Muls(matrix, matrix, -1.0f, 4096);
                    Write(lower[(block * 6 + vid * 3 + h) * 4096], matrix, 64, 64, 64);
                }
                gdn_solve16_batch<12>(leaves, selected, product);
                for (int h = 0; h < 3; ++h) {
                    Duplicate(matrix, 0.0f, 4096); PipeBarrier<PIPE_V>();
                    for (int tile = 0; tile < 4; ++tile)
                        DataCopy(matrix[tile * 1040], leaves[(h * 4 + tile) * 256], {16, 2, 0, 6});
                    PipeBarrier<PIPE_V>();
                    Write(inv[(block * 6 + vid * 3 + h) * 4096], matrix, 64, 64, 64);
                    Cast(ah, matrix, RoundMode::CAST_RINT, 4096);
                    Write(coef[(block * 6 + vid * 3 + h) * 4096], ah, 64, 64, 64);
                    if (h == 1) CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
                }
                CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
                // Gram/inverse construction is finished. Reuse its two FP32
                // buffers for K halves; retain head-major publication (2 + 1).
                for (int half = 0; half < 2; ++half) {
                    Read(bf, kp[(int64_t(kh) * p.chunks + c) * 8192 + half * 4096], 32, DIM, DIM);
                    Cast(half ? matrix : kg, bf, RoundMode::CAST_NONE, 4096);
                    PipeBarrier<PIPE_V>();
                }
                for (int h = 0; h < 3; ++h) {
                    Exp(gs, gates[h * 64], 64); PipeBarrier<PIPE_V>();
                    Mul(gs, gs, betas[h * 64], 64); Fence<HardEvent::V_S>();
                    for (int half = 0; half < 2; ++half) {
                        int count = Max(0, Min(32, valid - half * 32));
                        if (count < 32) Duplicate(bf.ReinterpretCast<uint16_t>(), uint16_t(0), 4096);
                        if (count) Read(bf, Global<bfloat16_t>(v)[(start + half * 32) * p.stride[4] + (first + h) * p.stride[5]],
                                        count, DIM, p.stride[4]);
                        Cast(x, bf, RoundMode::CAST_NONE, 4096); PipeBarrier<PIPE_V>();
                        Rows<DIM>(x, betas[h * 64 + half * 32], tmp, 32);
                        PipeBarrier<PIPE_V>(); Cast(bf, x, RoundMode::CAST_RINT, 4096);
                        int offset = (block * 6 + vid * 3 + h) * 8192 + half * 4096;
                        Write(uraw[offset], bf, 32, DIM, DIM);
                        DataCopy(x, half ? matrix : kg, 4096); PipeBarrier<PIPE_V>();
                        Rows<DIM>(x, gs[half * 32], tmp, 32);
                        PipeBarrier<PIPE_V>(); Cast(bf, x, RoundMode::CAST_RINT, 4096);
                        Write(wraw[offset], bf, 32, DIM, DIM);
                    }
                    if (h == 1) CrossCoreSetFlag<0x2, PIPE_MTE3>(3);
                }
                CrossCoreSetFlag<0x2, PIPE_MTE3>(5);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
};
}  // namespace chunk_gdn
