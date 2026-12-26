// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr uint32_t D = 128;
constexpr uint32_t Rows = 128;
constexpr uint32_t Tile = Rows * D;
constexpr uint32_t Header = 40; // aligned cursor and up to 32 gates
constexpr uint32_t Record = 2 * D;

template <HardEvent E> __aicore__ inline void SyncPipe()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

// Compute contiguous FP32 dot products in parallel. Each repeat consumes one row.
__aicore__ inline void Project(LocalTensor<float> out, LocalTensor<float> matrix,
                               LocalTensor<float> x, LocalTensor<float> tmp, uint8_t rows, uint8_t stride = 16)
{
    for (int halfId = 0; halfId < 2; ++halfId) {
        int offset = halfId * 64;
        Mul(tmp[offset], matrix[offset], x[offset], 64, rows, {1, 1, 1, 16, stride, 0});
    }
    PipeBarrier<PIPE_V>();
    Add(tmp, tmp, tmp[64], 64, rows, {1, 1, 1, 16, 16, 16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(out, tmp, 64, rows, 1, 1, 16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RankOne(LocalTensor<float> state, LocalTensor<float> k, LocalTensor<float> delta,
                              LocalTensor<float> tmp, LocalTensor<float> broadcast)
{
    Brcb(broadcast, delta, Rows / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    for (int halfId = 0; halfId < 2; ++halfId) {
        int offset = halfId * 64;
        Mul(tmp[offset], k[offset], broadcast, 64, Rows, {1, 1, 0, 16, 0, 1});
    }
    PipeBarrier<PIPE_V>();
    Add(state, state, tmp, Tile);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR ptr)
{
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
    return gm;
}

template <typename S>
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR slots,
                           GM_ADDR checkpoint, GM_ADDR history, GM_ADDR output, uint32_t total, uint32_t heads,
                           uint32_t group, uint32_t length, int64_t ss, int64_t hs, int64_t vs, uint32_t flags, GM_ADDR logA, GM_ADDR bias, int64_t qs, int64_t ks, int64_t gs, int64_t bs, GM_ADDR resetIds, uint32_t resets)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 180 * 1024);
    auto mem = buffer.Get<float>();
    auto state = mem;
    auto tmp = mem[Tile];
    auto records = mem[2 * Tile];
    auto header = mem[2 * Tile + 32 * Record];
    auto query = header[64];
    auto key = query[D];
    auto value = key[D];
    auto pred = value[D];
    auto out = pred[D];
    auto scale = out[D];
    auto coeff = scale[D];
    auto work = coeff[D];
    auto broadcast = work[D];
    auto bf = tmp.ReinterpretCast<bfloat16_t>();
    auto gates = broadcast[1024];
    const bool floatQK = flags & 2;
    const bool compact = flags & 4;
    // Compact history stores raw BF16 keys followed by FP32 residuals.
    // Header [1,L) holds inverse norms, then aligned log decays.
    const uint32_t decayBase = compact && length == 16 ? 16 : 8;
    const uint32_t keyWords = length * (D / 2);
    const uint32_t headStride = Header + length * (compact ? 192 : Record);
    auto raw = gates[64].ReinterpretCast<bfloat16_t>();
    auto gmState = Global<S>(checkpoint);
    auto gmHist = Global<float>(history);
    auto gmOut = Global<bfloat16_t>(output);
    // Prefill and decode own distinct pages. Dispatch cursor clears on the
    // last cores first, which have fewer heads in a partial final wave.
    for (uint32_t j = GetBlockNum() - 1 - GetBlockIdx(); j < resets * heads; j += GetBlockNum()) {
        int64_t id = Global<int32_t>(resetIds).GetValue(j / heads);
        if (id > 0) {
            Duplicate(header, 0.0f, 8);
            SyncPipe<HardEvent::V_MTE3>();
            DataCopy(gmHist[id * hs + (j % heads) * headStride], header, 8);
            SyncPipe<HardEvent::MTE3_MTE2>();
            SyncPipe<HardEvent::MTE3_V>();
        }
    }
    // Swap adjacent tokens on alternate full waves so that alternating
    // writebacks do not all land on the same vector cores.
    const uint32_t cores = GetBlockNum();
    const bool rotate = heads == 8 && cores % 16 == 0;
    for (uint32_t base = 0, wave = 0; base < total; base += cores, ++wave) {
        uint32_t lane = GetBlockIdx();
        if (rotate && (wave & 1) && base + cores <= total) {
            lane ^= 8;
        }
        uint32_t h = base + lane;
        if (h >= total) {
            break;
        }
        int64_t slot = Global<int32_t>(slots).GetValue(h / heads);
        if (slot <= 0) {
            Duplicate(out, 0.0f, D);
        } else {
            int64_t hist = slot * hs + (h % heads) * headStride;
            int64_t page = slot * ss + (h % heads) * D * D;
            DataCopy(header, gmHist[hist], Header);
            if (floatQK) {
                DataCopy(query, Global<float>(q)[(h / heads) * qs + (h % heads) / group * D], D);
                DataCopy(key, Global<float>(k)[(h / heads) * ks + (h % heads) / group * D], D);
            } else {
                DataCopy(bf, Global<bfloat16_t>(q)[(h / heads) * qs + (h % heads) / group * D], D);
                DataCopy(bf[D], Global<bfloat16_t>(k)[(h / heads) * ks + (h % heads) / group * D], D);
            }
            DataCopy(bf[2 * D], Global<bfloat16_t>(v)[(h / heads) * vs + (h % heads) * D], D);
            if (gs >= 0) {
                DataCopyExtParams shape{1, 16, 0, 0, 0};
                DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
                DataCopyPad(bf[384], Global<bfloat16_t>(g)[(h / heads) * gs], shape, pad);
                DataCopyPad(bf[400], Global<bfloat16_t>(beta)[(h / heads) * bs], shape, pad);
                DataCopy(gates[32], Global<float>(logA), 8);
                DataCopy(gates[40], Global<float>(bias), 8);
            }
            SyncPipe<HardEvent::MTE2_S>();
            // Start vector work on QKV independently of history and checkpoint DMA.
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            uint32_t count = static_cast<uint32_t>(header.GetValue(0)) & (length - 1);
            bool flush = count + 1 == length;
            if (count > 0) {
                if (compact) {
                    DataCopy(raw[D], Global<bfloat16_t>(history)[2 * (hist + Header)], count * D);
                    DataCopyParams rows{static_cast<uint16_t>(count), 16, 0, 16};
                    DataCopy(records[D], gmHist[hist + Header + keyWords], rows);
                } else {
                    DataCopy(records, gmHist[hist + Header], count * Record);
                }
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (floatQK) {
                Cast(value, bf[2 * D], RoundMode::CAST_NONE, D);
            } else {
                Cast(query, bf, RoundMode::CAST_NONE, 3 * D);
            }
            PipeBarrier<PIPE_V>();
            // Start fetching the FP32 checkpoint while the vector pipe prepares Q/K and gates.
            if constexpr (sizeof(S) == 4) {
                DataCopy(state, gmState[page], Tile);
            }
            float invK = 1.0f;
            if (compact && !flush) {
                // Key was widened exactly from BF16. Save before normalization.
                Cast(raw, key, RoundMode::CAST_RINT, D);
                PipeBarrier<PIPE_V>();
            }
            float decay, rate;
            if (gs >= 0) {
                Cast(gates, bf[384], RoundMode::CAST_NONE, 32);
                Mul(tmp, query, query, 2 * D);
                PipeBarrier<PIPE_V>();
                Add(tmp, tmp, tmp[64], 64, 2, {1, 1, 1, 16, 16, 16});
                Add(gates, gates, gates[40], 8);
                Muls(gates[16], gates[16], -1.0f, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(coeff, tmp, 64, 2, 1, 1, 16);
                Exp(gates[16], gates[16], 24);
                Mins(gates[8], gates, 20.0f, 8);
                PipeBarrier<PIPE_V>();
                Adds(coeff, coeff, 1e-6f, 8);
                Exp(gates[8], gates[8], 8);
                PipeBarrier<PIPE_V>();
                Sqrt(coeff, coeff, 8);
                Adds(gates[8], gates[8], 1.0f, 16);
                PipeBarrier<PIPE_V>();
                Ln(gates[8], gates[8], 8);
                SyncPipe<HardEvent::V_S>();
                uint32_t i = h % heads;
                float a = gates.GetValue(i);
                decay = -gates.GetValue(32 + i) * (a > 20.0f ? a : gates.GetValue(8 + i));
                rate = 1.0f / gates.GetValue(16 + i);
                Muls(query, query, 1.0f / coeff.GetValue(0), D);
                invK = 1.0f / coeff.GetValue(1);
                Muls(key, key, invK, D);
            } else {
                decay = Global<float>(g).GetValue(h);
                rate = Global<float>(beta).GetValue(h);
            }
            float logDecay = decay;
            for (int i = static_cast<int>(count) - 1; i >= 0; --i) {
                scale.SetValue(i, decay);
                decay += header.GetValue(decayBase + i);
            }
            scale.SetValue(count, decay);
            SyncPipe<HardEvent::S_V>();
            Exp(scale, scale, 32);
            PipeBarrier<PIPE_V>();
            Project(coeff, key, query, tmp, 1);
            SyncPipe<HardEvent::V_S>();
            float qk = coeff.GetValue(0);
            float weight = scale.GetValue(count);
            SyncPipe<HardEvent::MTE2_V>();
            if (compact && count > 0) {
                // Expand all keys into interleaved records in two vector instructions.
                // Header[0] is the cursor, so skip its broadcast block.
                Brcb(broadcast, header, 2, {1, 8});
                for (int half = 0; half < D; half += 64) {
                    Cast(records[half], raw[D + half], RoundMode::CAST_NONE, 64, count, {1, 1, 32, 8});
                }
                PipeBarrier<PIPE_V>();
                for (int half = 0; half < D; half += 64) {
                    Mul(records[half], records[half], broadcast[8], 64, count, {1, 1, 0, 32, 32, 1});
                }
                PipeBarrier<PIPE_V>();
            }
            if (count > 0 && !flush) {
                // Project each historical key once for both value tiles.
                Project(coeff, records, key, tmp, count, 32);
                Project(coeff[32], records, query, tmp, count, 32);
                Mul(coeff, coeff, scale, 32);
                Mul(coeff[32], coeff[32], scale, 32);
                SyncPipe<HardEvent::V_S>();
            }
            for (int r = 0; r < D; r += Rows) {
                if constexpr (sizeof(S) == 2) {
                    SyncPipe<HardEvent::V_MTE2>();
                    DataCopy(bf, gmState[page + r * D], Tile);
                    SyncPipe<HardEvent::MTE2_V>();
                    Cast(state, bf, RoundMode::CAST_NONE, Tile);
                    PipeBarrier<PIPE_V>();
                }
                if (flush) {
                    // Materialize once and project the refreshed matrix directly.
                    Muls(state, state, weight, Tile);
                    // Scale residuals in UB before the ordered FP32 rank-one updates.
                    // The flush consumes the records and never writes them back.
                    Brcb(broadcast, scale, 4, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (int half = 0; half < D; half += 64) {
                        auto delta = records[D + half];
                        Mul(delta, delta, broadcast, 64, count, {1, 1, 0, 32, 32, 1});
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t i = 0; i < count; ++i) {
                        auto old = records[i * Record];
                        RankOne(state, old, old[D + r], tmp, broadcast);
                    }
                }
                Project(pred[r], state, key, tmp, Rows);
                Project(out[r], state, query, tmp, Rows);
                if (!flush) {
                    Muls(pred[r], pred[r], weight, Rows);
                    Muls(out[r], out[r], weight, Rows);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t i = 0; i < count; ++i) {
                        auto old = records[i * Record];
                        Axpy(pred[r], old[D + r], coeff.GetValue(i), Rows);
                        Axpy(out[r], old[D + r], coeff.GetValue(32 + i), Rows);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Sub(pred[r], value[r], pred[r], Rows);
                PipeBarrier<PIPE_V>();
                Muls(pred[r], pred[r], rate, Rows);
                PipeBarrier<PIPE_V>();
                Axpy(out[r], pred[r], qk, Rows);
                PipeBarrier<PIPE_V>();
                if (flush) {
                    RankOne(state, key, pred[r], tmp, broadcast);
                    if constexpr (sizeof(S) == 2) {
                        Cast(bf, state, RoundMode::CAST_RINT, Tile);
                        SyncPipe<HardEvent::V_MTE3>();
                        DataCopy(gmState[page + r * D], bf, Tile);
                    } else {
                        SyncPipe<HardEvent::V_MTE3>();
                        DataCopy(gmState[page + r * D], state, Tile);
                    }
                    SyncPipe<HardEvent::MTE3_V>();
                    SyncPipe<HardEvent::MTE3_MTE2>();
                }
            }
            if (!flush) {
                header.SetValue(decayBase + count, logDecay);
                SyncPipe<HardEvent::V_MTE3>();
                if (compact) {
                    header.SetValue(1 + count, invK);
                    DataCopy(Global<bfloat16_t>(history)[2 * (hist + Header) + count * D], raw, D);
                    DataCopy(gmHist[hist + Header + keyWords + count * D], pred, D);
                } else {
                    DataCopy(gmHist[hist + Header + count * Record], key, D);
                    DataCopy(gmHist[hist + Header + count * Record + D], pred, D);
                }
            }
            header.SetValue(0, flush ? 0.0f : static_cast<float>(count + 1));
            SyncPipe<HardEvent::S_MTE3>();
            DataCopy(gmHist[hist], header, Header);
        }
        PipeBarrier<PIPE_V>();
        Muls(out, out, 0.08838834764831845f, D);
        PipeBarrier<PIPE_V>();
        Cast(bf, out, RoundMode::CAST_RINT, D);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopy(gmOut[h * D], bf, D);
        SyncPipe<HardEvent::MTE3_MTE2>();
        SyncPipe<HardEvent::MTE3_V>();
    }
}
} // namespace

extern "C" __global__ __aicore__ void gdn_replay_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR slots,
    GM_ADDR state, GM_ADDR hist, GM_ADDR out, uint32_t total, uint32_t heads,
    uint32_t group, uint32_t length, int64_t ss, int64_t hs, int64_t vs, uint32_t fp32, GM_ADDR logA, GM_ADDR bias, int64_t qs, int64_t ks, int64_t gs, int64_t bs, GM_ADDR resetIds, uint32_t resets)
{
    if (fp32 & 1) {
        Run<float>(q, k, v, g, beta, slots, state, hist, out, total, heads, group, length, ss, hs, vs, fp32, logA, bias, qs, ks, gs, bs, resetIds, resets);
    } else {
        Run<bfloat16_t>(q, k, v, g, beta, slots, state, hist, out, total, heads, group, length, ss, hs, vs, fp32, logA, bias, qs, ks, gs, bs, resetIds, resets);
    }
}

extern "C" void launch_gdn_replay(void* stream, void* q, void* k, void* v, void* g, void* beta, void* slots,
    void* state, void* hist, void* out, uint32_t total, uint32_t heads, uint32_t group, uint32_t length,
    int64_t ss, int64_t hs, int64_t vs, uint32_t fp32, uint32_t cores, void* logA, void* bias, int64_t qs, int64_t ks, int64_t gs, int64_t bs, void* resetIds, uint32_t resets)
{
    gdn_replay_kernel<<<cores, nullptr, stream>>>(q, k, v, g, beta, slots, state, hist, out, total, heads,
                                                group, length, ss, hs, vs, fp32, logA, bias, qs, ks, logA ? gs : -1, bs, resetIds, resets);
}
#endif
