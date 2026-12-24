// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once
#include "k64_cube.h"

namespace GdnReplay::K64 {

using Scratch = ProjectionScratch;
// QKV inputs may share storage or come from independent convolution views.
// The eight INT8 rows are ordered [block, term, Q or K, head, lane].
constexpr uint32_t PROJECTIONS = 8; // Q / K x two terms x two blocks
struct JointInputs {
    uintptr_t pool, ids, lengths, positions, q, k, v, gate, beta, logA, bias, out, due;
};
constexpr CastTrait ToFloat = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                               AscendC::RoundMode::CAST_ROUND};
// One 64-element register per half. Only store zeros for the inactive half.
// Keep the D-K64 codes, scale order and all downstream operators unchanged.
template<bool MORE, bool RIGHT>
__simd_callee__ inline void Half(Vec &v, __ubuf__ int8_t *dst, __ubuf__ float *&sc,
                                 UnalignRegForStore &u, MaskReg &m)
{
    Vec x, t, norm;
    RegTensor<int32_t> q, zero;
    Abs(t, v, m);
    ReduceMax(x, t, m);
    Maxs(x, x, 1.e-12f, m);
    Muls(x, x, 1.f / 127.f, m);
    StoreUnAlign(sc, x, u, 1);
    Duplicate(t, x, m);
    Div(norm, v, t, m);
    Cast<int32_t, float, ROUND_INT>(q, norm, m);
    Duplicate(zero, int32_t(0), m);
    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dst + (RIGHT ? 64 : 0), (RegTensor<int8_t>&)q, m);
    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dst + (RIGHT ? 0 : 64), (RegTensor<int8_t>&)zero, m);
    if constexpr (MORE) {
        Cast<float, int32_t, ToFloat>(norm, q, m);
        Mul(norm, norm, t, m);
        Sub(v, v, norm, m);
    }
}

__simd_vf__ inline void PackActivation(__ubuf__ bfloat16_t *src, __ubuf__ int8_t *dst,
                                       __ubuf__ float *scale, __ubuf__ float *col)
{
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    UnalignRegForStore u0, u1, u2, u3;
    constexpr int step = 4096;
    auto sc0 = scale;
    auto sc1 = scale + 16;
    auto sc2 = scale + step / 128;
    auto sc3 = sc2 + 16;
    for (uint16_t j = 0; j < 16; ++j) {
        Vec a, b, lo, hi;
        LoadBf16(a, src + 128 * j, m);
        LoadBf16(b, src + 128 * j + 64, m);
        LoadAlign(lo, col + (j % 8) * 128);
        LoadAlign(hi, col + (j % 8) * 128 + 64);
        Mul(a, a, lo, m);
        Mul(b, b, hi, m);
        Half<true, false>(a, dst + 128 * j, sc0, u0, m);
        Half<true, true>(b, dst + step + 128 * j, sc2, u2, m);
        {
            Half<false, false>(a, dst + 2048 + 128 * j, sc1, u1, m);
            Half<false, true>(b, dst + step + 2048 + 128 * j, sc3, u3, m);
        }
    }
    StoreUnAlignPost(sc0, u0, 0);
    StoreUnAlignPost(sc2, u2, 0);
    {
        StoreUnAlignPost(sc1, u1, 0);
        StoreUnAlignPost(sc3, u3, 0);
    }
}

__global__ __aicore__ void PackInt(JointInputs x, Tiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // UB byte ranges hold BF16 Q/K, INT8 codes, FP32 scales and shared smoothing.
    // Sizes are 4096, 8192, 256 and 4096 bytes respectively.
    pipe.InitBuffer(buf, 12544 + 4096);
    auto ub = buf.Get<uint8_t>();
    const uint32_t row = GetBlockIdx();
    int32_t id = ((__gm__ int32_t*)x.ids)[row];
    if (id <= 0 || uint32_t(id) >= t.pages) id = 0;
    Load(ub[12544], (GM_ADDR)x.pool + int64_t(id) * t.pageStride + t.page.smooth, 4096);
    Load(ub, (GM_ADDR)x.q + row * t.qStride, 2048);
    Load(ub[2048], (GM_ADDR)x.k + row * t.kStride, 2048);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto p = (__ubuf__ int8_t*)ub.GetPhyAddr();
    PackActivation((__ubuf__ bfloat16_t*)p, p + 4096, (__ubuf__ float*)(p + 12288), (__ubuf__ float*)(p + 12544));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    constexpr int bytes = 8192;
    Save((GM_ADDR)t.codes + row * bytes, ub[4096], bytes);
    Save((GM_ADDR)t.scales + row * (bytes / 32), ub[12288], bytes / 32);
}

// Two projection banks above the recurrence scratch. One AIV processes
// the three V heads of one Q/K group, each using the same pair of vectors.
constexpr uint32_t kBase = 128 * 1024;
constexpr uint32_t kStep = 24 * 1024;
constexpr FixpipeConfig kUB = {CO2Layout::ROW_MAJOR, true};
template<bool RAW>
__aicore__ inline void Consume(JointInputs x, Tiling t)
{
    constexpr bool PIPELINE = true;
    auto pool = (GM_ADDR)x.pool;
    auto ids = (GM_ADDR)x.ids;
    auto lengths = (GM_ADDR)x.lengths;
    auto positions = (GM_ADDR)x.positions;
    auto q = (GM_ADDR)x.q;
    auto k = (GM_ADDR)x.k;
    auto v = (GM_ADDR)x.v;
    auto a = (GM_ADDR)x.gate;
    auto b = (GM_ADDR)x.beta;
    auto logA = (GM_ADDR)x.logA;
    auto bias = (GM_ADDR)x.bias;
    auto out = (GM_ADDR)x.out;
    auto due = (GM_ADDR)x.due;
    constexpr uint32_t buffers = PIPELINE ? 2 : 1;
    static_assert(2 * sizeof(Scratch) <= 128 * 1024);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, buffers * sizeof(Scratch));
    TBuf<TPosition::VECCALC> header;
    pipe.InitBuffer(header, 2 * BLOCK);
    const uint32_t stride = t.cores;
    const uint32_t tasks = t.rows * t.heads;
    bool wroteHeader = false;
    // Alternate independent head buffers. MTE2 for the next head can run
    // during vector reduction and writeback of the current one.
    uint32_t turn = 0;
    // AIC i alternates destination AIVs. Both consumers acknowledge a bank
    // only when it will be reused. Padded rows must participate in the handshake.
    const uint32_t start = GetBlockIdx() / 2 + GetSubBlockIdx() * (stride / 2);
    uint32_t group = start;
    for (; group < tasks / 3; group += stride) {
        const uint32_t buf = (turn / 3) & 1;
        for (uint32_t h3 = 0; h3 < 3; ++h3, ++turn) {
            const uint32_t task = group * 3 + h3;
            const uint32_t bank = PIPELINE ? turn % 2 : 0;
            auto ub = storage.Get<uint8_t>()[bank * sizeof(Scratch)];
            if constexpr (PIPELINE) {
                if (turn >= 2) WaitFlag<HardEvent::MTE3_MTE2>(bank);
            }
            const uint32_t row = task / t.heads;
            const uint32_t h = task % t.heads;
            const uint32_t kh = h / t.group;
            const int32_t slot = Read(ids, row);
            const int32_t length = Read(lengths, row);
            const int32_t pos = Read(positions, row);
            const uint32_t request = Read((GM_ADDR)t.ring.ids, row);
            const bool live = request < t.ring.slots && slot > 0 && slot < t.pages && length > 0 && pos >= 0 && pos < WINDOW;
            constexpr uint32_t inputBytes = DIM * sizeof(bfloat16_t);
            constexpr uint32_t gateBytes = RAW ? sizeof(bfloat16_t) : sizeof(float);
            if (h == 0) {
                if constexpr (PIPELINE) {
                    if (wroteHeader) WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
                }
                auto meta = header.Get<uint8_t>();
                meta.SetValue(0, live && (pos == WINDOW - 1 || length % t.blockSize == 0));
                header.Get<int32_t>().SetValue(BLOCK / sizeof(int32_t), live ? pos + 1 : 0);
                SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
                Save(due + row, meta, 1);
                if (live) {
                    Save(pool + slot * t.pageStride + t.page.cursor, meta[BLOCK], sizeof(int32_t));
                }
                if constexpr (PIPELINE) {
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
                    wroteHeader = true;
                }
            }
            if (!h3) CrossCoreWaitFlag<0x4, PIPE_V>(buf);
            if (!live) {
                // A padded row also needs the bank reuse dependency.
                if constexpr (PIPELINE) {
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                Duplicate(ub.ReinterpretCast<int32_t>(), int32_t(0), inputBytes / sizeof(int32_t));
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Save(out + task * inputBytes, ub, inputBytes);
            } else {
                GM_ADDR base = pool + slot * t.pageStride;
                GM_ADDR history = (GM_ADDR)t.ring.data + int64_t(request) * t.ring.stride;
                GM_ADDR historyD = history + h * WINDOW * VECTOR_BYTES;
                GM_ADDR historyK = history + (t.page.k - t.page.d) + kh * WINDOW * VECTOR_BYTES;
                GM_ADDR historyG = history + (t.page.g - t.page.d) + h * WINDOW * sizeof(float);
                Load(ub[offsetof(Scratch, scale)], base + t.page.scale + h * VECTOR_BYTES * 2, VECTOR_BYTES * 2);
                Load(ub[offsetof(Scratch, smooth)], (GM_ADDR)t.scales + row * PROJECTIONS * 32, PROJECTIONS * 32);
                Load(ub[offsetof(Scratch, left)], base + t.page.left + h * FACTOR_BYTES, FACTOR_BYTES);
                Load(ub[offsetof(Scratch, right)], base + t.page.right + h * FACTOR_BYTES, FACTOR_BYTES);
                // Do not DMA the current shared K slot. A sibling value head may
                // already have appended its key, even while another head is loading.
                if (pos > 0) {
                    Load(ub[offsetof(Scratch, d)], historyD, pos * VECTOR_BYTES);
                    Load(ub[offsetof(Scratch, keys)], historyK, pos * VECTOR_BYTES);
                    Load(ub[offsetof(Scratch, gates)], historyG, pos * sizeof(float));
                }
                Load(ub[offsetof(Scratch, q)], q + row * t.qStride + kh * inputBytes, inputBytes);
                Load(ub[offsetof(Scratch, k)], k + row * t.kStride + kh * inputBytes, inputBytes);
                Load(ub[offsetof(Scratch, v)], v + row * t.vStride + h * inputBytes, inputBytes);
                Load(ub[offsetof(Scratch, a)], a + task * gateBytes, gateBytes);
                Load(ub[offsetof(Scratch, b)], b + task * gateBytes, gateBytes);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                float log = RAW ? ((__gm__ float *)logA)[h] : 0.f;
                float offset = RAW ? ((__gm__ float *)bias)[h] : 0.f;
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                auto scratch = (__ubuf__ Scratch *)ub.GetPhyAddr();
                auto bufY = LocalTensor<float>(TPosition::VECIN, kBase + buf * kStep, PROJECTIONS * 384);
                Project<RAW>(scratch, pos, log, offset, (__ubuf__ int32_t *)bufY.GetPhyAddr() + h3 * DIM, kh);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Save(historyD + pos * VECTOR_BYTES, ub[offsetof(Scratch, update)], VECTOR_BYTES);
                Save(historyG + pos * sizeof(float), ub[offsetof(Scratch, logGate)], sizeof(float));
                if (h % t.group == 0) {
                    Save(historyK + pos * VECTOR_BYTES, ub[offsetof(Scratch, key)], VECTOR_BYTES);
                }
                Save(out + task * inputBytes, ub[offsetof(Scratch, out)], inputBytes);
            }
            SetFlag<HardEvent::MTE3_MTE2>(bank);
        }
        // Only acknowledge if the producer will actually reuse this bank.
        if (group + 2 * stride < tasks / 3) CrossCoreSetFlag<0x4, PIPE_V>(2 + buf);
    }
    if (turn) {
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
    }
    if (wroteHeader) WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

template<bool ROW_MAJOR, bool CUBE>
__aicore__ inline void RunRefit(const Checkpoint &t, uint32_t begin, uint32_t end, uint32_t stride)
{
    auto ub = LocalTensor<uint8_t>(TPosition::VECIN, 0, sizeof(Fit));
    auto s = (__ubuf__ Fit *)ub.GetPhyAddr();
    uint32_t firstTask = GetBlockIdx();
    if constexpr (CUBE) {
        if ASCEND_IS_AIC {
            firstTask *= 2;
            SetHF32Mode(HF32Mode::DISABLE);
        }
    }
    for (uint32_t task = begin + firstTask; task < end; task += stride) {
        const uint32_t kh = task % 8, item = task / 8;
        uint32_t row = ROW_MAJOR ? item / t.depth : item % t.tasks;
        const auto &layer = t.layers[ROW_MAJOR ? item % t.depth : item / t.tasks];
        GM_ADDR base = Locate(t, layer, row);
        if (!base) continue;
        const uint32_t count = Read(base + t.page.cursor, 0);
        if (count > WINDOW) continue;
        const uint32_t request = Read((GM_ADDR)layer.ring.ids, row);
        if (request >= layer.ring.slots) continue;
        GM_ADDR history = (GM_ADDR)layer.ring.data + int64_t(request) * layer.ring.stride;
        if constexpr (CUBE) {
            // Each pair of adjacent tasks belongs to one row and layer.
            // Both AIVs and their AIC therefore see identical validity and
            // window length, including sparse masks and invalid slots.
            if ASCEND_IS_AIC {
                if (count == WINDOW) {
                    for (uint32_t head = 0; head < 3; ++head) {
                        MultiplyHead(0, head);
                        MultiplyHead(1, head);
                    }
                }
                continue;
            }
        }
        // Read the sketch, old smoothing and K history once per group.
        Load(ub[offsetof(Fit, basis)], (GM_ADDR)layer.basis, RANK * VECTOR_BYTES);
            Load(ub[offsetof(Fit, smooth)], base + t.page.smooth + kh * VECTOR_BYTES, VECTOR_BYTES);
            if (count) {
                Load(ub[offsetof(Fit, k)], history + (t.page.k - t.page.d) + kh * WINDOW * VECTOR_BYTES,
                     count * VECTOR_BYTES);
            }
        const uint32_t first = kh * 3;
            Load(ub[offsetof(Fit, l)], base + t.page.left + first * FACTOR_BYTES, 3 * FACTOR_BYTES);
            Load(ub[offsetof(Fit, r)], base + t.page.right + first * FACTOR_BYTES, 3 * FACTOR_BYTES);
        // Allow DMA for later heads to overlap the current VF. Inputs
        // live until Replay consumes them, before the third matrix is used.
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t h = first + j;
                auto input = ub[j == 2 ? offsetof(Fit, last) : 2 * sizeof(Matrix) + j * sizeof(History)];
                Load(input, base + h * CODE_BYTES, CODE_BYTES);
                Load(input[offsetof(Encoded, scale)], base + t.page.scale + h * VECTOR_BYTES * 2, VECTOR_BYTES * 2);
                if (count) {
                    Load(input[offsetof(History, d)], history + h * WINDOW * VECTOR_BYTES, count * VECTOR_BYTES);
                    Load(input[offsetof(History, g)], history + (t.page.g - t.page.d) + h * WINDOW * sizeof(float),
                         count * sizeof(float));
                }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (CUBE) {
                if (count == WINDOW) {
                    SubmitPanel(ub, s, j);
                    continue;
                }
            }
            RefitHead<false>(s, j, count);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Save(base + t.page.left + first * FACTOR_BYTES, ub[offsetof(Fit, l)], 3 * FACTOR_BYTES);
        Save(base + t.page.right + first * FACTOR_BYTES, ub[offsetof(Fit, r)], 3 * FACTOR_BYTES);

        SharedSmooth(s);
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t h = first + j;
            auto output = ub[j == 0 ? offsetof(Fit, last) : (j - 1) * sizeof(Encoded)];
            FinishInt(s, j);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Save(base + h * CODE_BYTES, output, CODE_BYTES);
            Save(base + t.page.scale + h * VECTOR_BYTES * 2, output[offsetof(Encoded, scale)], VECTOR_BYTES * 2);
            if (j == 0) Save(base + t.page.smooth + kh * VECTOR_BYTES, ub[offsetof(Fit, smooth)], VECTOR_BYTES);
        }
        // Both the VF and input DMA reuse this storage on the next task.
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

template<bool ROW_MAJOR = false>
__global__ __aicore__ void Refit(Checkpoint t, uint32_t begin, uint32_t end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunRefit<ROW_MAJOR, false>(t, begin, end, GetBlockNum());
}

template<bool ROW_MAJOR>
__global__ __aicore__ void RefitMixed(Checkpoint t, uint32_t begin, uint32_t end, uint32_t stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunRefit<ROW_MAJOR, true>(t, begin, end, stride);
}

template<int ROWS, int WIDTH>
__aicore__ inline void Fetch(LocalTensor<uint8_t> l1,
                            GM_ADDR p, uint32_t step, uint16_t rows)
{
    Nd2NzParams copyParams{};
    copyParams.ndNum = 1;
    copyParams.nValue = rows;
    copyParams.dValue = WIDTH;
    copyParams.srcDValue = WIDTH * step;
    copyParams.dstNzC0Stride = ROWS;
    copyParams.dstNzNStride = 1;
    DataCopy(l1, Bytes(p), copyParams);

}

template<class T, int ROWS, int WIDTH>
__aicore__ inline void ToL0(LocalTensor<T> dst, LocalTensor<uint8_t> l1)
{
    LoadData2DParamsV2 ld{};
    ld.mStep = ld.srcStride = ld.dstStride = ROWS / 16;
    ld.kStep = WIDTH / 32;
    LoadData(dst, l1.ReinterpretCast<T>(), ld);
}

template<class T, int WIDTH>
__aicore__ inline void Produce(JointInputs input, Tiling t)
{

    constexpr int N = 384;
    constexpr int M = 16;
    constexpr int HK = 8;
    uint32_t stride = t.cores / 2;
    const uint32_t total = t.rows * HK;
    for (uint32_t task = GetBlockIdx(), it = 0; task < total; task += stride, ++it) {
        uint32_t row = task / HK;
        uint32_t kh = task % HK;
        int32_t slot = Read((GM_ADDR)input.ids, row);
        // An inactive row maps to the reserved zero checkpoint. The vector
        // consumer independently masks invalid IDs, lengths and request slots.
        if (slot <= 0 || slot >= t.pages) slot = 0;
        int64_t x = int64_t(row) * PROJECTIONS * HK + kh;
        int64_t w = int64_t(slot) * t.pageStride + kh * N * WIDTH;
        uint32_t bank = it % 2;
        uint32_t offset = bank * 65536;
        auto xa = LocalTensor<uint8_t>(TPosition::A1, offset, M * WIDTH);
        auto wb = LocalTensor<uint8_t>(TPosition::B1, offset + 4096, N * WIDTH);
        if (it >= 2) WaitFlag<HardEvent::MTE1_MTE2>(bank);
        Fetch<N, WIDTH>(wb, (GM_ADDR)input.pool + w, 1, N);
        Fetch<M, WIDTH>(xa, (GM_ADDR)t.codes + x * WIDTH, HK, PROJECTIONS);
        SetFlag<HardEvent::MTE2_MTE1>(bank);
        auto a = LocalTensor<T>(TPosition::A2, 0, M * WIDTH);
        auto b = LocalTensor<T>(TPosition::B2, 0, N * WIDTH);
        auto c = LocalTensor<int32_t>(TPosition::CO1, bank * 32768, N * M);
        WaitFlag<HardEvent::MTE2_MTE1>(bank);
        if (it) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        ToL0<T, M, WIDTH>(a, xa);
        ToL0<T, N, WIDTH>(b, wb);
        if (task + 2 * stride < total) SetFlag<HardEvent::MTE1_MTE2>(bank);
        SetFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::MTE1_M>(bank);
        if (it >= 2) WaitFlag<HardEvent::FIX_M>(bank);
        MmadParams p{};
        p.m = PROJECTIONS;
        p.n = N;
        p.k = 128;
        p.cmatrixInitVal = true;
        p.cmatrixSource = false;
        p.unitFlag = 0;
        Mmad(c, a, b, p);
        if (task + stride < total) SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_FIX>(bank);
        WaitFlag<HardEvent::M_FIX>(bank);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> f{};
        f.nSize = N;
        f.mSize = PROJECTIONS;
        f.srcStride = M;
        f.dstStride = N;
        f.quantPre = QuantMode_t::NoQuant;
        f.params.ndNum = 1;
        const uint32_t buf = (it / 2)&1;
        const uint16_t flag = (it % 2) * 16 + buf;
        if (it >= 4) CrossCoreWaitFlag<0x4, PIPE_FIX>(flag + 2);
        f.dualDstCtl = 0;
        f.subBlockId = it % 2;
        f.isChannelSplit = false;
        auto dst = LocalTensor<int32_t>(TPosition::VECIN, kBase + buf * kStep, 16 * N);
        Fixpipe<int32_t, int32_t, kUB>(dst, c, f);
        CrossCoreSetFlag<0x4, PIPE_FIX>(flag);
        if (task + 2 * stride < total) SetFlag<HardEvent::FIX_M>(bank);
    }
}

template<bool RAW>
__global__ __aicore__ void Joint(JointInputs x, Tiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        Consume<RAW>(x, t);
    } else {
        Produce<int8_t, DIM>(x, t);
    }
}

inline void Run(void *stream, Inputs x, Tiling t, bool raw)
{
    JointInputs p{uintptr_t(x.pool), uintptr_t(x.ids), uintptr_t(x.lengths), uintptr_t(x.positions),
                  uintptr_t(x.q), uintptr_t(x.k), uintptr_t(x.v), uintptr_t(x.gate), uintptr_t(x.beta),
                  uintptr_t(x.logA), uintptr_t(x.bias), uintptr_t(x.out), uintptr_t(x.due)};
    PackInt<<<t.rows, nullptr, stream>>>(p, t);
    if (raw) Joint<true><<<t.cores / 2, nullptr, stream>>>(p, t);
    else Joint<false><<<t.cores / 2, nullptr, stream>>>(p, t);
}
} // namespace GdnReplay::K64
