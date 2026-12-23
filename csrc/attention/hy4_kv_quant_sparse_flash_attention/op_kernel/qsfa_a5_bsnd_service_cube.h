// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
// Ascend 950 BSND QSFA. One AIC and two AIVs share the local query heads.
#pragma once
#include "kernel_operator.h"

#if __has_include("../../common/matmul.h")
#include "../../common/matmul.h"
#include "../../common/CopyInL1.h"
#include "../../common/FixpipeOut.h"
#else
#include "../../common/op_kernel/matmul.h"
#include "../../common/op_kernel/CopyInL1.h"
#include "../../common/op_kernel/FixpipeOut.h"
#endif

namespace qsfa_a5_bsnd {
using namespace AscendC;
constexpr int Heads = 32, HalfHeads = 16, KTile = 128, TopK = 2048;
constexpr int KeyDim = 576, ValueDim = 512, RecordBytes = 656, RawPitch = 672;
using BF = bfloat16_t;

// All offsets are bytes, shared with Fixpipe's split-M destination on both AIVs.
struct Ub {
    static constexpr int Score = 0;
    static constexpr int PV = Score + 2 * HalfHeads * KTile * 4;
    static constexpr int Acc = PV + HalfHeads * ValueDim * 4;
    static constexpr int Out = Acc + HalfHeads * ValueDim * 4;
    static constexpr int Prob = Out + HalfHeads * ValueDim * 2;
    static constexpr int Id = Prob + 2 * HalfHeads * KTile * 2;
    static constexpr int Bias = Id + TopK * 4;
    static constexpr int Raw = Bias + TopK * 4;
    static constexpr int Pack = Raw + 2 * 64 * RawPitch;
    static constexpr int Stats = Pack + 2 * 17 * KeyDim * 2;
    static constexpr int Sink = Stats + 1024;
    static constexpr int End = Sink + HalfHeads * sizeof(float);
};
static_assert(Ub::End <= 256 * 1024, "AIV UB capacity");
constexpr int KvBytes = KTile * KeyDim * 2;
constexpr int QL1 = 3 * KvBytes, PL1 = QL1 + Heads * KeyDim * 2;
static_assert(PL1 + 2 * Heads * KTile * 2 <= 512 * 1024, "AIC L1 capacity");
constexpr int PL0A = Heads * KeyDim * 2;
static_assert(PL0A + Heads * KTile * 2 <= 64 * 1024, "resident Q and P in L0A");

template <class T, TPosition Position = TPosition::VECIN> __aicore__ inline LocalTensor<T> Local(int byte, int count) {
    return LocalTensor<T>(Position, byte, count);
}
template <class T> __aicore__ inline __ubuf__ T *UbPtr(int byte) {
    return reinterpret_cast<__ubuf__ T *>(Local<T>(byte, 1).GetPhyAddr());
}
template <class T> __aicore__ inline GlobalTensor<T> Global(GM_ADDR p) {
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return t;
}
template <HardEvent E> __aicore__ inline void Fence(int id) {
    SetFlag<E>(id);
    WaitFlag<E>(id);
}
// Mode-4 events are directional. Reserve one ID per physical slot in both directions.
enum Signal { KvSlot = 0, ScoreSlot = 3, ProbSlot = 5, ValueSlot = 7, CountReady = 8, RowDone = 9 };
template <pipe_t Pipe> __aicore__ inline void Send(int id) {
    CrossCoreSetFlag<4, Pipe>(id);
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<4, Pipe>(id + 16);
    }
}
template <pipe_t Pipe> __aicore__ inline void Receive(int id) {
    CrossCoreWaitFlag<4, Pipe>(id);
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<4, Pipe>(id + 16);
    }
}

// Local hardware buffer ownership. A producer releases a bank on its own pipe;
// the next consumer acquires it on its own pipe without fencing unrelated banks.
template <pipe_t Pipe> __aicore__ inline void Acquire(int id) { get_buf(Pipe, id, false); }
template <pipe_t Pipe> __aicore__ inline void Release(int id) { rls_buf(Pipe, id, false); }

// Preload five independently laid-out K-panels. Each L0A panel has its own M stride.
template <int HeadTile = Heads>
__aicore__ inline void LoadQ(GlobalTensor<BF> gm, int row, int queryHeads = Heads) {
    auto l1 = Local<BF, TPosition::A1>(QL1, HeadTile * KeyDim);
    CopyToL1Nd2Nz(l1, gm[static_cast<int64_t>(row) * queryHeads * KeyDim], queryHeads, KeyDim, KeyDim);
    Fence<HardEvent::MTE2_MTE1>(0);
    // The preceding query drains its readers at the row boundary.
    fa_base_matmul::MMParam p{HeadTile, KTile, KeyDim, false, true};
#pragma unroll
    for (int panel = 0; panel < 5; ++panel) {
        const int k = panel == 4 ? 64 : 128;
        auto l0 = Local<BF, TPosition::A2>(panel * HeadTile * 128 * 2, HeadTile * k);
        fa_base_matmul::LoadDataToL0A(l0, l1, p, panel * HeadTile * 128, k, HeadTile);
    }
}

template <int HeadTile = Heads>
__aicore__ inline void FixTile(LocalTensor<float> src, int dest, int cols, int queryHeads = Heads) {
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp{};
    fp.mSize = queryHeads;
    fp.nSize = cols;
    fp.srcStride = HeadTile;
    fp.dstStride = cols;
    fp.dualDstCtl = 1;
    fp.params.ndNum = 1;
    auto dst = Local<float>(dest, queryHeads / 2 * cols);
    Fixpipe<float, float, PFA_CFG_ROW_MAJOR_UB>(dst, src, fp);
}

template <bool QK, int HeadTile = Heads> __aicore__ inline void MatmulTile(int tile, int queryHeads = Heads) {
    constexpr int panels = QK ? 5 : 4;
    auto kv = Local<BF, TPosition::A1>((tile % 3) * KvBytes, KTile * KeyDim);
    auto p0 = Local<BF, TPosition::A2>(PL0A, HeadTile * KTile);
    fa_base_matmul::MMParam shape{HeadTile, QK ? KTile : ValueDim, QK ? KeyDim : KTile, false, QK};
    auto c = Local<float, TPosition::CO1>(QK ? 0 : HeadTile * KTile * 4, HeadTile * (QK ? KTile : ValueDim));
    if constexpr (QK) {
        Receive<PIPE_MTE1>(KvSlot + tile % 3);
    } else {
        Receive<PIPE_MTE1>(ProbSlot + (tile & 1));
    }
    Acquire<PIPE_M>(QK ? 2 : 3);
#pragma unroll
    for (int panel = 0; panel < panels; ++panel) {
        const int k = QK && panel == 4 ? 64 : 128;
        const int bank = panel & 1;
        auto b = Local<BF, TPosition::B2>(bank * 32768, KTile * 128);
        Acquire<PIPE_MTE1>(bank);
        if (!QK && panel == 0) {
            // Matmul has consumed the previous P operand before MTE1 installs this tile.
            auto prob = Local<BF, TPosition::A1>(PL1 + (tile & 1) * HeadTile * KTile * 2, HeadTile * KTile);
            Acquire<PIPE_MTE1>(4);
            fa_base_matmul::LoadDataToL0A(p0, prob, shape, 0, KTile, HeadTile);
            Release<PIPE_MTE1>(4);
            Send<PIPE_MTE1>(ProbSlot + (tile & 1));
        }
        fa_base_matmul::LoadDataToL0B(b, kv, shape, panel * KTile * 128, k, 128);
        if (!QK && panel == panels - 1) {
            Send<PIPE_MTE1>(KvSlot + tile % 3);
        }
        Release<PIPE_MTE1>(bank);
        Acquire<PIPE_M>(bank);
        if (!QK && panel == 0)
            Acquire<PIPE_M>(4);
        auto a = QK ? Local<BF, TPosition::A2>(panel * HeadTile * 128 * 2, HeadTile * k) : p0;
        auto cc = QK ? c : c[panel * HeadTile * 128];
        MmadParams mm{};
        mm.m = queryHeads;
        mm.n = 128;
        mm.k = k;
        mm.cmatrixInitVal = (!QK || panel == 0);
        Mmad(cc, a, b, mm);
        Release<PIPE_M>(bank);
        if (!QK && panel == panels - 1)
            Release<PIPE_M>(4);
    }
    Release<PIPE_M>(QK ? 2 : 3);
    Acquire<PIPE_FIX>(QK ? 2 : 3);
    Receive<PIPE_FIX>(QK ? ScoreSlot + (tile & 1) : ValueSlot);
    FixTile<HeadTile>(c, QK ? Ub::Score + (tile & 1) * HalfHeads * KTile * 4 : Ub::PV,
                      QK ? KTile : ValueDim, queryHeads);
    Release<PIPE_FIX>(QK ? 2 : 3);
    Send<PIPE_FIX>(QK ? ScoreSlot + (tile & 1) : ValueSlot);
}
} // namespace qsfa_a5_bsnd
