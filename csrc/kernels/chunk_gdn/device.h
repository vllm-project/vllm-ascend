// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "catlass/gemm/tile/atlasa2/copy_gm_to_l1.hpp"
#include "catlass/gemm/tile/atlasa2/copy_l1_to_l0a.hpp"
#include "catlass/gemm/tile/atlasa2/copy_l1_to_l0b.hpp"
#include "params.h"

namespace chunk_gdn {
using namespace AscendC;
constexpr FixpipeConfig kRowMajor{CO2Layout::ROW_MAJOR, false};
template <HardEvent E> __aicore__ inline void Fence(event_t id = static_cast<event_t>(7)) {
    SetFlag<E>(id);
    WaitFlag<E>(id);
}
template <typename T> __aicore__ inline GlobalTensor<T> Global(GM_ADDR base, int64_t offset = 0) {
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base + offset));
    return t;
}
// Enqueue-only variants: the caller owns producer/consumer fences. In particular,
// a source UB buffer must remain live until MTE3 has finished reading it.
template <typename T> __aicore__ inline void ReadAsync(LocalTensor<T> dst, GlobalTensor<T> src,
                                                    int rows, int cols, int pitch) {
    if (pitch == cols && cols * sizeof(T) % 32 == 0 &&
        reinterpret_cast<uint64_t>(src.GetPhyAddr()) % 32 == 0) {
        DataCopy(dst, src, rows * cols);
    } else {
        DataCopyExtParams p{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)),
                           static_cast<uint32_t>((pitch - cols) * sizeof(T)), 0, 0};
        DataCopyPad(dst, src, p, DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
}
template <typename T> __aicore__ inline void WriteAsync(GlobalTensor<T> dst, LocalTensor<T> src,
                                                     int rows, int cols, int pitch) {
    if (pitch == cols && cols * sizeof(T) % 32 == 0 &&
        reinterpret_cast<uint64_t>(dst.GetPhyAddr()) % 32 == 0) {
        DataCopy(dst, src, rows * cols);
    } else {
        DataCopyExtParams p{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)), 0,
                           static_cast<uint32_t>((pitch - cols) * sizeof(T)), 0};
        DataCopyPad(dst, src, p);
    }
}
template <typename T> __aicore__ inline void Read(LocalTensor<T> dst, GlobalTensor<T> src,
                                               int rows, int cols, int pitch) {
    Fence<HardEvent::V_MTE2>();
    ReadAsync(dst, src, rows, cols, pitch);
    Fence<HardEvent::MTE2_V>();
}
template <typename T> __aicore__ inline void Write(GlobalTensor<T> dst, LocalTensor<T> src,
                                                int rows, int cols, int pitch) {
    Fence<HardEvent::V_MTE3>();
    WriteAsync(dst, src, rows, cols, pitch);
    Fence<HardEvent::MTE3_V>();
}
template <typename T, int M, int N>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, int pitch = N,
                            int rows = M, int cols = N, bool clear = true) {
    Nd2NzParams p{1, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols), 0,
                 static_cast<uint16_t>(pitch), M, 1, 0};
    if (clear && (rows != M || cols != N)) {
        InitConstValue(dst, {1, static_cast<uint16_t>(M * N * sizeof(T) / 32), 0, 0});
        PipeBarrier<PIPE_MTE2>();
    }
    DataCopy(dst, src, p);
}
template <typename T, int M, int N, bool Transpose, bool IsA>
__aicore__ inline void ToL0(LocalTensor<T> dst, LocalTensor<T> src) {
    using In = std::conditional_t<Transpose, Catlass::layout::nZ, Catlass::layout::zN>;
    using Out = std::conditional_t<IsA, Catlass::layout::zZ, Catlass::layout::nZ>;
    using Pos = std::conditional_t<IsA, Catlass::Arch::PositionL0A, Catlass::Arch::PositionL0B>;
    auto input = tla::MakeTensor(src, tla::MakeLayout<T, In>(M, N), Catlass::Arch::PositionL1{});
    auto output = tla::MakeTensor(dst, tla::MakeLayout<T, Out>(M, N), Pos{});
    Catlass::Gemm::Tile::TileCopyTla<Catlass::Arch::AtlasA2, decltype(input), decltype(output)>{}(output, input);
}
template <typename T, int M, int N, int K, bool TA = false, bool TB = false>
__aicore__ inline void Gemm(LocalTensor<T> a, LocalTensor<T> b, LocalTensor<float> c,
                           TBuf<TPosition::A2>& la, TBuf<TPosition::B2>& lb) {
    Fence<HardEvent::MTE2_MTE1>();
    Fence<HardEvent::M_MTE1>();
    ToL0<T, M, K, TA, true>(la.Get<T>(), a);
    ToL0<T, K, N, TB, false>(lb.Get<T>(), b);
    Fence<HardEvent::MTE1_M>();
    MmadParams p;
    p.m = M; p.n = N; p.k = K; p.cmatrixInitVal = true; p.cmatrixSource = false;
    Mmad(c, la.Get<T>(), lb.Get<T>(), p);
    Fence<HardEvent::M_FIX>();
}
template <typename T, int M, int N>
__aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<float> src, int pitch = N) {
    FixpipeParamsV220 p;
    p.nSize = N; p.mSize = M; p.srcStride = M; p.dstStride = pitch;
    p.quantPre = std::is_same_v<T, float> ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
    Fixpipe<T, float, kRowMajor>(dst, src, p);
}
// Broadcast each row scale through vector repeat strides, without scalar extraction.
template <int Columns, bool Subtract = false>
__aicore__ inline void Rows(LocalTensor<float> x, LocalTensor<float> values, LocalTensor<float> tmp, int rows) {
    Brcb(tmp, values, rows / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    for (int col = 0; col < Columns; col += 64) {
        if constexpr (Subtract) Sub(x[col], x[col], tmp, 64, rows, {1, 1, 0, Columns / 8, Columns / 8, 1});
        else Mul(x[col], x[col], tmp, 64, rows, {1, 1, 0, Columns / 8, Columns / 8, 1});
    }
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void Normalize(LocalTensor<float> x, LocalTensor<float> tmp, LocalTensor<float> row,
                                int rows, float factor = 1.0f) {
    Mul(tmp, x, x, rows * DIM);
    PipeBarrier<PIPE_V>();
    Add(tmp, tmp, tmp[64], 64, rows, {1, 1, 1, 16, 16, 16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(row, tmp, 64, rows, 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Muls(row, row, factor, rows);
    PipeBarrier<PIPE_V>();
    Adds(row, row, 1e-6f, rows);
    PipeBarrier<PIPE_V>();
    // Match the A3 FLA Prepare epilogue before rounding Q and K to BF16.
    if (factor == 1.0f) {
        Sqrt(row, row, rows);
        Duplicate(tmp, 1.0f, rows);
        PipeBarrier<PIPE_V>();
        Div(row, tmp, row, rows);
        PipeBarrier<PIPE_V>();
        Rows<DIM>(x, row, tmp, rows);
        return;
    }
    // Keep the reciprocal-square-root refinement used by the validated backend.
    DataCopy(tmp, row, 32);
    Rsqrt(row, row, rows);
    PipeBarrier<PIPE_V>();
    Mul(tmp[64], row, row, rows);
    PipeBarrier<PIPE_V>();
    Mul(tmp[64], tmp[64], tmp, rows);
    PipeBarrier<PIPE_V>();
    Muls(tmp[64], tmp[64], -0.5f, rows);
    PipeBarrier<PIPE_V>();
    Adds(tmp[64], tmp[64], 1.5f, rows);
    PipeBarrier<PIPE_V>();
    Mul(row, row, tmp[64], rows);
    PipeBarrier<PIPE_V>();
    Rows<DIM>(x, row, tmp, rows);
}
}  // namespace chunk_gdn
