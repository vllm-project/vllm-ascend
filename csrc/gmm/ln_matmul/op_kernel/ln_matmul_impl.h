// SPDX-License-Identifier: Apache-2.0
/*!
 * \file ln_matmul_impl.h
 * \brief LNMatmul kernel: 向量侧手写 LayerNorm(AIV) + cube 侧 MatMul(AIC)
 *
 * y = LayerNorm(x; gamma, beta) @ weight^T (+ bias)。
 * M 方向按 chunks 分块流水: 每块 AIV 算 LN 写入用户 workspace [M, K] (xType) ->
 * SyncAll 屏障 -> 异步 IterateAll 投递该块 matmul tiles, 与下一块 LN 重叠;
 * 末块末 tile 同步收尾。chunks=1 时等价整块串行。
 * LayerNorm 高阶 API 不支持 bf16, 故向量侧手写 fp32 reduce。
 */
#ifndef LN_MATMUL_IMPL_H
#define LN_MATMUL_IMPL_H

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace NsLNMatmul {
using namespace AscendC;
using namespace matmul;

constexpr float LN_EPS = 1e-5f;
// LN 最大批处理行数(K<=1280 用 8 行, 否则 4 行, 双缓冲 ping-pong, UB <= 192KB)
constexpr int32_t LN_MAX_ROWS = 8;

// xType: 输入/输出数据类型; CType: LN 内部 fp32 累加类型;
// TransposeW: weight 是否转置(编译期常量, 由 TilingKey 选择)
template <typename xType, typename cType, bool TransposeW>
class LNMatmulImpl {
public:
    using AType = MatmulType<TPosition::GM, CubeFormat::ND, xType, false>;
    using BType = MatmulType<TPosition::GM, CubeFormat::ND, xType, TransposeW>;
    using CTypeMm = MatmulType<TPosition::GM, CubeFormat::ND, xType>;
    using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, cType>;

    static constexpr MatmulConfig LN_MM_CFG = GetMDLConfig(
        false, false, 0, false, false, false, true, true, true, false, false, true, false);
    Matmul<AType, BType, CTypeMm, BiasType, LN_MM_CFG> mm;
    TPipe pipe;

    __aicore__ inline LNMatmulImpl() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR gamma, GM_ADDR beta,
                                GM_ADDR y, GM_ADDR userWs, const optiling::LNMatmulTilingData* tilingData)
    {
        m_ = static_cast<uint64_t>(tilingData->mmTiling.M);
        k_ = static_cast<uint64_t>(tilingData->mmTiling.Ka);
        n_ = static_cast<uint64_t>(tilingData->mmTiling.N);
        hasBias_ = (tilingData->hasBias == 1U);
        chunks_ = tilingData->chunks;
        chunkRows_ = tilingData->chunkRows;
        invK_ = tilingData->invK;
        singleCoreM_ = static_cast<uint64_t>(tilingData->mmTiling.singleCoreM);
        singleCoreN_ = static_cast<uint64_t>(tilingData->mmTiling.singleCoreN);

        xGm_.SetGlobalBuffer((__gm__ xType*)x, m_ * k_);
        wGm_.SetGlobalBuffer((__gm__ xType*)weight, n_ * k_);
        if (hasBias_) {
            biasGm_.SetGlobalBuffer((__gm__ cType*)bias, n_);
        }
        gammaGm_.SetGlobalBuffer((__gm__ xType*)gamma, k_);
        betaGm_.SetGlobalBuffer((__gm__ xType*)beta, k_);
        yGm_.SetGlobalBuffer((__gm__ xType*)y, m_ * n_);
        lnGm_.SetGlobalBuffer((__gm__ xType*)userWs, m_ * k_);  // [M,K] xType LN 中间结果

        const uint32_t kCnt = static_cast<uint32_t>(k_);
        rowsPerBatch_ = (k_ <= 1280U) ? 8 : 4;
        const uint32_t rCnt = static_cast<uint32_t>(rowsPerBatch_);
        // xIn/lnOut 双缓冲, xFp 仅 PIPE_V 内使用故单缓冲
        pipe.InitBuffer(xInBuf_, 2U * rCnt * kCnt * sizeof(xType));
        pipe.InitBuffer(xFpBuf_, rCnt * kCnt * sizeof(cType));
        pipe.InitBuffer(lnOutBuf_, 2U * rCnt * kCnt * sizeof(xType));
        // 每行独立 x^2 行缓冲 + 64 lane 折叠累加器
        pipe.InitBuffer(sqBuf_, rCnt * kCnt * sizeof(cType));
        pipe.InitBuffer(gFpBuf_, kCnt * sizeof(cType));
        pipe.InitBuffer(bFpBuf_, kCnt * sizeof(cType));
        pipe.InitBuffer(redTmpBuf_, rCnt * 64U * sizeof(cType));
        // 向量统计槽(每行 8 lane, 32B 对齐): sum at r*8, sq at R*8+r*8, tmp at 2R*8+r*8
        pipe.InitBuffer(scalarBuf_, static_cast<uint32_t>((3 * rowsPerBatch_ + 8) * 8) * sizeof(cType));
    }

    __aicore__ inline void Process()
    {
        // 混合核分离模式: AIC 在 REGIST_MATMUL_OBJ 内进入 KFC server 循环, 后续代码仅 AIV 执行。
        // 按 M 分 chunk: AIV 算完 chunk c 的 LN -> AIV 全核硬同步 -> 用异步 IterateAll<false>
        // 向 AIC 投递该 chunk 的 matmul tiles(不等待) -> 继续下一 chunk 的 LN, 与 AIC 计算重叠。
        if ASCEND_IS_AIV {
            const uint32_t aivNum = 2U * static_cast<uint32_t>(GetBlockNum());
            const int64_t mAll = static_cast<int64_t>(m_);
            for (uint32_t c = 0; c < chunks_; ++c) {
                const int64_t cStart = static_cast<int64_t>(c) * static_cast<int64_t>(chunkRows_);
                if (cStart >= mAll) {
                    break;
                }
                int64_t cEnd = cStart + static_cast<int64_t>(chunkRows_);
                cEnd = cEnd < mAll ? cEnd : mAll;
                const int64_t cRows = cEnd - cStart;
                const int64_t rowsPerCore = (cRows + static_cast<int64_t>(aivNum) - 1) / static_cast<int64_t>(aivNum);
                const int64_t rowStart = cStart + static_cast<int64_t>(GetBlockIdx()) * rowsPerCore;
                int64_t rowEnd = rowStart + rowsPerCore;
                rowEnd = rowEnd < cEnd ? rowEnd : cEnd;
                if (rowStart < rowEnd) {
                    LayerNormRange(rowStart, rowEnd);
                }
                const bool isLastChunk = (cEnd == mAll);
                SyncAll<true>();
                PostChunkTiles(cStart, cEnd, isLastChunk);
            }
            mm.End();
        }
    }

private:
    // 阶段2: AIV 侧 KFC client 驱动 AIC, 每个 AIV 逻辑核负责 chunk 内 tiling 切分的一个 tile。
    // lastSync=true 时最后一个 tile 用同步 IterateAll, 等待 fixpipe 完成后返回(收尾 drain)。
    __aicore__ inline void PostChunkTiles(int64_t cStart, int64_t cEnd, bool lastChunk)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t numAic = static_cast<uint32_t>(GetBlockNum());
        const uint64_t cRows = static_cast<uint64_t>(cEnd - cStart);
        const uint32_t mBlocks = static_cast<uint32_t>((cRows + singleCoreM_ - 1) / singleCoreM_);
        const uint32_t nBlocks = static_cast<uint32_t>((n_ + singleCoreN_ - 1) / singleCoreN_);
        const uint32_t totalTiles = mBlocks * nBlocks;
        // AIC i 服务 AIV 2i/2i+1: 按 tile 交错分配到不同 AIC, 避免 tile 数<48 时堆在前几个 AIC
        const uint32_t tileStart = (blockIdx % 2U) * numAic + blockIdx / 2U;
        const uint32_t tileStep = 2U * numAic;
        for (uint32_t tileIdx = tileStart; tileIdx < totalTiles; tileIdx += tileStep) {
            const uint32_t mIdx = tileIdx % mBlocks;
            const uint32_t nIdx = tileIdx / mBlocks;
            const uint64_t rowBase = static_cast<uint64_t>(cStart) + static_cast<uint64_t>(mIdx) * singleCoreM_;
            const uint64_t offA = rowBase * k_;
            const uint64_t offB = TransposeW ? static_cast<uint64_t>(nIdx) * singleCoreN_ * k_
                                             : static_cast<uint64_t>(nIdx) * singleCoreN_;
            const uint64_t offBias = static_cast<uint64_t>(nIdx) * singleCoreN_;
            const uint64_t offC = rowBase * n_ + offBias;

            int32_t tailM = static_cast<int32_t>(static_cast<uint64_t>(cEnd) - rowBase);
            int32_t tailN = static_cast<int32_t>(n_ - static_cast<uint64_t>(nIdx) * singleCoreN_);
            tailM = tailM < static_cast<int32_t>(singleCoreM_) ? tailM : static_cast<int32_t>(singleCoreM_);
            tailN = tailN < static_cast<int32_t>(singleCoreN_) ? tailN : static_cast<int32_t>(singleCoreN_);

            mm.SetTensorA(lnGm_[offA], false);
            mm.SetTensorB(wGm_[offB], TransposeW);
            if (hasBias_) {
                mm.SetBias(biasGm_[offBias]);
            }
            mm.SetTail(tailM, tailN);
            const bool sync = lastChunk && (tileIdx + tileStep >= totalTiles);
            if (sync) {
                mm.template IterateAll<true>(yGm_[offC]);
            } else {
                mm.template IterateAll<false>(yGm_[offC]);
            }
        }
    }

    // 阶段1: 批量 LayerNorm(双缓冲 ping-pong), 结果写 lnGm_ [rowStart, rowEnd)
    __aicore__ inline void LayerNormRange(int64_t rowStart, int64_t rowEnd)
    {
        const int32_t k32 = static_cast<int32_t>(k_);
        const DataCopyPadExtParams<xType> padIn{false, 0, 0, 0};
        LocalTensor<xType> xInAll = xInBuf_.Get<xType>();
        LocalTensor<cType> gFp = gFpBuf_.Get<cType>();
        LocalTensor<cType> bFp = bFpBuf_.Get<cType>();

        // gamma/beta 循环外一次性加载 + 转 fp32
        if constexpr (std::is_same<xType, cType>::value) {
            DataCopyExtParams cpK{1, static_cast<uint32_t>(k_ * sizeof(cType)), 0, 0, 0};
            DataCopyPad(gFp, gammaGm_, cpK, padIn);
            DataCopyPad(bFp, betaGm_, cpK, padIn);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
        } else {
            DataCopyExtParams cpK{1, static_cast<uint32_t>(k_ * sizeof(xType)), 0, 0, 0};
            DataCopyPad(xInAll, gammaGm_, cpK, padIn);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(gFp, xInAll, RoundMode::CAST_NONE, k32);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            DataCopyPad(xInAll, betaGm_, cpK, padIn);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(bFp, xInAll, RoundMode::CAST_NONE, k32);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<cType> sq = sqBuf_.Get<cType>();
        LocalTensor<cType> redTmp = redTmpBuf_.Get<cType>();
        LocalTensor<cType> scalar = scalarBuf_.Get<cType>();
        const int32_t rpb = rowsPerBatch_;

        const int64_t totalRows = rowEnd - rowStart;
        const int64_t nBatches = (totalRows + rpb - 1) / rpb;
        cType means[LN_MAX_ROWS];
        cType rstds[LN_MAX_ROWS];

        // 初始释放两个 slot
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        // 预加载 batch 0
        {
            const int64_t cur0 = totalRows < rpb ? totalRows : rpb;
            DataCopyExtParams cp0{1, static_cast<uint32_t>(cur0 * k_ * sizeof(xType)), 0, 0, 0};
            WaitFlag<HardEvent::V_MTE2>(0);
            DataCopyPad(xInAll, xGm_[rowStart * k_], cp0, padIn);
            SetFlag<HardEvent::MTE2_V>(0);
        }

        for (int64_t b = 0; b < nBatches; ++b) {
            const int buf = static_cast<int>(b & 1);
            const int nbuf = 1 - buf;
            const int64_t r0 = rowStart + b * rpb;
            int64_t cur = rowEnd - r0;
            cur = cur < rpb ? cur : rpb;
            const int32_t cnt = static_cast<int32_t>(cur) * k32;

            if (b + 1 < nBatches) {
                const int64_t rNext = r0 + rpb;
                int64_t curNext = rowEnd - rNext;
                curNext = curNext < rpb ? curNext : rpb;
                DataCopyExtParams cpN{1, static_cast<uint32_t>(curNext * k_ * sizeof(xType)), 0, 0, 0};
                WaitFlag<HardEvent::V_MTE2>(nbuf);
                DataCopyPad(xInAll[nbuf * rpb * k32], xGm_[rNext * k_], cpN, padIn);
                SetFlag<HardEvent::MTE2_V>(nbuf);
            }

            WaitFlag<HardEvent::MTE2_V>(buf);
            LocalTensor<xType> xin = xInAll[buf * rpb * k32];
            LocalTensor<cType> xfp = xFpBuf_.Get<cType>();
            if constexpr (std::is_same<xType, cType>::value) {
                DataCopy(xfp, xin, cnt);
            } else {
                Cast(xfp, xin, RoundMode::CAST_NONE, cnt);
            }
            SetFlag<HardEvent::V_MTE2>(buf);
            PipeBarrier<PIPE_V>();

            // 每行 sum / sum-of-squares: Add 折叠到 64 lane + ReduceRepeat(vcadd) 归约,
            // 统计量在向量 pipe 高维切分跨行一次发射, 仅一次 V_S 回读 mean/rstd。
            // 要求 K 为 64 的倍数且 K >= 128 (host tiling 已校验)
            const int32_t nBlk = k32 >> 6;
            const BinaryRepeatParams foldParams{1, 1, 1, 0, 8, 0};
            const BinaryRepeatParams initParams{1, 1, 1, 0, 1, 8};
            for (int r = 0; r < cur; ++r) {
                LocalTensor<cType> row = xfp[r * k32];
                Mul(sq[r * k32], row, row, k32);
                Add(redTmp[r * 64], row, row[64], 64, 1, initParams);
            }
            PipeBarrier<PIPE_V>();
            for (int r = 0; r < cur; ++r) {
                LocalTensor<cType> row = xfp[r * k32];
                Add(sq[r * k32], sq[r * k32][64], sq[r * k32], 64, nBlk - 1, foldParams);
                Add(redTmp[r * 64], row[128], redTmp[r * 64], 64, nBlk - 2, foldParams);
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<cType> sumVec = scalar;
            LocalTensor<cType> sqVec = scalar[rpb * 8];
            LocalTensor<cType> tmpVec = scalar[2 * rpb * 8];
            for (int r = 0; r < cur; ++r) {
                ReduceRepeat<ReduceType::SUM>(sumVec[r * 8], redTmp[r * 64], 64, 1, 1, 1, 8);
                ReduceRepeat<ReduceType::SUM>(sqVec[r * 8], sq[r * k32], 64, 1, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            const UnaryRepeatParams up{1, 1, 1, 1};
            const BinaryRepeatParams bp{1, 1, 1, 1, 1, 1};
            Muls(sumVec, sumVec, invK_, 8, cur, up);
            Muls(sqVec, sqVec, invK_, 8, cur, up);
            PipeBarrier<PIPE_V>();
            Mul(tmpVec, sumVec, sumVec, 8, cur, bp);
            PipeBarrier<PIPE_V>();
            Sub(sqVec, sqVec, tmpVec, 8, cur, bp);
            PipeBarrier<PIPE_V>();
            Maxs(sqVec, sqVec, 0.0f, 8, cur, up);
            Adds(sqVec, sqVec, LN_EPS, 8, cur, up);
            PipeBarrier<PIPE_V>();
            Sqrt(sqVec, sqVec, 8, cur, up);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            for (int r = 0; r < cur; ++r) {
                means[r] = sumVec[r * 8].GetValue(0);
                rstds[r] = 1.0f / sqVec[r * 8].GetValue(0);
            }

            // 归一化: (x - mean) * rstd * gamma + beta, 分阶段跨行批量发射
            for (int r = 0; r < cur; ++r) {
                Adds(xfp[r * k32], xfp[r * k32], -means[r], k32);
            }
            PipeBarrier<PIPE_V>();
            for (int r = 0; r < cur; ++r) {
                Muls(xfp[r * k32], xfp[r * k32], rstds[r], k32);
            }
            PipeBarrier<PIPE_V>();
            for (int r = 0; r < cur; ++r) {
                Mul(xfp[r * k32], xfp[r * k32], gFp, k32);
            }
            PipeBarrier<PIPE_V>();
            for (int r = 0; r < cur; ++r) {
                Add(xfp[r * k32], xfp[r * k32], bFp, k32);
            }
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(buf);
            LocalTensor<xType> lno = lnOutBuf_.Get<xType>()[buf * rpb * k32];
            if constexpr (std::is_same<xType, cType>::value) {
                DataCopy(lno, xfp, cnt);
            } else {
                Cast(lno, xfp, RoundMode::CAST_RINT, cnt);
            }
            SetFlag<HardEvent::V_MTE3>(buf);
            WaitFlag<HardEvent::V_MTE3>(buf);
            DataCopyExtParams cpOut{1, static_cast<uint32_t>(cnt * sizeof(xType)), 0, 0, 0};
            DataCopyPad(lnGm_[r0 * k_], lno, cpOut);
            SetFlag<HardEvent::MTE3_V>(buf);
        }

        // 收尾: 等 MTE3 写完、消费剩余释放标志
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
    }

private:
    TBuf<TPosition::VECCALC> xInBuf_;    // xType 批输入(双缓冲)
    TBuf<TPosition::VECCALC> xFpBuf_;    // cType fp32 x 批(双缓冲)
    TBuf<TPosition::VECCALC> lnOutBuf_;  // xType LN 输出批(双缓冲)
    TBuf<TPosition::VECCALC> sqBuf_;     // cType x^2 行
    TBuf<TPosition::VECCALC> gFpBuf_;    // cType gamma 行
    TBuf<TPosition::VECCALC> bFpBuf_;    // cType beta 行
    TBuf<TPosition::VECCALC> redTmpBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;

    GlobalTensor<xType> xGm_;
    GlobalTensor<xType> wGm_;
    GlobalTensor<cType> biasGm_;
    GlobalTensor<xType> gammaGm_;
    GlobalTensor<xType> betaGm_;
    GlobalTensor<xType> yGm_;
    GlobalTensor<xType> lnGm_;

    uint64_t m_ = 0;
    uint64_t k_ = 0;
    uint64_t n_ = 0;
    uint64_t chunks_ = 1;
    uint64_t chunkRows_ = 0;
    uint64_t singleCoreM_ = 0;
    uint64_t singleCoreN_ = 0;
    float invK_ = 1.0f;
    bool hasBias_ = false;
    int32_t rowsPerBatch_ = 4;
};

}  // namespace NsLNMatmul
#endif  // LN_MATMUL_IMPL_H
