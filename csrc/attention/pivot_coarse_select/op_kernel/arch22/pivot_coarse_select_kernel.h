/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/*!
 * \file pivot_coarse_select_kernel.h
 * \brief
 */

#ifndef PIVOT_COARSE_SELECT_KERNEL_H
#define PIVOT_COARSE_SELECT_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../pivot_coarse_select_common.h"
#include "pivot_coarse_select_service_vector.h"
#include "pivot_coarse_select_service_cube.h"

namespace PivotCoarseSelectKernelImpl {
using namespace PivotCoarseSelectCommon;
using namespace PivotCoarseSelectVec;
using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用TempLoopInfo临时存放B、N、S1轴相关的信息；同时减少重复计算
struct TempLoopInfo {
    uint32_t bN2Idx = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t gS1Idx = 0U;
    uint32_t gS1LoopEnd = 0U;      // gS1方向循环的结束Idx
    uint32_t s2LoopEnd = 0U;       // S2方向循环的结束Idx
    uint32_t actS1Size = 1ULL;     // 当前Batch循环处理的S1轴的实际大小
    uint32_t actS2Size = 0ULL;
    bool curActSeqLenIsZero = false;
    bool needDealActS1LessThanS1 = false; // S1的实际长度小于shape的S1长度时，是否需要清理输出
    uint32_t actMBaseSize = 0U;    // m轴(gS1)方向实际大小
    uint32_t mBasicSizeTail = 0U;  // gS1方向循环的尾基本块大小
    uint32_t s2BasicSizeTail = 0U; // S2方向循环的尾基本块大小
};

template <typename LIT>
class PivotCoarseSelectKernel {
public:
    __aicore__ inline PivotCoarseSelectKernel(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *weights,
                                __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
                                __gm__ uint8_t *blockTable, __gm__ uint8_t *sparseIndices, __gm__ uint8_t *sparseValues,
                                __gm__ uint8_t *workspace, const PivotCoarseSelectTilingData *__restrict tiling, TPipe *tPipe,
                                __gm__ const PivotGroup *pivotGroups = nullptr,
                                __gm__ const uint32_t *sharedPairs = nullptr);
    __aicore__ inline void Process();

    // =================================类型定义区=================================
    static constexpr bool DT_W_FLAG = LIT::weightsTypeFlag;
    using Q_T = typename LIT::queryType;
    using K_T = typename LIT::keyType;
    using OUT_T = typename LIT::outputType;
    static constexpr bool PAGE_ATTENTION = LIT::pageAttention;
    static constexpr LI_LAYOUT LAYOUT_T = LIT::layout;
    static constexpr LI_LAYOUT K_LAYOUT_T = LIT::keyLayout;
    // 编译期条件选择模板第二个参数的类型，直接声明W_T
    // 第一个模板参数：固定为Q_T；第二个模板参数：编译期选float/void
    using W_T = typename PivotCoarseSelectTypeTraits<Q_T,
                                                typename std::conditional<DT_W_FLAG, float, void>::type>::weightsType;

    using MM1_OUT_T = float;

    PivotCoarseSelectServiceCube<LIT> matmulService;
    PivotCoarseSelectServiceVector<LIT> vectorService;

    // =================================常量区=================================
    static constexpr uint32_t SYNC_C1_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_C1_FLAG = 5;

    static constexpr uint32_t M_BASE_SIZE = 512;
    static constexpr uint32_t S2_BASE_SIZE = 512;
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t K_HEAD_NUM = 1;
    static constexpr uint32_t GM_ALIGN_BYTES = 512;
    static constexpr uint32_t SPARSE_COUNT_8K = 8192;
    static constexpr uint32_t BLOCK_CUBE_SIZE = 16;

    static constexpr int64_t LD_PREFETCH_LEN = 2;
    // for workspace double
    static constexpr uint32_t WS_DOUBLE = 2;

protected:
    TPipe *pipe = nullptr;

    // offset
    uint64_t queryCoreOffset = 0ULL;
    uint64_t keyCoreOffset = 0ULL;
    uint64_t weightsCoreOffset = 0ULL;
    uint64_t indiceOutCoreOffset = 0ULL;

    // ================================Global Buffer区=================================
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<K_T> keyGm;
    GlobalTensor<W_T> weightsGm;

    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<K_T> valueOutGm;
    GlobalTensor<int32_t> blockTableGm;

    GlobalTensor<uint32_t> actualSeqLengthsGmQ;
    GlobalTensor<uint32_t> actualSeqLengthsGm;
    // workspace
    GlobalTensor<MM1_OUT_T> mm1ResGm;  // 存放S
    GlobalTensor<float> vec1ResGm;     // 存放TopK计算中间结果
    GlobalTensor<int64_t> vec1ParamGm; // 存放LD参数信息

    // ================================类成员变量====================================
    // aic、aiv核信息
    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    uint32_t usedCoreNum = 0U;
    bool pairCoarseRows = false;
    bool splitCoarsePairs = false;
    __gm__ const uint32_t *sharedCoarsePairs = nullptr;

    PivotCoarseSelectCommon::ConstInfo constInfo{};
    TempLoopInfo tempLoopInfo{};
    PivotCoarseSelectCommon::SplitCoreInfo splitCoreInfo{};

    // ================================Init functions==================================
    __aicore__ inline void InitTilingData(const PivotCoarseSelectTilingData *__restrict tilingData);
    __aicore__ inline bool ShouldSplitCoarsePairs() const;
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths);
    // ================================Split Core================================
    __aicore__ inline void SplitCore(uint32_t curCoreIdx, uint32_t &coreNum, PivotCoarseSelectCommon::SplitCoreInfo &info);
    __aicore__ inline uint32_t GetS2BaseBlockNumOnMask(uint32_t bIdx, uint32_t s1gIdx,
                                                       uint32_t actS1Size, uint32_t actS2Size);
    __aicore__ inline uint32_t GetTotalBaseBlockNum();
    // ================================Process functions================================
    __aicore__ inline void ProcessMain();
    __aicore__ inline void ProcessCoarsePairs();
    __aicore__ inline void ProcessSplitCoarsePairs();
    __aicore__ inline void SetPairVectorInfo(PivotCoarseSelectCommon::RunInfo &info, uint32_t row,
        uint32_t s2, uint32_t length, uint32_t lane, uint32_t loop, uint32_t sharedLength);
    __aicore__ inline void SetPairRunInfo(PivotCoarseSelectCommon::RunInfo &info, uint32_t row,
        uint32_t s2, uint32_t length, uint32_t lane, uint32_t loop);
    __aicore__ inline void ProcessBaseBlock(uint32_t loop, uint64_t s2LoopIdx, PivotCoarseSelectCommon::RunInfo &runInfo);
    __aicore__ inline void ProcessDecode();
    __aicore__ inline void ProcessInvalid();
    // ================================Params Calc=====================================
    __aicore__ inline void CalcGS1LoopParams(uint32_t bN2Idx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx);
    __aicore__ inline uint32_t GetActualSeqLen(uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq,
                                               GlobalTensor<uint32_t> &actualSeqLengthsGm, uint32_t defaultSeqLen);
    __aicore__ inline void GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t &actS1Size, uint32_t &actS2Size);
    __aicore__ inline void CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx);
    __aicore__ inline void CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx, PivotCoarseSelectCommon::RunInfo &runInfo);
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start);
};

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::InitTilingData(const PivotCoarseSelectTilingData *__restrict tilingData)
{
    usedCoreNum = tilingData->usedCoreNum;
    constInfo.batchSize = tilingData->bSize;
    constInfo.qHeadNum = constInfo.gSize = tilingData->gSize;
    constInfo.kSeqSize = tilingData->s2Size;
    constInfo.qSeqSize = tilingData->s1Size;
    constInfo.attenMaskFlag = (tilingData->sparseMode == 3);
    constInfo.kCacheBlockSize = tilingData->blockSize;
    constInfo.maxBlockNumPerBatch = tilingData->maxBlockNumPerBatch;
    constInfo.sparseCount = tilingData->sparseCount;
    constInfo.preTokens = tilingData->preTokens;
    constInfo.nextTokens = tilingData->nextTokens;
    constInfo.returnValue = tilingData->returnValue;

    constInfo.outputLayout = LAYOUT_T; // 输出和输入形状一致
    if (LAYOUT_T == LI_LAYOUT::TND) {
        constInfo.isAccumSeqS1 = true;
    }
    if (K_LAYOUT_T == LI_LAYOUT::TND) {
        constInfo.isAccumSeqS2 = true;
    }

    constInfo.kHeadNum = K_HEAD_NUM;
    constInfo.headDim = HEAD_DIM;
    constInfo.s2BaseSize = S2_BASE_SIZE;
    constInfo.isSparseCountOver2K = (constInfo.sparseCount <= BASE_TOPK) ? false : true;

    // A grouped coarse request has one query per metadata row. Reserve one running list per AIV
    // and spend the remaining UB on a group of sorted key tiles.
    constInfo.batchWideMerge = LAYOUT_T == LI_LAYOUT::TND && PAGE_ATTENTION &&
        constInfo.sparseCount == SPARSE_COUNT_4K && !constInfo.returnValue && !constInfo.attenMaskFlag &&
        constInfo.batchSize == constInfo.qSeqSize;
    constInfo.s1BaseSize = constInfo.batchWideMerge ? 2 :
        (constInfo.isSparseCountOver2K ? SPARSE_COUNT_8K / constInfo.sparseCount * 2 : 8);
    constInfo.mBaseSize = constInfo.s1BaseSize * constInfo.gSize;
    constInfo.mBaseSizeAlign = PivotCoarseSelectCommon::Align(constInfo.mBaseSize, BLOCK_CUBE_SIZE);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        vectorService.InitBuffers(pipe);
    } else {
        matmulService.InitBuffers(pipe);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                        __gm__ uint8_t *actualSeqLengths)
{
    if (actualSeqLengthsQ == nullptr) {
        constInfo.actualLenQDims = 0;
    } else {
        constInfo.actualLenQDims = constInfo.batchSize;
        actualSeqLengthsGmQ.SetGlobalBuffer((__gm__ uint32_t *)actualSeqLengthsQ, constInfo.actualLenQDims);
    }
    if (actualSeqLengths == nullptr) {
        constInfo.actualLenDims = 0;
    } else {
        constInfo.actualLenDims = constInfo.batchSize;
        actualSeqLengthsGm.SetGlobalBuffer((__gm__ uint32_t *)actualSeqLengths, constInfo.actualLenDims);
    }
}

template <typename LIT>
__aicore__ inline uint32_t PivotCoarseSelectKernel<LIT>::GetActualSeqLen(uint32_t bIdx,
                                                           uint32_t actualLenDims, bool isAccumSeq,
                                                           GlobalTensor<uint32_t> &actualSeqLengthsGm,
                                                           uint32_t defaultSeqLen)
{
    if (actualLenDims == 0) {
        return defaultSeqLen;
    } else if (isAccumSeq && bIdx > 0) {
        return actualSeqLengthsGm.GetValue(bIdx) - actualSeqLengthsGm.GetValue(bIdx - 1);
    } else {
        return actualSeqLengthsGm.GetValue(bIdx);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::GetS1S2ActualSeqLen(uint32_t bIdx,
                                                         uint32_t &actS1Size, uint32_t &actS2Size)
{
    actS1Size = GetActualSeqLen(bIdx, constInfo.actualLenQDims, constInfo.isAccumSeqS1, actualSeqLengthsGmQ,
                                constInfo.qSeqSize);
    actS2Size =
        GetActualSeqLen(bIdx, constInfo.actualLenDims, constInfo.isAccumSeqS2, actualSeqLengthsGm, constInfo.kSeqSize);
}

template <typename LIT>
__aicore__ inline uint32_t PivotCoarseSelectKernel<LIT>::GetS2BaseBlockNumOnMask(uint32_t bIdx, uint32_t s1gIdx,
                                                                   uint32_t actS1Size, uint32_t actS2Size)
{
    if (actS2Size == 0) {
        return 0;
    }
    uint32_t s1Offset = constInfo.s1BaseSize * s1gIdx;
    int32_t validS2LenBase = static_cast<int32_t>(actS2Size) - static_cast<int32_t>(actS1Size);
    int32_t validS2Len = s1Offset + validS2LenBase + constInfo.s1BaseSize;
    if constexpr (LIT::pivotReuse) {
        uint32_t lastRow = Min(s1Offset + constInfo.s1BaseSize, actS1Size) - 1;
        uint32_t base = bIdx == 0 ? 0 : actualSeqLengthsGmQ.GetValue(bIdx - 1);
        validS2Len = constInfo.pivotGroups[base + lastRow].visibleKeys;
    }
    validS2Len = Min(validS2Len, static_cast<int32_t>(actS2Size));
    validS2Len = Max(validS2Len, 1);
    return (validS2Len + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
}

template <typename LIT>
__aicore__ inline uint32_t PivotCoarseSelectKernel<LIT>::GetTotalBaseBlockNum()
{
    uint32_t totalBlockNum = 0;
    uint32_t actS1Size, actS2Size;
    uint32_t s1GBaseNum, s2BaseNum;
    for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; bIdx++) {
        GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
        s1GBaseNum = CeilDiv(actS1Size, constInfo.s1BaseSize);
        if (!constInfo.attenMaskFlag) {
            s2BaseNum = constInfo.isSparseCountOver2K && !constInfo.splitWideRows
                      ? (actS2Size > 0 ? 1 : 0)
                      : CeilDiv(actS2Size, constInfo.s2BaseSize);
            totalBlockNum += s1GBaseNum * s2BaseNum * constInfo.kHeadNum;
            continue;
        }
        for (uint32_t s1gIdx = 0; s1gIdx < s1GBaseNum; s1gIdx++) {
            s2BaseNum = constInfo.isSparseCountOver2K && !constInfo.splitWideRows
                      ? (actS2Size > 0 ? 1 : 0)
                      : GetS2BaseBlockNumOnMask(bIdx, s1gIdx, actS1Size, actS2Size);
            totalBlockNum += s2BaseNum * constInfo.kHeadNum;
        }
    }
    return totalBlockNum;
}

// 多核版本，双闭区间
template <typename LIT>
__aicore__ void inline PivotCoarseSelectKernel<LIT>::SplitCore(uint32_t curCoreIdx,
                                                         uint32_t &coreNum, PivotCoarseSelectCommon::SplitCoreInfo &info)
{
    // 计算每个核最少处理的块数, 剩余的部分前面的核每个核多处理一块
    uint32_t totalBlockNum = GetTotalBaseBlockNum();
    uint32_t minBlockPerCore = totalBlockNum / coreNum;
    uint32_t deal1MoreBlockCoreNum = totalBlockNum % coreNum;
    uint32_t coreIdx = 0;
    uint32_t lastGS1RemainBlockCnt = 0;
    uint32_t coreDealBlockCnt = coreIdx < deal1MoreBlockCoreNum ? minBlockPerCore + 1 : minBlockPerCore;
    coreNum = minBlockPerCore == 0 ? deal1MoreBlockCoreNum : coreNum;

    bool findLastCoreEnd = true;
    uint32_t actS1Size, actS2Size;
    uint32_t s1GBaseNum, s2BaseNum, s2Loop;
    for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kHeadNum; bN2Idx++) {
        uint32_t bIdx = bN2Idx / constInfo.kHeadNum;
        if (bN2Idx % constInfo.kHeadNum == 0) {
            GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
            s1GBaseNum = CeilDiv(actS1Size, constInfo.s1BaseSize);
            s2BaseNum = CeilDiv(actS2Size, constInfo.s2BaseSize);
        }
        if constexpr (LAYOUT_T == LI_LAYOUT::BSND) {
            if (findLastCoreEnd && (s1GBaseNum == 0U || s2BaseNum == 0U)) {
                info.bN2Start = bN2Idx;
                info.gS1Start = 0;
                info.s2Start = 0;
                findLastCoreEnd = false;
            }
        }
        for (uint32_t gS1Idx = 0; gS1Idx < s1GBaseNum; gS1Idx++) {
            if (constInfo.attenMaskFlag) {
                s2BaseNum = GetS2BaseBlockNumOnMask(bIdx, gS1Idx, actS1Size, actS2Size);
            }
            if (findLastCoreEnd && s2BaseNum == 0U) {
                info.bN2Start = bN2Idx;
                info.gS1Start = gS1Idx;
                info.s2Start = 0;
                findLastCoreEnd = false;
            }
            s2Loop = constInfo.isSparseCountOver2K && !constInfo.splitWideRows ? (actS2Size > 0 ? 1 : 0) : s2BaseNum;
            for (uint32_t s2Idx = 0; s2Idx < s2Loop;) {
                if (findLastCoreEnd) {
                    info.bN2Start = bN2Idx;
                    info.gS1Start = gS1Idx;
                    info.s2Start = s2Idx;
                    findLastCoreEnd = false;
                }
                uint32_t s2RemainBaseNum = s2Loop - s2Idx;
                if (lastGS1RemainBlockCnt + s2RemainBaseNum >= coreDealBlockCnt) {
                    info.bN2End = bN2Idx;
                    info.gS1End = gS1Idx;
                    info.s2End = constInfo.isSparseCountOver2K && !constInfo.splitWideRows
                               ? s2BaseNum - 1
                               : s2Idx + coreDealBlockCnt - lastGS1RemainBlockCnt - 1;

                    if (coreIdx == curCoreIdx) {
                        // S2被切N核，那么只有第一个核需要处理LD，其他核不用
                        if (s2Idx == 0 && info.s2End + 1 < s2BaseNum) {
                            info.isLD = true;
                        }
                        // 最后一个核处理的不是最后一个Batch，表明后面的Batch为空块(S2=0), 调整终点坐标以便清理输出
                        if (coreIdx == coreNum - 1 && info.bN2End != constInfo.batchSize -1) {
                            info.bN2End = constInfo.batchSize -1;
                            info.gS1End = 0;
                            info.s2End = 0;
                        }
                        return;
                    }
                    coreIdx++;
                    findLastCoreEnd = true;
                    s2Idx = info.s2End + 1;
                    lastGS1RemainBlockCnt = 0;
                    coreDealBlockCnt = coreIdx < deal1MoreBlockCoreNum ? minBlockPerCore + 1 : minBlockPerCore;
                } else {
                    lastGS1RemainBlockCnt += s2RemainBaseNum;
                    break;
                }
            }
        }
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start)
{
    if ASCEND_IS_AIV {
        if (constInfo.outputLayout == LI_LAYOUT::TND) {
            uint32_t tSize = actualSeqLengthsGmQ.GetValue(constInfo.batchSize - 1);
            uint32_t tBase = bIdx == 0 ? 0 : actualSeqLengthsGmQ.GetValue(bIdx - 1);
            uint32_t s1Count = tempLoopInfo.actS1Size;

            for (uint32_t s1Idx = s1Start; s1Idx < s1Count; s1Idx++) {
                uint64_t indiceOutOffset =
                    (tBase + s1Idx) * constInfo.kHeadNum * constInfo.sparseCount + // T轴、s1轴偏移
                    n2Idx * constInfo.sparseCount;                                 // N2轴偏移
                vectorService.CleanInvalidOutput(indiceOutOffset);
            }
        } else if (constInfo.outputLayout == LI_LAYOUT::BSND) {
            for (uint32_t s1Idx = s1Start; s1Idx < constInfo.qSeqSize; s1Idx++) {
                // B,S1,N2,K
                uint64_t indiceOutOffset = bIdx * constInfo.qSeqSize * constInfo.kHeadNum * constInfo.sparseCount +
                                           s1Idx * constInfo.kHeadNum * constInfo.sparseCount + // B轴、S1轴偏移
                                           n2Idx * constInfo.sparseCount;                       // N2轴偏移
                vectorService.CleanInvalidOutput(indiceOutOffset);
            }
        }
    }
}

template <typename LIT>
__aicore__ inline bool PivotCoarseSelectKernel<LIT>::ShouldSplitCoarsePairs() const
{
    // Use the visible history, since the page table can be padded to the model's maximum context.
    constexpr uint32_t MIN_KV_TILES_PER_VECTOR = 42;
    const uint32_t pairs = constInfo.batchSize / 2;
    const uint32_t coresPerPair = usedCoreNum / pairs;
    const uint32_t extraCores = usedCoreNum % pairs;
    uint32_t totalTiles = 0;
    uint32_t longestPair = 0;
    for (uint32_t pair = 0; pair < pairs; ++pair) {
        const uint32_t left = CeilDiv(static_cast<uint32_t>(actualSeqLengthsGm.GetValue(2 * pair)),
            constInfo.s2BaseSize);
        const uint32_t right = CeilDiv(static_cast<uint32_t>(actualSeqLengthsGm.GetValue(2 * pair + 1)),
            constInfo.s2BaseSize);
        const uint32_t cores = coresPerPair + (pair < extraCores ? 1 : 0);
        totalTiles += left + right;
        longestPair = Max(longestPair, CeilDiv(Max(left, right), cores));
    }
    // Amortize the cross-core merge and avoid assigning a ragged batch's longest row too few cores.
    return totalTiles >= 2 * usedCoreNum * MIN_KV_TILES_PER_VECTOR &&
        longestPair < CeilDiv(totalTiles, usedCoreNum);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::Init(__gm__ uint8_t *query,
                                            __gm__ uint8_t *key, __gm__ uint8_t *weights,
                                            __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
                                            __gm__ uint8_t *blockTable, __gm__ uint8_t *sparseIndices,
                                            __gm__ uint8_t *sparseValues,
                                            __gm__ uint8_t *workspace, const PivotCoarseSelectTilingData *__restrict tiling,
                                            TPipe *tPipe, __gm__ const PivotGroup *pivotGroups,
                                            __gm__ const uint32_t *sharedPairs)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx(); // vec:0-47
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx(); // cube:0-23
        aiCoreIdx = tmpBlockIdx;
    }

    InitTilingData(tiling);
    constInfo.pivotGroups = pivotGroups;
    sharedCoarsePairs = sharedPairs;
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengths);

    const bool groupedWide = constInfo.batchWideMerge && tiling->groupSize != 0 && !tiling->modifyLocalwindow;
    const bool enoughPairs = constInfo.batchSize >= 2 * usedCoreNum;
    splitCoarsePairs = groupedWide && !enoughPairs && constInfo.batchSize >= 2 && constInfo.batchSize % 2 == 0 &&
        constInfo.gSize == 32 && ShouldSplitCoarsePairs();
    pairCoarseRows = groupedWide && (enoughPairs || splitCoarsePairs);
    constInfo.splitWideRows = groupedWide && !pairCoarseRows;
    if (pairCoarseRows) {
        // Each slot stores two proxy rows. Four slots still fit the original M=512 double-buffer budget.
        constInfo.scoreSlots = 2 * NATIVE_SCORE_SLOTS;
        constInfo.mBaseSizeAlign = 2 * PivotCoarseSelectCommon::Align<uint32_t>(constInfo.gSize, BLOCK_CUBE_SIZE);
    } else {
        SplitCore(aiCoreIdx, usedCoreNum, splitCoreInfo);
    }

    pipe = tPipe;
    // workspace 内存排布
    // |mm1ResGm(存S)|vec1ResGm(存LD中间结果)|vec1ParamGm(存LD参数)
    // |Core0_mm1ResDB0-Core0_mm1ResDB1-Core1_mm1ResDB0....Core23_mm1ResDB0-Core23_mm1ResDB1|Core0_vec1Res...
    uint64_t offset = 0;

    // mm1开DoubleBuffer
    uint64_t singleCoreMm1ResSize = constInfo.scoreSlots * constInfo.mBaseSizeAlign * constInfo.s2BaseSize * sizeof(MM1_OUT_T);
    mm1ResGm.SetGlobalBuffer((__gm__ MM1_OUT_T *)(workspace + offset + aiCoreIdx * singleCoreMm1ResSize));
    offset += GetBlockNum() * singleCoreMm1ResSize;

    // ld流程需要ws大小: [aicnum, 2, CeilDiv(constInfo.mBaseSize, constInfo.gSize), topkOut_*2]
    // (aic, 8, 2, 2, 2048)
    // (aic, s1_cube, 头尾, idx/value, K)
    vec1ResGm.SetGlobalBuffer((__gm__ float *)(workspace + offset));
    const uint32_t partialWidth = constInfo.splitWideRows || splitCoarsePairs
        ? constInfo.sparseCount : BASE_TOPK;
    offset += GetBlockNum() * constInfo.s1BaseSize * WS_DOUBLE * WS_DOUBLE * partialWidth * sizeof(float);

    // (aic, 8, 2, 16)
    // (aic, s1_cube, 头尾，16ele)
    vec1ParamGm.SetGlobalBuffer((__gm__ int64_t *)(workspace + offset));
    offset += GetBlockNum() * constInfo.s1BaseSize * WS_DOUBLE * LD_PARAM_NUM * sizeof(int64_t);

    if ASCEND_IS_AIV {
        vectorService.InitParams(constInfo, tiling);
        indiceOutGm.SetGlobalBuffer((__gm__ int32_t *)sparseIndices);
        valueOutGm.SetGlobalBuffer((__gm__ K_T *)sparseValues);
        weightsGm.SetGlobalBuffer((__gm__ W_T *)weights);
        vectorService.InitVec1GlobalTensor(mm1ResGm, vec1ResGm, vec1ParamGm, weightsGm, indiceOutGm, valueOutGm);
    } else {
        matmulService.InitParams(constInfo);
        queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
        if constexpr (PAGE_ATTENTION) {
            blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
        }
        keyGm.SetGlobalBuffer((__gm__ K_T *)key);
        matmulService.InitMm1GlobalTensor(blockTableGm, keyGm, queryGm, mm1ResGm);
    }
    InitBuffers();
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::GetBN2Idx(uint32_t bN2Idx)
{
    tempLoopInfo.bN2Idx = bN2Idx;
    tempLoopInfo.bIdx = bN2Idx / constInfo.kHeadNum;
    tempLoopInfo.n2Idx = bN2Idx % constInfo.kHeadNum;
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx)
{
    tempLoopInfo.gS1Idx = gS1LoopIdx;
    tempLoopInfo.actMBaseSize = constInfo.mBaseSize;
    uint32_t remainedGS1Size = tempLoopInfo.actS1Size * constInfo.gSize - tempLoopInfo.gS1Idx * constInfo.mBaseSize;
    if (remainedGS1Size <= constInfo.mBaseSize && remainedGS1Size > 0) {
        tempLoopInfo.actMBaseSize = tempLoopInfo.mBasicSizeTail;
    }

    bool isEnd = (bN2LoopIdx == splitCoreInfo.bN2End) && (gS1LoopIdx == splitCoreInfo.gS1End);
    uint32_t s2BlockNum;
    if (constInfo.attenMaskFlag) {
        s2BlockNum = GetS2BaseBlockNumOnMask(tempLoopInfo.bIdx, gS1LoopIdx,
                                            tempLoopInfo.actS1Size, tempLoopInfo.actS2Size);
    } else {
        s2BlockNum = (tempLoopInfo.actS2Size + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    }
    tempLoopInfo.s2LoopEnd = isEnd ? splitCoreInfo.s2End : s2BlockNum - 1;
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::CalcGS1LoopParams(uint32_t bN2LoopIdx)
{
    GetBN2Idx(bN2LoopIdx);
    GetS1S2ActualSeqLen(tempLoopInfo.bIdx, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size);
    if ((tempLoopInfo.actS2Size == 0) || (tempLoopInfo.actS1Size == 0)) {
        tempLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    tempLoopInfo.curActSeqLenIsZero = false;
    tempLoopInfo.s2BasicSizeTail = tempLoopInfo.actS2Size % constInfo.s2BaseSize;
    tempLoopInfo.s2BasicSizeTail =
        (tempLoopInfo.s2BasicSizeTail == 0) ? constInfo.s2BaseSize : tempLoopInfo.s2BasicSizeTail;
    tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * constInfo.gSize) % constInfo.mBaseSize;
    tempLoopInfo.mBasicSizeTail =
        (tempLoopInfo.mBasicSizeTail == 0) ? constInfo.mBaseSize : tempLoopInfo.mBasicSizeTail;

    uint32_t gS1SplitNum = (tempLoopInfo.actS1Size * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
    tempLoopInfo.gS1LoopEnd = (bN2LoopIdx == splitCoreInfo.bN2End) ? splitCoreInfo.gS1End : gS1SplitNum - 1;
    if constexpr (LAYOUT_T == LI_LAYOUT::BSND) {
        if (tempLoopInfo.gS1LoopEnd == gS1SplitNum - 1 && constInfo.qSeqSize > tempLoopInfo.actS1Size) {
            tempLoopInfo.needDealActS1LessThanS1 = true;
        }
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::CalcRunInfo(uint32_t loop,
                                                         uint32_t s2LoopIdx, PivotCoarseSelectCommon::RunInfo &runInfo)
{
    runInfo.loop = loop;
    runInfo.bIdx = tempLoopInfo.bIdx;
    runInfo.gS1Idx = tempLoopInfo.gS1Idx;
    runInfo.s2Idx = s2LoopIdx;
    runInfo.bN2Idx = tempLoopInfo.bN2Idx;

    runInfo.actS1Size = tempLoopInfo.actS1Size;
    runInfo.actS2Size = tempLoopInfo.actS2Size;
    // 计算实际基本块size
    runInfo.actMBaseSize = tempLoopInfo.actMBaseSize;
    runInfo.actualSingleProcessSInnerSize = constInfo.s2BaseSize;
    uint32_t s2SplitNum = (tempLoopInfo.actS2Size + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    if (runInfo.s2Idx == s2SplitNum - 1) {
        runInfo.actualSingleProcessSInnerSize = tempLoopInfo.s2BasicSizeTail;
    }
    runInfo.actualSingleProcessSInnerSizeAlign =
        PivotCoarseSelectCommon::Align((uint32_t)runInfo.actualSingleProcessSInnerSize, PivotCoarseSelectCommon::ConstInfo::BUFFER_SIZE_BYTE_32B);

    runInfo.isFirstS2InnerLoop = s2LoopIdx == splitCoreInfo.s2Start;
    runInfo.isLastS2InnerLoop = s2LoopIdx == tempLoopInfo.s2LoopEnd;
    runInfo.isAllLoopEnd = (runInfo.bN2Idx == splitCoreInfo.bN2End) && (runInfo.gS1Idx == splitCoreInfo.gS1End) &&
                           (runInfo.s2Idx == splitCoreInfo.s2End);

    if (runInfo.isFirstS2InnerLoop) {
        uint64_t actualSeqQPrefixSum;
        uint64_t actualSeqKPrefixSum;
        if constexpr (LAYOUT_T == LI_LAYOUT::TND) {
            actualSeqQPrefixSum = (runInfo.bIdx <= 0) ? 0 : actualSeqLengthsGmQ.GetValue(runInfo.bIdx - 1);
            actualSeqKPrefixSum = (runInfo.bIdx <= 0) ? 0 : actualSeqLengthsGm.GetValue(runInfo.bIdx - 1);
        } else { // BSND
            actualSeqQPrefixSum = (runInfo.bIdx <= 0) ? 0 : runInfo.bIdx * constInfo.qSeqSize;
            actualSeqKPrefixSum = (runInfo.bIdx <= 0) ? 0 : runInfo.bIdx * constInfo.kSeqSize;
        }
        uint64_t tndBIdxOffset = actualSeqQPrefixSum * constInfo.qHeadNum * constInfo.headDim;
        uint64_t tndKeyBIdxOffset = actualSeqKPrefixSum * constInfo.kHeadNum * constInfo.headDim;
        // B,S1,N1(N2,G),D
        queryCoreOffset = tndBIdxOffset + runInfo.gS1Idx * constInfo.mBaseSize * constInfo.headDim;
        keyCoreOffset = tndKeyBIdxOffset + runInfo.n2Idx * constInfo.headDim;
        // B,S1,N1(N2,G)/T,N1(N2,G)
        weightsCoreOffset = actualSeqQPrefixSum * constInfo.qHeadNum + runInfo.n2Idx * constInfo.gSize;
        // B,S1,N2,k/T,N2,k
        indiceOutCoreOffset = actualSeqQPrefixSum * constInfo.kHeadNum * constInfo.sparseCount +
                              runInfo.n2Idx * constInfo.sparseCount;
    }
    runInfo.tensorQueryOffset = queryCoreOffset;
    runInfo.tensorKeyOffset = keyCoreOffset + runInfo.s2Idx * constInfo.s2BaseSize * constInfo.kHeadNum
    * constInfo.headDim;
    runInfo.tensorWeightsOffset = weightsCoreOffset;
    runInfo.indiceOutOffset = indiceOutCoreOffset;
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::Process()
{
    if (usedCoreNum == 0) {
        // 没有计算任务，直接清理输出
        ProcessInvalid();
        return;
    }
    if (splitCoarsePairs) {
        ProcessSplitCoarsePairs();
        return;
    }
    if (pairCoarseRows) {
        ProcessCoarsePairs();
        return;
    }
    ProcessMain();
    ProcessDecode();
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::ProcessInvalid()
{
    if ASCEND_IS_AIV {
        uint32_t aivCoreNum = GetBlockNum() * 2; // 2 means c:v = 1:2
        uint64_t totalOutputSize =
            (constInfo.isAccumSeqS1 ? constInfo.qSeqSize : constInfo.batchSize * constInfo.qSeqSize) *
            constInfo.kHeadNum * constInfo.sparseCount;
        uint64_t singleCoreSize =
            PivotCoarseSelectCommon::Align((totalOutputSize + aivCoreNum - 1) / aivCoreNum, GM_ALIGN_BYTES / sizeof(OUT_T));
        uint64_t baseSize = tmpBlockIdx * singleCoreSize;
        if (baseSize < totalOutputSize) {
            uint64_t dealSize =
                (baseSize + singleCoreSize <= totalOutputSize) ? singleCoreSize : totalOutputSize - baseSize;
            GlobalTensor<OUT_T> output = indiceOutGm[baseSize];
            AscendC::InitGlobalMemory(output, dealSize, constInfo.INVALID_IDX);
            if (constInfo.returnValue) {
                event_t eventIDMTE3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);

                GlobalTensor<uint16_t> valueOutGmTmp;
                valueOutGmTmp.SetGlobalBuffer((__gm__ uint16_t *)valueOutGm.GetPhyAddr());
                GlobalTensor<uint16_t> valueOut = valueOutGmTmp[baseSize];

                uint16_t negInf = 0;
                if constexpr(std::is_same<K_T, float16_t>::value) {
                    negInf = 0xFC00;
                } else {
                    negInf = 0xFF80;
                }
                AscendC::InitGlobalMemory(valueOut, dealSize, negInf);
            }
        }
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::SetPairRunInfo(PivotCoarseSelectCommon::RunInfo &info,
    uint32_t row, uint32_t s2, uint32_t length, uint32_t lane, uint32_t loop)
{
    info.loop = loop;
    info.bN2Idx = row;
    info.bIdx = row;
    info.gS1Idx = 0;
    info.s2Idx = s2;
    info.actS1Size = 1;
    info.actS2Size = length;
    info.actMBaseSize = constInfo.gSize;
    info.actualSingleProcessSInnerSize = Min(length - s2 * constInfo.s2BaseSize, constInfo.s2BaseSize);
    info.actualSingleProcessSInnerSizeAlign = PivotCoarseSelectCommon::Align(info.actualSingleProcessSInnerSize,
        PivotCoarseSelectCommon::ConstInfo::BUFFER_SIZE_BYTE_32B);
    info.tensorQueryOffset = static_cast<uint64_t>(row) * constInfo.gSize * constInfo.headDim;
    info.tensorWeightsOffset = static_cast<uint64_t>(row) * constInfo.gSize;
    info.tensorKeyOffset = 0; // The paged key loader addresses the table row by bIdx.
    info.indiceOutOffset = static_cast<uint64_t>(row) * constInfo.sparseCount;
    info.isFirstS2InnerLoop = s2 == 0;
    info.isLastS2InnerLoop = (s2 + 1) * constInfo.s2BaseSize >= length;
    info.isAllLoopEnd = false;
    info.pairedRows = true;
    info.vectorLane = lane;
    info.scoreOffset = lane * (constInfo.mBaseSizeAlign / 2) * constInfo.s2BaseSize;
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::SetPairVectorInfo(
    PivotCoarseSelectCommon::RunInfo &info, uint32_t row, uint32_t s2, uint32_t length,
    uint32_t lane, uint32_t loop, uint32_t sharedLength)
{
    SetPairRunInfo(info, row, s2, length, lane, loop);
    if (sharedLength != 0) {
        const uint32_t copied = Min(sharedLength - s2 * constInfo.s2BaseSize, constInfo.s2BaseSize);
        info.actualSingleProcessSInnerSizeAlign = PivotCoarseSelectCommon::Align(
            copied, PivotCoarseSelectCommon::ConstInfo::BUFFER_SIZE_BYTE_32B);
        info.scoreOffset = lane * constInfo.gSize * info.actualSingleProcessSInnerSizeAlign;
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::ProcessCoarsePairs()
{
    if (aiCoreIdx >= usedCoreNum) {
        return;
    }
    if ASCEND_IS_AIV {
        vectorService.AllocEventID();
        for (uint32_t slot = 0; slot < constInfo.scoreSlots; ++slot) {
            CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
        }
    } else {
        matmulService.AllocEventID();
    }

    const uint32_t totalPairs = CeilDiv(static_cast<uint32_t>(constInfo.batchSize), 2U);
    const uint32_t vectorLane = tmpBlockIdx % 2;
    uint32_t loop = 0;
    // Neighbouring proxy pairs usually share a request's KV history. Run
    // them on different cores so their key loads can use the same L2 lines.
    for (uint32_t pair = aiCoreIdx; pair < totalPairs; pair += usedCoreNum) {
        const uint32_t first = 2 * pair;
        const uint32_t second = first + 1;
        const uint32_t k0 = actualSeqLengthsGm.GetValue(first);
        const uint32_t k1 = second < constInfo.batchSize ? actualSeqLengthsGm.GetValue(second) : 0;
        const uint32_t maxLen = Max(k0, k1);
        const uint32_t steps = CeilDiv(maxLen, constInfo.s2BaseSize);
        const bool shared = sharedCoarsePairs != nullptr && sharedCoarsePairs[pair] != 0;
        bool prefetched = false;
        for (uint32_t s2 = 0; s2 < steps; ++s2, ++loop) {
            const uint32_t offset = s2 * constInfo.s2BaseSize;
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag(constInfo.syncV1C1);
                PivotCoarseSelectCommon::RunInfo info;
                if (shared) {
                    SetPairRunInfo(info, first, s2, maxLen, 0, loop);
                    info.bIdx = k0 >= k1 ? first : second;
                    info.actMBaseSize = 2 * constInfo.gSize;
                    matmulService.ComputeMm1(info);
                } else {
                    if (offset < k0) {
                        SetPairRunInfo(info, first, s2, k0, 0, loop);
                        matmulService.ComputeMm1(info);
                    }
                    if (offset < k1) {
                        SetPairRunInfo(info, second, s2, k1, 1, loop);
                        matmulService.ComputeMm1(info);
                    }
                }
                CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
            } else {
                if (!prefetched) {
                    CrossCoreWaitFlag(constInfo.syncC1V1);
                }
                const uint32_t length = vectorLane == 0 ? k0 : k1;
                if (offset < length) {
                    const uint32_t sharedLength = shared ? maxLen : 0;
                    PivotCoarseSelectCommon::RunInfo info, next;
                    SetPairVectorInfo(info, first + vectorLane, s2, length, vectorLane, loop, sharedLength);
                    const bool hasNext = offset + constInfo.s2BaseSize < length;
                    if (hasNext) {
                        SetPairVectorInfo(next, first + vectorLane, s2 + 1, length, vectorLane,
                            loop + 1, sharedLength);
                    }
                    prefetched = vectorService.template ProcessVec<true>(info, hasNext ? &next : nullptr, prefetched);
                } else {
                    CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
                }
            }
        }
    }

    if ASCEND_IS_AIV {
        vectorService.FreeEventID();
    } else {
        matmulService.FreeEventID();
        for (uint32_t slot = 0; slot < constInfo.scoreSlots; ++slot) {
            CrossCoreWaitFlag(constInfo.syncV1C1);
        }
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::ProcessSplitCoarsePairs()
{
    if (aiCoreIdx >= usedCoreNum) {
        return;
    }
    if ASCEND_IS_AIV {
        vectorService.AllocEventID();
        for (uint32_t slot = 0; slot < constInfo.scoreSlots; ++slot) {
            CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
        }
    } else {
        matmulService.AllocEventID();
    }

    const uint32_t totalPairs = constInfo.batchSize / 2;
    const uint32_t coresPerPair = usedCoreNum / totalPairs;
    const uint32_t extra = usedCoreNum % totalPairs;
    const uint32_t boundary = (coresPerPair + 1) * extra;
    const uint32_t pair = aiCoreIdx < boundary ? aiCoreIdx / (coresPerPair + 1) :
        extra + (aiCoreIdx - boundary) / coresPerPair;
    const uint32_t firstCore = pair * coresPerPair + Min(pair, extra);
    const uint32_t coreCount = coresPerPair + (pair < extra ? 1 : 0);
    const uint32_t part = aiCoreIdx - firstCore;
    const uint32_t first = pair * 2;
    const uint32_t keys[2] = {
        static_cast<uint32_t>(actualSeqLengthsGm.GetValue(first)),
        static_cast<uint32_t>(actualSeqLengthsGm.GetValue(first + 1))
    };
    if ASCEND_IS_AIC {
        // Preserve L2 for pairs that may reuse a common KV prefix.
        const uint64_t stride = constInfo.maxBlockNumPerBatch;
        if (keys[0] != 0 && keys[1] != 0 &&
            blockTableGm.GetValue(first * stride) != blockTableGm.GetValue((first + 1) * stride)) {
            matmulService.BypassKeyCache();
        }
    }
    const uint32_t tiles[2] = {CeilDiv(keys[0], constInfo.s2BaseSize), CeilDiv(keys[1], constInfo.s2BaseSize)};
    const uint32_t chunk[2] = {CeilDiv(tiles[0], coreCount), CeilDiv(tiles[1], coreCount)};
    const uint32_t begin[2] = {Min(part * chunk[0], tiles[0]), Min(part * chunk[1], tiles[1])};
    const uint32_t count[2] = {Min(chunk[0], tiles[0] - begin[0]), Min(chunk[1], tiles[1] - begin[1])};

    const uint32_t steps = Max(count[0], count[1]);
    const uint32_t vectorLane = tmpBlockIdx % 2;
    bool prefetched = false;
    for (uint32_t step = 0; step < steps; ++step) {
        if ASCEND_IS_AIC {
            // Key loads use L1 and can start before the vector lane releases a score slot.
            const uint32_t lane = step < count[0] ? 0 : 1;
            PivotCoarseSelectCommon::RunInfo info;
            SetPairRunInfo(info, first + lane, begin[lane] + step, keys[lane], lane, step);
            info.isFirstS2InnerLoop = step == 0;
            info.isLastS2InnerLoop = step + 1 == count[lane];
            matmulService.PrefetchFirstKey(info);
            CrossCoreWaitFlag(constInfo.syncV1C1);
            matmulService.template ComputeMm1<true>(info);
            if (lane == 0 && step < count[1]) {
                SetPairRunInfo(info, first + 1, begin[1] + step, keys[1], 1, step);
                info.isFirstS2InnerLoop = step == 0;
                info.isLastS2InnerLoop = step + 1 == count[1];
                matmulService.ComputeMm1(info);
            }
            CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
        } else {
            if (!prefetched) {
                CrossCoreWaitFlag(constInfo.syncC1V1);
            }
            if (step < count[vectorLane]) {
                const uint32_t row = first + vectorLane;
                const uint32_t tile = begin[vectorLane] + step;
                const uint32_t length = keys[vectorLane];
                const bool hasNext = step + 1 < count[vectorLane];
                PivotCoarseSelectCommon::RunInfo info, next;
                SetPairRunInfo(info, row, tile, length, vectorLane, step);
                info.isLastS2InnerLoop = !hasNext;
                if (hasNext) {
                    SetPairRunInfo(next, row, tile + 1, length, vectorLane, step + 1);
                }
                prefetched = vectorService.template ProcessVec<true, true>(info, hasNext ? &next : nullptr, prefetched);
            } else {
                CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
            }
        }
    }

    if ASCEND_IS_AIV {
        if (count[vectorLane] != 0) {
            vectorService.StorePairedPartial();
        }
        SyncAll();
        vectorService.FreeEventID();
        if (part == 0 && chunk[vectorLane] != 0) {
            vectorService.InitLDBuffers(pipe);
            vectorService.MergePairedPartials(firstCore, CeilDiv(tiles[vectorLane], chunk[vectorLane]),
                vectorLane, first + vectorLane);
        }
    } else {
        matmulService.FreeEventID();
        for (uint32_t slot = 0; slot < constInfo.scoreSlots; ++slot) {
            CrossCoreWaitFlag(constInfo.syncV1C1);
        }
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::ProcessMain()
{
    if (aiCoreIdx >= usedCoreNum) {
        // 无任务核直接返回
        return;
    }

    if ASCEND_IS_AIV {
        vectorService.AllocEventID();
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
    } else {
        matmulService.AllocEventID();
    }

    PivotCoarseSelectCommon::RunInfo runInfo;
    uint32_t gloop = 0;
    for (uint32_t bN2LoopIdx = splitCoreInfo.bN2Start; bN2LoopIdx <= splitCoreInfo.bN2End; bN2LoopIdx++) {
        CalcGS1LoopParams(bN2LoopIdx);
        if (tempLoopInfo.curActSeqLenIsZero) {
            DealActSeqLenIsZero(tempLoopInfo.bIdx, tempLoopInfo.n2Idx, 0U);
            continue;
        }
        for (uint32_t gS1LoopIdx = splitCoreInfo.gS1Start; gS1LoopIdx <= tempLoopInfo.gS1LoopEnd; gS1LoopIdx++) {
            CalcS2LoopParams(bN2LoopIdx, gS1LoopIdx);
            const uint32_t s2Start = splitCoreInfo.s2Start;
            const uint32_t s2End = tempLoopInfo.s2LoopEnd;
            const uint32_t s2Count = (s2End >= s2Start) ? (s2End - s2Start + 1U) : 0U;
            constexpr uint32_t MIN_SPLIT_S2_AIV_TILES = 12U;
            constexpr uint32_t MIN_SPLIT_S2_ROW_TILES = 32U;
            const uint32_t s2BlockNum = PivotCoarseSelectCommon::CeilDiv(tempLoopInfo.actS2Size, constInfo.s2BaseSize);
            const bool isMultiCoreRow = (s2Start > 0U) || (s2End + 1U < s2BlockNum);
            const bool isSingleQueryReuse = !constInfo.splitWideRows && !constInfo.isSparseCountOver2K &&
                !constInfo.returnValue && !constInfo.attenMaskFlag && (tempLoopInfo.actS1Size == 1U);
            const bool canSplitS2Aiv = (constInfo.splitWideRows || isSingleQueryReuse) && isMultiCoreRow &&
                (s2BlockNum >= MIN_SPLIT_S2_ROW_TILES) && (s2Count >= MIN_SPLIT_S2_AIV_TILES);
            if (canSplitS2Aiv) {
                const uint32_t mid = s2Start + PivotCoarseSelectCommon::CeilDiv(s2Count, 2U);
                for (uint32_t step = 0; step < s2Count; ++step) {
                    const uint32_t lane = step & 1U;
                    const uint32_t s2LoopIdx = (lane == 0U) ? (s2Start + step / 2U) : (mid + step / 2U);
                    CalcRunInfo(gloop, s2LoopIdx, runInfo);
                    runInfo.isFirstS2InnerLoop = (step == 0U);
                    runInfo.isLastS2InnerLoop = (step + 1U == s2Count);
                    runInfo.splitS2Aiv = true;
                    runInfo.isFirstAivLoop = (step < 2U);
                    runInfo.isLastAivLoop = (step + 2U >= s2Count);
                    runInfo.aivIsTail = (s2Start == 0U);
                    runInfo.aivRowS2End = (s2End + 1U == s2BlockNum);
                    if ASCEND_IS_AIC {
                        matmulService.PrefetchFirstKey(runInfo);
                        CrossCoreWaitFlag(constInfo.syncV1C1);
                        matmulService.template ComputeMm1<true>(runInfo);
                        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(
                            constInfo.syncC1V1);
                    } else {
                        CrossCoreWaitFlag(constInfo.syncC1V1);
                        if ((tmpBlockIdx % 2U) == lane) {
                            vectorService.ProcessVec(runInfo);
                        } else {
                            CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(
                                constInfo.syncV1C1);
                        }
                    }
                    ++gloop;
                }
                constexpr uint16_t WIDE_LOCAL_AIV_TO_AIC = 3;
                constexpr uint16_t WIDE_LOCAL_AIC_TO_AIV = 4;
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag(WIDE_LOCAL_AIV_TO_AIC);
                    CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(
                        WIDE_LOCAL_AIC_TO_AIV);
                } else {
                    CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(
                        WIDE_LOCAL_AIV_TO_AIC);
                    CrossCoreWaitFlag(WIDE_LOCAL_AIC_TO_AIV);
                    if ((tmpBlockIdx % 2U) == 0U) {
                        vectorService.MergeLocalWidePeer(s2Start == 0U, tempLoopInfo.bN2Idx,
                            indiceOutCoreOffset, (s2End + 1U == s2BlockNum));
                    }
                }
            } else {
                for (int s2LoopIdx = splitCoreInfo.s2Start; s2LoopIdx <= tempLoopInfo.s2LoopEnd; s2LoopIdx++) {
                    ProcessBaseBlock(gloop, s2LoopIdx, runInfo);
                    ++gloop;
                }
            }
            splitCoreInfo.s2Start = 0;
        }
        if (tempLoopInfo.needDealActS1LessThanS1) {
            DealActSeqLenIsZero(tempLoopInfo.bIdx, tempLoopInfo.n2Idx, tempLoopInfo.actS1Size);
        }
        splitCoreInfo.gS1Start = 0;
    }

    if ASCEND_IS_AIV {
        vectorService.FreeEventID();
    } else {
        matmulService.FreeEventID();
        CrossCoreWaitFlag(constInfo.syncV1C1);
        CrossCoreWaitFlag(constInfo.syncV1C1);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::ProcessBaseBlock(uint32_t loop,
                                                         uint64_t s2LoopIdx, PivotCoarseSelectCommon::RunInfo &runInfo)
{
    runInfo.splitS2Aiv = false;
    CalcRunInfo(loop, s2LoopIdx, runInfo);
    if ASCEND_IS_AIC {
        matmulService.PrefetchFirstKey(runInfo);
        CrossCoreWaitFlag(constInfo.syncV1C1);
        matmulService.template ComputeMm1<true>(runInfo);
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
    } else {
        CrossCoreWaitFlag(constInfo.syncC1V1);
        vectorService.ProcessVec(runInfo);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectKernel<LIT>::ProcessDecode()
{
    if ASCEND_IS_AIV {
        vectorService.InitLDBuffers(pipe);
        ICachePreLoad(LD_PREFETCH_LEN);
        SyncAll();
        if (splitCoreInfo.isLD) {
            if (constInfo.splitWideRows) {
                vectorService.ProcessWideSplitLD();
            } else {
                vectorService.ProcessLD();
            }
        }
    } else if (splitCoreInfo.isLD && constInfo.splitWideRows) {
        constexpr uint16_t WIDE_LD_AIV_TO_AIC = 5;
        constexpr uint16_t WIDE_LD_AIC_TO_AIV = 6;
        CrossCoreWaitFlag(WIDE_LD_AIV_TO_AIC);
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(WIDE_LD_AIC_TO_AIV);
    }
}
} // namespace PivotCoarseSelectKernelImpl
#endif // PIVOT_COARSE_SELECT_KERNEL_H
