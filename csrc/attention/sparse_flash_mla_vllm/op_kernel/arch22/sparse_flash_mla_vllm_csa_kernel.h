/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_mla_vllm_csa_kernel.h
 * \brief
 */

#ifndef SPARSE_FLASH_MLA_VLLM_CSA_KERNEL_H
#define SPARSE_FLASH_MLA_VLLM_CSA_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_mla_vllm_common_arch22.h"
#include "sparse_flash_mla_vllm_csa_block_cube.h"
#include "sparse_flash_mla_vllm_csa_block_vector.h"
#include "sparse_flash_mla_vllm_arch22_metadata.h"

namespace SMLAKernel {
using namespace matmul;
using namespace optiling;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用Bngs1Param临时存放B、N、S1轴相关的信息；同时减少重复计算
struct TempLoopInfo {
    uint32_t bn2IdxInCurCore = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint64_t s2BasicSizeTail = 0U; // S2方向循环的尾基本块大小
    uint32_t s2LoopTimes = 0U; // S2方向循环的总次数，无论TND还是BXXD都是等于实际次数，不用减1

    int32_t actS1Size = 0; // TND场景下当前Batch循环处理的S1轴的大小
    int32_t actOriS2Size = 0;
    int32_t actCmpS2Size = 0;

    bool curActSeqLenIsZero = false;

    uint32_t tndCoreStartKVSplitPos = 0;
    bool tndIsS2SplitCore = false;
    uint32_t gS1Idx = 0U;
    uint32_t s1StartIdx = 0;
    uint32_t s1EndIdx = 0;
    uint64_t mBasicSizeTail = 0U; // gS1方向循环的尾基本块大小
    uint32_t cmpLoopTimes = 0;
    uint32_t oriLoopTimes = 0;
    uint32_t v0OriSize = 0;
    uint32_t v0CmpSize = 0;

    // sparsemode = 4
    int32_t oriMaskRight = 0;
    int32_t oriMaskLeft = 0;

    // sparsemode = 3
    int32_t cmpMaskRight = 0;

    uint64_t actualSeqQPrefixSum = 0;
    uint64_t actualSeqKVPrefixSum = 0;
    uint64_t actualSeqCmpKVPrefixSum = 0;
};

template <typename SMLAT>
class SparseFlashMlaVllmCsa {
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using Q_T = typename SMLAT::queryType;
    using KV_T = typename SMLAT::kvType;
    using OUT_T = typename SMLAT::outputType;
    using SINKS_T = float;
    using UPDATE_T = T;
    using MM1_OUT_T = T;
    using MM2_OUT_T = T;

    __aicore__ inline SparseFlashMlaVllmCsa(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *oriKV, __gm__ uint8_t *cmpKV,
                                __gm__ uint8_t *oriSparseIndices, __gm__ uint8_t *cmpSparseIndices,
                                __gm__ uint8_t *oriBlockTable, __gm__ uint8_t *cmpBlockTable,
                                __gm__ uint8_t *cuSeqlensQ, __gm__ uint8_t *cuSeqlensKV, __gm__ uint8_t *cuSeqlensCmpKV,
                                __gm__ uint8_t *seqUsedQ, __gm__ uint8_t *seqUsedKV, __gm__ uint8_t *seqUsedCmpKV,
                                __gm__ uint8_t *cmpResidualKV, __gm__ uint8_t *oriTopkLength,
                                __gm__ uint8_t *cmpTopkLength, __gm__ uint8_t *sinks, __gm__ uint8_t *metadata,
                                __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
                                const SparseFlashMlaVllmTilingData *__restrict tiling, __gm__ uint8_t *gmTiling,
                                TPipe *tPipe);

    __aicore__ inline void Process();

private:
    static constexpr bool PAGE_ATTENTION = SMLAT::pageAttention;
    static constexpr bool FLASH_DECODE = SMLAT::flashDecode;
    static constexpr SMLA_LAYOUT LAYOUT_T = SMLAT::layout;
    static constexpr SMLA_LAYOUT KV_LAYOUT_T = SMLAT::kvLayout;
    static constexpr bool HEAD_RATIO_ONE = SMLAT::headRatioOne;

    static constexpr uint32_t PRELOAD_NUM = 2;
    static constexpr uint32_t N_BUFFER_M_BASIC_SIZE = 256;
    static constexpr uint32_t SMLA_PRELOAD_TASK_CACHE_SIZE = 3;
    static constexpr uint32_t MERGE_CACHE_GM_BUF_NUM = 3;

    static constexpr uint32_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint32_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint32_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint32_t SYNC_C2_V2_FLAG = 9;

    static constexpr uint64_t headDim = 512ULL;

    static constexpr uint32_t dbWorkspaceRatio = PRELOAD_NUM;

    const SparseFlashMlaVllmTilingData *__restrict tilingData = nullptr;

    TPipe *pipe = nullptr;
    GlobalTensor<uint32_t> metadataGm;
    uint64_t mSizeVStart = 0ULL;
    uint64_t topKBaseOffset = 0ULL;
    uint64_t tensorACoreOffset = 0ULL;
    uint64_t tensorBCoreOffset = 0ULL;
    uint64_t tensorCmpBCoreOffset = 0ULL;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;

    ConstInfo constInfo{};
    TempLoopInfo tempLoopInfo{};

    SMLACubeBlock<SMLAT> cubeBlock;
    SMLAVectorBlock<SMLAT> vectorBlock;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> oriKvGm;
    GlobalTensor<KV_T> cmpKvGm;
    GlobalTensor<SINKS_T> sinksGm;

    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<T> softmaxLseGm;

    GlobalTensor<int32_t> oriBlockTableGm;
    GlobalTensor<int32_t> cmpBlockTableGm;
    GlobalTensor<int32_t> topKGm;
    // SWA bounded replay: per-token visible ori KV length in band mode (the SWA
    // template owns the sparse-index path that also feeds this tensor).
    GlobalTensor<int32_t> oriTopkLengthGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<int32_t> actualSeqLengthsCmpKVGm;
    GlobalTensor<int32_t> cmpResidualKVGm;

    // workspace
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<KV_T> kvMergeGm_;

    GlobalTensor<UPDATE_T> vec2ResGm;

    GlobalTensor<T> accumOutGm;

    // ================================Init functions==================================
    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsKV);
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsKV,
                                            __gm__ uint8_t *actualSeqLengthsCmpKV);
    __aicore__ inline void InitOutputSingleCore();
    // ================================Process functions================================
    __aicore__ inline void ProcessBalance();
    __aicore__ inline void PreloadPipeline(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start, uint64_t s2LoopIdx,
                                           RunInfo extraInfo[SMLA_PRELOAD_TASK_CACHE_SIZE]);
    // ================================Offset Calc=====================================
    __aicore__ inline void GetSparseActualSeqLen();
    __aicore__ inline int32_t CountValidCmpSparseLen(int32_t maxLen);
    __aicore__ inline void UpdateInnerLoopCond();
    __aicore__ inline void CalcParams(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start, uint32_t s2LoopIdx,
                                      RunInfo &info);
    __aicore__ inline int32_t GetActualSeqLenQ(uint32_t bIdx);
    __aicore__ inline int32_t GetActualSeqLenKV(uint32_t bIdx);
    __aicore__ inline int32_t GetActualSeqLenCmpKV(uint32_t bIdx, int32_t actualOriS2Size);
    __aicore__ inline int32_t GetCmpMaskS2Size(uint32_t bIdx, int32_t actualOriS2Size, int32_t actualCmpS2Size);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx);
    // ================================Mm1==============================================
    __aicore__ inline void ComputeMm1(const RunInfo &info);
    // ================================Mm2==============================================
    __aicore__ inline void ComputeMm2(const RunInfo &info);
    __aicore__ inline void InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
};

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitTilingData()
{
    // singleCoreParams
    // singleCoreTensorSize
    constInfo.mmResUbSize = tilingData->baseParams.mmResUbSize;
    constInfo.bmm2ResUbSize = tilingData->baseParams.bmm2ResUbSize;

    // baseParams
    constInfo.batchSize = tilingData->baseParams.batchSize;
    constInfo.gSize = tilingData->baseParams.nNumOfQInOneGroup;
    constInfo.kvHeadNum = (tilingData->baseParams.kvHeadNum == 0) ? 1 : tilingData->baseParams.kvHeadNum;
    constInfo.qHeadNum = constInfo.gSize * constInfo.kvHeadNum;
    constInfo.kvSeqSize = tilingData->baseParams.kvSeqSize;
    constInfo.qSeqSize = tilingData->baseParams.qSeqSize;
    constInfo.oriMaxBlockNumPerBatch = tilingData->baseParams.oriMaxBlockNumPerBatch;
    constInfo.cmpMaxBlockNumPerBatch = tilingData->cmpParams.cmpMaxBlockNumPerBatch;
    constInfo.kvCacheBlockSize = tilingData->baseParams.paBlockSize;
    constInfo.paOriBlockSize = tilingData->baseParams.oriBlockSize;
    constInfo.paCmpBlockSize = tilingData->baseParams.cmpBlockSize;
    constInfo.outputLayout = static_cast<SMLA_LAYOUT>(tilingData->baseParams.outputLayout);
    constInfo.headDim = headDim;
    constInfo.oriMaskMode = tilingData->baseParams.oriMaskMode;
    constInfo.oriKvStride0 = tilingData->baseParams.oriKvStride0;
    constInfo.oriWinLeft = tilingData->baseParams.oriWinLeft;
    constInfo.oriWinRight = tilingData->baseParams.oriWinRight;

    constInfo.actualLenDimsQ = tilingData->baseParams.actualLenDimsQ;
    constInfo.actualLenDimsKV = tilingData->baseParams.actualLenDimsKV;
    constInfo.actualLenDimsCmpKV = tilingData->baseParams.actualLenDimsCmpKV;
    constInfo.cmpResidualKVSize = tilingData->baseParams.cmpResidualKVSize;
    constInfo.returnSoftmaxLse = tilingData->baseParams.returnSoftmaxLse;
    // innerSplitParams
    constInfo.mBaseSize = constInfo.gSize;
    constInfo.s2BaseSize = tilingData->baseParams.s2BaseSize;

    constInfo.preLoadNum = PRELOAD_NUM;
    constInfo.nBufferMBaseSize = N_BUFFER_M_BASIC_SIZE;
    constInfo.syncV0C1 = SYNC_V0_C1_FLAG;
    constInfo.syncC1V1 = SYNC_C1_V1_FLAG;
    constInfo.syncV1C2 = SYNC_V1_C2_FLAG;
    constInfo.syncC2V2 = SYNC_C2_V2_FLAG;

    // cmp
    constInfo.cmpRatio = tilingData->cmpParams.cmpRatio;
    constInfo.sparseBlockCount = tilingData->cmpParams.sparseBlockCount;
    constInfo.sparseBlockSize = 1; // sparseBlockSize 固定为1
    constInfo.cmpMaskMode = tilingData->cmpParams.cmpMaskMode;
    constInfo.cmpKvStride0 = tilingData->cmpParams.cmpKvStride0;
    constInfo.cmpSeqSize = tilingData->cmpParams.cmpKvSeqSize;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        vectorBlock.InitBuffers(pipe);
    } else {
        cubeBlock.InitBuffers(pipe);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                  __gm__ uint8_t *actualSeqLengthsKV)
{
    if (constInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKV, constInfo.actualLenDimsKV);
    }
    if (constInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ, constInfo.actualLenDimsQ);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                  __gm__ uint8_t *actualSeqLengthsKV,
                                                                  __gm__ uint8_t *actualSeqLengthsCmpKV)
{
    if (constInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKV, constInfo.actualLenDimsKV);
    }
    if (constInfo.actualLenDimsCmpKV != 0) {
        actualSeqLengthsCmpKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsCmpKV, constInfo.actualLenDimsCmpKV);
    }
    if (constInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ, constInfo.actualLenDimsQ);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if (constInfo.outputLayout == SMLA_LAYOUT::TND) {
        if (tempLoopInfo.actS1Size == 0) {
            return;
        }
        uint32_t tBase = actualSeqLengthsQGm.GetValue(bIdx);
        uint32_t s1Count = tempLoopInfo.actS1Size;

        uint64_t attenOutOffset = (tBase + s1Idx) * constInfo.kvHeadNum * constInfo.gSize * constInfo.headDim +
                                  n2Idx * constInfo.gSize * constInfo.headDim;
        uint64_t lseOffset = (tBase + s1Idx) * constInfo.gSize +           // T轴、s1轴偏移
                             n2Idx * constInfo.qSeqSize * constInfo.gSize; // N2轴偏移
        matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], constInfo.gSize * constInfo.headDim, 0);
        if (constInfo.returnSoftmaxLse) {
            matmul::InitOutput<T>(softmaxLseGm[lseOffset], constInfo.gSize, 0);
        }
    } else if (constInfo.outputLayout == SMLA_LAYOUT::BSND) {
        uint64_t attenOutOffset =
            bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.gSize * constInfo.headDim +
            s1Idx * constInfo.kvHeadNum * constInfo.gSize * constInfo.headDim +
            n2Idx * constInfo.gSize * constInfo.headDim;
        uint64_t lseOffset = bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.gSize + // B轴偏移
                             n2Idx * constInfo.qSeqSize * constInfo.gSize +                      // N2轴偏移
                             s1Idx * constInfo.gSize;                                            // S1轴偏移
        matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], constInfo.gSize * constInfo.headDim, 0);
        if (constInfo.returnSoftmaxLse) {
            matmul::InitOutput<T>(softmaxLseGm[lseOffset], constInfo.gSize, 0);
        }
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitOutputSingleCore()
{
    uint32_t coreNum = GetBlockNum();
    if (coreNum != 0) {
        uint64_t totalOutputSize = constInfo.batchSize * constInfo.qHeadNum * constInfo.qSeqSize * constInfo.headDim;
        uint64_t singleCoreSize = (totalOutputSize + (2 * coreNum) - 1) / (2 * coreNum); // 2 means c:v = 1:2
        uint64_t tailSize = totalOutputSize - tmpBlockIdx * singleCoreSize;
        uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (singleInitOutputSize > 0) {
            matmul::InitOutput<OUT_T>(attentionOutGm[tmpBlockIdx * singleCoreSize], singleInitOutputSize, 0);
        }
        SyncAll();
    }
}

template <typename SMLAT>
__aicore__ inline int32_t SparseFlashMlaVllmCsa<SMLAT>::GetActualSeqLenQ(uint32_t bIdx)
{
    if constexpr (LAYOUT_T == SMLA_LAYOUT::TND) {
        int32_t actualSeqQPrefixSum = actualSeqLengthsQGm.GetValue(bIdx);
        int32_t actualSeqQNextSum = actualSeqLengthsQGm.GetValue(bIdx + 1);
        tempLoopInfo.actualSeqQPrefixSum = static_cast<uint64_t>(actualSeqQPrefixSum);
        return actualSeqQNextSum - actualSeqQPrefixSum;
    } else {
        tempLoopInfo.actualSeqQPrefixSum = static_cast<uint64_t>(bIdx * constInfo.qSeqSize);
        if (constInfo.actualLenDimsQ == 0) {
            return static_cast<int32_t>(constInfo.qSeqSize);
        } else {
            return actualSeqLengthsQGm.GetValue(bIdx);
        }
    }
}

template <typename SMLAT>
__aicore__ inline int32_t SparseFlashMlaVllmCsa<SMLAT>::GetActualSeqLenKV(uint32_t bIdx)
{
    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
        tempLoopInfo.actualSeqKVPrefixSum = static_cast<uint64_t>(bIdx * constInfo.kvSeqSize);
        if (constInfo.actualLenDimsKV == 0) {
            return static_cast<int32_t>(constInfo.kvSeqSize);
        }
        return actualSeqLengthsKVGm.GetValue(bIdx);
    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
        tempLoopInfo.actualSeqKVPrefixSum = static_cast<uint64_t>(bIdx * constInfo.kvSeqSize);
        if (constInfo.actualLenDimsKV != 0) {
            return actualSeqLengthsKVGm.GetValue(bIdx);
        }
        return static_cast<int32_t>(constInfo.kvSeqSize);
    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
        int32_t actualSeqKVPrefixSum = actualSeqLengthsKVGm.GetValue(bIdx);
        int32_t actualSeqKVNextSum = actualSeqLengthsKVGm.GetValue(bIdx + 1);
        tempLoopInfo.actualSeqKVPrefixSum = actualSeqKVPrefixSum;
        return actualSeqKVNextSum - actualSeqKVPrefixSum;
    }
}

template <typename SMLAT>
__aicore__ inline int32_t SparseFlashMlaVllmCsa<SMLAT>::GetActualSeqLenCmpKV(uint32_t bIdx, int32_t actualOriS2Size)
{
    (void)actualOriS2Size;
    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
        int32_t actualSeqCmpKVPrefixSum = actualSeqLengthsCmpKVGm.GetValue(bIdx);
        int32_t actualSeqCmpKVNextSum = actualSeqLengthsCmpKVGm.GetValue(bIdx + 1);
        tempLoopInfo.actualSeqCmpKVPrefixSum = actualSeqCmpKVPrefixSum;
        return actualSeqCmpKVNextSum - actualSeqCmpKVPrefixSum;
    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
        tempLoopInfo.actualSeqCmpKVPrefixSum = static_cast<uint64_t>(bIdx * constInfo.cmpSeqSize);
        if (constInfo.actualLenDimsCmpKV != 0) {
            return actualSeqLengthsCmpKVGm.GetValue(bIdx);
        }
        return static_cast<int32_t>(constInfo.cmpSeqSize);
    } else {
        tempLoopInfo.actualSeqCmpKVPrefixSum = static_cast<uint64_t>(bIdx * constInfo.cmpSeqSize);
        if (constInfo.actualLenDimsCmpKV != 0) {
            return actualSeqLengthsCmpKVGm.GetValue(bIdx);
        }
        return (constInfo.cmpSeqSize != 0) ? static_cast<int32_t>(constInfo.cmpSeqSize) :
                                             actualOriS2Size / static_cast<int32_t>(constInfo.cmpRatio);
    }
}

template <typename SMLAT>
__aicore__ inline int32_t SparseFlashMlaVllmCsa<SMLAT>::GetCmpMaskS2Size(uint32_t bIdx, int32_t actualOriS2Size,
                                                                     int32_t actualCmpS2Size)
{
    (void)actualOriS2Size;
    int32_t residual = 0;
    if (constInfo.cmpResidualKVSize != 0) {
        residual = cmpResidualKVGm.GetValue(bIdx);
    }
    return actualCmpS2Size * static_cast<int32_t>(constInfo.cmpRatio) + residual;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::GetSparseActualSeqLen()
{
    // 行无效通过ori部分判断, ori部分如果有行无效那么ori和cmp都有
    if (static_cast<int32_t>(tempLoopInfo.s1EndIdx) < -(tempLoopInfo.actOriS2Size - tempLoopInfo.actS1Size)) {
        tempLoopInfo.actOriS2Size = 0;
        tempLoopInfo.actCmpS2Size = 0;
        return;
    }

    // 对于cmp部分还有top k, tempLoopInfo.actS2Size只针对cmp。
    // 因果可见长度是 q_idx+1，连续 indices（0..q_idx,-1）时有效条数等于该长度；
    // 出现 sparse gap（如 0..70,88,89,90,-1）时有效条数更少，gather 与计算都按真实有效条数走。
    int32_t thresHold = (tempLoopInfo.cmpMaskRight + tempLoopInfo.s1EndIdx + 1) / constInfo.cmpRatio;
    int32_t bound = Min(tempLoopInfo.actCmpS2Size,
                        Min(constInfo.sparseBlockCount * constInfo.sparseBlockSize, Max(thresHold, 0)));
    tempLoopInfo.actCmpS2Size = Min(bound, CountValidCmpSparseLen(bound));
}

template <typename SMLAT>
__aicore__ inline int32_t SparseFlashMlaVllmCsa<SMLAT>::CountValidCmpSparseLen(int32_t maxLen)
{
    if (maxLen <= 0) {
        return 0;
    }
    int64_t base;
    if constexpr (LAYOUT_T == SMLA_LAYOUT::BSND) {
        base = (static_cast<int64_t>(tempLoopInfo.bIdx) * constInfo.qSeqSize + tempLoopInfo.s1StartIdx) *
                   constInfo.kvHeadNum * constInfo.sparseBlockCount +
               static_cast<int64_t>(tempLoopInfo.n2Idx) * constInfo.sparseBlockCount;
    } else {
        base = (static_cast<int64_t>(tempLoopInfo.actualSeqQPrefixSum) + tempLoopInfo.s1StartIdx) *
                   constInfo.kvHeadNum * constInfo.sparseBlockCount +
               static_cast<int64_t>(tempLoopInfo.n2Idx) * constInfo.sparseBlockCount;
    }
    int32_t lo = 0;
    int32_t hi = maxLen;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (topKGm.GetValue(base + mid) < 0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::UpdateInnerLoopCond()
{
    if ((tempLoopInfo.actCmpS2Size == 0 && tempLoopInfo.actOriS2Size == 0) || (tempLoopInfo.actS1Size == 0)) {
        tempLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    tempLoopInfo.curActSeqLenIsZero = false;
    tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * constInfo.gSize) % constInfo.mBaseSize;
    tempLoopInfo.mBasicSizeTail =
        (tempLoopInfo.mBasicSizeTail == 0) ? constInfo.mBaseSize : tempLoopInfo.mBasicSizeTail;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *oriKV, __gm__ uint8_t *cmpKV, __gm__ uint8_t *oriSparseIndices,
    __gm__ uint8_t *cmpSparseIndices, __gm__ uint8_t *oriBlockTable, __gm__ uint8_t *cmpBlockTable,
    __gm__ uint8_t *cuSeqlensQ, __gm__ uint8_t *cuSeqlensKV, __gm__ uint8_t *cuSeqlensCmpKV, __gm__ uint8_t *seqUsedQ,
    __gm__ uint8_t *seqUsedKV, __gm__ uint8_t *seqUsedCmpKV, __gm__ uint8_t *cmpResidualKV,
    __gm__ uint8_t *oriTopkLength, __gm__ uint8_t *cmpTopkLength, __gm__ uint8_t *sinks, __gm__ uint8_t *metadata,
    __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
    const SparseFlashMlaVllmTilingData *__restrict tiling, __gm__ uint8_t *gmTiling, TPipe *tPipe)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx(); // vec:0-47
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx(); // cube:0-23
        aiCoreIdx = tmpBlockIdx;
    }

    // init tiling data
    tilingData = tiling;
    InitTilingData();
    if (KV_LAYOUT_T == SMLA_LAYOUT::TND && LAYOUT_T == SMLA_LAYOUT::TND) {
        InitActualSeqLen(cuSeqlensQ, cuSeqlensKV, cuSeqlensCmpKV);
    } else if (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
        InitActualSeqLen(seqUsedQ, cuSeqlensKV, cuSeqlensCmpKV);
    } else if ((KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND || KV_LAYOUT_T == SMLA_LAYOUT::BSND) &&
               LAYOUT_T == SMLA_LAYOUT::TND) {
        InitActualSeqLen(cuSeqlensQ, seqUsedKV, seqUsedCmpKV);
    } else if ((KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND || KV_LAYOUT_T == SMLA_LAYOUT::BSND)) {
        InitActualSeqLen(seqUsedQ, seqUsedKV, seqUsedCmpKV);
    }

    metadataGm.SetGlobalBuffer((__gm__ uint32_t *)metadata);
    InitCalcParamsEach();

    pipe = tPipe;
    // init global buffer
    queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
    oriKvGm.SetGlobalBuffer((__gm__ KV_T *)oriKV);
    cmpKvGm.SetGlobalBuffer((__gm__ KV_T *)cmpKV);
    if (constInfo.cmpResidualKVSize != 0) {
        cmpResidualKVGm.SetGlobalBuffer((__gm__ int32_t *)cmpResidualKV, constInfo.cmpResidualKVSize);
    }

    if (sinks != nullptr) {
        sinksGm.SetGlobalBuffer((__gm__ SINKS_T *)sinks);
    }

    attentionOutGm.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);
    softmaxLseGm.SetGlobalBuffer((__gm__ T *)softmaxLse);

    if ASCEND_IS_AIV {
        if (LAYOUT_T != SMLA_LAYOUT::TND) {
            if (constInfo.needInit) {
                InitOutputSingleCore();
            }
        }
    }

    if constexpr (PAGE_ATTENTION) {
        oriBlockTableGm.SetGlobalBuffer((__gm__ int32_t *)oriBlockTable);
        cmpBlockTableGm.SetGlobalBuffer((__gm__ int32_t *)cmpBlockTable);
    }
    topKGm.SetGlobalBuffer((__gm__ int32_t *)cmpSparseIndices);
    // SWA bounded replay: the tensor is optional; its presence is what tells the
    // band's left edge to follow the caller's per-token count (see below).
    constInfo.hasOriTopkLength = (oriTopkLength != nullptr);
    if (constInfo.hasOriTopkLength) {
        oriTopkLengthGm.SetGlobalBuffer((__gm__ int32_t *)oriTopkLength);
    }

    // workspace 内存排布
    // |Q--|mm1ResGm|vec1ResGm|mm2ResGm|vec2ResGm
    // |Core0_Q1-Core0_Q2-Core1_Q1-Core1_Q2....Core32_Q1-Core32_Q2|Core0_mmRes
    uint64_t offset = 0;
    mm1ResGm.SetGlobalBuffer(
        (__gm__ MM1_OUT_T *)(workspace + offset +
                             aiCoreIdx * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(MM1_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(MM1_OUT_T);

    vec1ResGm.SetGlobalBuffer(
        (__gm__ Q_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(KV_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(KV_T);

    mm2ResGm.SetGlobalBuffer(
        (__gm__ MM2_OUT_T *)(workspace + offset +
                             aiCoreIdx * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(MM2_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(MM2_OUT_T);

    vec2ResGm.SetGlobalBuffer(
        (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(T)));
    offset += GetBlockNum() * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(T);

    kvMergeGm_.SetGlobalBuffer(
        (__gm__ KV_T *)(workspace + offset + aiCoreIdx * 512 * 512 * MERGE_CACHE_GM_BUF_NUM * sizeof(KV_T)));
    offset += GetBlockNum() * 512 * 512 * 4 * sizeof(KV_T);

    if ASCEND_IS_AIV {
        vectorBlock.InitParams(constInfo, tilingData);
        vectorBlock.InitVec0GlobalTensor(kvMergeGm_, oriKvGm, cmpKvGm, oriBlockTableGm, cmpBlockTableGm);
        if (tilingData->baseParams.topkValueMode == 71 || tilingData->baseParams.topkValueMode == 72) {
            vectorBlock.InitSharedPackedRows((__gm__ int8_t *)metadata + constInfo.cmpRatio * 4096);
        }
        vectorBlock.InitVec1GlobalTensor(mm1ResGm, vec1ResGm, actualSeqLengthsQGm, actualSeqLengthsKVGm, topKGm,
                                         sinksGm, softmaxLseGm);
        vectorBlock.InitVec2GlobalTensor(accumOutGm, vec2ResGm, mm2ResGm, attentionOutGm);
    }

    if ASCEND_IS_AIC {
        cubeBlock.InitParams(constInfo);
        cubeBlock.InitMm1GlobalTensor(queryGm, oriKvGm, cmpKvGm, mm1ResGm);
        cubeBlock.InitMm2GlobalTensor(vec1ResGm, mm2ResGm, attentionOutGm);
        cubeBlock.InitPageAttentionInfo(oriKvGm, kvMergeGm_, oriBlockTableGm, cmpBlockTableGm);
    }
    // 要在InitParams之后执行
    if (pipe != nullptr) {
        InitBuffers();
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::InitCalcParamsEach()
{
    if (aiCoreIdx != 0) {
        constInfo.bN2Start = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_BN2_START_INDEX, false));
        constInfo.gS1Start = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_M_START_INDEX, false));
        constInfo.s2Start = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_S2_START_INDEX, false));
    }
    constInfo.bN2End = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_BN2_END_INDEX, false));
    constInfo.gS1End = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_M_END_INDEX, false));
    constInfo.s2End = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_S2_END_INDEX, false));
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::CalcParams(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start,
                                                            uint32_t s2LoopIdx, RunInfo &info)
{
    info.isValid = s2LoopIdx < tempLoopInfo.s2LoopTimes;
    info.loop = loop;
    info.cmpLoop = cmpLoop;
    info.bIdx = tempLoopInfo.bIdx;
    info.n2IdxReal = tempLoopInfo.n2Idx;

    info.gS1Idx = tempLoopInfo.gS1Idx;
    info.s1Idx = tempLoopInfo.gS1Idx / constInfo.gSize;
    info.s2Idx = s2LoopIdx;
    info.curSInnerLoopTimes = tempLoopInfo.s2LoopTimes;
    info.tndIsS2SplitCore = tempLoopInfo.tndIsS2SplitCore;
    info.tndCoreStartKVSplitPos = tempLoopInfo.tndCoreStartKVSplitPos;
    info.isBmm2Output = false;
    info.actS1Size = tempLoopInfo.actS1Size;

    // M方向的尾块
    info.actMBaseSize = tempLoopInfo.mBasicSizeTail;

    if ASCEND_IS_AIV {
        info.mSize = info.actMBaseSize;
        info.mSizeV = (info.mSize <= 16) ? info.mSize : ((CeilDiv(info.mSize, 16) + 1) / 2 * 16);
        info.mSizeVStart = 0;
        if (tmpBlockIdx % 2 == 1) {
            info.mSizeVStart = info.mSizeV;
            info.mSizeV = info.mSize - info.mSizeV;
        }
    }

    info.isFirstSInnerLoop = s2LoopIdx == s2Start;
    if (info.isFirstSInnerLoop) {
        tempLoopInfo.bn2IdxInCurCore++;
    }
    info.isLastS2Loop = (s2LoopIdx == (tempLoopInfo.s2LoopTimes - 1));
    info.bn2IdxInCurCore = tempLoopInfo.bn2IdxInCurCore - 1;

    uint64_t tndBIdxOffsetForQ = tempLoopInfo.actualSeqQPrefixSum * constInfo.qHeadNum * constInfo.headDim;
    uint64_t tndBIdxOffsetForKV = tempLoopInfo.actualSeqKVPrefixSum * constInfo.kvHeadNum * constInfo.headDim;
    uint64_t tndBIdxOffsetForCmpKV = tempLoopInfo.actualSeqCmpKVPrefixSum * constInfo.kvHeadNum * constInfo.headDim;

    if (info.isFirstSInnerLoop) {
        uint64_t s1HeadOffset = (info.gS1Idx / constInfo.gSize) * constInfo.qHeadNum;
        uint64_t qHeadOffset = info.n2Idx * constInfo.gSize + info.gS1Idx % constInfo.gSize;
        tensorACoreOffset = tndBIdxOffsetForQ + (s1HeadOffset + qHeadOffset) * constInfo.headDim;
        tensorBCoreOffset = tndBIdxOffsetForKV + info.n2Idx * constInfo.headDim; // 当前为PA场景，该变量失效
        tensorCmpBCoreOffset = tndBIdxOffsetForCmpKV + info.n2Idx * constInfo.headDim;
        if constexpr (LAYOUT_T == SMLA_LAYOUT::BSND) { // B,S1,N2 K
            topKBaseOffset = (info.bIdx * constInfo.qSeqSize + tempLoopInfo.s1StartIdx) * constInfo.kvHeadNum *
                                 constInfo.sparseBlockCount +
                             info.n2Idx * constInfo.sparseBlockCount;
        } else if (LAYOUT_T == SMLA_LAYOUT::TND) { // T N2 K
            topKBaseOffset = (tempLoopInfo.actualSeqQPrefixSum + tempLoopInfo.s1StartIdx) * constInfo.kvHeadNum *
                                 constInfo.sparseBlockCount +
                             info.n2Idx * constInfo.sparseBlockCount;
        }
    }
    info.tensorAOffset = tensorACoreOffset;
    info.tensorBOffset = tensorBCoreOffset;
    info.tensorCmpBOffset = tensorCmpBCoreOffset;
    info.attenOutOffset = tensorACoreOffset;
    info.topKBaseOffset = topKBaseOffset;

    if (s2LoopIdx < tempLoopInfo.oriLoopTimes) {
        // S2首次循环只能在ori_kv
        info.isOriOnly = true;
        info.relativeS2Idx = 0;
        uint64_t s2Offset = info.s2Idx * constInfo.s2BaseSize;
        if (s2LoopIdx + 1 == tempLoopInfo.oriLoopTimes) {
            info.actualSingleProcessSInnerSize = (tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1) - s2Offset;
        } else {
            info.actualSingleProcessSInnerSize = constInfo.s2BaseSize;
        }
        info.s2StartPoint = tempLoopInfo.oriMaskLeft;
        info.cmpS2IdLimit = (tempLoopInfo.cmpMaskRight + tempLoopInfo.s1EndIdx + 1) / constInfo.cmpRatio;
    } else {
        info.isOriOnly = false;
        info.relativeS2Idx = info.s2Idx - tempLoopInfo.oriLoopTimes;
        uint64_t s2Offset = (info.s2Idx - tempLoopInfo.oriLoopTimes) * constInfo.s2BaseSize;
        if (s2LoopIdx + 1 == tempLoopInfo.s2LoopTimes) {
            info.actualSingleProcessSInnerSize = tempLoopInfo.actCmpS2Size - s2Offset;
        } else {
            info.actualSingleProcessSInnerSize = constInfo.s2BaseSize;
        }
        info.s2StartPoint = 0;
        info.cmpS2IdLimit = (tempLoopInfo.cmpMaskRight + tempLoopInfo.s1EndIdx + 1) / constInfo.cmpRatio;
        if constexpr (HEAD_RATIO_ONE) {
            info.v0S2Start = static_cast<int32_t>(s2Offset);
            info.v0S2DealSize = static_cast<int32_t>(info.actualSingleProcessSInnerSize);
        } else {
            info.v0S2Start = 0;
            if (s2LoopIdx + 1 == tempLoopInfo.s2LoopTimes && s2LoopIdx == 2) {
                info.v0S2Start = 512;
            }
            info.v0S2DealSize = 512;
        }
    }

    info.actualSingleProcessSInnerSizeAlign =
        SMLAAlign(info.actualSingleProcessSInnerSize, SMLAVectorBlock<SMLAT>::BYTE_BLOCK);
    // On a full long-KV tile, subblock 0 owns the entire first QK panel.
    info.streamPackedQk = tilingData->cmpParams.cmpPackedInt8 && !info.isOriOnly &&
                          info.v0S2DealSize == 512 && info.actualSingleProcessSInnerSize == 512;
    if (info.isOriOnly) {
        info.v0S2Start = 0;
        info.v0S2DealSize = 0;
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::ComputeMm1(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = CeilDiv(info.actMBaseSize, constInfo.nBufferMBaseSize);
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        cubeBlock.ComputeMm1(info, mSplitInfo);
        if constexpr (HEAD_RATIO_ONE) {
            event_t eventIdFixWait = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::FIX_M));
            SetFlag<HardEvent::FIX_M>(eventIdFixWait);
            WaitFlag<HardEvent::FIX_M>(eventIdFixWait);
        }
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::ComputeMm2(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        if constexpr (HEAD_RATIO_ONE) {
            CrossCoreWaitFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C2);
        } else {
            CrossCoreWaitFlag(constInfo.syncV1C2);
        }
        cubeBlock.ComputeMm2(info, mSplitInfo);
        if constexpr (HEAD_RATIO_ONE) {
            event_t eventIdFixWait = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::FIX_M));
            SetFlag<HardEvent::FIX_M>(eventIdFixWait);
            WaitFlag<HardEvent::FIX_M>(eventIdFixWait);
        }
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V2);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::Process()
{
    uint32_t hasLoad = metadataGm.GetValue(GetAttrAbsIndex(aiCoreIdx, FA_CORE_ENABLE_INDEX, false));
    if (hasLoad == 0) {
        return;
    }
    if ASCEND_IS_AIV {
        vectorBlock.AllocEventID();
        vectorBlock.InitSoftmaxDefaultBuffer();
    } else {
        cubeBlock.AllocEventID();
    }
    ProcessBalance();
    if ASCEND_IS_AIV {
        vectorBlock.FreeEventID();
    } else {
        cubeBlock.FreeEventID();
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx)
{
    bIdx = bN2Idx / constInfo.kvHeadNum;
    n2Idx = bN2Idx % constInfo.kvHeadNum;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::ProcessBalance()
{
    RunInfo extraInfo[SMLA_PRELOAD_TASK_CACHE_SIZE];
    uint32_t gloop = 0;
    uint32_t cmpLoop = 0;
    uint32_t gS1LoopEnd = 0;
    bool globalLoopStart = true;

    if ASCEND_IS_AIC {
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE2>(3);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE2>(3);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE2>(3);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE2>(3);
    }

    // 适配左闭右开
    if (constInfo.bN2Start == constInfo.bN2End) {
        if (constInfo.gS1Start != constInfo.gS1End || constInfo.s2Start != constInfo.s2End) {
            constInfo.bN2End += 1;
        }
    } else if ((constInfo.gS1End != 0) || (constInfo.s2End != 0)) {
        constInfo.bN2End += 1;
    }

    for (uint32_t bN2LoopIdx = constInfo.bN2Start; bN2LoopIdx < constInfo.bN2End; bN2LoopIdx++) {
        GetBN2Idx(bN2LoopIdx, tempLoopInfo.bIdx, tempLoopInfo.n2Idx);
        tempLoopInfo.actS1Size = GetActualSeqLenQ(tempLoopInfo.bIdx); // 获取actualSeqLength
        bool isS1ZeroAndLastBatch = (tempLoopInfo.actS1Size == 0) && ((constInfo.outputLayout == SMLA_LAYOUT::BSND) ||
                                                                      (bN2LoopIdx + 1 == constInfo.bN2End));
        uint32_t gS1SplitNum = CeilDiv(tempLoopInfo.actS1Size * constInfo.gSize, constInfo.mBaseSize);

        // 当处于最后一个BN2时, 且gS1End为0时, 说明当前BN2里的所有数据都在当前核处理
        gS1LoopEnd = (bN2LoopIdx + 1 == constInfo.bN2End && constInfo.gS1End != 0) ? constInfo.gS1End : gS1SplitNum;
        // 当处于最后一个BN2且当前S1为0时，需要进入循环计算preload导致的未完成的部分
        gS1LoopEnd = isS1ZeroAndLastBatch ? gS1LoopEnd + 1 : gS1LoopEnd;
        for (uint32_t gS1LoopIdx = constInfo.gS1Start; gS1LoopIdx < gS1LoopEnd; gS1LoopIdx++) {
            tempLoopInfo.actOriS2Size = GetActualSeqLenKV(tempLoopInfo.bIdx);
            tempLoopInfo.actCmpS2Size = GetActualSeqLenCmpKV(tempLoopInfo.bIdx, tempLoopInfo.actOriS2Size);
            // 计算需要的数据, 避免重复计算
            tempLoopInfo.gS1Idx = gS1LoopIdx * constInfo.mBaseSize;
            tempLoopInfo.s1StartIdx = tempLoopInfo.gS1Idx / constInfo.gSize;
            tempLoopInfo.s1EndIdx =
                Min((tempLoopInfo.s1StartIdx + constInfo.mBaseSize / constInfo.gSize - 1), tempLoopInfo.actS1Size - 1);

            // 此处均为闭区间
            tempLoopInfo.oriMaskRight = tempLoopInfo.actOriS2Size - tempLoopInfo.actS1Size +
                                        static_cast<int32_t>(tempLoopInfo.s1EndIdx) + constInfo.oriWinRight;
            tempLoopInfo.oriMaskLeft = Max(tempLoopInfo.actOriS2Size - tempLoopInfo.actS1Size +
                                               static_cast<int32_t>(tempLoopInfo.s1EndIdx) - constInfo.oriWinLeft,
                                           0);
            // SWA bounded replay: in band mode a supplied ori_topk_length is how
            // many ori KV entries this query token may see. Keep that many ending
            // at the same right edge; max() keeps ori_win_left as the upper
            // bound, so this only ever narrows. The row is the token here, since
            // this template runs one S1 row per tile (mBaseSize == gSize).
            if (constInfo.hasOriTopkLength && constInfo.oriMaskMode == 4U) {
                uint64_t qTokenOffset =
                    tempLoopInfo.actualSeqQPrefixSum + static_cast<uint64_t>(tempLoopInfo.s1EndIdx);
                int32_t rowLen =
                    oriTopkLengthGm.GetValue(qTokenOffset * constInfo.kvHeadNum + tempLoopInfo.n2Idx);
                if (rowLen > 0) {
                    tempLoopInfo.oriMaskLeft = Max(tempLoopInfo.oriMaskLeft, tempLoopInfo.oriMaskRight - rowLen + 1);
                }
            }
            int32_t cmpMaskS2Size =
                GetCmpMaskS2Size(tempLoopInfo.bIdx, tempLoopInfo.actOriS2Size, tempLoopInfo.actCmpS2Size);
            tempLoopInfo.cmpMaskRight = cmpMaskS2Size - tempLoopInfo.actS1Size;
            GetSparseActualSeqLen();
            UpdateInnerLoopCond();

            uint32_t oriS2Size = tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1;
            uint32_t oriSplitNum = 0;
            uint32_t cmpSplitNum = 0;
            uint32_t cmpS2Size = 0;
            bool isEnd = (bN2LoopIdx + 1 == constInfo.bN2End) && (gS1LoopIdx + 1 == gS1LoopEnd);
            if (tempLoopInfo.curActSeqLenIsZero) {
                if ASCEND_IS_AIV {
                    InitAllZeroOutput(tempLoopInfo.bIdx, tempLoopInfo.s1StartIdx, tempLoopInfo.n2Idx);
                }
                if (!isEnd) {
                    continue;
                }
            } else {
                oriSplitNum = CeilDiv(oriS2Size, constInfo.s2BaseSize);
                cmpS2Size = tempLoopInfo.actCmpS2Size;
                cmpSplitNum = CeilDiv(cmpS2Size, constInfo.s2BaseSize);
            }

            uint32_t s2SplitNum = oriSplitNum + cmpSplitNum;
            constexpr uint32_t V0_SPLIT = 32; // align to 32
            uint32_t v0OriSize = CeilDiv(oriS2Size * cmpS2Size, oriS2Size + cmpS2Size);
            if (cmpS2Size > V0_SPLIT * oriSplitNum) {
                v0OriSize = SMLAAlign(v0OriSize, V0_SPLIT * oriSplitNum);
            }
            uint32_t v0CmpSize = cmpS2Size - v0OriSize;

            tempLoopInfo.oriLoopTimes = oriSplitNum;
            tempLoopInfo.cmpLoopTimes = cmpSplitNum;
            tempLoopInfo.s2LoopTimes = s2SplitNum;
            tempLoopInfo.v0OriSize = v0OriSize;
            tempLoopInfo.v0CmpSize = v0CmpSize;

            uint32_t s2LoopEnd = (isEnd && constInfo.s2End != 0) ? constInfo.s2End : tempLoopInfo.s2LoopTimes;
            tempLoopInfo.s2LoopTimes = s2LoopEnd;
            // 分核修改后需要打开
            // 当前s2是否被切，决定了输出是否要写到attenOut上
            tempLoopInfo.tndIsS2SplitCore = ((constInfo.s2Start == 0) && (s2LoopEnd == s2SplitNum)) ? false : true;
            tempLoopInfo.tndCoreStartKVSplitPos = globalLoopStart ? constInfo.coreStartKVSplitPos : 0;
            uint32_t extraLoop = isEnd ? 2 : 0;
            uint32_t curTopKIdx = 0;
            for (uint32_t s2LoopIdx = constInfo.s2Start; s2LoopIdx < (s2LoopEnd + extraLoop); s2LoopIdx++) {
                PreloadPipeline(gloop, cmpLoop, constInfo.s2Start, s2LoopIdx, extraInfo);
                ++gloop;
                if (s2LoopIdx >= tempLoopInfo.oriLoopTimes && s2LoopIdx < s2LoopEnd) { // 用于判断v0使用的循环GM的id
                    ++cmpLoop;
                }
            }
            globalLoopStart = false;
            constInfo.s2Start = 0;
        }
        constInfo.gS1Start = 0;
    }
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag(3);
        CrossCoreWaitFlag(3);
        CrossCoreWaitFlag(3);
        CrossCoreWaitFlag(3);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmCsa<SMLAT>::PreloadPipeline(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start,
                                                                 uint64_t s2LoopIdx,
                                                                 RunInfo extraInfo[SMLA_PRELOAD_TASK_CACHE_SIZE])
{
    RunInfo &extraInfo0 = extraInfo[loop % SMLA_PRELOAD_TASK_CACHE_SIZE];       // 本轮任务
    RunInfo &extraInfo2 = extraInfo[(loop + 2) % SMLA_PRELOAD_TASK_CACHE_SIZE]; // 上一轮任务
    RunInfo &extraInfo1 = extraInfo[(loop + 1) % SMLA_PRELOAD_TASK_CACHE_SIZE]; // 上两轮任务

    CalcParams(loop, cmpLoop, s2Start, s2LoopIdx, extraInfo0);
    if constexpr (!HEAD_RATIO_ONE) {
        if (extraInfo0.isValid) {
            if ASCEND_IS_AIC {
                if (!extraInfo0.isOriOnly) {
                    CrossCoreWaitFlag(extraInfo0.streamPackedQk ? PACKED_QK_PREFIX_READY : constInfo.syncV0C1);
                }
                ComputeMm1(extraInfo0);
            } else {
                if (extraInfo0.isFirstSInnerLoop) {
                    CrossCoreWaitFlag(3);
                }
                vectorBlock.ProcessVec0L(extraInfo0);
                if (!extraInfo0.isOriOnly) {
                    CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
                }
            }
        }
        if (extraInfo2.isValid) {
            if ASCEND_IS_AIV {
                vectorBlock.ProcessVec1L(extraInfo2);
            }
            if ASCEND_IS_AIC {
                ComputeMm2(extraInfo2);
                if (extraInfo2.isLastS2Loop) {
                    CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE2>(3);
                }
            }
        }
        if (extraInfo1.isValid) {
            if ASCEND_IS_AIV {
                vectorBlock.ProcessVec2L(extraInfo1);
            }
            extraInfo1.isValid = false;
        }
    } else {
        if (extraInfo0.isValid) {
            if ASCEND_IS_AIV {
                if (extraInfo0.isFirstSInnerLoop) {
                    CrossCoreWaitFlag(3);
                }
                vectorBlock.ProcessVec0L(extraInfo0);
                if (!extraInfo0.isOriOnly) {
                    CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
                }
            }
        }
        if (extraInfo2.isValid) {
            if ASCEND_IS_AIV {
                vectorBlock.ProcessVec1L(extraInfo2);
            }
            if ASCEND_IS_AIC {
                ComputeMm2(extraInfo2);
                if (extraInfo2.isLastS2Loop) {
                    CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE2>(3);
                }
            }
        }
        if (extraInfo1.isValid) {
            if ASCEND_IS_AIV {
                vectorBlock.ProcessVec2L(extraInfo1);
            }
            extraInfo1.isValid = false;
        }
        if (extraInfo0.isValid) {
            if ASCEND_IS_AIC {
                if (!extraInfo0.isOriOnly) {
                    CrossCoreWaitFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(
                        extraInfo0.streamPackedQk ? PACKED_QK_PREFIX_READY : constInfo.syncV0C1);
                }
                ComputeMm1(extraInfo0);
            }
        }
    }
}

} // namespace SMLAKernel
#endif // SPARSE_FLASH_MLA_VLLM_CSA_KERNEL_H
