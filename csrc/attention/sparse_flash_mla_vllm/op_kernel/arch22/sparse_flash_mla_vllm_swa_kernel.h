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
 * \file sparse_flash_mla_vllm_swa_kernel.h
 * \brief
 */

#ifndef SPARSE_FLASH_MLA_VLLM_SWA_KERNEL_H
#define SPARSE_FLASH_MLA_VLLM_SWA_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_mla_vllm_common_arch22.h"
#include "sparse_flash_mla_vllm_swa_block_cube.h"
#include "sparse_flash_mla_vllm_swa_block_vector.h"
#include "sparse_flash_mla_vllm_arch22_metadata.h"

namespace SMLAKernel {
using namespace matmul;
using namespace optiling;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用Bngs1Param临时存放B、N、S1轴相关的信息；同时减少重复计算
struct SwaTempLoopInfo {
    uint32_t bn2IdxInCurCore = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t s2LoopTimes = 0U; // S2方向循环的总次数，无论TND还是BXXD都是等于实际次数，不用减1
    uint64_t s2BasicSizeTail = 0U; // S2方向循环的尾基本块大小

    int32_t actS1Size = 0; // TND场景下当前Batch循环处理的S1轴的大小
    int32_t actOriS2Size = 0;
    int32_t actCmpS2Size = 0;

    bool curActSeqLenIsZero = false;
    bool hasInvalidRow = false;
    bool tndIsS2SplitCore = false;
    bool resv;
    uint32_t tndCoreStartKVSplitPos = 0;
    uint32_t gS1Idx = 0U;
    uint32_t s1StartIdx = 0;
    uint32_t s1EndIdx = 0;
    uint64_t mBasicSizeTail = 0U; // gS1方向循环的尾基本块大小
    uint32_t cmpLoopTimes = 0;
    uint32_t oriLoopTimes = 0;
    uint32_t oriCmpMixLoopTimes = 0;
    uint32_t cmpMixSize = 0;

    int32_t oriMaskRight = 0;
    int32_t oriMaskLeft = 0;
    int32_t cmpMaskRight = 0;

    uint64_t actualSeqQPrefixSum = 0;
    uint64_t actualSeqKVPrefixSum = 0;
    uint64_t actualSeqCmpKVPrefixSum = 0;
};

template <typename SMLAT>
class SparseFlashMlaVllmSwa {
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

    __aicore__ inline SparseFlashMlaVllmSwa(){};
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
    static constexpr int TEMPLATE_MODE = SMLAT::templateMode;
    static constexpr bool FLASH_DECODE = SMLAT::flashDecode;
    static constexpr SMLA_LAYOUT LAYOUT_T = SMLAT::layout;
    static constexpr SMLA_LAYOUT KV_LAYOUT_T = SMLAT::kvLayout;

    static constexpr uint32_t PRELOAD_NUM = 2;
    static constexpr uint32_t N_BUFFER_M_BASIC_SIZE = 256;
    static constexpr uint32_t SMLA_PRELOAD_TASK_CACHE_SIZE = 3;

    static constexpr uint32_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint32_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint32_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint32_t SYNC_C2_V2_FLAG = 9;
    static constexpr uint32_t MERGE_CACHE_GM_BUF_NUM = 3;

    static constexpr uint64_t SYNC_MM2RES_BUF1_FLAG = 10;
    static constexpr uint64_t SYNC_MM2RES_BUF2_FLAG = 11;
    static constexpr uint64_t SYNC_FDOUTPUT_BUF_FLAG = 12;

    static constexpr uint64_t headDim = 512ULL;
    static constexpr uint64_t headDimAlign = 512ULL;
    static constexpr uint32_t msdIterNum = 2U;

    static constexpr uint32_t dbWorkspaceRatio = PRELOAD_NUM;

    const SparseFlashMlaVllmTilingData *__restrict tilingData = nullptr;

    TPipe *pipe = nullptr;
    GlobalTensor<uint32_t> metadataGm;

    uint64_t mSizeVStart = 0ULL;
    int64_t threshold = 0;
    uint64_t s2BatchBaseOffset = 0;
    uint64_t tensorACoreOffset = 0ULL;
    uint64_t tensorBCoreOffset = 0ULL;
    uint64_t tensorCmpBCoreOffset = 0ULL;
    uint64_t attenOutOffset = 0ULL;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;

    ConstInfo constInfo{};
    SwaTempLoopInfo tempLoopInfo{};

    SWACubeBlock<SMLAT> cubeBlock;
    SWAVectorBlock<SMLAT> vectorBlock;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> oriKvGm;
    GlobalTensor<KV_T> cmpKvGm;
    GlobalTensor<SINKS_T> sinksGm;

    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<T> softmaxLseGm;

    GlobalTensor<int32_t> oriBlockTableGm;
    GlobalTensor<int32_t> cmpBlockTableGm;
    GlobalTensor<int32_t> oriSparseIndicesGm;
    GlobalTensor<int32_t> oriTopkLengthGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<int32_t> actualSeqLengthsCmpKVGm;
    GlobalTensor<int32_t> cmpResidualKVGm;

    // workspace
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;

    GlobalTensor<UPDATE_T> vec2ResGm;

    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<T> accumOutGm;
    // ================================Init functions==================================
    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsKv);
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsKV,
                                            __gm__ uint8_t *actualSeqLengthsCmpKV);
    __aicore__ inline void InitOutputSingleCore();
    // ================================Process functions================================
    __aicore__ inline void ProcessBalance();
    __aicore__ inline void PreloadPipeline(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start, uint64_t s2LoopIdx,
                                           RunInfo extraInfo[SMLA_PRELOAD_TASK_CACHE_SIZE]);
    // ================================Offset Calc=====================================
    __aicore__ inline void GetSparseActualSeqLen();
    __aicore__ inline void UpdateInnerLoopCond();
    __aicore__ inline void CalcParams(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start, uint32_t s2LoopIdx,
                                      RunInfo &info);
    __aicore__ inline int32_t GetActualSeqLenQ(uint32_t bIdx);
    __aicore__ inline int32_t GetActualSeqLenKV(uint32_t bIdx);
    __aicore__ inline uint32_t GetOriSparseActualSeqLen();
    __aicore__ inline int32_t GetActualSeqLenCmpKV(uint32_t bIdx, int32_t actualOriS2Size);
    __aicore__ inline int32_t GetCmpMaskS2Size(uint32_t bIdx, int32_t actualOriS2Size, int32_t actualCmpS2Size);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx);
    // ================================Mm1==============================================
    __aicore__ inline void ComputeMm1(const RunInfo &info);
    // ================================Mm2==============================================
    __aicore__ inline void ComputeMm2(const RunInfo &info);
    __aicore__ inline void InitAllZeroOutput(uint32_t bIdx, uint32_t inValidRowS1StartIdx, int32_t inValidRowCount,
                                             uint32_t n2Idx);
};

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitTilingData()
{
    // singleCoreParams
    // singleCoreTensorSize
    constInfo.mmResUbSize = tilingData->baseParams.mmResUbSize;
    constInfo.bmm2ResUbSize = tilingData->baseParams.bmm2ResUbSize;
    constInfo.usedCoreNum = tilingData->baseParams.usedCoreNum;
    // baseParams
    constInfo.batchSize = tilingData->baseParams.batchSize;
    constInfo.gSize = tilingData->baseParams.nNumOfQInOneGroup;
    constInfo.kvHeadNum = (tilingData->baseParams.kvHeadNum == 0) ? 1 : tilingData->baseParams.kvHeadNum;
    constInfo.qHeadNum = constInfo.gSize * constInfo.kvHeadNum;
    constInfo.kvSeqSize = tilingData->baseParams.kvSeqSize;
    constInfo.qSeqSize = tilingData->baseParams.qSeqSize;
    constInfo.oriMaxBlockNumPerBatch = tilingData->baseParams.oriMaxBlockNumPerBatch;
    constInfo.kvCacheBlockSize = tilingData->baseParams.paBlockSize;

    constInfo.paOriBlockSize = tilingData->baseParams.oriBlockSize;
    constInfo.paCmpBlockSize = tilingData->baseParams.cmpBlockSize;
    constInfo.outputLayout = static_cast<SMLA_LAYOUT>(tilingData->baseParams.outputLayout);
    constInfo.headDim = headDim;
    constInfo.oriMaskMode = tilingData->baseParams.oriMaskMode;
    constInfo.oriKvStride0 = tilingData->baseParams.oriKvStride0;
    constInfo.oriWinLeft = tilingData->baseParams.oriWinLeft;
    constInfo.oriWinRight = tilingData->baseParams.oriWinRight;
    constInfo.hasOriSparseIndices = tilingData->baseParams.hasOriSparseIndices != 0;
    constInfo.oriSparseIndexWidth = tilingData->baseParams.oriSparseIndexWidth;
    constInfo.returnSoftmaxLse = tilingData->baseParams.returnSoftmaxLse;

    constInfo.actualLenDimsQ = tilingData->baseParams.actualLenDimsQ;
    constInfo.actualLenDimsKV = tilingData->baseParams.actualLenDimsKV;
    constInfo.actualLenDimsCmpKV = tilingData->baseParams.actualLenDimsCmpKV;
    constInfo.cmpResidualKVSize = tilingData->baseParams.cmpResidualKVSize;

    // innerSplitParams
    constInfo.mBaseSize = tilingData->baseParams.mBaseSize;
    constInfo.s2BaseSize = tilingData->baseParams.s2BaseSize;
    constInfo.sparseBlockSize = tilingData->baseParams.sparseBlockSize;

    constInfo.preLoadNum = PRELOAD_NUM;
    constInfo.nBufferMBaseSize = N_BUFFER_M_BASIC_SIZE;
    constInfo.syncV0C1 = SYNC_V0_C1_FLAG;
    constInfo.syncC1V1 = SYNC_C1_V1_FLAG;
    constInfo.syncV1C2 = SYNC_V1_C2_FLAG;
    constInfo.syncC2V2 = SYNC_C2_V2_FLAG;
    constInfo.templateMode = TEMPLATE_MODE;

    // cmp
    if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
        constInfo.cmpRatio = tilingData->cmpParams.cmpRatio;
        constInfo.cmpMaskMode = tilingData->cmpParams.cmpMaskMode;
        constInfo.cmpKvStride0 = tilingData->cmpParams.cmpKvStride0;
        constInfo.cmpMaxBlockNumPerBatch = tilingData->cmpParams.cmpMaxBlockNumPerBatch;
        constInfo.cmpSeqSize = tilingData->cmpParams.cmpKvSeqSize;
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        vectorBlock.InitBuffers(pipe);
    } else {
        cubeBlock.InitBuffers(pipe);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                  __gm__ uint8_t *actualSeqLengthsKv)
{
    if (constInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKv, constInfo.actualLenDimsKV);
    }
    if (constInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ, constInfo.actualLenDimsQ);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                  __gm__ uint8_t *actualSeqLengthsKV,
                                                                  __gm__ uint8_t *actualSeqLengthsCmpKV)
{
    if (constInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKV, constInfo.actualLenDimsKV);
    }
    if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
        if (constInfo.actualLenDimsCmpKV != 0) {
            actualSeqLengthsCmpKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsCmpKV,
                                                    constInfo.actualLenDimsCmpKV);
        }
    }
    if (constInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ, constInfo.actualLenDimsQ);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitAllZeroOutput(uint32_t bIdx, uint32_t inValidRowS1StartIdx,
                                                                   int32_t inValidRowCount, uint32_t n2Idx)
{
    if (constInfo.outputLayout == SMLA_LAYOUT::TND) {
        if (tempLoopInfo.actS1Size == 0) {
            return;
        }
        uint32_t tBase = actualSeqLengthsQGm.GetValue(bIdx);
        uint64_t attenOutOffset =
            (tBase + inValidRowS1StartIdx) * constInfo.kvHeadNum * constInfo.gSize * constInfo.headDim +
            n2Idx * constInfo.gSize * constInfo.headDim;                        // N2轴偏移
        uint64_t lseOffset = (tBase + inValidRowS1StartIdx) * constInfo.gSize + // T轴、s1轴偏移
                             n2Idx * constInfo.qSeqSize * constInfo.gSize;      // N2轴偏移
        if (constInfo.kvHeadNum == 1 || inValidRowCount <= 1) {
            matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset],
                                      inValidRowCount * constInfo.gSize * constInfo.headDim, 0);
        } else {
            uint64_t attenOutRowStride = constInfo.qHeadNum * constInfo.headDim;
            for (int32_t rowIdx = 0; rowIdx < inValidRowCount; ++rowIdx) {
                matmul::InitOutput<OUT_T>(
                    attentionOutGm[attenOutOffset + static_cast<uint64_t>(rowIdx) * attenOutRowStride],
                    constInfo.gSize * constInfo.headDim, 0);
            }
        }
        if (constInfo.returnSoftmaxLse) {
            matmul::InitOutput<T>(softmaxLseGm[lseOffset], inValidRowCount * constInfo.gSize, 0);
        }
    } else if (constInfo.outputLayout == SMLA_LAYOUT::BSND) {
        uint64_t attenOutOffset =
            bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.gSize * constInfo.headDim +
            inValidRowS1StartIdx * constInfo.kvHeadNum * constInfo.gSize * constInfo.headDim +
            n2Idx * constInfo.gSize * constInfo.headDim;                                         // N2轴偏移
        uint64_t lseOffset = bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.gSize + // B轴偏移
                             n2Idx * constInfo.qSeqSize * constInfo.gSize +                      // N2轴偏移
                             inValidRowS1StartIdx * constInfo.gSize;                             // S1轴偏移
        if (constInfo.kvHeadNum == 1 || inValidRowCount <= 1) {
            matmul::InitOutput<OUT_T>(attentionOutGm[attenOutOffset],
                                      inValidRowCount * constInfo.gSize * constInfo.headDim, 0);
        } else {
            uint64_t attenOutRowStride = constInfo.qHeadNum * constInfo.headDim;
            for (int32_t rowIdx = 0; rowIdx < inValidRowCount; ++rowIdx) {
                matmul::InitOutput<OUT_T>(
                    attentionOutGm[attenOutOffset + static_cast<uint64_t>(rowIdx) * attenOutRowStride],
                    constInfo.gSize * constInfo.headDim, 0);
            }
        }
        if (constInfo.returnSoftmaxLse) {
            matmul::InitOutput<T>(softmaxLseGm[lseOffset], inValidRowCount * constInfo.gSize, 0);
        }
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitOutputSingleCore()
{
    uint32_t coreNum = GetBlockNum();
    if (coreNum != 0) {
        uint64_t totalOutputSize = constInfo.batchSize * constInfo.qHeadNum * constInfo.qSeqSize * constInfo.headDim;
        uint64_t singleCoreSize = (totalOutputSize + (2 * coreNum) - 1) / (2 * coreNum); // 2 means c:v = 1:2
        uint64_t offset = tmpBlockIdx * singleCoreSize;
        if (offset < totalOutputSize) {
            uint64_t tailSize = totalOutputSize - offset;
            uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
            if (singleInitOutputSize > 0) {
                matmul::InitOutput<OUT_T>(attentionOutGm[offset], singleInitOutputSize, 0);
            }
        }
        SyncAll();
    }
}

template <typename SMLAT>
__aicore__ inline int32_t SparseFlashMlaVllmSwa<SMLAT>::GetActualSeqLenQ(uint32_t bIdx)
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
__aicore__ inline int32_t SparseFlashMlaVllmSwa<SMLAT>::GetActualSeqLenKV(uint32_t bIdx)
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
__aicore__ inline int32_t SparseFlashMlaVllmSwa<SMLAT>::GetActualSeqLenCmpKV(uint32_t bIdx, int32_t actualOriS2Size)
{
    (void)actualOriS2Size;
    if constexpr (TEMPLATE_MODE != HCA_TEMPLATE) {
        return 0;
    }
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
__aicore__ inline int32_t SparseFlashMlaVllmSwa<SMLAT>::GetCmpMaskS2Size(uint32_t bIdx, int32_t actualOriS2Size,
                                                                     int32_t actualCmpS2Size)
{
    (void)actualOriS2Size;
    if constexpr (TEMPLATE_MODE != HCA_TEMPLATE) {
        return actualOriS2Size;
    }
    int32_t residual = 0;
    if (constInfo.cmpResidualKVSize != 0) {
        residual = cmpResidualKVGm.GetValue(bIdx);
    }
    return actualCmpS2Size * static_cast<int32_t>(constInfo.cmpRatio) + residual;
}

template <typename SMLAT>
__aicore__ inline uint32_t SparseFlashMlaVllmSwa<SMLAT>::GetOriSparseActualSeqLen()
{
    if (!constInfo.hasOriSparseIndices || constInfo.oriSparseIndexWidth == 0 || tempLoopInfo.actOriS2Size <= 0) {
        return 0;
    }
    uint64_t qTokenOffset = tempLoopInfo.actualSeqQPrefixSum + tempLoopInfo.s1StartIdx;
    uint64_t topkLenOffset = qTokenOffset * constInfo.kvHeadNum + tempLoopInfo.n2Idx;
    if (!constInfo.hasOriTopkLength) {
        return 0;
    }
    int32_t topkLen = oriTopkLengthGm.GetValue(topkLenOffset);
    if (topkLen <= 0) {
        return 0;
    }
    return Min(static_cast<uint32_t>(topkLen), constInfo.oriSparseIndexWidth);
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::GetSparseActualSeqLen()
{
    // 行无效通过ori部分判断, ori部分如果有行无效那么ori和cmp都有
    if (static_cast<int32_t>(tempLoopInfo.s1EndIdx) < -(tempLoopInfo.actOriS2Size - tempLoopInfo.actS1Size)) {
        tempLoopInfo.actOriS2Size = 0;
        tempLoopInfo.actCmpS2Size = 0;
        return;
    }

    // 对于cmp部分还有top k, tempLoopInfo.actS2Size只针对cmp
    if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
        int32_t thresHold = (tempLoopInfo.cmpMaskRight + tempLoopInfo.s1EndIdx + 1) / constInfo.cmpRatio;
        tempLoopInfo.actCmpS2Size = Min(tempLoopInfo.actCmpS2Size, Max(thresHold, 0));
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::UpdateInnerLoopCond()
{
    if ((tempLoopInfo.actCmpS2Size == 0 && tempLoopInfo.actOriS2Size == 0) || (tempLoopInfo.actS1Size == 0)) {
        tempLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    tempLoopInfo.curActSeqLenIsZero = false;
    tempLoopInfo.mBasicSizeTail =
        ((tempLoopInfo.s1EndIdx - tempLoopInfo.s1StartIdx + 1) * constInfo.gSize) % constInfo.mBaseSize;
    tempLoopInfo.mBasicSizeTail =
        (tempLoopInfo.mBasicSizeTail == 0) ? constInfo.mBaseSize : tempLoopInfo.mBasicSizeTail;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::Init(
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
    constInfo.hasOriTopkLength = (oriTopkLength != nullptr);
    if (constInfo.hasOriTopkLength) {
        oriTopkLengthGm.SetGlobalBuffer((__gm__ int32_t *)oriTopkLength);
    }
    (void)cmpTopkLength;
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
    if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
        cmpKvGm.SetGlobalBuffer((__gm__ KV_T *)cmpKV);
        if (constInfo.cmpResidualKVSize != 0) {
            cmpResidualKVGm.SetGlobalBuffer((__gm__ int32_t *)cmpResidualKV, constInfo.cmpResidualKVSize);
        }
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
        if (constInfo.hasOriSparseIndices) {
            oriSparseIndicesGm.SetGlobalBuffer((__gm__ int32_t *)oriSparseIndices);
        }
        if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
            cmpBlockTableGm.SetGlobalBuffer((__gm__ int32_t *)cmpBlockTable);
        }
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

    if (constInfo.hasOriSparseIndices) {
        kvMergeGm_.SetGlobalBuffer(
            (__gm__ KV_T *)(workspace + offset + aiCoreIdx * 512 * 512 * MERGE_CACHE_GM_BUF_NUM * sizeof(KV_T)));
        offset += static_cast<uint64_t>(GetBlockNum()) * 512 * 512 * MERGE_CACHE_GM_BUF_NUM * sizeof(KV_T);
    }

    if ASCEND_IS_AIV {
        vectorBlock.InitParams(constInfo, tilingData);
        if (constInfo.hasOriSparseIndices) {
            vectorBlock.InitVec0GlobalTensor(kvMergeGm_, oriKvGm, oriBlockTableGm, oriSparseIndicesGm);
        }
        vectorBlock.InitVec1GlobalTensor(mm1ResGm, vec1ResGm, actualSeqLengthsQGm, actualSeqLengthsKVGm, sinksGm,
                                         softmaxLseGm, oriSparseIndicesGm, oriTopkLengthGm);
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
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::InitCalcParamsEach()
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
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::CalcParams(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start,
                                                            uint32_t s2LoopIdx, RunInfo &info)
{
    info.isValid = s2LoopIdx < tempLoopInfo.s2LoopTimes;
    info.loop = loop;
    info.cmpLoop = cmpLoop;
    info.bIdx = tempLoopInfo.bIdx;
    info.gS1Idx = tempLoopInfo.gS1Idx;
    info.s1Idx = tempLoopInfo.gS1Idx / constInfo.gSize;
    info.s2Idx = s2LoopIdx;
    info.n2IdxReal = tempLoopInfo.n2Idx;

    info.curSInnerLoopTimes = tempLoopInfo.s2LoopTimes;
    info.tndIsS2SplitCore = tempLoopInfo.tndIsS2SplitCore;
    info.tndCoreStartKVSplitPos = tempLoopInfo.tndCoreStartKVSplitPos;
    info.isBmm2Output = false;
    info.actS1Size = tempLoopInfo.actS1Size;
    info.oriDealSize =
        tempLoopInfo.oriMaskRight + tempLoopInfo.s1StartIdx - tempLoopInfo.oriMaskLeft - tempLoopInfo.s1EndIdx;
    info.cmpMaskRight = tempLoopInfo.cmpMaskRight;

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
        tensorBCoreOffset = tndBIdxOffsetForKV + info.n2Idx * constInfo.headDim;
        tensorCmpBCoreOffset = tndBIdxOffsetForCmpKV + info.n2Idx * constInfo.headDim;
    }
    info.tensorAOffset = tensorACoreOffset;
    info.tensorBOffset = tensorBCoreOffset;
    info.tensorCmpBOffset = tensorCmpBCoreOffset;
    info.attenOutOffset = tensorACoreOffset;
    if constexpr (LAYOUT_T == SMLA_LAYOUT::TND) {
        info.qTokenOffset = tempLoopInfo.actualSeqQPrefixSum + info.s1Idx;
    } else {
        info.qTokenOffset = info.bIdx * constInfo.qSeqSize + info.s1Idx;
    }

    if constexpr (TEMPLATE_MODE == SWA_TEMPLATE) {
        // SWA只有ori_kv
        info.isOriOnly = true;
        info.isOriCmpMix = false;
        info.relativeS2Idx = 0;
        uint64_t s2Offset = info.s2Idx * constInfo.s2BaseSize;
        if (s2LoopIdx + 1 == tempLoopInfo.oriLoopTimes) {
            info.actualSingleProcessSInnerOriSize =
                (tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1) - s2Offset;
        } else {
            info.actualSingleProcessSInnerOriSize = constInfo.s2BaseSize;
        }
        info.actualSingleProcessSInnerSize = info.actualSingleProcessSInnerOriSize;
        info.s2StartPoint = constInfo.hasOriSparseIndices ? 0 : tempLoopInfo.oriMaskLeft;
        info.cmpS2IdLimit = 0;
    } else { // HCA_TEMPLATE场景
        if (s2LoopIdx < tempLoopInfo.oriLoopTimes) {
            // S2首次循环只能在ori_kv
            info.isOriOnly = true;
            info.isOriCmpMix = false;
            info.relativeS2Idx = 0;
            uint64_t s2Offset = info.s2Idx * constInfo.s2BaseSize;
            if (s2LoopIdx + 1 == tempLoopInfo.oriLoopTimes) { // HCA场景可能处理oriLen / cmpRatio等于0的场景
                info.actualSingleProcessSInnerOriSize =
                    (tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1) - s2Offset;
            } else {
                info.actualSingleProcessSInnerOriSize = constInfo.s2BaseSize;
            }
            info.actualSingleProcessSInnerSize = info.actualSingleProcessSInnerOriSize;
            info.s2StartPoint = tempLoopInfo.oriMaskLeft;
            info.cmpS2IdLimit = 0;
        } else if (s2LoopIdx - tempLoopInfo.oriLoopTimes < tempLoopInfo.oriCmpMixLoopTimes) {
            uint64_t s2Offset = info.s2Idx * constInfo.s2BaseSize;
            info.isOriOnly = false;
            info.isOriCmpMix = true;
            info.relativeS2Idx = info.s2Idx - tempLoopInfo.oriLoopTimes;
            info.actualSingleProcessSInnerOriSize =
                (tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1) - s2Offset;
            info.s2StartPoint = tempLoopInfo.oriMaskLeft + tempLoopInfo.oriLoopTimes * constInfo.s2BaseSize;
            info.actualSingleProcessSInnerCmpSize = tempLoopInfo.cmpMixSize;
            info.cmpS2IdLimit = tempLoopInfo.cmpMixSize;
            info.actualSingleProcessSInnerSize =
                info.actualSingleProcessSInnerOriSize + info.actualSingleProcessSInnerCmpSize;
        } else {
            info.isOriOnly = false;
            info.isOriCmpMix = false;
            info.relativeS2Idx = info.s2Idx - tempLoopInfo.oriLoopTimes - tempLoopInfo.oriCmpMixLoopTimes;
            uint64_t s2Offset = info.relativeS2Idx * constInfo.s2BaseSize + tempLoopInfo.cmpMixSize;
            if (s2LoopIdx + 1 == tempLoopInfo.s2LoopTimes) {
                info.actualSingleProcessSInnerSize = tempLoopInfo.actCmpS2Size - s2Offset;
            } else {
                info.actualSingleProcessSInnerSize = constInfo.s2BaseSize;
            }
            info.s2StartPoint = tempLoopInfo.cmpMixSize;
            info.cmpS2IdLimit = (tempLoopInfo.cmpMaskRight + tempLoopInfo.s1EndIdx + 1) / constInfo.cmpRatio;
        }
    }

    info.inValidRowCount = tempLoopInfo.actS1Size - tempLoopInfo.actOriS2Size - tempLoopInfo.s1StartIdx;
    info.actualSingleProcessSInnerSizeAlign =
        SMLAAlign(info.actualSingleProcessSInnerSize, SMLAVectorBlock<SMLAT>::BYTE_BLOCK);
    info.actualSingleProcessSInnerOriAlignSize =
        SMLAAlign(info.actualSingleProcessSInnerOriSize, SMLAVectorBlock<SMLAT>::BYTE_BLOCK);
    info.actualSingleProcessSInnerCmpAlignSize =
        SMLAAlign(info.actualSingleProcessSInnerCmpSize, SMLAVectorBlock<SMLAT>::BYTE_BLOCK);
    if (constInfo.hasOriSparseIndices && info.isValid) {
        info.v0S2Start = 0;
        info.v0S2DealSize = static_cast<int32_t>(info.actualSingleProcessSInnerOriSize);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::ComputeMm1(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = CeilDiv(info.actMBaseSize, constInfo.nBufferMBaseSize);
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        cubeBlock.ComputeMm1(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::ComputeMm2(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        CrossCoreWaitFlag(constInfo.syncV1C2);
        cubeBlock.ComputeMm2(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V2);
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::Process()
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
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx)
{
    bIdx = bN2Idx / constInfo.kvHeadNum;
    n2Idx = bN2Idx % constInfo.kvHeadNum;
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::ProcessBalance()
{
    RunInfo extraInfo[SMLA_PRELOAD_TASK_CACHE_SIZE];
    uint32_t gloop = 0;
    uint32_t cmpLoop = 0;
    uint32_t gS1LoopEnd = 0;
    bool globalLoopStart = true;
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
        tempLoopInfo.actS1Size = GetActualSeqLenQ(tempLoopInfo.bIdx);     // 获取actualSeqLength
        tempLoopInfo.actOriS2Size = GetActualSeqLenKV(tempLoopInfo.bIdx); // 获取actualSeqLengthKV
        // 判断是否存在行无效场景，直接全部刷零（DSpark 走 sparse topk，不做 dense 行无效清零）
        int32_t inValidRowCount = 0;
        int32_t inValidRowS1StartIdx = 0;
        if (!constInfo.hasOriSparseIndices &&
            inValidRowS1StartIdx < (tempLoopInfo.actS1Size - tempLoopInfo.actOriS2Size)) {
            inValidRowCount = tempLoopInfo.actS1Size - tempLoopInfo.actOriS2Size;
            tempLoopInfo.hasInvalidRow = true;
            if ASCEND_IS_AIV {
                InitAllZeroOutput(tempLoopInfo.bIdx, inValidRowS1StartIdx, inValidRowCount, tempLoopInfo.n2Idx);
            }
        }
        bool isS1S2ZeroAndLastBatch =
            (tempLoopInfo.actS1Size == 0 || tempLoopInfo.actOriS2Size == 0) &&
            ((constInfo.outputLayout == SMLA_LAYOUT::BSND) || (bN2LoopIdx + 1 == constInfo.bN2End));
        uint32_t gS1SplitNum = CeilDiv((tempLoopInfo.actS1Size - inValidRowCount) * constInfo.gSize,
                                       constInfo.mBaseSize); // gS1轴上有效基本块数量

        // 当处于最后一个BN2时, 且gS1End为0时, 说明当前BN2里的所有数据都在当前核处理
        gS1LoopEnd = (bN2LoopIdx == constInfo.bN2End - 1 && constInfo.gS1End != 0) ? constInfo.gS1End : gS1SplitNum;
        // 当处于最后一个BN2且当前S1为0时，需要进入循环计算preload导致的未完成的部分
        gS1LoopEnd = isS1S2ZeroAndLastBatch ? gS1LoopEnd + 1 : gS1LoopEnd;
        for (uint32_t gS1LoopIdx = constInfo.gS1Start; gS1LoopIdx < gS1LoopEnd; gS1LoopIdx++) {
            tempLoopInfo.actOriS2Size = GetActualSeqLenKV(tempLoopInfo.bIdx);
            if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
                tempLoopInfo.actCmpS2Size = GetActualSeqLenCmpKV(tempLoopInfo.bIdx, tempLoopInfo.actOriS2Size);
            }
            // 对于各轴上的真实的idx, 采用左闭右闭的方案
            // 跳过行无效部分，从有效行开始后续计算
            tempLoopInfo.gS1Idx = inValidRowCount * constInfo.gSize + gS1LoopIdx * constInfo.mBaseSize;
            tempLoopInfo.s1StartIdx = tempLoopInfo.gS1Idx / constInfo.gSize;
            tempLoopInfo.s1EndIdx =
                Min((tempLoopInfo.s1StartIdx + constInfo.mBaseSize / constInfo.gSize - 1), tempLoopInfo.actS1Size - 1);
            // 此处均为闭区间
            // oriMaskMode 0 (DSpark): effective ori S2 from sparse topk_length, not band window.
            if (constInfo.hasOriSparseIndices) {
                uint32_t sparseOriS2Size = GetOriSparseActualSeqLen();
                tempLoopInfo.oriMaskLeft = 0;
                tempLoopInfo.oriMaskRight = sparseOriS2Size == 0 ? -1 : static_cast<int32_t>(sparseOriS2Size - 1U);
            } else {
                // oriMaskMode 4 (Band): sliding window on dense ori_kv.
                tempLoopInfo.oriMaskRight = tempLoopInfo.actOriS2Size - tempLoopInfo.actS1Size +
                                            static_cast<int32_t>(tempLoopInfo.s1EndIdx) + constInfo.oriWinRight;
                tempLoopInfo.oriMaskRight = Min(tempLoopInfo.oriMaskRight, tempLoopInfo.actOriS2Size - 1);
                tempLoopInfo.oriMaskLeft = Max(tempLoopInfo.actOriS2Size - tempLoopInfo.actS1Size +
                                                   static_cast<int32_t>(tempLoopInfo.s1StartIdx) - constInfo.oriWinLeft,
                                               0);
            }
            if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
                int32_t cmpMaskS2Size =
                    GetCmpMaskS2Size(tempLoopInfo.bIdx, tempLoopInfo.actOriS2Size, tempLoopInfo.actCmpS2Size);
                tempLoopInfo.cmpMaskRight = cmpMaskS2Size - tempLoopInfo.actS1Size;
            }
            GetSparseActualSeqLen();
            UpdateInnerLoopCond();
            bool isEnd = (bN2LoopIdx + 1 == constInfo.bN2End) && (gS1LoopIdx + 1 == gS1LoopEnd);
            if (tempLoopInfo.curActSeqLenIsZero && !isEnd) {
                continue;
            }
            if constexpr (TEMPLATE_MODE == SWA_TEMPLATE) {
                uint32_t oriS2Size =
                    (tempLoopInfo.oriMaskRight >= tempLoopInfo.oriMaskLeft) ?
                        static_cast<uint32_t>(tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1) :
                        0U;
                tempLoopInfo.oriLoopTimes = CeilDiv(oriS2Size, constInfo.s2BaseSize);
                tempLoopInfo.oriCmpMixLoopTimes = 0;
                tempLoopInfo.cmpLoopTimes = 0;
                tempLoopInfo.s2LoopTimes = tempLoopInfo.oriLoopTimes;
            } else { // HCA_TEMPLATE
                uint32_t oriLen = tempLoopInfo.oriMaskRight - tempLoopInfo.oriMaskLeft + 1;
                if (tempLoopInfo.actCmpS2Size == 0) { // ori/cmp_ratio长度等于0的场景
                    tempLoopInfo.oriLoopTimes = (oriLen + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
                    tempLoopInfo.oriCmpMixLoopTimes = 0;
                    tempLoopInfo.cmpLoopTimes = 0;
                } else {
                    tempLoopInfo.oriLoopTimes = oriLen / constInfo.s2BaseSize;
                    tempLoopInfo.oriCmpMixLoopTimes = (oriLen % constInfo.s2BaseSize == 0) ? 0 : 1;
                    if (tempLoopInfo.oriCmpMixLoopTimes == 0) {
                        tempLoopInfo.cmpMixSize = 0;
                    } else {
                        uint32_t cmpLeftSize =
                            constInfo.s2BaseSize - (oriLen - tempLoopInfo.oriLoopTimes * constInfo.s2BaseSize);
                        tempLoopInfo.cmpMixSize =
                            (cmpLeftSize < tempLoopInfo.actCmpS2Size) ? cmpLeftSize : tempLoopInfo.actCmpS2Size;
                    }
                    tempLoopInfo.cmpLoopTimes =
                        CeilDiv(tempLoopInfo.actCmpS2Size - tempLoopInfo.cmpMixSize, constInfo.s2BaseSize);
                }
                tempLoopInfo.s2LoopTimes =
                    tempLoopInfo.oriLoopTimes + tempLoopInfo.oriCmpMixLoopTimes + tempLoopInfo.cmpLoopTimes;
            }

            tempLoopInfo.tndIsS2SplitCore = false; // 当前不支持核间切S2
            tempLoopInfo.tndCoreStartKVSplitPos = 0;
            uint32_t extraLoop = isEnd ? PRELOAD_NUM : 0;

            for (uint32_t s2LoopIdx = constInfo.s2Start; s2LoopIdx < (tempLoopInfo.s2LoopTimes + extraLoop);
                 s2LoopIdx++) {
                PreloadPipeline(gloop, cmpLoop, constInfo.s2Start, s2LoopIdx, extraInfo);
                ++gloop;
                if (constInfo.hasOriSparseIndices && s2LoopIdx < tempLoopInfo.s2LoopTimes) {
                    ++cmpLoop;
                }
            }
            globalLoopStart = false;
            constInfo.s2Start = 0;
        }
        constInfo.gS1Start = 0;
        tempLoopInfo.hasInvalidRow = false;
    }
}

template <typename SMLAT>
__aicore__ inline void SparseFlashMlaVllmSwa<SMLAT>::PreloadPipeline(uint32_t loop, uint32_t cmpLoop, uint64_t s2Start,
                                                                 uint64_t s2LoopIdx,
                                                                 RunInfo extraInfo[SMLA_PRELOAD_TASK_CACHE_SIZE])
{
    RunInfo &extraInfo0 = extraInfo[loop % SMLA_PRELOAD_TASK_CACHE_SIZE];       // 本轮任务
    RunInfo &extraInfo2 = extraInfo[(loop + 2) % SMLA_PRELOAD_TASK_CACHE_SIZE]; // 上一轮任务
    RunInfo &extraInfo1 = extraInfo[(loop + 1) % SMLA_PRELOAD_TASK_CACHE_SIZE]; // 上两轮任务

    CalcParams(loop, cmpLoop, s2Start, s2LoopIdx, extraInfo0);
    if (extraInfo0.isValid) {
        if (constInfo.hasOriSparseIndices) {
            if ASCEND_IS_AIV {
                vectorBlock.ProcessVec0L(extraInfo0);
                CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
            }
        } else if ASCEND_IS_AIC {
            ComputeMm1(extraInfo0);
        }
    }
    if (extraInfo2.isValid) {
        if ASCEND_IS_AIV {
            vectorBlock.ProcessVec1L(extraInfo2);
        }
        if ASCEND_IS_AIC {
            ComputeMm2(extraInfo2);
        }
    }
    if (extraInfo1.isValid) {
        if ASCEND_IS_AIV {
            vectorBlock.ProcessVec2L(extraInfo1);
        }
        extraInfo1.isValid = false;
    }
    if (extraInfo0.isValid && constInfo.hasOriSparseIndices) {
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
            ComputeMm1(extraInfo0);
        }
    }
}
} // namespace SMLAKernel
#endif // SPARSE_FLASH_MLA_VLLM_SWA_KERNEL_H
