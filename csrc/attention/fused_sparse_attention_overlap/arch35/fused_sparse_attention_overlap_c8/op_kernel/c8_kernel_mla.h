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
 * \file c8_kernel_mla.h
 * \brief
 */

#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_C8_KERNEL_MLA_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_C8_KERNEL_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "c8_service_cube_mla.h"
#include "c8_service_vector_mla.h"
#include "c8_common_arch35.h"
#include "c8_kvcache.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;

namespace BaseApi {
template <typename CubeBlockType, typename VecBlockType> class FusedSparseAttentionOverlapC8Mla {
public:
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *sparseIndices,
        __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *hisparseHostCache,
        __gm__ uint8_t *hisparsePlan, __gm__ uint8_t *attentionOut,
        const FusedSparseAttentionOverlapC8TilingData *__restrict tiling, TPipe *tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitMMResBufL1();
    __aicore__ inline void InitMMResBufUb();

    TPipe *pipe;
    static constexpr uint32_t PRELOAD_NUM = 2;
    /* 核间通道 */
    BufferManager<BufferType::UB> ubBufferManager;
    BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm1Buffers;
    BuffersPolicySingleBuffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm2Buffers;
    // mm2左矩阵P
    BufferManager<BufferType::L1> l1BufferManager;
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> l1RightBuffers;
    CVSharedParams sharedParams{};
    __gm__ int32_t *actualSeqKvlenAddr;
    __gm__ int32_t *actualSeqQlenAddr;
    GlobalTensor<int32_t> sparseIndicesGm;
    uint32_t aicIdx;
    ConstInfo constInfo;
    CubeBlockType cubeBlock;
    VecBlockType vecBlock;
    uint32_t crossCoreSyncBufId = 0;
};

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void FusedSparseAttentionOverlapC8Mla<CubeBlockType, VecBlockType>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *sparseIndices,
    __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *hisparseHostCache,
    __gm__ uint8_t *hisparsePlan, __gm__ uint8_t *attentionOut,
    const FusedSparseAttentionOverlapC8TilingData *__restrict tiling, TPipe *tPipe)
{
    fa_base_matmul::idCounterNum = 0;
    constInfo.subBlockIdx = GetSubBlockIdx();
    if ASCEND_IS_AIC {
        this->aicIdx = GetBlockIdx();
        constInfo.aivIdx = 0;
    } else {
        constInfo.aivIdx = GetBlockIdx();
        this->aicIdx = constInfo.aivIdx >> 1;
    }

    constInfo.s1BaseSize = 64;
    constInfo.s2BaseSize = 128;

    this->pipe = tPipe;
    vecBlock.InitVecBlock(tPipe, tiling, sharedParams, constInfo.subBlockIdx, actualSeqLengthsQ, actualSeqLengths);
    if ASCEND_IS_AIV {
        vecBlock.InitHiSparse(hisparseHostCache, hisparsePlan);
    }
    if ASCEND_IS_AIC {
        /* wait kfc message */
        CrossCoreWaitFlag<SYNC_MODE, PIPE_S>(15);
        auto tempTilingSSbuf = reinterpret_cast<__ssbuf__ uint32_t*>(0); // 从ssbuf的0地址开始拷贝
        auto tempTiling = reinterpret_cast<uint32_t *>(&sharedParams);
        #pragma unroll
        for (int i = 0; i < sizeof(CVSharedParams) / sizeof(uint32_t); ++i, ++tempTilingSSbuf, ++tempTiling) {
            *tempTiling = *tempTilingSSbuf;
        }
    }
    constInfo.bSize = 1;
    constInfo.n2Size = 1;
    constInfo.gSize = sharedParams.gSize;
    constInfo.s1Size = sharedParams.s1Size;
    constInfo.needInit = sharedParams.needInit;
    constInfo.dSizeV = QSFA_NOPE_DIM;
    constInfo.dSizeNope = QSFA_NOPE_DIM;
    constInfo.dSizeRope = QSFA_ROPE_DIM;
    constInfo.sparseBlockCount = sharedParams.sparseBlockCount;
    constInfo.mm1Ka = C8_QUERY_DIM;
    constInfo.attentionOutStride = 0;
    constInfo.softmaxScale = sharedParams.softmaxScale;
    vecBlock.CleanOutput(attentionOut, constInfo);
    InitMMResBufL1();
    if ASCEND_IS_AIC {
        cubeBlock.InitCubeBlock(pipe, &l1BufferManager, query, C8_QUERY_DIM);
    }
    actualSeqQlenAddr = reinterpret_cast<__gm__ int32_t *>(actualSeqLengthsQ);
    actualSeqKvlenAddr = reinterpret_cast<__gm__ int32_t *>(actualSeqLengths);
    sparseIndicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(sparseIndices));
    vecBlock.InitGlobalBuffer(key, sparseIndices);
    cubeBlock.InitCubeInput(actualSeqLengthsQ, constInfo);
    InitMMResBufUb();
    vecBlock.InitLocalBuffer(pipe, constInfo);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void FusedSparseAttentionOverlapC8Mla<CubeBlockType, VecBlockType>::InitMMResBufL1()
{
    // After QK, P reuses the 64 RoPE columns following the 512 columns of V.
    uint32_t mm1RightSize =
        constInfo.s2BaseSize * (constInfo.dSizeNope + constInfo.s1BaseSize) * sizeof(bfloat16_t);
    l1BufferManager.Init(pipe, 524288); // 512 * 1024
    l1RightBuffers.Init(l1BufferManager, mm1RightSize);
    l1RightBuffers.Get().SetCrossCoreID(crossCoreSyncBufId, INVALID_CROSS_CORE_EVENT_ID);
    crossCoreSyncBufId++;
    l1RightBuffers.Get().SetCrossCoreID(crossCoreSyncBufId, INVALID_CROSS_CORE_EVENT_ID);
    crossCoreSyncBufId++;
    l1RightBuffers.Get().SetCrossCoreID(crossCoreSyncBufId, INVALID_CROSS_CORE_EVENT_ID);
    crossCoreSyncBufId++;

    if ASCEND_IS_AIC {
        l1RightBuffers.Get().SetCrossCore();
        l1RightBuffers.Get().SetCrossCore();
        l1RightBuffers.Get().SetCrossCore();
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void FusedSparseAttentionOverlapC8Mla<CubeBlockType, VecBlockType>::InitMMResBufUb()
{
    uint32_t mm1ResultSize = constInfo.s1BaseSize / CV_RATIO * constInfo.s2BaseSize * sizeof(float);
    uint32_t mm2ResultSize = constInfo.s1BaseSize / CV_RATIO * 512 * sizeof(float);
    ubBufferManager.Init(pipe, mm1ResultSize * 2 + mm2ResultSize);

    bmm1Buffers.Init(ubBufferManager, mm1ResultSize);
    bmm1Buffers.Get().SetCrossCoreID(crossCoreSyncBufId, crossCoreSyncBufId);
    crossCoreSyncBufId++;
    bmm1Buffers.Get().SetCrossCoreID(crossCoreSyncBufId, crossCoreSyncBufId);
    crossCoreSyncBufId++;
    if ASCEND_IS_AIV {
        bmm1Buffers.Get().SetCrossCore();
        bmm1Buffers.Get().SetCrossCore();
    }

    bmm2Buffers.Init(ubBufferManager, mm2ResultSize);
    bmm2Buffers.Get().SetCrossCoreID(crossCoreSyncBufId, crossCoreSyncBufId);
    crossCoreSyncBufId++;

    if ASCEND_IS_AIV {
        bmm2Buffers.Get().SetCrossCore();
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void FusedSparseAttentionOverlapC8Mla<CubeBlockType, VecBlockType>::Process()
{
    if (sharedParams.needInit) {
        SyncAll<false>();
    }

    // Graph capture fixes launch capacity. Use the live query end to share
    // consecutive rows across the same Cube / Vector pairs on every replay.
    const uint32_t rows = actualSeqQlenAddr[0];
    const uint32_t cores = sharedParams.usedCoreNum;
    const uint32_t rowsPerCore = (rows + cores - 1) / cores;
    const uint32_t begin = aicIdx * rowsPerCore;
    if (begin >= rows) {
        return;
    }
    const uint32_t end = Min(begin + rowsPerCore, rows);
    const uint32_t topK = constInfo.sparseBlockCount;
    const uint32_t limit = Min(static_cast<uint32_t>(actualSeqKvlenAddr[0]), topK);
    RunInfo runInfo[3];
    int64_t taskId = 0;
    uint32_t activeRows = 0;
    // Drain the two pending stages after the last row, including empty tails.
    for (uint32_t row = begin; row < end + PRELOAD_NUM; ++row) {
        const bool produce = row < end;
        uint32_t tiles = 1;
        uint32_t valid = 0;
        if (produce) {
            valid = ValidPrefix(sparseIndicesGm, static_cast<uint64_t>(row) * topK, limit);
            if (valid == 0) {
                if ASCEND_IS_AIV {
                    RunInfo &empty = runInfo[taskId % 3];
                    SetQueryRow(empty, row, constInfo.gSize, constInfo.subBlockIdx);
                    vecBlock.ClearEmptyQueryOutput(empty, constInfo);
                }
                continue;
            }
            ++activeRows;
            tiles = (valid + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
        }
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            if (produce) {
                RunInfo &next = runInfo[taskId % 3];
                SetQueryRow(next, row, constInfo.gSize, constInfo.subBlockIdx);
                next.taskIdMod2 = taskId & 1;
                next.multiCoreIdxMod2 = activeRows & 1;
                next.s2LoopCount = tile;
                next.s2LoopLimit = tiles - 1;
                next.s2RealSize = Min(valid - tile * constInfo.s2BaseSize, constInfo.s2BaseSize);
                if ASCEND_IS_AIC {
                    cubeBlock.IterateBmm1(bmm1Buffers.Get(), l1RightBuffers.Get(), next, constInfo);
                } else {
                    vecBlock.ProcessVec0(l1RightBuffers.Get(), next, constInfo);
                }
            }
            if (taskId > 0 && row <= end) {
                RunInfo &prev = runInfo[(taskId + 2) % 3];
                if ASCEND_IS_AIV {
                    vecBlock.ProcessVec1(l1RightBuffers.GetReused(), bmm1Buffers.Get(), prev, constInfo);
                } else {
                    cubeBlock.IterateBmm2(bmm2Buffers.Get(), l1RightBuffers.GetReused(), prev, constInfo);
                }
            }
            if (taskId > 1) {
                if ASCEND_IS_AIV {
                    vecBlock.ProcessVec2(bmm2Buffers.Get(), runInfo[(taskId + 1) % 3], constInfo);
                }
            }
            ++taskId;
        }
    }
}
}  // namespace BaseApi
#endif // FUSED_SPARSE_ATTENTION_OVERLAP_C8_KERNEL_MLA_H
