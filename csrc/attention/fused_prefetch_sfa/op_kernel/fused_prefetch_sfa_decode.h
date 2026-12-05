/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "fused_prefetch_sfa_template_tiling_key.h"

// The installed AscendC package flattens the dependency's op_kernel directory.
#if __has_include("../kv_quant_sparse_flash_attention_vllm/arch35/kv_quant_sparse_flash_attention_vllm_service_cube_mla.h")
#include "../kv_quant_sparse_flash_attention_vllm/arch35/kv_quant_sparse_flash_attention_vllm_service_cube_mla.h"
#include "../kv_quant_sparse_flash_attention_vllm/arch35/kv_quant_sparse_flash_attention_vllm_service_vector_mla.h"
#include "../kv_quant_sparse_flash_attention_vllm/arch35/kv_quant_sparse_flash_attention_vllm_kvcache.h"
#elif __has_include("../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_service_cube_mla.h")
#include "../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_service_cube_mla.h"
#include "../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_service_vector_mla.h"
#include "../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_kvcache.h"
#else
#include "../../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_service_cube_mla.h"
#include "../../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_service_vector_mla.h"
#include "../../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_kvcache.h"
#endif

namespace fused_prefetch {
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace BaseApi;
using namespace regbaseutil;

// Single-segment packed C8 decode. Own the MIX schedule here so ordinary QSFA
// can keep using all of its launch groups. Reuse the native C8 compute stages.
template <typename CubeBlockType, typename VecBlockType>
class PackedQsfaDecode {
    ARGS_TRAITS;
    static_assert(!isFd && !isPa && !IS_SPLIT_G && !NO_ROPE && !IS_VEC_S2PHYADDR &&
                  LAYOUT_T == QSFA_LAYOUT::TND && KV_LAYOUT_T == QSFA_LAYOUT::TND,
                  "Packed decode requires whole query rows and non-paged TND KV");
    static_assert(kAivsPerPair == CV_RATIO, "Prefetch and QSFA must agree on the MIX layout");

public:
    __aicore__ inline PackedQsfaDecode() {}

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR sparseIndices,
        GM_ADDR blockTable, GM_ADDR queryLengths, GM_ADDR kvLengths, GM_ADDR attentionOut,
        const KvQuantSparseFlashAttentionVllmTilingDataMla *__restrict tiling, TPipe *pipe)
    {
        fa_base_matmul::idCounterNum = 0;
        constInfo_.subBlockIdx = GetSubBlockIdx();
        constInfo_.s1BaseSize = kHeadTile;
        constInfo_.s2BaseSize = kKvTile;
        queryLengths_ = reinterpret_cast<__gm__ int32_t *>(queryLengths);

        if ASCEND_IS_AIV {
            constInfo_.aivIdx = GetBlockIdx();
            group_ = constInfo_.aivIdx / kAivsPerPair;
            vec_.InitVecBlock(pipe, tiling, shared_, group_, constInfo_.subBlockIdx, queryLengths, kvLengths);
            InitOutput(attentionOut);
        } else {
            group_ = GetBlockIdx();
            constInfo_.aivIdx = 0;
            CrossCoreWaitFlag<SYNC_MODE, PIPE_S>(15);
            auto src = reinterpret_cast<__ssbuf__ uint32_t *>(0);
            auto dst = reinterpret_cast<uint32_t *>(&shared_);
            #pragma unroll
            for (uint32_t i = 0; i < sizeof(CVSharedParams) / sizeof(uint32_t); ++i) {
                dst[i] = src[i];
            }
        }

        if (IsPrefetchGroup()) {
            return;
        }
        InitAttentionConstants();
        InitL1(pipe);
        if ASCEND_IS_AIC {
            cube_.InitCubeBlock(pipe, &l1_, query, QSFA_NOPE_DIM + QSFA_ROPE_DIM);
        }
        kvLengths_ = reinterpret_cast<__gm__ int32_t *>(kvLengths);
        sparseIndices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(sparseIndices));
        vec_.InitGlobalBuffer(key, value, sparseIndices, blockTable);
        cube_.InitCubeInput(queryLengths, constInfo_);
        AssignRows();
        InitUb(pipe);
        vec_.InitLocalBuffer(pipe, constInfo_);
    }

    // A reserved pair can start prefetch only after every core has reached
    // the same output-initialization barrier.
    __aicore__ inline bool Process()
    {
        if (shared_.needInit) {
            SyncAll<false>();
        }
        if (IsPrefetchGroup()) {
            return true;
        }
        if (group_ < usedCoreNum_) {
            RunAttention();
        }
        return false;
    }

private:
    static constexpr uint32_t kHeadTile = 64;
    static constexpr uint32_t kKvTile = 128;
    static constexpr uint32_t kL1Bytes = 512 * 1024;
    static constexpr uint32_t kPipelineDepth = 3;

    __aicore__ inline bool IsPrefetchGroup() const
    {
        return group_ >= shared_.usedCoreNum;
    }

    __aicore__ inline void InitOutput(GM_ADDR attentionOut)
    {
        // The stock TND service binds its output before the zero-batch early
        // return. Packed decode has no LSE output. Clear with the MIX layout
        // below, using aligned, disjoint ranges for each launched AIV.
        constInfo_.bSize = 0;
        constInfo_.needInit = 0;
        vec_.CleanOutput(attentionOut, nullptr, nullptr, constInfo_);

        const bool clearAll = shared_.needInit != 0;
        const uint32_t firstRow = clearAll ? 0 : static_cast<uint32_t>(queryLengths_[0]);
        if (firstRow < shared_.s1Size) {
            constexpr uint64_t align = BLOCK_BYTE / sizeof(OUTPUT_T);
            const uint64_t rowSize = uint64_t(shared_.n2Size) * shared_.gSize * QSFA_NOPE_DIM;
            const uint64_t total = (shared_.s1Size - firstRow) * rowSize;
            const uint64_t lanes = kAivsPerPair * GetBlockNum();
            const uint64_t perLane = ((total + lanes - 1) / lanes + align - 1) / align * align;
            const uint64_t offset = constInfo_.aivIdx * perLane;
            if (offset < total) {
                const uint64_t length = Min(perLane, total - offset);
                GlobalTensor<OUTPUT_T> output;
                output.SetGlobalBuffer(reinterpret_cast<__gm__ OUTPUT_T *>(attentionOut));
                if (clearAll) {
                    matmul::InitOutput<OUTPUT_T>(output[offset], length, 0);
                } else {
                    GlobalTensor<OUTPUT_T> tailGm = output[firstRow * rowSize + offset];
                    AscendC::Fill<OUTPUT_T>(tailGm, length, static_cast<OUTPUT_T>(0));
                    const auto storeDone = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
                    SetFlag<HardEvent::MTE3_V>(storeDone);
                    WaitFlag<HardEvent::MTE3_V>(storeDone);
                    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(storeDone);
                    if (IsPrefetchGroup()) {
                        // The next use of this lane's UB is the MTE2 gather load.
                        const auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                        SetFlag<HardEvent::MTE3_MTE2>(id);
                        WaitFlag<HardEvent::MTE3_MTE2>(id);
                    }
                }
            }
        }
        if (clearAll) {
            SyncAll();
        }
    }

    __aicore__ inline void InitAttentionConstants()
    {
        constInfo_.bSize = shared_.bSize;
        constInfo_.gSize = shared_.gSize;
        constInfo_.s1Size = shared_.s1Size;
        constInfo_.s2Size = shared_.s2Size;
        constInfo_.needInit = shared_.needInit;
        constInfo_.n2Size = shared_.n2Size;
        constInfo_.dSizeV = QSFA_NOPE_DIM;
        constInfo_.dSize = QSFA_NOPE_DIM + QSFA_ROPE_DIM;
        constInfo_.dSizeVInput = shared_.dSizeVInput;
        constInfo_.dSizeRope = QSFA_ROPE_DIM;
        constInfo_.dSizeNope = QSFA_NOPE_DIM;
        constInfo_.tileSize = kKvTile;
        constInfo_.sparseBlockCount = shared_.sparseBlockCount;
        constInfo_.sparseBlockSize = 1;
        constInfo_.sparseMode = shared_.oriMaskMode;
        constInfo_.n2G = constInfo_.n2Size * constInfo_.gSize;
        constInfo_.s1Dv = constInfo_.s1Size * constInfo_.dSizeV;
        constInfo_.s2Dv = constInfo_.s2Size * constInfo_.dSizeV;
        constInfo_.n2Dv = constInfo_.n2Size * constInfo_.dSizeV;
        constInfo_.gDv = constInfo_.gSize * constInfo_.dSizeV;
        constInfo_.n2S2Dv = constInfo_.n2Size * constInfo_.s2Dv;
        constInfo_.n2GDv = constInfo_.n2Size * constInfo_.gDv;
        constInfo_.s2BaseN2Dv = constInfo_.s2BaseSize * constInfo_.n2Dv;
        constInfo_.layoutType = shared_.layoutType;
        constInfo_.isActualLenDimsNull = shared_.isActualSeqLengthsNull;
        constInfo_.isActualLenDimsKVNull = shared_.isActualSeqLengthsKVNull;
        constInfo_.s1BaseN2GDv = constInfo_.s1BaseSize * constInfo_.n2GDv;
        constInfo_.mm1Ka = constInfo_.n2Size * QueryInputDim(constInfo_);
        constInfo_.actualSeqLenSize = shared_.bSize;
        constInfo_.actualSeqLenKVSize = shared_.bSize;
        if ASCEND_IS_AIV {
            constInfo_.attentionOutStride = (constInfo_.n2G - constInfo_.gSize) * constInfo_.dSizeV * sizeof(OUTPUT_T);
            constInfo_.oriBlockSize = 0;
            constInfo_.softmaxScale = shared_.softmaxScale;
            constInfo_.oriMaxBlockNumPerBatch = 0;
        }
    }

    __aicore__ inline void AssignRows()
    {
        // The device length can change on ACLGraph replay. The tiling shape
        // describes the bucket and is still used by the prefetch plan.
        const uint32_t rows = static_cast<uint32_t>(queryLengths_[0]);
        usedCoreNum_ = Min(rows, shared_.usedCoreNum);
        if (group_ >= usedCoreNum_) {
            return;
        }
        const uint32_t perGroup = rows / usedCoreNum_;
        const uint32_t extra = rows % usedCoreNum_;
        firstRow_ = group_ * perGroup + Min(group_, extra);
        endRow_ = firstRow_ + perGroup + (group_ < extra ? 1U : 0U);
    }

    __aicore__ inline void InitL1(TPipe *pipe)
    {
        // P shares the 64-column tail after V.
        const uint32_t rightSize = constInfo_.s2BaseSize * (constInfo_.dSizeNope + constInfo_.s1BaseSize) * sizeof(Q_T);
        l1_.Init(pipe, kL1Bytes);
        right_.Init(l1_, rightSize);
        #pragma unroll
        for (uint32_t i = 0; i < kPipelineDepth; ++i) {
            right_.Get().SetCrossCoreID(nextBufferId_++, INVALID_CROSS_CORE_EVENT_ID);
        }
        if ASCEND_IS_AIC {
            right_.Get().SetCrossCore();
            right_.Get().SetCrossCore();
            right_.Get().SetCrossCore();
        }
    }

    __aicore__ inline void InitUb(TPipe *pipe)
    {
        const uint32_t bmm1Size = constInfo_.s1BaseSize / CV_RATIO * constInfo_.s2BaseSize * sizeof(T);
        const uint32_t bmm2Size = constInfo_.s1BaseSize / CV_RATIO * QSFA_NOPE_DIM * sizeof(T);
        ub_.Init(pipe, bmm1Size * 2 + bmm2Size);
        bmm1_.Init(ub_, bmm1Size);
        bmm1_.Get().SetCrossCoreID(nextBufferId_, nextBufferId_);
        ++nextBufferId_;
        bmm1_.Get().SetCrossCoreID(nextBufferId_, nextBufferId_);
        ++nextBufferId_;
        if ASCEND_IS_AIV {
            bmm1_.Get().SetCrossCore();
            bmm1_.Get().SetCrossCore();
        }
        bmm2_.Init(ub_, bmm2Size);
        bmm2_.Get().SetCrossCoreID(nextBufferId_, nextBufferId_);
        if ASCEND_IS_AIV {
            bmm2_.Get().SetCrossCore();
        }
    }

    __aicore__ inline void RunAttention()
    {
        RunInfo tasks[kPipelineDepth];
        RunParamStr params;
        params.boIdx = 0;
        params.n2oIdx = 0;
        params.softmaxLseOffset = 0;
        ComputeParamBatch<TEMPLATE_INTF_ARGS>(params, constInfo_, queryLengths_, kvLengths_);
        ComputeS1LoopInfo<TEMPLATE_INTF_ARGS>(params, constInfo_, true, endRow_, firstRow_);
        const int64_t rowEnd = params.gs1LoopEndIdx;
        int64_t taskId = 0;
        int64_t rowTask = 1;
        // After the last query row, drain the BMM2 and Vec2 pipeline stages.
        for (int64_t row = params.gs1LoopStartIdx; row < rowEnd + kPipelineDepth - 1; ++row) {
            const bool hasInput = row < rowEnd;
            uint32_t lastTile = 0;
            if (hasInput) {
                params.s1oIdx = row * params.qSNumInOneBlock;
                params.goIdx = 0;
                if (!PrepareRow(params, row)) {
                    continue;
                }
                lastTile = params.s2LoopEndIdx - 1;
            }

            for (int64_t tile = 0; tile <= lastTile; ++tile) {
                if (hasInput) {
                    auto &task = tasks[taskId % kPipelineDepth];
                    SetRunInfo(task, params, taskId, tile, lastTile, rowTask);
                    if ASCEND_IS_AIC {
                        cube_.IterateBmm1(bmm1_.Get(), right_.Get(), splitWorkspace_, task, constInfo_);
                    } else {
                        vec_.ProcessVec0(right_.Get(), splitWorkspace_, task, constInfo_);
                    }
                }
                if (taskId > 0 && row < rowEnd + 1) {
                    auto &task = tasks[(taskId - 1) % kPipelineDepth];
                    if ASCEND_IS_AIV {
                        vec_.ProcessVec1(right_.GetReused(), bmm1_.Get(), task, constInfo_);
                    } else {
                        cube_.IterateBmm2(bmm2_.Get(), right_, right_.GetReused(), task, constInfo_);
                    }
                }
                if ASCEND_IS_AIV {
                    if (taskId > 1) {
                        auto &task = tasks[(taskId - 2) % kPipelineDepth];
                        vec_.ProcessVec2(bmm2_.Get(), task, constInfo_);
                    }
                }
                ++taskId;
            }
            ++rowTask;
        }
    }

    __aicore__ inline bool PrepareRow(RunParamStr &params, uint32_t row)
    {
        const bool skipQuery = ComputeParamS1<TEMPLATE_INTF_ARGS>(params, constInfo_, row, queryLengths_);
        const bool skipKv = ComputeS2LoopInfo<TEMPLATE_INTF_ARGS>(params, constInfo_);
        if (skipQuery || skipKv) {
            return false;
        }
        // Both types of core must see the same length. Valid indices precede
        // the -1 padding written by the residency resolver.
        const uint64_t offset = uint64_t(params.s1oIdx) * constInfo_.sparseBlockCount;
        int64_t valid = params.s2LineEndIdx;
        if (valid > 0 && sparseIndices_.GetValue(offset + valid - 1) < 0) {
            int64_t high = valid;
            valid = 0;
            while (valid < high) {
                const int64_t mid = valid + (high - valid) / 2;
                if (sparseIndices_.GetValue(offset + mid) >= 0) {
                    valid = mid + 1;
                } else {
                    high = mid;
                }
            }
        }
        params.s2LineEndIdx = valid;
        params.kvLoopEndIdx = (valid + constInfo_.s2BaseSize - 1) / constInfo_.s2BaseSize;
        params.s2LoopEndIdx = params.kvLoopEndIdx;
        if ASCEND_IS_AIV {
            if (valid == 0) {
                vec_.ClearEmptyQueryOutput(params, constInfo_);
            }
        }
        return valid != 0;
    }

    __aicore__ inline void SetRunInfo(RunInfo &task, RunParamStr &params, int64_t taskId,
        int64_t tile, int64_t lastTile, int64_t rowTask)
    {
        if (tile < params.kvLoopEndIdx) {
            task.s2StartIdx = params.s2LineStartIdx;
            task.s2EndIdx = params.s2LineEndIdx;
        }
        task.s2LoopCount = tile;
        if (task.multiCoreInnerIdx != rowTask) {
            task.boIdx = params.boIdx;
            task.s1oIdx = params.s1oIdx;
            task.n2oIdx = params.n2oIdx;
            task.goIdx = params.goIdx;
            task.multiCoreInnerIdx = rowTask;
            task.multiCoreIdxMod2 = rowTask & 1;
            task.multiCoreIdxMod3 = rowTask % kPipelineDepth;
        }
        task.s2LoopLimit = lastTile;
        task.taskId = taskId;
        task.taskIdMod2 = taskId & 1;
        task.taskIdMod3 = taskId % kPipelineDepth;
        task.sOuterOffset = params.sOuterOffset;
        task.actualS1Size = params.actualS1Size;
        task.actualS2Size = params.actualS2Size;
        if ASCEND_IS_AIV {
            task.attentionOutOffset = params.attentionOutOffset;
        }

        task.s1RealSize = params.s1RealSize;
        task.halfS1RealSize = params.halfS1RealSize;
        task.firstHalfS1RealSize = params.firstHalfS1RealSize;
        task.halfMRealSize = params.halfMRealSize;
        task.firstHalfMRealSize = params.firstHalfMRealSize;
        task.mRealSize = params.mRealSize;
        task.vec2S1BaseSize = task.halfS1RealSize;
        task.vec2MBaseSize = task.halfMRealSize;

        task.s2RealSize = constInfo_.s2BaseSize;
        task.s2AlignedSize = task.s2RealSize;
        if (task.s2StartIdx + (tile + 1) * task.s2RealSize > task.s2EndIdx) {
            task.s2RealSize = task.s2EndIdx - tile * task.s2RealSize - task.s2StartIdx;
            task.s2AlignedSize = Align(task.s2RealSize);
        }
        InitTaskParamByRun<TEMPLATE_INTF_ARGS>(params, task);
    }

    BufferManager<BufferType::L1> l1_;
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> right_;
    BufferManager<BufferType::UB> ub_;
    BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm1_;
    BuffersPolicySingleBuffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm2_;
    // The shared stage interface only accesses this buffer in split-G mode.
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> splitWorkspace_;
    CubeBlockType cube_;
    VecBlockType vec_;
    CVSharedParams shared_;
    ConstInfo constInfo_;
    GlobalTensor<int32_t> sparseIndices_;
    __gm__ int32_t *queryLengths_;
    __gm__ int32_t *kvLengths_;
    uint32_t group_;
    uint32_t usedCoreNum_ = 0;
    uint32_t firstRow_;
    uint32_t endRow_;
    uint32_t nextBufferId_ = 0;
};
}  // namespace fused_prefetch
