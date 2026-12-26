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
 * \file pivot_coarse_select_service_vector.h
 * \brief
 */
#ifndef PIVOT_COARSE_SELECT_SERVICE_VECTOR_H
#define PIVOT_COARSE_SELECT_SERVICE_VECTOR_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../pivot_coarse_select_common.h"
#include "pivot_coarse_select_vector.h"

namespace PivotCoarseSelectKernelImpl {
using namespace PivotCoarseSelectCommon;
using namespace PivotCoarseSelectVec;
constexpr uint32_t BASE_TOPK = 2048;
constexpr uint32_t SPARSE_COUNT_4K = 4096;
constexpr uint32_t LD_PARAM_NUM = 16;
constexpr uint32_t EVENTID_V_TO_MTE2_PING = 0;
constexpr uint32_t EVENTID_V_TO_MTE2_PONG = 1;
constexpr uint32_t EVENTID_V_TO_MTE2_TMPUB = 2;
// Use a separate DMA event for the tile staged while the main buffers are merging.
constexpr uint32_t EVENTID_V_TO_MTE2_LOOKAHEAD = EVENT_ID3;
// The VECOUT scratch is a single-slot TBuf driven by explicit events: IDs 6 and 7
// are free in this kernel (the V_MTE2 ring uses 0-3, the cube side 2/3/5). The
// V_MTE3 wait stays immediate; the MTE3_V hand-back is armed after a copy-out and
// consumed by the next producer or by FreeEventID, so the copy-out DMA overlaps
// the surrounding vector work with at most one flag outstanding per ID.
constexpr uint32_t EVENTID_OUT_V_TO_MTE3 = EVENT_ID6;
constexpr uint32_t EVENTID_OUT_MTE3_TO_V = EVENT_ID7;

// V finished writing UB -> MTE3 may read it.
__aicore__ inline void SyncOutVToMte3()
{
    SetFlag<HardEvent::V_MTE3>(EVENTID_OUT_V_TO_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EVENTID_OUT_V_TO_MTE3);
}

// Hand the buffer to MTE3 after a copy-out and defer the matching wait; the flag is
// consumed by the next producer of the buffer or by FreeEventID.
__aicore__ inline void ArmOutMte3ToV(bool &pending)
{
    SetFlag<HardEvent::MTE3_V>(EVENTID_OUT_MTE3_TO_V);
    pending = true;
}

__aicore__ inline void WaitOutMte3ToV(bool &pending)
{
    if (pending) {
        WaitFlag<HardEvent::MTE3_V>(EVENTID_OUT_MTE3_TO_V);
        pending = false;
    }
}

// 主模板：Q_T必选，W_T可选（默认void），无论W_T传什么，默认weightsType=Q_T
template<typename Q_T, typename W_T = void>
struct PivotCoarseSelectTypeTraits {
    using weightsType = Q_T;   // 默认：weightsType绑定Q_T
};

// 偏特化1：固定第二个参数W_T=float，Q_T保留泛型
template<typename Q_T>
struct PivotCoarseSelectTypeTraits<Q_T, float> {
    using weightsType = float;  // W_T=float时，强制weightsType为float
};

template <typename LIT>
class PivotCoarseSelectServiceVector {
public:
    // =================================类型定义区=================================
    // 中间计算数据类型为float，高精度模式
    static constexpr bool DT_W_FLAG = LIT::weightsTypeFlag;
    using Q_T = typename LIT::queryType;
    using K_T = typename LIT::keyType;
    static constexpr LI_LAYOUT LAYOUT_T = LIT::layout;
    using W_T = typename PivotCoarseSelectTypeTraits<Q_T,
                                         typename std::conditional<DT_W_FLAG, float, void>::type>::weightsType;

    // MM输出数据类型, 当前只支持float
    using MM1_OUT_T = float;

    __aicore__ inline PivotCoarseSelectServiceVector(){};
    template <bool PREFETCH_SCORES = false, bool STORE_PARTIAL = false>
    __aicore__ inline bool ProcessVec(const PivotCoarseSelectCommon::RunInfo &info,
        const PivotCoarseSelectCommon::RunInfo *next = nullptr, bool prefetched = false);
    __aicore__ inline void ProcessLD();
    __aicore__ inline void ProcessWideSplitLD();
    __aicore__ inline void MergeLocalWidePeer(bool isTail, uint32_t bN2Idx, uint64_t outOffset, bool isRowEnd);
    __aicore__ inline bool MergePrunedChunk(const LocalTensor<float> &accumulator, int32_t dstCount,
        LocalTensor<float> &incoming, uint32_t maxSrcCount, LocalTensor<float> &scratch);
    __aicore__ inline void StorePairedPartial();
    __aicore__ inline void MergePairedPartials(uint32_t firstCore, uint32_t count, uint32_t lane, uint32_t row);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct PivotCoarseSelectCommon::ConstInfo &constInfo,
                                      const PivotCoarseSelectTilingData *__restrict tilingData);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<float> vec1ResGm,
                                                GlobalTensor<int64_t> vec1ParamGm, GlobalTensor<W_T> weightsGm,
                                                GlobalTensor<int32_t> indiceOutGm, GlobalTensor<K_T> valueOutGm);
    __aicore__ inline void CleanInvalidOutput(int64_t invalidS1offset);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitLDBuffers(TPipe *pipe);

protected:
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<float> vec1ResGm;
    GlobalTensor<int64_t> vec1ParamGm;
    GlobalTensor<W_T> weightsGm;
    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<K_T> valueOutGm;
    // =================================常量区=================================

private:
    // ================================Local Buffer区====================================
    // Single-slot UB scratch for the stacked sort and copy-out path. Synchronization
    // is explicit (SyncOutVToMte3 / ArmOutMte3ToV / WaitOutMte3ToV) instead of a
    // depth-1 TQue, which keeps the event IDs compile-time constants.
    TBuf<TPosition::VECCALC> outBuf_;
    bool outMte3Pending_ = false;

    // tmp buff for vector
    TBuf<TPosition::VECCALC> sortOutBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> indexBuf_;
    TBuf<TPosition::VECCALC> reduceOutBuf_;
    TBuf<TPosition::VECCALC> brcBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> sortedTileBuf_;
    TBuf<TPosition::VECCALC> lookaheadBuf_;

    // MrgSort accepts four independently sorted runs per instruction.
    static constexpr uint32_t MERGE_FAN_IN = PivotCoarseSelectVec::MRG_BLOCK_4;
    static constexpr uint32_t SORT_ELEMENTS_PER_REPEAT = 32; // Sort encodes a run of 32 elements per repeat.
    static constexpr uint32_t LD_STATUS = 0;
    static constexpr uint32_t LD_ROW_END = 4;
    static constexpr uint32_t LD_ROW = 5;
    static constexpr uint32_t LD_DST = 8;
    static constexpr int64_t LD_SLOT_READY = 1;
    uint32_t pendingTiles_ = 0;
    template <bool LOOKAHEAD = false>
    __aicore__ inline void LoadScaleTile(int32_t headTile, int64_t rowOffset, int64_t weightOffset,
        int32_t scoreStride, int32_t mmUbStride);
    __aicore__ inline void StageNextTile(const PivotCoarseSelectCommon::RunInfo &next);
    __aicore__ inline void AccumulateWideTile(const LocalTensor<float> &scores,
        const LocalTensor<uint32_t> &ids, LocalTensor<float> &sortScratch, bool lastTile);

    // tmp buff for LD
    TBuf<> ldToBeMrgBuf_;
    TBuf<> ldTmpBuf_;
    TBuf<> ldOutValueBuf_;
    TBuf<> ldOutIdxBuf_;

    LocalTensor<float> tmpUb_;
    LocalTensor<int32_t> globalTopkIndice_;
    LocalTensor<float> globalTopkUb_;
    LocalTensor<float> SortedBasicBlock_;

    // UB views cached as members after InitBuffer; their addresses are fixed, so
    // reusing them in hot loops is equivalent to calling .Get<T>() on each access.
    LocalTensor<float> reduceOutUb_;
    LocalTensor<float> brcUb_;
    LocalTensor<int64_t> paramUb_;
    LocalTensor<float> sortedTileUb_;   // Backed by a TBuf only when batchWideMerge is set.
    LocalTensor<float> lookaheadUb_;    // Backed by a TBuf only when scoreSlots > NATIVE_SCORE_SLOTS.
    // The four LD-phase UB views are re-allocated and re-cached in InitLDBuffers after pipe->Reset().
    LocalTensor<float> ldToBeMrgUb_;
    LocalTensor<float> ldTmpUb_;
    LocalTensor<float> ldOutValueUb_;
    LocalTensor<uint32_t> ldOutIdxUb_;

    int32_t blockId_ = -1;
    // para for vector
    int32_t groupInner_ = 0;
    int32_t globalTopkNum_ = 0;
    int64_t blockS2StartIdx_ = 0;
    int32_t gSize_ = 0;
    int32_t kHeadNum_ = 0;
    int32_t s1BaseSize_ = 0;
    int32_t s2BaseSize_ = 0;

    // para for LD
    uint32_t mrgListNum_ = 4;
    uint32_t paramNum_ = 16;
    int32_t virTopK = 0;

    constexpr static uint32_t REDUCE_BANK_CONFLICT_OFFSETS = 256;
    constexpr static uint32_t REDUCE_BANK_CONFLICT_NUM = REDUCE_BANK_CONFLICT_OFFSETS / sizeof(float);

    struct PivotCoarseSelectCommon::ConstInfo constInfo_;
};

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::InitBuffers(TPipe *pipe)
{
    uint32_t outNeedBufSize = (BASE_TOPK * 2) * 2 * sizeof(float);
    uint32_t reduceCacheSize = REDUCE_BANK_CONFLICT_OFFSETS + groupInner_ * s2BaseSize_ * sizeof(float);
    outNeedBufSize = reduceCacheSize > outNeedBufSize ? reduceCacheSize : outNeedBufSize;
    virTopK = constInfo_.isSparseCountOver2K ? constInfo_.sparseCount : BASE_TOPK;

    pipe->InitBuffer(outBuf_, outNeedBufSize);                                                 // 32KB  extract
    // 68KB 在搬运cube核计算得到的结果和weight时，分成两块34KB，用于db；在mrgsort时，用作临时UB
    pipe->InitBuffer(tmpBuf_, (groupInner_ * s2BaseSize_ + s2BaseSize_) * 2 * sizeof(float));
    pipe->InitBuffer(sortOutBuf_, CeilDiv(s1BaseSize_, 2) * virTopK * 2 * sizeof(float));    // 64KB
    pipe->InitBuffer(indexBuf_, s2BaseSize_ * sizeof(int32_t));                                // 2KB
    pipe->InitBuffer(reduceOutBuf_, s2BaseSize_ * 2 * sizeof(float));                          // 4KB
    pipe->InitBuffer(brcBuf_, groupInner_ * 8 * sizeof(float));
    pipe->InitBuffer(paramBuf_, LD_PARAM_NUM * sizeof(int64_t));

    if (constInfo_.batchWideMerge) {
        pipe->InitBuffer(sortedTileBuf_, MERGE_FAN_IN * s2BaseSize_ * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM * sizeof(float));
    }

    // Only the paired scan uses a deeper score ring and stages a tile
    // while the native score buffers are being used for the merge.
    if (constInfo_.scoreSlots > NATIVE_SCORE_SLOTS) {
        pipe->InitBuffer(lookaheadBuf_, (groupInner_ + 1) * s2BaseSize_ * sizeof(float));
    }

    tmpUb_ = tmpBuf_.Get<float>();
    globalTopkIndice_ = indexBuf_.Get<int32_t>();
    globalTopkUb_ = sortOutBuf_.Get<float>();
    // Cache the UB views used by the hot loops once the buffers exist.
    reduceOutUb_ = reduceOutBuf_.Get<float>();
    brcUb_ = brcBuf_.Get<float>();
    paramUb_ = paramBuf_.Get<int64_t>();
    if (constInfo_.batchWideMerge) {
        sortedTileUb_ = sortedTileBuf_.Get<float>();
    }
    if (constInfo_.scoreSlots > NATIVE_SCORE_SLOTS) {
        lookaheadUb_ = lookaheadBuf_.Get<float>();
    }
    if (!constInfo_.isSparseCountOver2K) {
        SortedBasicBlock_ = globalTopkUb_[virTopK * 2 * 2];
    }
    globalTopkNum_ = 0;

    // 基本块执行前初始化UB和GM
    // step1. 初始化一个有序索引 0 - s2BaseSize_
    ArithProgression<int32_t>(globalTopkIndice_, 0, 1, s2BaseSize_);
    // step2. globalTopkUb_ [CeilDiv(s1BaseSize_, 2), BASE_TOPK, 2]   -inf,-1
    InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * virTopK * 2);

    // step3. 初始化vec1ParamGm，是否进行LD的标志位设为-1(needFd=-1)
    // vec1ResIn32Gm = [aic, 2, s1BaseSize_, 16] int32
    // ws清零 [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, ......]
    LocalTensor<float> tmpBuff = outBuf_.Get<float>();
    Duplicate(tmpBuff.template ReinterpretCast<int32_t>(), -1, 2 * (s1BaseSize_ / 2) * paramNum_ * 2);
    SyncOutVToMte3();
    int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +      // 2个AIV共同地址偏移
                           (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_; // 每个AIV的地址偏移，S1方向
    DataCopyPad(vec1ParamGm[wsInfoOffset], tmpBuff.template ReinterpretCast<int64_t>(),
                {1, static_cast<uint16_t>((s1BaseSize_ / 2) * 2 * paramNum_ * sizeof(int64_t)), 0, 0});
    // Drain in InitBuffers so early-return paths that skip FreeEventID never leak a pending flag.
    ArmOutMte3ToV(outMte3Pending_);
    WaitOutMte3ToV(outMte3Pending_);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::InitLDBuffers(TPipe *pipe)
{
    pipe->Reset();
    pipe->InitBuffer(ldToBeMrgBuf_, 2 * BASE_TOPK * mrgListNum_ * sizeof(float)); // 2：value + index
    pipe->InitBuffer(ldTmpBuf_, 2 * BASE_TOPK * mrgListNum_ * sizeof(float));     // 2：value + index
    pipe->InitBuffer(ldOutValueBuf_, BASE_TOPK * sizeof(float));
    pipe->InitBuffer(ldOutIdxBuf_, BASE_TOPK * sizeof(int32_t));
    // pipe->Reset() reallocates UB, so the views must be refreshed here.
    ldToBeMrgUb_ = ldToBeMrgBuf_.Get<float>();
    ldTmpUb_ = ldTmpBuf_.Get<float>();
    ldOutValueUb_ = ldOutValueBuf_.Get<float>();
    ldOutIdxUb_ = ldOutIdxBuf_.Get<uint32_t>();
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::InitParams(const struct PivotCoarseSelectCommon::ConstInfo &constInfo,
                                                 const PivotCoarseSelectTilingData *__restrict tilingData)
{
    this->constInfo_ = constInfo;
    blockS2StartIdx_ = 0;
    gSize_ = constInfo.gSize;
    // define N2 para
    kHeadNum_ = constInfo.kHeadNum;
    // define MMBase para
    s1BaseSize_ = constInfo.s1BaseSize;
    s2BaseSize_ = constInfo.s2BaseSize;

    // group ub 切分因子当前按照UB空间强制为16
    groupInner_ = 16;

    blockId_ = GetBlockIdx();
}

template <typename LIT>
__aicore__ inline void
PivotCoarseSelectServiceVector<LIT>::InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm,
                                    GlobalTensor<float> vec1ResGm,
                                    GlobalTensor<int64_t> vec1ParamGm, GlobalTensor<W_T> weightsGm,
                                    GlobalTensor<int32_t> indiceOutGm, GlobalTensor<K_T> valueOutGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->vec1ParamGm = vec1ParamGm;
    this->weightsGm = weightsGm;
    this->indiceOutGm = indiceOutGm;
    this->valueOutGm = valueOutGm;
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::AllocEventID()
{
    SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PING);
    SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PONG);
    SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
    if (constInfo_.scoreSlots > NATIVE_SCORE_SLOTS) {
        SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_LOOKAHEAD);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::FreeEventID()
{
    WaitOutMte3ToV(outMte3Pending_);
    WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PING);
    WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PONG);
    WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
    if (constInfo_.scoreSlots > NATIVE_SCORE_SLOTS) {
        WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_LOOKAHEAD);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::CleanInvalidOutput(int64_t invalidS1offset)
{
    // init -1 and copy to output
    LocalTensor<float> valueULocal = outBuf_.Get<float>();
    LocalTensor<int32_t> idxULocal1 = valueULocal.template ReinterpretCast<int32_t>();
    WaitOutMte3ToV(outMte3Pending_);
    Duplicate(idxULocal1, constInfo_.INVALID_IDX, constInfo_.sparseCount);
    SyncOutVToMte3();
    PivotCoarseSelectVec::CopyOut(indiceOutGm[invalidS1offset], idxULocal1, constInfo_.sparseCount);
    ArmOutMte3ToV(outMte3Pending_);

    if (constInfo_.returnValue) {
        uint16_t negInf = 0;
        if constexpr(std::is_same<K_T, float16_t>::value) {
            negInf = 0xFC00;
        } else {
            negInf = 0xFF80;
        }
        LocalTensor<uint16_t> valueULocal = outBuf_.Get<uint16_t>();
        // The buffer is rewritten here after the idx copy-out; wait for that DMA first.
        WaitOutMte3ToV(outMte3Pending_);
        Duplicate(valueULocal, negInf, constInfo_.sparseCount);
        SyncOutVToMte3();
        GlobalTensor<uint16_t> valueOutGmTmp;
        valueOutGmTmp.SetGlobalBuffer((__gm__ uint16_t *)valueOutGm.GetPhyAddr());
        PivotCoarseSelectVec::CopyOut(valueOutGmTmp[invalidS1offset], valueULocal, constInfo_.sparseCount);
        ArmOutMte3ToV(outMte3Pending_);
    }
}

template <typename LIT>
template <bool LOOKAHEAD>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::LoadScaleTile(int32_t headTile,
    int64_t rowOffset, int64_t weightOffset, int32_t scoreStride, int32_t mmUbStride)
{
    const int32_t count = Min(groupInner_, gSize_ - headTile * groupInner_);
    const int32_t slot = LOOKAHEAD ? EVENTID_V_TO_MTE2_LOOKAHEAD : headTile % 2;
    // lookaheadUb_ exists only when scoreSlots > NATIVE_SCORE_SLOTS, and the LOOKAHEAD
    // branch is instantiated only by the paired-rows path, which guarantees that condition.
    auto tile = LOOKAHEAD ? lookaheadUb_ :
        tmpUb_[slot * (groupInner_ * s2BaseSize_ + s2BaseSize_)];
    auto weight = tile[count * s2BaseSize_].template ReinterpretCast<W_T>();
    if constexpr (!IsSameType<W_T, float>::value) {
        weight = weight[groupInner_];
    }
    WaitFlag<HardEvent::V_MTE2>(slot);
    PivotCoarseSelectVec::CopyIn(tile, weight, mm1ResGm, weightsGm,
        rowOffset + headTile * groupInner_ * scoreStride, weightOffset + headTile * groupInner_,
        count, scoreStride, mmUbStride);
    SetFlag<HardEvent::MTE2_V>(slot);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::StageNextTile(
    const PivotCoarseSelectCommon::RunInfo &next)
{
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag(constInfo_.syncC1V1);
        const uint32_t slot = next.loop & (constInfo_.scoreSlots - 1);
        const int64_t offset = slot * constInfo_.mBaseSizeAlign * s2BaseSize_ + next.scoreOffset;
        const int32_t scoreStride = next.actualSingleProcessSInnerSizeAlign;
        const int32_t ubStride = (s2BaseSize_ - scoreStride) / B32_BLOCK_ALIGN_NUM;
        LoadScaleTile<true>(0, offset, next.tensorWeightsOffset, scoreStride, ubStride);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::AccumulateWideTile(
    const LocalTensor<float> &scores, const LocalTensor<uint32_t> &ids,
    LocalTensor<float> &sortScratch, bool lastTile)
{
    auto tileRuns = sortedTileUb_;
    const uint32_t tilePairs = s2BaseSize_ * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    Sort<float, true>(tileRuns[pendingTiles_ * tilePairs], scores, ids, sortScratch, s2BaseSize_ / SORT_ELEMENTS_PER_REPEAT);
    PipeBarrier<PIPE_V>();
    ++pendingTiles_;
    if (pendingTiles_ != MERGE_FAN_IN && !lastTile) {
        return;
    }

    auto incoming = tileRuns;
    if (pendingTiles_ > 1) {
        PivotCoarseSelectVec::MrgBasicBlock(sortScratch, tileRuns, pendingTiles_, s2BaseSize_);
        PipeBarrier<PIPE_V>();
        incoming = sortScratch;
    }
    // An incoming run is sorted. Drop suffix runs whose highest score is below the running boundary.
    // Retaining the entire boundary block preserves tie behavior across merges.
    const uint32_t granularity = VEC_REPEAT_BYTES / sizeof(float);
    constexpr uint32_t pairs = PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const float threshold = globalTopkUb_.GetValue((virTopK - 1) * pairs);
    uint32_t low = 0;
    uint32_t high = pendingTiles_ * s2BaseSize_ / granularity;
    while (low < high) {
        const uint32_t middle = low + (high - low) / 2;
        if (incoming.GetValue(middle * granularity * pairs) < threshold) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    if (low != 0) {
        PivotCoarseSelectVec::MergeSort(globalTopkUb_, virTopK, incoming, low * granularity, tmpUb_);
    }
    pendingTiles_ = 0;
}

template <typename LIT>
template <bool PREFETCH_SCORES, bool STORE_PARTIAL>
__aicore__ inline bool PivotCoarseSelectServiceVector<LIT>::ProcessVec(const PivotCoarseSelectCommon::RunInfo &info,
    const PivotCoarseSelectCommon::RunInfo *next, bool prefetched)
{
    bool stagedNext = false;
    const uint32_t rowLane = info.pairedRows ? 0 : blockId_ % 2;
    int32_t cuBaseS1Idx = info.gS1Idx * s1BaseSize_;
    int32_t cuBaseS2Idx = info.s2Idx * s2BaseSize_;

    // 计算基本块基地址偏移 偶数循环 -> 0 + aic_offset  奇数循环 -> 512*512 + aic_offset
    const uint32_t scoreSlot = info.pairedRows ? info.loop & (constInfo_.scoreSlots - 1) : info.loop % NATIVE_SCORE_SLOTS;
    int64_t mmGmOffset = scoreSlot * (constInfo_.mBaseSizeAlign * s2BaseSize_);
    // (B,S1,N1,1);(T,N1,1) -> (B,S1,N2,G,1) 当前只切分到S1轴
    int64_t weightGmOffset = info.tensorWeightsOffset + cuBaseS1Idx * kHeadNum_ * gSize_;

    PipeBarrier<PIPE_V>();
    // cuS1BeginIdxPerAiv: 每个AIV的S1起始偏移
    int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
    int32_t cuS1ProcNum =
        cuS1BeginIdxPerAiv + s1BaseSize_ > info.actS1Size ? info.actS1Size % s1BaseSize_ : s1BaseSize_;
    // cuS1ProcNumPerAiv: 每个AIv的S1计算量
    int32_t cuS1ProcNumPerAiv = info.splitS2Aiv ? 1 : (rowLane == 0 ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2));
    if (!info.splitS2Aiv) {
        cuS1BeginIdxPerAiv += (rowLane) * CeilDiv(cuS1ProcNum, 2);
        // 基本块基地址偏移奇数核加一个S1地址偏移
        weightGmOffset += (rowLane) * CeilDiv(cuS1ProcNum, 2) * kHeadNum_ * gSize_;
        mmGmOffset += (rowLane) * CeilDiv(cuS1ProcNum, 2) * gSize_ * info.actualSingleProcessSInnerSizeAlign;
    }

    mmGmOffset += info.scoreOffset;

    if (cuS1ProcNumPerAiv == 0) {
        if constexpr (!PREFETCH_SCORES) {
            CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo_.syncV1C1);
        }
    }

    // cut G
    int32_t outerG = CeilDiv(gSize_, groupInner_);

    // 非首个基本块, M(S1)轴发生切换需要初始化
    if (info.splitS2Aiv) {
        if (info.isFirstAivLoop) {
            InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * virTopK * 2);
            blockS2StartIdx_ = info.s2Idx;
            pendingTiles_ = 0;
        }
    } else if (info.loop != 0 && info.s2Idx == 0) {
        // globalTopkUb_ value,index=-inf,-1
        InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * virTopK * 2);
        blockS2StartIdx_ = 0;
        pendingTiles_ = 0;
    } else if (info.loop == 0) {
        blockS2StartIdx_ = info.s2Idx;
    }
    // cuRealAcSeq: 当前基本块S1对应的AcSeq
    int32_t cuRealAcSeq = info.actS2Size;
    if (constInfo_.attenMaskFlag) {
        // attenMask true场景
        cuRealAcSeq = info.actS2Size - (info.actS1Size - cuS1BeginIdxPerAiv);
    }
    LocalTensor<float> reduceOutBuff = reduceOutUb_;
    LocalTensor<float> brcBuf = brcUb_;
    // The outBuf_ view is invariant across the S1 loop, so hoist it out of the loop.
    LocalTensor<float> outBufUb = outBuf_.Get<float>();
    // LD输出S1方向偏移，保证2个Vector输出的内容连续
    uint32_t ldS1Offset = (blockId_ % 2 == 0) ? s1BaseSize_ / 2 - cuS1ProcNumPerAiv : 0;
    for (int innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; innerS1Idx++) {
        if (constInfo_.attenMaskFlag) {
            if constexpr (LIT::pivotReuse) {
                uint64_t row = info.indiceOutOffset / constInfo_.sparseCount + cuS1BeginIdxPerAiv + innerS1Idx;
                cuRealAcSeq = constInfo_.pivotGroups[row].visibleKeys;
            } else {
                cuRealAcSeq += 1;
            }
        }
        int32_t cuS2Len = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : s2BaseSize_;
        int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
        if (cuRealAcSeq > 0 && cuS2Len > 0) {
            int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, s2BaseSize_) * s2BaseSize_;
            int32_t mmUbStride = (cuS2LenVecAlign - info.actualSingleProcessSInnerSizeAlign) / B32_BLOCK_ALIGN_NUM;
            LocalTensor<float> reduceOutInner = reduceOutBuff[s2BaseSize_];
            PipeBarrier<PIPE_V>();
            // V is about to reuse the copy-out buffer; finish any outstanding MTE3 read.
            WaitOutMte3ToV(outMte3Pending_);
            LocalTensor<float> reduceCacheBuf = outBufUb;
            if (constInfo_.isSparseCountOver2K) {
                WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
            }
            const bool fastWide = !LIT::pivotReuse && constInfo_.batchWideMerge;
            const int64_t rowOffset = mmGmOffset + innerS1Idx * gSize_ * info.actualSingleProcessSInnerSizeAlign;
            const int64_t weightOffset = weightGmOffset + innerS1Idx * gSize_;
            if (fastWide && (!PREFETCH_SCORES || !prefetched)) {
                LoadScaleTile(0, rowOffset, weightOffset, info.actualSingleProcessSInnerSizeAlign, mmUbStride);
            }
            for (int32_t headTile = 0; headTile < outerG; ++headTile) {
                const int32_t count = Min(groupInner_, gSize_ - headTile * groupInner_);
                const bool useLookahead = PREFETCH_SCORES && prefetched && headTile == 0;
                const int32_t slot = useLookahead ? EVENTID_V_TO_MTE2_LOOKAHEAD : headTile % 2;
                auto tile = useLookahead ? lookaheadUb_ :
                    tmpUb_[slot * (groupInner_ * s2BaseSize_ + s2BaseSize_)];
                auto fp32Weight = tile[count * s2BaseSize_];
                auto weight = fp32Weight.template ReinterpretCast<W_T>();
                if constexpr (!IsSameType<W_T, float>::value) {
                    weight = weight[groupInner_];
                }
                if (!fastWide) {
                    LoadScaleTile(headTile, rowOffset, weightOffset, info.actualSingleProcessSInnerSizeAlign, mmUbStride);
                } else if (headTile + 1 < outerG) {
                    // Submit the next DMA into the other slot before scaling the current scores.
                    LoadScaleTile(headTile + 1, rowOffset, weightOffset, info.actualSingleProcessSInnerSizeAlign, mmUbStride);
                }
                WaitFlag<HardEvent::MTE2_V>(slot);
                PivotCoarseSelectVec::DoScale(reduceCacheBuf[REDUCE_BANK_CONFLICT_NUM], tile, fp32Weight, weight,
                    brcBuf, count, s2BaseSize_, headTile);
                SetFlag<HardEvent::V_MTE2>(slot);
            }

            if constexpr (PREFETCH_SCORES) {
                if ASCEND_IS_AIV {
                    // All reads from this GM slot have been queued on MTE2.
                    CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(
                        constInfo_.syncV1C1);
                    if (next != nullptr) {
                        StageNextTile(*next);
                        stagedNext = true;
                    }
                }
            } else if (innerS1Idx + 1 == cuS1ProcNumPerAiv) {
                CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(
                    constInfo_.syncV1C1);
            }

            int32_t gRedCnt = groupInner_ > gSize_ ? gSize_ : groupInner_;
            bool isS2End = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq;
            PivotCoarseSelectVec::DoReduce(reduceCacheBuf[REDUCE_BANK_CONFLICT_NUM], reduceOutInner, gRedCnt, s2BaseSize_);

            const bool fullWideTile = fastWide && cuS2Len == s2BaseSize_;
            auto sortScoreUb = fullWideTile ? reduceOutInner : reduceOutBuff;
            auto sortIndiceUb = fullWideTile ? reduceOutBuff : reduceOutBuff[cuS2LenVecAlign];
            auto sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();
            if (!fullWideTile) {
                Duplicate(sortScoreUb.template ReinterpretCast<int32_t>(), PivotCoarseSelectVec::NEG_INF, cuS2LenVecAlign);
                PipeBarrier<PIPE_V>();
                Adds(sortScoreUb, reduceOutInner, 0.0f, cuS2Len);
                PipeBarrier<PIPE_V>();
                if (cuS2LenVecAlign != cuS2Len) {
                    Duplicate(sortIndiceUbInt, -1, cuS2LenVecAlign);
                    PipeBarrier<PIPE_V>();
                }
            }
            Adds(sortIndiceUbInt, globalTopkIndice_, static_cast<int32_t>(cuBaseS2Idx), cuS2Len);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> tmpSortBuf = outBufUb;
            if (constInfo_.batchWideMerge) {
                AccumulateWideTile(sortScoreUb, sortIndiceUbInt.template ReinterpretCast<uint32_t>(),
                    tmpSortBuf, isS2End || (info.splitS2Aiv ? info.isLastAivLoop : info.isLastS2InnerLoop));
            } else if (info.actS1Size > 4 || constInfo_.isSparseCountOver2K) {
                // info.actS1Size > 4 则单个vector核内处理的 s1>2，缓存方案无法处理
                PivotCoarseSelectVec::SortAll(reduceOutBuff, tmpSortBuf,
                                      cuS2LenVecAlign); //  cuS2LenVecAlign <= s2BaseSize_, fill -inf
                PipeBarrier<PIPE_V>();
                LocalTensor<float> UbTmpSort = constInfo_.isSparseCountOver2K ? tmpUb_ : tmpSortBuf;
                PivotCoarseSelectVec::MergeSort(globalTopkUb_[innerS1Idx * virTopK * 2], virTopK, reduceOutBuff,
                                        cuS2LenVecAlign, UbTmpSort);
            } else {
                int64_t globalTopkUbCacheIdx = (info.s2Idx - blockS2StartIdx_) % 4;
                Sort<float, true>(
                    SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2 + globalTopkUbCacheIdx * s2BaseSize_ * 2],
                    reduceOutBuff, sortIndiceUbInt.template ReinterpretCast<uint32_t>(), tmpSortBuf,
                    cuS2LenVecAlign / 32);
                AscendC::PipeBarrier<PIPE_V>();
                // 缓存4块512或者S2结束, 需要进行精排
                if (globalTopkUbCacheIdx == 3 || isS2End || (info.splitS2Aiv ? info.isLastAivLoop : info.isAllLoopEnd)) {
                    LocalTensor<float> tt = SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2];
                    // 前4块直接精排覆盖到globalTopkUb_
                    if (info.s2Idx - blockS2StartIdx_ < 4) {
                        MrgBasicBlock(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], tt,
                                      static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_);
                    } else { // 后面缓存在 SortedBasicBlock_, 先精排, 再merge到globalTopkUb_
                        if (globalTopkUbCacheIdx > 0) {
                            MrgBasicBlock(tmpSortBuf, tt, static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_);
                            PipeBarrier<PIPE_V>();
                            DataCopy(SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2], tmpSortBuf,
                                     (globalTopkUbCacheIdx + 1) * s2BaseSize_ * 2);
                        }
                        PipeBarrier<PIPE_V>();
                        SparseTopK(globalTopkUb_[innerS1Idx * BASE_TOPK * 2],
                                   SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2], tmpSortBuf, BASE_TOPK,
                                   s2BaseSize_ * (globalTopkUbCacheIdx + 1));
                    }
                }
            }
            if (constInfo_.isSparseCountOver2K) {
                SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
            }

            PipeBarrier<PIPE_V>();

            if constexpr (STORE_PARTIAL) {
                continue;
            }
            bool needCopyOutGm = !info.splitS2Aiv && blockS2StartIdx_ == 0 && isS2End;

            // 中间结果保存
            bool needCopyWsGm = info.splitS2Aiv ? (info.isLastAivLoop && (blockId_ % 2 == 1)) : (info.isAllLoopEnd || isS2End);

            if (needCopyOutGm) {
                int64_t offset = (constInfo_.sparseCount <= SPARSE_COUNT_4K) ? virTopK : constInfo_.sparseCount / 2;
                int64_t copyLen = (constInfo_.sparseCount <= SPARSE_COUNT_4K)
                                ? constInfo_.sparseCount
                                : constInfo_.sparseCount / 2;
                int64_t copyNum = (constInfo_.sparseCount <= SPARSE_COUNT_4K) ? 1 : 2;
                for (int64_t i = 0; i < copyNum; i++) {
                    // The next Extract overwrites the buffer; wait for the previous copy-out.
                    WaitOutMte3ToV(outMte3Pending_);
                    LocalTensor<float> outValueUb = outBufUb;
                    LocalTensor<uint32_t> outIdxUb = outValueUb[offset].template ReinterpretCast<uint32_t>();
                    Extract(outValueUb, outIdxUb,
                     globalTopkUb_[innerS1Idx * virTopK * 2 + 2 * i * offset], (offset /32));

                    LocalTensor<K_T> valueULocal1 = outValueUb.template ReinterpretCast<K_T>();
                    if (constInfo_.returnValue) {
                        PipeBarrier<PIPE_V>();
                        Cast(valueULocal1, outValueUb, RoundMode::CAST_ROUND, copyLen);
                    }

                    LocalTensor<int32_t> idxULocal1 = outValueUb[offset].template ReinterpretCast<int32_t>();
                    SyncOutVToMte3();

                    PivotCoarseSelectVec::CopyOut(indiceOutGm[info.indiceOutOffset + cuS1Idx *
                                                         constInfo_.sparseCount + i * offset],
                                         idxULocal1, copyLen);
                    if (constInfo_.returnValue) {
                        PivotCoarseSelectVec::CopyOut(valueOutGm[info.indiceOutOffset + cuS1Idx *
                                                            constInfo_.sparseCount + i * offset],
                                             valueULocal1, copyLen);
                    }
                    // Defer the hand-back; the next Extract or the final FreeEventID waits.
                    ArmOutMte3ToV(outMte3Pending_);
                }
            } else if (needCopyWsGm) {
                // vec1Res Gm = [aic, s1BaseSize_, 2, 2, topkOut_] float32
                // vec1Param Gm = [aic, s1BaseSize_, 2, 16] int64
                //     16 = [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, S1ProcNum, ......]

                const uint32_t partialWidth = constInfo_.splitWideRows ? virTopK : BASE_TOPK;
                int64_t wsOffset = (blockId_ / 2) * s1BaseSize_ * 2 * 2 * partialWidth +       // 2个AIV共同地址偏移
                                   (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * 2 * partialWidth + // 每个AIV的地址偏移，S1方向
                                   (ldS1Offset + innerS1Idx) * 2 * 2 * partialWidth;
                int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +       // 2个AIV共同地址偏移
                                       (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_ + // 每个AIV的地址偏移，S1方向
                                       (ldS1Offset + innerS1Idx) * 2 * paramNum_;

                LocalTensor<int64_t> tmpiBuff = paramUb_;
                SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                tmpiBuff.SetValue(LD_STATUS, LD_SLOT_READY);
                tmpiBuff.SetValue(1, static_cast<int64_t>(cuRealAcSeq));
                tmpiBuff.SetValue(2, static_cast<int64_t>(blockS2StartIdx_));
                tmpiBuff.SetValue(3, static_cast<int64_t>(cuBaseS2Idx + cuS2Len));
                tmpiBuff.SetValue(LD_ROW_END, static_cast<int64_t>(info.splitS2Aiv ? (info.aivRowS2End ? 1 : 0) : isS2End));
                tmpiBuff.SetValue(LD_ROW, static_cast<int64_t>(info.bN2Idx));
                tmpiBuff.SetValue(6, static_cast<int64_t>(cuS1Idx));
                tmpiBuff.SetValue(7, static_cast<int64_t>(cuS1ProcNum));
                tmpiBuff.SetValue(LD_DST, static_cast<int64_t>(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount));
                // 写入头尾判断
                // [head, tail]
                // head: 与前面规约，与前后规约
                // tail: 与后面规约
                bool isTailReduce = info.splitS2Aiv ? info.aivIsTail : (blockS2StartIdx_ == 0); // 一定是isLastTile
                // WS偏移规则 blockS2StartIdx_ != 0
                // 跟前面块做规约 写到0偏移 不用做计算 blockS2StartIdx_ == 0 and !isS2End
                // 跟后面块做规约 写到1偏移  需要 + s1BaseSize_, partialWidth*2
                if (isTailReduce) { // S2不是最后结束的数据就需要往后做规约，放入第二块ws
                    wsInfoOffset += paramNum_;
                    wsOffset += 2 * partialWidth;
                }
                if (!info.splitS2Aiv) {
                    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    PivotCoarseSelectVec::CopyOut(vec1ParamGm[wsInfoOffset], tmpiBuff, 16);
                }
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                PivotCoarseSelectVec::CopyOut(vec1ResGm[wsOffset], globalTopkUb_[innerS1Idx * partialWidth * 2], 2 * partialWidth);
                SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
        } else if (cuRealAcSeq <= 0) {
            CleanInvalidOutput(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount);
            if constexpr (!PREFETCH_SCORES) {
                if (innerS1Idx + 1 == cuS1ProcNumPerAiv) {
                    CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(
                        constInfo_.syncV1C1);
                }
            }
        } else {
            if constexpr (!PREFETCH_SCORES) {
                if (innerS1Idx + 1 == cuS1ProcNumPerAiv) {
                    CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(
                        constInfo_.syncV1C1);
                }
            }
        }
    }

    // BNSD场景无效S1 输出-1
    if (LAYOUT_T == LI_LAYOUT::BSND) {
        // 最后一个S1的基本块, 需要 >= info.actS1Size
        bool isS1LoopEnd = (cuBaseS1Idx + s1BaseSize_) >= info.actS1Size;
        int32_t invalidS1Num = constInfo_.qSeqSize - info.actS1Size;
        // blockS2StartIdx_ == 0 控制S2从开始的核去做冗余清理
        if (invalidS1Num > 0 && isS1LoopEnd && blockS2StartIdx_ == 0) {
            int32_t s1NumPerAiv = blockId_ % 2 == 0 ? CeilDiv(invalidS1Num, 2) : (invalidS1Num / 2);
            int32_t s1OffsetPerAiv = info.actS1Size + (blockId_ % 2) * CeilDiv(invalidS1Num, 2);
            for (int innerS1Idx = 0; innerS1Idx < s1NumPerAiv; innerS1Idx++) {
                CleanInvalidOutput(info.indiceOutOffset + (s1OffsetPerAiv + innerS1Idx) * constInfo_.sparseCount);
            }
        }

        int32_t invalidS1Num2 = info.actS1Size - info.actS2Size;
        if (invalidS1Num2 > 0 && isS1LoopEnd && blockS2StartIdx_ == 0 && constInfo_.attenMaskFlag) {
            int32_t s1NumPerAiv = blockId_ % 2 == 0 ? CeilDiv(invalidS1Num2, 2) : (invalidS1Num2 / 2);
            int32_t s1OffsetPerAiv = (blockId_ % 2) * CeilDiv(invalidS1Num2, 2);
            for (int innerS1Idx = 0; innerS1Idx < s1NumPerAiv; innerS1Idx++) {
                CleanInvalidOutput((info.bN2Idx * constInfo_.qSeqSize + s1OffsetPerAiv + innerS1Idx) *
                                   constInfo_.sparseCount);
            }
        }
    }

    if (info.isLastS2InnerLoop) {
        // S2最后一个Loop后, 下一个基本块初始从0开始
        blockS2StartIdx_ = 0;
    }
    return stagedNext;
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::StorePairedPartial()
{
    const uint32_t entries = virTopK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    DataCopy(vec1ResGm[static_cast<uint64_t>(blockId_) * entries], globalTopkUb_, entries);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::MergePairedPartials(
    uint32_t firstCore, uint32_t count, uint32_t lane, uint32_t row)
{
    const uint32_t entries = virTopK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    const uint32_t chunkEntries = BASE_TOPK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    auto accumulator = ldToBeMrgUb_;
    auto incoming = accumulator[entries];
    auto scratch = ldTmpUb_;
    DataCopy(accumulator, vec1ResGm[(2ULL * firstCore + lane) * entries], entries);
    SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    for (uint32_t core = firstCore + 1; core < firstCore + count; ++core) {
        const uint64_t offset = (2ULL * core + lane) * entries;
        for (uint32_t part = 0; part < entries; part += chunkEntries) {
            DataCopy(incoming, vec1ResGm[offset + part], chunkEntries);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            PivotCoarseSelectVec::MergeSort(accumulator, virTopK, incoming, BASE_TOPK, scratch);
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        }
    }
    auto out = ldOutIdxUb_;
    for (uint32_t part = 0; part < entries; part += chunkEntries) {
        PivotCoarseSelectVec::ExtractIndex(out, accumulator[part].template ReinterpretCast<uint32_t>(), BASE_TOPK);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        DataCopy(indiceOutGm[static_cast<uint64_t>(row) * virTopK + part / PivotCoarseSelectVec::VALUE_AND_INDEX_NUM],
            out.template ReinterpretCast<int32_t>(), BASE_TOPK);
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }
}

template <typename LIT>
__aicore__ inline bool PivotCoarseSelectServiceVector<LIT>::MergePrunedChunk(
    const LocalTensor<float> &accumulator, int32_t dstCount,
    LocalTensor<float> &incoming, uint32_t maxSrcCount, LocalTensor<float> &scratch)
{
    constexpr uint32_t granularity = VEC_REPEAT_BYTES / sizeof(float);
    constexpr uint32_t pairs = PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    const float threshold = accumulator.GetValue((dstCount - 1) * pairs);
    if (incoming.GetValue(0) < threshold) {
        return false;
    }
    uint32_t low = 0U;
    uint32_t high = maxSrcCount / granularity;
    while (low < high) {
        const uint32_t middle = low + (high - low) / 2U;
        if (incoming.GetValue(middle * granularity * pairs) < threshold) {
            high = middle;
        } else {
            low = middle + 1U;
        }
    }
    if (low != 0U) {
        PivotCoarseSelectVec::MergeSort(
            accumulator, dstCount, incoming, static_cast<int32_t>(low * granularity), scratch);
    }
    return (low == maxSrcCount / granularity);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::MergeLocalWidePeer(
    bool isTail, uint32_t bN2Idx, uint64_t outOffset, bool isRowEnd)
{
    const uint32_t core = blockId_ / 2;
    const uint32_t slotsPerCore = s1BaseSize_ * 2;
    const uint32_t aiv0Slot = core * slotsPerCore + (isTail ? 1U : 0U);
    const uint32_t aiv1Slot = core * slotsPerCore + s1BaseSize_ + (isTail ? 1U : 0U);
    const uint32_t pairsPerList = virTopK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    const uint32_t tilePairs = BASE_TOPK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    const uint64_t peerOffset = static_cast<uint64_t>(aiv1Slot) * pairsPerList;
    LocalTensor<float> incoming = outBuf_.Get<float>();
    LocalTensor<float> mergeScratch = constInfo_.isSparseCountOver2K ? tmpUb_ : globalTopkUb_[pairsPerList];

    if (constInfo_.isSparseCountOver2K) {
        WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
    }
    // MTE2 is about to overwrite the copy-out buffer; finish any outstanding MTE3 read.
    WaitOutMte3ToV(outMte3Pending_);
    for (uint32_t chunk = 0; chunk < pairsPerList; chunk += tilePairs) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        DataCopy(incoming, vec1ResGm[peerOffset + chunk], tilePairs);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        if (!MergePrunedChunk(globalTopkUb_, virTopK, incoming, BASE_TOPK, mergeScratch)) {
            break;
        }
    }
    if (constInfo_.isSparseCountOver2K) {
        SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
    }

    LocalTensor<int64_t> tmpiBuff = paramUb_;
    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    tmpiBuff.SetValue(LD_STATUS, LD_SLOT_READY);
    tmpiBuff.SetValue(LD_ROW_END, static_cast<int64_t>(isRowEnd ? 1 : 0));
    tmpiBuff.SetValue(LD_ROW, static_cast<int64_t>(bN2Idx));
    tmpiBuff.SetValue(6, static_cast<int64_t>(0));
    tmpiBuff.SetValue(7, static_cast<int64_t>(1));
    tmpiBuff.SetValue(LD_DST, static_cast<int64_t>(outOffset));
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    PivotCoarseSelectVec::CopyOut(vec1ParamGm[static_cast<uint64_t>(aiv0Slot) * paramNum_], tmpiBuff, 16);
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    PivotCoarseSelectVec::CopyOut(vec1ResGm[static_cast<uint64_t>(aiv0Slot) * pairsPerList], globalTopkUb_, pairsPerList);
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::ProcessWideSplitLD()
{
    constexpr uint16_t WIDE_LD_AIV_TO_AIC = 5;
    constexpr uint16_t WIDE_LD_AIC_TO_AIV = 6;
    constexpr uint32_t MAX_WIDE_PARTIALS = 48;
    const uint32_t core = blockId_ / 2;
    const uint32_t lane = blockId_ % 2;
    const uint32_t slotsPerCore = s1BaseSize_ * 2; // Head and tail for each query slot.
    const uint32_t tail = core * slotsPerCore + 1;
    if (vec1ParamGm.GetValue(tail * paramNum_ + LD_STATUS) != LD_SLOT_READY) {
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(WIDE_LD_AIV_TO_AIC);
        CrossCoreWaitFlag(WIDE_LD_AIC_TO_AIV);
        return;
    }
    const uint64_t row = vec1ParamGm.GetValue(tail * paramNum_ + LD_ROW);
    const uint64_t outputOffset = vec1ParamGm.GetValue(tail * paramNum_ + LD_DST);

    uint32_t partialSlots[MAX_WIDE_PARTIALS];
    uint32_t partialCount = 0;
    partialSlots[partialCount++] = tail;
    const uint32_t aiv1Tail = core * slotsPerCore + 3;
    if (vec1ParamGm.GetValue(aiv1Tail * paramNum_ + LD_STATUS) == LD_SLOT_READY &&
        static_cast<uint64_t>(vec1ParamGm.GetValue(aiv1Tail * paramNum_ + LD_ROW)) == row) {
        partialSlots[partialCount++] = aiv1Tail;
    }
    if (vec1ParamGm.GetValue(tail * paramNum_ + LD_ROW_END) != 1) {
        for (uint32_t next = core + 1; next < GetBlockNum() && partialCount + 2 <= MAX_WIDE_PARTIALS; ++next) {
            const uint32_t head = next * slotsPerCore;
            const uint32_t metadata = head * paramNum_;
            if (vec1ParamGm.GetValue(metadata + LD_STATUS) != LD_SLOT_READY ||
                static_cast<uint64_t>(vec1ParamGm.GetValue(metadata + LD_ROW)) != row) {
                break;
            }
            partialSlots[partialCount++] = head;
            const uint32_t aiv1Head = head + 2;
            if (vec1ParamGm.GetValue(aiv1Head * paramNum_ + LD_STATUS) == LD_SLOT_READY &&
                static_cast<uint64_t>(vec1ParamGm.GetValue(aiv1Head * paramNum_ + LD_ROW)) == row) {
                partialSlots[partialCount++] = aiv1Head;
            }
            if (vec1ParamGm.GetValue(metadata + LD_ROW_END) == 1) {
                break;
            }
        }
    }

    const uint32_t pairsPerList = virTopK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    const uint32_t tilePairs = BASE_TOPK * PivotCoarseSelectVec::VALUE_AND_INDEX_NUM;
    auto accumulator = ldToBeMrgUb_;
    auto incoming = accumulator[pairsPerList];
    auto scratch = ldTmpUb_;

    const uint32_t mid = (partialCount + 1U) / 2U;
    if (partialCount == 1U) {
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(WIDE_LD_AIV_TO_AIC);
        CrossCoreWaitFlag(WIDE_LD_AIC_TO_AIV);
        if (lane != 0U) {
            return;
        }
        DataCopy(accumulator, vec1ResGm[static_cast<uint64_t>(partialSlots[0]) * pairsPerList], pairsPerList);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    } else {
        const uint32_t begin = (lane == 0U) ? 0U : mid;
        const uint32_t end = (lane == 0U) ? mid : partialCount;
        DataCopy(accumulator, vec1ResGm[static_cast<uint64_t>(partialSlots[begin]) * pairsPerList], pairsPerList);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        for (uint32_t idx = begin + 1U; idx < end; ++idx) {
            const uint64_t offset = static_cast<uint64_t>(partialSlots[idx]) * pairsPerList;
            // Feed bounded runs to the four-input merge, whose single-run limit is below 4096.
            for (uint32_t chunk = 0; chunk < pairsPerList; chunk += tilePairs) {
                DataCopy(incoming, vec1ResGm[offset + chunk], tilePairs);
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                const bool fullChunk = MergePrunedChunk(accumulator, virTopK, incoming, BASE_TOPK, scratch);
                SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                if (!fullChunk) {
                    break;
                }
            }
        }
        const uint64_t peerOffset = static_cast<uint64_t>(partialSlots[mid]) * pairsPerList;
        if (lane == 1U) {
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            DataCopy(vec1ResGm[peerOffset], accumulator, pairsPerList);
            CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(WIDE_LD_AIV_TO_AIC);
            CrossCoreWaitFlag(WIDE_LD_AIC_TO_AIV);
            return;
        }
        CrossCoreSetFlag<PivotCoarseSelectCommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(WIDE_LD_AIV_TO_AIC);
        CrossCoreWaitFlag(WIDE_LD_AIC_TO_AIV);
        for (uint32_t chunk = 0; chunk < pairsPerList; chunk += tilePairs) {
            DataCopy(incoming, vec1ResGm[peerOffset + chunk], tilePairs);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            const bool fullChunk = MergePrunedChunk(accumulator, virTopK, incoming, BASE_TOPK, scratch);
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
            if (!fullChunk) {
                break;
            }
        }
    }

    auto out = ldOutIdxUb_;
    for (uint32_t chunk = 0; chunk < pairsPerList; chunk += tilePairs) {
        PivotCoarseSelectVec::ExtractIndex(out, accumulator[chunk].template ReinterpretCast<uint32_t>(), BASE_TOPK);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        DataCopy(indiceOutGm[outputOffset + chunk / PivotCoarseSelectVec::VALUE_AND_INDEX_NUM], out.template ReinterpretCast<int32_t>(), BASE_TOPK);
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }
}

template <typename LIT>
__aicore__ inline void PivotCoarseSelectServiceVector<LIT>::ProcessLD()
{
    int32_t curCubeId = blockId_ / 2;
    int32_t tmpCubeId = curCubeId;

    int64_t s2Start;
    int64_t s2End;
    int64_t isS2End;
    int64_t bn2Idx;
    int64_t s1Idx;
    uint32_t acc_list_num = 0;
    int64_t bIdx = 0;
    int64_t needFd;
    int64_t wsOffset;
    int64_t wsInfoOffset = 0;
    int64_t nextneedFd;
    int64_t valueOffset = 0;
    int64_t outOffset = 0;

    LocalTensor<float> curValueIdxUb = ldToBeMrgUb_;
    LocalTensor<float> tmpUb = ldTmpUb_;

    // S2开头信息
    // 开始必然没有头规约，因此从尾规约开始处理，while循环读取下一个核的头规约
    // 存满4个list或者遇到S2结尾，则做merge，直到做完S2
    // 每个核都忽略自己的头规约，因为必然由前面的核做完
    uint32_t s1LdStartIdx = 0;
    uint32_t s1ProcNum = 0;
    uint64_t paramGmCoreOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_;
    for (uint32_t innerS1Idx = 0; innerS1Idx < s1BaseSize_; innerS1Idx++) {
        needFd = vec1ParamGm.GetValue(paramGmCoreOffset + innerS1Idx * 2 * paramNum_ + paramNum_);
        if (needFd == 1) {
            s1LdStartIdx = (s1ProcNum == 0) ? innerS1Idx : s1LdStartIdx;
            s1ProcNum++;
        }
    }

    if (s1ProcNum == 0) {
        return;
    }

    // S1逐行计算
    uint32_t s1VecNum = CeilDiv(s1ProcNum, 2);
    if (blockId_ % 2 == 1) {
        s1LdStartIdx = s1LdStartIdx + s1VecNum;
        s1VecNum = s1ProcNum - s1VecNum;
    }
    for (uint32_t innerS1Idx = s1LdStartIdx; innerS1Idx < s1LdStartIdx + s1VecNum; innerS1Idx++) {
        // 重置偏移
        tmpCubeId = curCubeId;
        acc_list_num = 0;
        valueOffset = 0;

        // 搬入数据
        wsOffset = tmpCubeId * s1BaseSize_ * 2 * 2 * BASE_TOPK + // 2个AIV共同地址偏移
                   innerS1Idx * 2 * 2 * BASE_TOPK + 2 * BASE_TOPK;
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        DataCopyPad(curValueIdxUb, vec1ResGm[wsOffset],
                    {1, static_cast<uint16_t>(2 * BASE_TOPK * sizeof(int32_t)), 0, 0}, {true, 0, 0, 0});
        acc_list_num++;
        valueOffset += 2 * BASE_TOPK;

        // 获取下一个核规约信息
        tmpCubeId++;
        wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
        needFd = vec1ParamGm.GetValue(wsInfoOffset);
        isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        s1Idx = vec1ParamGm.GetValue(wsInfoOffset + 6);
        outOffset = vec1ParamGm.GetValue(wsInfoOffset + 8);

        while (needFd == 1) {
            // 搬入头规约数据
            wsOffset = tmpCubeId * s1BaseSize_ * 2 * 2 * BASE_TOPK + // 2个AIV共同地址偏移
                       innerS1Idx * 2 * 2 * BASE_TOPK;
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(curValueIdxUb[valueOffset], vec1ResGm[wsOffset],
                        {1, static_cast<uint16_t>(2 * BASE_TOPK * sizeof(int32_t)), 0, 0}, {true, 0, 0, 0});
            valueOffset += 2 * BASE_TOPK;
            acc_list_num++;

            // 每满4个list，聚合  前2K为mrg结果
            if (acc_list_num == mrgListNum_) {
                // MrgSort 四条2048的队列，Mrg成一条
                AscendC::MrgSort4Info params;
                params.elementLengths[0] = BASE_TOPK;
                params.elementLengths[1] = BASE_TOPK;
                params.elementLengths[2] = BASE_TOPK;
                params.elementLengths[3] = BASE_TOPK;
                params.ifExhaustedSuspension = true;
                params.validBit = 0b1111;
                params.repeatTimes = 1;

                AscendC::MrgSortSrcList<float> srcList;
                srcList.src1 = curValueIdxUb[0];
                srcList.src2 = curValueIdxUb[2 * BASE_TOPK];
                srcList.src3 = curValueIdxUb[4 * BASE_TOPK];
                srcList.src4 = curValueIdxUb[6 * BASE_TOPK];
                SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                MrgSort(tmpUb, srcList, params);
                PipeBarrier<PIPE_V>();
                DataCopy(curValueIdxUb, tmpUb, 2 * BASE_TOPK);
                PipeBarrier<PIPE_V>();
                acc_list_num = 1;
                valueOffset = 2 * BASE_TOPK;
            }

            // reduce到S2末尾，则跳出
            if (isS2End == 1) {
                break;
            }

            tmpCubeId++;
            wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
            needFd = vec1ParamGm.GetValue(wsInfoOffset);
            isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        }

        // mrg不足4个list的数据
        if (acc_list_num != 1) {
            AscendC::MrgSort4Info params;
            params.elementLengths[0] = BASE_TOPK;
            params.elementLengths[1] = BASE_TOPK;
            params.elementLengths[2] = BASE_TOPK;
            params.elementLengths[3] = BASE_TOPK;
            params.ifExhaustedSuspension = true;
            if (acc_list_num == 2) {
                params.validBit = 0b0011;
            } else if (acc_list_num == 3) {
                params.validBit = 0b0111;
            }
            params.repeatTimes = 1;

            AscendC::MrgSortSrcList<float> srcList;
            srcList.src1 = curValueIdxUb[0];
            srcList.src2 = curValueIdxUb[2 * BASE_TOPK];
            srcList.src3 = curValueIdxUb[4 * BASE_TOPK];
            srcList.src4 = curValueIdxUb[6 * BASE_TOPK];
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            MrgSort(tmpUb, srcList, params);
            PipeBarrier<PIPE_V>();
            DataCopy(curValueIdxUb, tmpUb, 2 * BASE_TOPK);
            PipeBarrier<PIPE_V>();
        }

        // 搬出
        LocalTensor<float> outValueUb = ldOutValueUb_;
        LocalTensor<uint32_t> outIdxUb = ldOutIdxUb_;
        if (!constInfo_.returnValue) {
            Extract(outValueUb, outIdxUb, curValueIdxUb, (BASE_TOPK / 32));
            LocalTensor<int32_t> idxULocal1 = outIdxUb.template ReinterpretCast<int32_t>();
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(indiceOutGm[outOffset], idxULocal1,
                        {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        } else {
            Extract(outValueUb, outIdxUb, curValueIdxUb, (BASE_TOPK / 32));
            PipeBarrier<PIPE_V>();
            LocalTensor<int32_t> idxULocal1 = outIdxUb.template ReinterpretCast<int32_t>();
            LocalTensor<K_T> valueULocal1 = outValueUb.template ReinterpretCast<K_T>();
            Cast(valueULocal1, outValueUb, RoundMode::CAST_ROUND, constInfo_.sparseCount);
            PipeBarrier<PIPE_V>();
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(indiceOutGm[outOffset], idxULocal1,
                        {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
            DataCopyPad(valueOutGm[outOffset], valueULocal1,
                        {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(K_T)), 0, 0});
            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        }
    }
}
} // namespace PivotCoarseSelectKernelImpl
#endif
