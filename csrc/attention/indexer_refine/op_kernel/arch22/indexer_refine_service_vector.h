/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

#ifndef INDEXER_REFINE_SERVICE_VECTOR_H
#define INDEXER_REFINE_SERVICE_VECTOR_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../indexer_refine_common.h"
#include "indexer_refine_vector.h"

namespace LIKernel {
using namespace IndexerRefineCommon;
using namespace IndexerRefineServiceVec;
constexpr uint32_t BASE_TOPK = 2048;
constexpr uint32_t SPARSE_COUNT_4K = 4096;
constexpr uint32_t MERGE_PARAM_COUNT = 16;

constexpr uint32_t EVENTID_V_TO_MTE2_PING = 0;
constexpr uint32_t EVENTID_V_TO_MTE2_PONG = 1;
constexpr uint32_t EVENTID_V_TO_MTE2_TMPUB = 2;
constexpr uint32_t EVENTID_CANDIDATE_BUFFER = 3;

constexpr uint32_t EVENTID_KEY_STAGE_MTE2_TO_MTE3 = 3;
constexpr uint32_t EVENTID_KEY_STAGE_MTE3_TO_MTE2 = 4; // Events 4 and 5 track the two staging slots.
constexpr uint32_t EVENTID_KEY_STAGE_V_TO_MTE3 = 5;

template<typename Q_T, typename W_T = void>
struct IndexerRefineTypeTraits {
    using weightsType = Q_T;
};

template<typename Q_T>
struct IndexerRefineTypeTraits<Q_T, float> {
    using weightsType = float;
};

template <typename LIT>
class IndexerRefineServiceVector {
public:

    static constexpr bool DT_W_FLAG = LIT::weightsTypeFlag;
    using Q_T = typename LIT::queryType;

    static constexpr uint32_t PRESTAGE_SUB_ROWS = 256U;

    static constexpr uint32_t PRESTAGE_UB_BYTES = 12288U;
    using W_T = typename IndexerRefineTypeTraits<Q_T,
                                         typename std::conditional<DT_W_FLAG, float, void>::type>::weightsType;

    using MM1_OUT_T = float;

    __aicore__ inline IndexerRefineServiceVector(){};
    __aicore__ __attribute__((noinline)) void ProcessVec(const IndexerRefineCommon::RunInfo &info);

    __aicore__ inline void MergeSplitRows();
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct IndexerRefineCommon::ConstInfo &constInfo,
                                      const IndexerRefineTilingData *__restrict tilingData);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<float> vec1ResGm,
                                                GlobalTensor<int64_t> vec1ParamGm, GlobalTensor<W_T> weightsGm,
                                                GlobalTensor<int32_t> indiceOutGm, GlobalTensor<int32_t> candidatesGm);

    __aicore__ inline void InitPrestageGlobalTensor(const GlobalTensor<typename LIT::keyType> &paKeyGm,
                                                    const GlobalTensor<int32_t> &blkTableGm,
                                                    const GlobalTensor<typename LIT::keyType> &stageGm);
    // 保留搬入与消费的函数边界，限制内联造成的代码生成回退。
    __aicore__ __attribute__((noinline)) void PrestageKeys(const IndexerRefineCommon::RunInfo &info, uint32_t slabSlot);
    __aicore__ inline void ZeroStageSlab();
    __aicore__ inline void CleanInvalidOutput(int64_t invalidS1offset);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitMergeBuffers(TPipe *pipe);

protected:
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<float> vec1ResGm;
    GlobalTensor<int64_t> vec1ParamGm;
    GlobalTensor<W_T> weightsGm;
    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<int32_t> candidatesGm_;

    GlobalTensor<typename LIT::keyType> paKeyGm_;
    GlobalTensor<int32_t> blkTableGm_;
    GlobalTensor<typename LIT::keyType> stageGm_;

private:

    TQue<QuePosition::VECOUT, 1> outQueue_;

    TBuf<TPosition::VECCALC> sortOutBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    TBuf<TPosition::VECCALC> stageBuf_;
    TBuf<TPosition::VECCALC> reduceOutBuf_;
    TBuf<TPosition::VECCALC> brcBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;

    TBuf<TPosition::VECCALC> candsFullBuf_;

    TBuf<> ldToBeMrgBuf_;
    TBuf<> ldTmpBuf_;
    TBuf<> ldOutValueBuf_;
    TBuf<> ldOutIdxBuf_;

    LocalTensor<float> tmpUb_;
    LocalTensor<float> globalTopkUb_;
    LocalTensor<float> SortedBasicBlock_;

    int32_t blockId_ = -1;

    int32_t groupInner_ = 0;
    int64_t blockS2StartIdx_ = 0;
    int32_t gSize_ = 0;
    int32_t kHeadNum_ = 0;
    int32_t s1BaseSize_ = 0;
    int32_t s2BaseSize_ = 0;

    int32_t tmpSlotStride_ = 0;
    uint32_t stageUbBytes_ = PRESTAGE_UB_BYTES;
    int32_t candsLoadedBIdx_ = -1;
    int32_t candsLoadedS2Idx_ = -1;
    uint32_t sharedCandidateCount_ = 0;

    uint32_t mrgListNum_ = 4;
    uint32_t paramNum_ = 16;
    int32_t virTopK = 0;

    constexpr static uint32_t REDUCE_BANK_CONFLICT_OFFSETS = 256;
    constexpr static uint32_t REDUCE_BANK_CONFLICT_NUM = REDUCE_BANK_CONFLICT_OFFSETS / sizeof(float);

    struct IndexerRefineCommon::ConstInfo constInfo_;
};

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::InitBuffers(TPipe *pipe)
{
    uint32_t outNeedBufSize = (BASE_TOPK * 2) * 2 * sizeof(float);
    virTopK = constInfo_.isSparseCountOver2K ? constInfo_.sparseCount : BASE_TOPK;
    if (constInfo_.isSparseCountOver2K) {
        int64_t copyOff = (constInfo_.sparseCount <= SPARSE_COUNT_4K)
                              ? constInfo_.sparseCount
                              : constInfo_.sparseCount / 2;
        outNeedBufSize = 2 * copyOff * sizeof(float);
    }
    uint32_t reduceCacheSize = REDUCE_BANK_CONFLICT_OFFSETS + groupInner_ * s2BaseSize_ * sizeof(float);
    outNeedBufSize = reduceCacheSize > outNeedBufSize ? reduceCacheSize : outNeedBufSize;

    pipe->InitBuffer(outQueue_, 1, outNeedBufSize);

    const uint32_t pingPongElements = tmpSlotStride_ * 2;
    // Both merge passes write their full inputs before copying out the retained pairs.
    const uint32_t mergeElements = constInfo_.isSparseCountOver2K ? 2 * virTopK + 4 * s2BaseSize_ : 0;
    const uint32_t tmpElements = mergeElements > pingPongElements ? mergeElements : pingPongElements;
    // Keep the combined scratch and key-staging allocation constant.
    stageUbBytes_ = PRESTAGE_UB_BYTES - (tmpElements - pingPongElements) * sizeof(float);
    pipe->InitBuffer(tmpBuf_, tmpElements * sizeof(float));

    pipe->InitBuffer(stageBuf_, stageUbBytes_);
    pipe->InitBuffer(sortOutBuf_, CeilDiv(s1BaseSize_, 2) * virTopK * 2 * sizeof(float));

    pipe->InitBuffer(reduceOutBuf_, s2BaseSize_ * 5 * sizeof(float));

    pipe->InitBuffer(brcBuf_,
                     static_cast<uint32_t>(CeilDiv(static_cast<int64_t>(groupInner_),
                                                   static_cast<int64_t>(B32_BLOCK_ALIGN_NUM))) *
                         static_cast<uint32_t>(B32_BLOCK_ALIGN_NUM) * 8U * sizeof(float));
    pipe->InitBuffer(paramBuf_, MERGE_PARAM_COUNT * sizeof(int64_t));

    pipe->InitBuffer(candsFullBuf_, s2BaseSize_ * sizeof(int32_t));

    tmpUb_ = tmpBuf_.Get<float>();
    globalTopkUb_ = sortOutBuf_.Get<float>();
    SortedBasicBlock_ = globalTopkUb_[virTopK * 2 * 2];

    InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * virTopK * 2);

    LocalTensor<float> tmpBuff = outQueue_.AllocTensor<float>();
    Duplicate(tmpBuff.template ReinterpretCast<int32_t>(), -1, 2 * (s1BaseSize_ / 2) * paramNum_ * 2);
    outQueue_.EnQue<float>(tmpBuff);
    tmpBuff = outQueue_.DeQue<float>();
    int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +
                           (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_;
    DataCopyPad(vec1ParamGm[wsInfoOffset], tmpBuff.template ReinterpretCast<int64_t>(),
                {1, static_cast<uint16_t>((s1BaseSize_ / 2) * 2 * paramNum_ * sizeof(int64_t)), 0, 0});
    outQueue_.FreeTensor(tmpBuff);
}

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::InitMergeBuffers(TPipe *pipe)
{
    pipe->Reset();
    pipe->InitBuffer(ldToBeMrgBuf_, 2 * BASE_TOPK * mrgListNum_ * sizeof(float));
    pipe->InitBuffer(ldTmpBuf_, 2 * BASE_TOPK * mrgListNum_ * sizeof(float));
    pipe->InitBuffer(ldOutValueBuf_, BASE_TOPK * sizeof(float));
    pipe->InitBuffer(ldOutIdxBuf_, BASE_TOPK * sizeof(int32_t));

    uint32_t candsFullSize = IndexerRefineCommon::Align<uint32_t>(constInfo_.kSeqSize, 8);
    pipe->InitBuffer(candsFullBuf_, candsFullSize * sizeof(int32_t));
}

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::InitParams(const struct IndexerRefineCommon::ConstInfo &constInfo,
                                                 const IndexerRefineTilingData *__restrict )
{
    this->constInfo_ = constInfo;
    blockS2StartIdx_ = 0;
    gSize_ = constInfo.gSize;

    kHeadNum_ = constInfo.kHeadNum;

    s1BaseSize_ = constInfo.s1BaseSize;
    s2BaseSize_ = constInfo.s2BaseSize;

    groupInner_ = 16;

    tmpSlotStride_ = (groupInner_ + 1) * s2BaseSize_;

    blockId_ = GetBlockIdx();
}

template <typename LIT>
__aicore__ inline void
IndexerRefineServiceVector<LIT>::InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm,
                                    GlobalTensor<float> vec1ResGm,
                                    GlobalTensor<int64_t> vec1ParamGm, GlobalTensor<W_T> weightsGm,
                                    GlobalTensor<int32_t> indiceOutGm, GlobalTensor<int32_t> candidatesGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->vec1ParamGm = vec1ParamGm;
    this->weightsGm = weightsGm;
    this->indiceOutGm = indiceOutGm;
    this->candidatesGm_ = candidatesGm;
}

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::AllocEventID()
{
    SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PING);
    SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PONG);
    SetFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
}

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::FreeEventID()
{
    WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PING);
    WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_PONG);
    WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
}

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::CleanInvalidOutput(int64_t invalidS1offset)
{
    LocalTensor<float> valueULocal = outQueue_.AllocTensor<float>();
    LocalTensor<int32_t> idxULocal1 = valueULocal.template ReinterpretCast<int32_t>();
    Duplicate(idxULocal1, constInfo_.INVALID_IDX, constInfo_.sparseCount);
    outQueue_.EnQue<float>(valueULocal);
    valueULocal = outQueue_.DeQue<float>();
    IndexerRefineServiceVec::CopyOut(indiceOutGm[invalidS1offset], idxULocal1, constInfo_.sparseCount);
    outQueue_.FreeTensor(valueULocal);
}

template <typename LIT>
__aicore__ __attribute__((noinline)) void IndexerRefineServiceVector<LIT>::ProcessVec(const IndexerRefineCommon::RunInfo &info)
{
    int32_t cuBaseS1Idx = info.gS1Idx * s1BaseSize_;
    int32_t cuBaseS2Idx = info.s2Idx * s2BaseSize_;

    int64_t mmGmOffset = (info.loop % 2) * (constInfo_.mBaseSizeAlign * s2BaseSize_);

    int64_t weightGmOffset = info.tensorWeightsOffset + cuBaseS1Idx * kHeadNum_ * gSize_;

    PipeBarrier<PIPE_V>();

    int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
    int32_t cuS1ProcNum =
        cuS1BeginIdxPerAiv + s1BaseSize_ > info.actS1Size ? info.actS1Size % s1BaseSize_ : s1BaseSize_;

    int32_t cuS1ProcNumPerAiv = blockId_ % 2 == 0 ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
    cuS1BeginIdxPerAiv += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);

    weightGmOffset += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * kHeadNum_ * gSize_;
    mmGmOffset += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * gSize_ * info.actualSingleProcessSInnerSizeAlign;

    int32_t outerG = CeilDiv(gSize_, groupInner_);

    if (info.loop != 0 && info.s2Idx == 0) {
        InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * virTopK * 2);
        blockS2StartIdx_ = 0;
    } else if (info.loop == 0) {
        blockS2StartIdx_ = info.s2Idx;
    }

    int32_t cuRealAcSeq = info.actS2Size;
    LocalTensor<float> reduceOutBuff = reduceOutBuf_.Get<float>();
    LocalTensor<float> brcBuf = brcBuf_.Get<float>();

    const int32_t cuS2Len = cuBaseS2Idx + s2BaseSize_ >= info.actS2Size ? info.actS2Size - cuBaseS2Idx
                                                                       : s2BaseSize_;
    if (candsLoadedBIdx_ != static_cast<int32_t>(info.bIdx) ||
               candsLoadedS2Idx_ != cuBaseS2Idx) {
        if (candsLoadedBIdx_ != static_cast<int32_t>(info.bIdx)) {
            const uint32_t windowUnion = 2U * constInfo_.windowSize - 1U;
            const uint32_t first = info.actS2Size > windowUnion ? info.actS2Size - windowUnion : 0U;
            const uint64_t base = static_cast<uint64_t>(info.bIdx) * constInfo_.kSeqSize;
            sharedCandidateCount_ = info.historyLength < constInfo_.coarseCount ?
                info.historyLength : constInfo_.coarseCount;
            // 新布局先追加组内新键。组首位置出现在最多 2g-1 个槽的尾段。
            for (uint32_t slot = first; slot < info.actS2Size; ++slot) {
                if (candidatesGm_.GetValue(base + slot) == static_cast<int32_t>(info.historyLength)) {
                    sharedCandidateCount_ = slot;
                    break;
                }
            }
        }
        LocalTensor<int32_t> candsFullUb = candsFullBuf_.Get<int32_t>();
        // Level2 DataCopy count 单位为元素;count 按 8(int32=32B)对齐(部分尾块,读入同行的

        int32_t chunkAligned = static_cast<int32_t>(IndexerRefineCommon::Align<uint32_t>(cuS2Len, 8));
        // Keep the previous chunk's vector readers ahead of the copy into this buffer.
        SetFlag<HardEvent::V_MTE2>(EVENTID_CANDIDATE_BUFFER);
        WaitFlag<HardEvent::V_MTE2>(EVENTID_CANDIDATE_BUFFER);
        AscendC::DataCopy(candsFullUb,
                          candidatesGm_[info.bIdx * constInfo_.kSeqSize + cuBaseS2Idx], chunkAligned);
        SetFlag<HardEvent::MTE2_V>(EVENTID_CANDIDATE_BUFFER);
        WaitFlag<HardEvent::MTE2_V>(EVENTID_CANDIDATE_BUFFER);
        candsLoadedBIdx_ = static_cast<int32_t>(info.bIdx);
        candsLoadedS2Idx_ = cuBaseS2Idx;
    }

    uint32_t ldS1Offset = (blockId_ % 2 == 0) ? s1BaseSize_ / 2 - cuS1ProcNumPerAiv : 0;
    for (int innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; innerS1Idx++) {
        int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
        if (cuRealAcSeq > 0 && cuS2Len > 0) {
            int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, s2BaseSize_) * s2BaseSize_;

            int32_t mmUbStride = (cuS2LenVecAlign - info.actualSingleProcessSInnerSizeAlign) / B32_BLOCK_ALIGN_NUM;
            LocalTensor<float> reduceOutInner = reduceOutBuff[s2BaseSize_];
            PipeBarrier<PIPE_V>();
            LocalTensor<float> reduceCacheBuf = outQueue_.AllocTensor<float>();
            if (constInfo_.isSparseCountOver2K) {
                WaitFlag<HardEvent::V_MTE2>(EVENTID_V_TO_MTE2_TMPUB);
            }
            for (int outerGidx = 0; outerGidx < outerG; outerGidx++) {
                int32_t procGnum = outerGidx != outerG - 1 ? groupInner_ : gSize_ - outerGidx * groupInner_;

                int32_t pingpong = outerGidx % 2;
                LocalTensor<float> dbTmpUb = tmpUb_[pingpong * tmpSlotStride_];
                LocalTensor<float> weightsInUb = dbTmpUb[procGnum * s2BaseSize_];
                WaitFlag<HardEvent::V_MTE2>(pingpong);
                LocalTensor<W_T> weightsInTUb = weightsInUb.template ReinterpretCast<W_T>();
                if constexpr (!IsSameType<W_T, float>::value) {
                    weightsInTUb = weightsInTUb[static_cast<int64_t>(groupInner_)];
                }
                int64_t mmGmAllOffet = mmGmOffset + innerS1Idx * gSize_ * info.actualSingleProcessSInnerSizeAlign +
                                       outerGidx * groupInner_ * info.actualSingleProcessSInnerSizeAlign;
                int64_t weightGmAllOffset = weightGmOffset + innerS1Idx * gSize_ + outerGidx * groupInner_;

                IndexerRefineServiceVec::CopyIn(dbTmpUb, weightsInTUb, mm1ResGm, weightsGm, mmGmAllOffet, weightGmAllOffset,
                                     procGnum, info.actualSingleProcessSInnerSizeAlign, mmUbStride);

                SetFlag<HardEvent::MTE2_V>(pingpong);
                WaitFlag<HardEvent::MTE2_V>(pingpong);

                LocalTensor<float> scoreUb = dbTmpUb;

                IndexerRefineServiceVec::DoScale(reduceCacheBuf[REDUCE_BANK_CONFLICT_NUM], scoreUb, weightsInUb, weightsInTUb,
                                      brcBuf, procGnum, s2BaseSize_, outerGidx);
                SetFlag<HardEvent::V_MTE2>(pingpong);
            }

            int32_t gRedCnt = groupInner_ > gSize_ ? gSize_ : groupInner_;

            bool isS2End = (cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq);
            IndexerRefineServiceVec::DoReduce(reduceCacheBuf[REDUCE_BANK_CONFLICT_NUM], reduceOutInner, gRedCnt, s2BaseSize_);
            outQueue_.FreeTensor(reduceCacheBuf);

            LocalTensor<float> sortScoreUb = reduceOutBuff;
            LocalTensor<float> sortIndiceUb = reduceOutBuff[cuS2LenVecAlign];
            LocalTensor<int32_t> scoreI32 = sortScoreUb.template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();

            Duplicate(scoreI32, IndexerRefineServiceVec::NEG_INF, cuS2LenVecAlign);
            PipeBarrier<PIPE_V>();

            LocalTensor<int32_t> candsSeg =
                candsFullBuf_.Get<int32_t>();

            LocalTensor<int32_t> sMask = reduceOutBuff[2 * s2BaseSize_].template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> sTmp = reduceOutBuff[3 * s2BaseSize_].template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> sScr = reduceOutBuff[4 * s2BaseSize_].template ReinterpretCast<int32_t>();
            Adds(sMask, candsSeg, static_cast<int32_t>(1), cuS2Len);
            PipeBarrier<PIPE_V>();
            Mins(sMask, sMask, static_cast<int32_t>(1), cuS2Len);
            PipeBarrier<PIPE_V>();
            Maxs(sMask, sMask, static_cast<int32_t>(0), cuS2Len);
            PipeBarrier<PIPE_V>();
            const int32_t queryPosition = static_cast<int32_t>(info.historyLength) + cuS1Idx;
            Muls(sTmp, candsSeg, static_cast<int32_t>(-1), cuS2Len);
            PipeBarrier<PIPE_V>();
            Adds(sTmp, sTmp, queryPosition + 1, cuS2Len);
            PipeBarrier<PIPE_V>();
            Mins(sTmp, sTmp, static_cast<int32_t>(1), cuS2Len);
            PipeBarrier<PIPE_V>();
            Maxs(sTmp, sTmp, static_cast<int32_t>(0), cuS2Len);
            PipeBarrier<PIPE_V>();
            Mul(sMask, sMask, sTmp, cuS2Len);
            PipeBarrier<PIPE_V>();
            // Coarse candidates remain shared; appended candidates belong only to this query window.
            Adds(sTmp, candsSeg, static_cast<int32_t>(constInfo_.windowSize) - queryPosition, cuS2Len);
            PipeBarrier<PIPE_V>();
            Mins(sTmp, sTmp, static_cast<int32_t>(1), cuS2Len);
            PipeBarrier<PIPE_V>();
            Maxs(sTmp, sTmp, static_cast<int32_t>(0), cuS2Len);
            PipeBarrier<PIPE_V>();
            const uint32_t coarseCandidates = sharedCandidateCount_;
            const uint32_t sharedInChunk = coarseCandidates > static_cast<uint32_t>(cuBaseS2Idx) ?
                ((coarseCandidates - static_cast<uint32_t>(cuBaseS2Idx)) < static_cast<uint32_t>(cuS2Len) ?
                    coarseCandidates - static_cast<uint32_t>(cuBaseS2Idx) : static_cast<uint32_t>(cuS2Len)) : 0U;
            if (sharedInChunk != 0U) {
                Duplicate(sTmp, static_cast<int32_t>(1), sharedInChunk);
                PipeBarrier<PIPE_V>();
            }
            Mul(sMask, sMask, sTmp, cuS2Len);
            PipeBarrier<PIPE_V>();
            if (queryPosition >= static_cast<int32_t>(info.sequenceLength)) {
                Duplicate(sMask, static_cast<int32_t>(0), cuS2Len);
                PipeBarrier<PIPE_V>();
            }

            Adds(sScr, reduceOutInner.template ReinterpretCast<int32_t>(),
                 static_cast<int32_t>(-IndexerRefineServiceVec::NEG_INF), cuS2Len);
            PipeBarrier<PIPE_V>();
            Mul(sScr, sScr, sMask, cuS2Len);
            PipeBarrier<PIPE_V>();
            Adds(scoreI32, sScr, IndexerRefineServiceVec::NEG_INF, cuS2Len);
            PipeBarrier<PIPE_V>();

            if (cuS2LenVecAlign != cuS2Len) {
                Duplicate(sortIndiceUbInt, -1, cuS2LenVecAlign);
            }
            PipeBarrier<PIPE_V>();

            Adds(sTmp, candsSeg, static_cast<int32_t>(1), cuS2Len);
            PipeBarrier<PIPE_V>();
            Mul(sTmp, sTmp, sMask, cuS2Len);
            PipeBarrier<PIPE_V>();
            Adds(sortIndiceUbInt, sTmp, static_cast<int32_t>(-1), cuS2Len);

            AscendC::PipeBarrier<PIPE_V>();

            LocalTensor<float> tmpSortBuf = outQueue_.AllocTensor<float>();

            if (info.actS1Size > 4 || constInfo_.isSparseCountOver2K) {
                if (constInfo_.isSparseCountOver2K) {
                    SortAll(reduceOutBuff, tmpSortBuf, cuS2LenVecAlign);
                    PipeBarrier<PIPE_V>();
                    IndexerRefineServiceVec::MergeSort(globalTopkUb_[innerS1Idx * virTopK * 2], virTopK / 2,
                                            reduceOutBuff, cuS2LenVecAlign, tmpUb_);

                    LocalTensor<float> ubTail = tmpUb_[virTopK];
                    LocalTensor<float> ubScratch = tmpUb_[virTopK + 2 * cuS2LenVecAlign];
                    IndexerRefineServiceVec::MergeSort(globalTopkUb_[innerS1Idx * virTopK * 2 + virTopK], virTopK / 2,
                                            ubTail, cuS2LenVecAlign, ubScratch);
                } else {
                    IndexerRefineServiceVec::SortAll(reduceOutBuff, tmpSortBuf, cuS2LenVecAlign);
                    PipeBarrier<PIPE_V>();
                    IndexerRefineServiceVec::MergeSort(globalTopkUb_[innerS1Idx * virTopK * 2], virTopK, reduceOutBuff,
                                            cuS2LenVecAlign, tmpSortBuf);
                }
            } else {
                int64_t globalTopkUbCacheIdx = (info.s2Idx - blockS2StartIdx_) % 4;
                Sort<float, true>(
                    SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2 + globalTopkUbCacheIdx * s2BaseSize_ * 2],
                    reduceOutBuff, sortIndiceUbInt.template ReinterpretCast<uint32_t>(), tmpSortBuf,
                    cuS2LenVecAlign / 32);
                AscendC::PipeBarrier<PIPE_V>();

                if (globalTopkUbCacheIdx == 3 || isS2End || info.isAllLoopEnd) {
                    LocalTensor<float> tt = SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2];

                    if (info.s2Idx - blockS2StartIdx_ < 4) {
                        MrgBasicBlock(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], tt,
                                      static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_);
                    } else {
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
            outQueue_.FreeTensor(tmpSortBuf);

            bool needCopyOutGm = blockS2StartIdx_ == 0 && isS2End;

            bool needCopyWsGm = info.isLastS2InnerLoop;

            if (needCopyOutGm) {
                int64_t offset = (constInfo_.sparseCount <= SPARSE_COUNT_4K) ? virTopK : constInfo_.sparseCount / 2;
                int64_t copyLen = (constInfo_.sparseCount <= SPARSE_COUNT_4K)
                                ? constInfo_.sparseCount
                                : constInfo_.sparseCount / 2;
                int64_t copyNum = (constInfo_.sparseCount <= SPARSE_COUNT_4K) ? 1 : 2;
                for (int64_t i = 0; i < copyNum; i++) {
                    LocalTensor<float> outValueUb = outQueue_.AllocTensor<float>();
                    LocalTensor<uint32_t> outIdxUb = outValueUb[offset].template ReinterpretCast<uint32_t>();
                    Extract(outValueUb, outIdxUb,
                            globalTopkUb_[innerS1Idx * virTopK * 2 + 2 * i * offset], offset / 32);
                    LocalTensor<int32_t> idxULocal1 = outValueUb[offset].template ReinterpretCast<int32_t>();
                    outQueue_.EnQue<float>(outValueUb);
                    outValueUb = outQueue_.DeQue<float>();

                    IndexerRefineServiceVec::CopyOut(indiceOutGm[info.indiceOutOffset + cuS1Idx *
                                                                 constInfo_.sparseCount + i * offset],
                                        idxULocal1, copyLen);
                    outQueue_.FreeTensor(outValueUb);
                }
            } else if (needCopyWsGm) {
                int64_t wsOffset = (blockId_ / 2) * s1BaseSize_ * 2 * 2 * BASE_TOPK +
                                   (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * 2 * BASE_TOPK +
                                   (ldS1Offset + innerS1Idx) * 2 * 2 * BASE_TOPK;
                int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +
                                       (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_ +
                                       (ldS1Offset + innerS1Idx) * 2 * paramNum_;

                LocalTensor<int64_t> tmpiBuff = paramBuf_.Get<int64_t>();
                SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                tmpiBuff.SetValue(0, static_cast<int64_t>(1));
                tmpiBuff.SetValue(1, static_cast<int64_t>(cuRealAcSeq));
                tmpiBuff.SetValue(2, static_cast<int64_t>(blockS2StartIdx_));
                tmpiBuff.SetValue(3, static_cast<int64_t>(cuBaseS2Idx + cuS2Len));
                tmpiBuff.SetValue(4, static_cast<int64_t>(isS2End));
                tmpiBuff.SetValue(5, static_cast<int64_t>(info.bN2Idx));
                tmpiBuff.SetValue(6, static_cast<int64_t>(cuS1Idx));
                tmpiBuff.SetValue(7, static_cast<int64_t>(cuS1ProcNum));
                tmpiBuff.SetValue(8, static_cast<int64_t>(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount));

                bool isTailReduce = blockS2StartIdx_ == 0;

                if (isTailReduce) {
                    wsInfoOffset += paramNum_;
                    wsOffset += 2 * BASE_TOPK;
                }
                SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                IndexerRefineServiceVec::CopyOut(vec1ParamGm[wsInfoOffset], tmpiBuff, 16);
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                IndexerRefineServiceVec::CopyOut(vec1ResGm[wsOffset], globalTopkUb_[innerS1Idx * BASE_TOPK * 2], 2 * BASE_TOPK);
                SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
        } else if (cuRealAcSeq <= 0) {
            CleanInvalidOutput(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount);
        }
    }

    if (info.isLastS2InnerLoop) {
        blockS2StartIdx_ = 0;
    }
}

template <typename LIT>
__aicore__ inline void IndexerRefineServiceVector<LIT>::MergeSplitRows()
{
    int32_t curCubeId = blockId_ / 2;
    int32_t tmpCubeId = curCubeId;

    int64_t isS2End;
    uint32_t acc_list_num = 0;
    int64_t needFd;
    int64_t wsOffset;
    int64_t wsInfoOffset = 0;
    int64_t valueOffset = 0;
    int64_t outOffset = 0;

    LocalTensor<float> curValueIdxUb = ldToBeMrgBuf_.Get<float>();
    LocalTensor<float> tmpUb = ldTmpBuf_.Get<float>();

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

    uint32_t s1VecNum = CeilDiv(s1ProcNum, 2);
    if (blockId_ % 2 == 1) {
        s1LdStartIdx = s1LdStartIdx + s1VecNum;
        s1VecNum = s1ProcNum - s1VecNum;
    }
    for (uint32_t innerS1Idx = s1LdStartIdx; innerS1Idx < s1LdStartIdx + s1VecNum; innerS1Idx++) {
        tmpCubeId = curCubeId;
        acc_list_num = 0;
        valueOffset = 0;

        wsOffset = tmpCubeId * s1BaseSize_ * 2 * 2 * BASE_TOPK +
                   innerS1Idx * 2 * 2 * BASE_TOPK + 2 * BASE_TOPK;
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        DataCopyPad(curValueIdxUb, vec1ResGm[wsOffset],
                    {1, static_cast<uint16_t>(2 * BASE_TOPK * sizeof(int32_t)), 0, 0}, {true, 0, 0, 0});
        acc_list_num++;
        valueOffset += 2 * BASE_TOPK;

        tmpCubeId++;
        wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
        needFd = vec1ParamGm.GetValue(wsInfoOffset);
        isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        outOffset = vec1ParamGm.GetValue(wsInfoOffset + 8);

        while (needFd == 1) {
            wsOffset = tmpCubeId * s1BaseSize_ * 2 * 2 * BASE_TOPK +
                       innerS1Idx * 2 * 2 * BASE_TOPK;
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(curValueIdxUb[valueOffset], vec1ResGm[wsOffset],
                        {1, static_cast<uint16_t>(2 * BASE_TOPK * sizeof(int32_t)), 0, 0}, {true, 0, 0, 0});
            valueOffset += 2 * BASE_TOPK;
            acc_list_num++;

            if (acc_list_num == mrgListNum_) {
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
                // 归并读完四路后，才允许下一批搬入覆盖旧槽位。
                SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                acc_list_num = 1;
                valueOffset = 2 * BASE_TOPK;
            }

            if (isS2End == 1) {
                break;
            }

            tmpCubeId++;
            wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
            needFd = vec1ParamGm.GetValue(wsInfoOffset);
            isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        }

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

        LocalTensor<float> outValueUb = ldOutValueBuf_.Get<float>();
        LocalTensor<uint32_t> outIdxUb = ldOutIdxBuf_.Get<uint32_t>();
        Extract(outValueUb, outIdxUb, curValueIdxUb, (BASE_TOPK / 32));
        LocalTensor<int32_t> idxULocal1 = outIdxUb.template ReinterpretCast<int32_t>();
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(indiceOutGm[outOffset], idxULocal1,
                    {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }
}

template <typename LIT>
__aicore__ inline void
IndexerRefineServiceVector<LIT>::InitPrestageGlobalTensor(const GlobalTensor<typename LIT::keyType> &paKeyGm,
                                                          const GlobalTensor<int32_t> &blkTableGm,
                                                          const GlobalTensor<typename LIT::keyType> &stageGm)
{
    paKeyGm_ = paKeyGm;
    blkTableGm_ = blkTableGm;
    stageGm_ = stageGm;
}

template <typename LIT>
__aicore__ inline void
IndexerRefineServiceVector<LIT>::ZeroStageSlab()
{
    using K_T = typename LIT::keyType;
    const uint32_t d = static_cast<uint32_t>(constInfo_.headDim);
    const uint32_t chunkElems = stageUbBytes_ / static_cast<uint32_t>(sizeof(K_T));

    const uint32_t slotElems = static_cast<uint32_t>(constInfo_.s2BaseSize) * d;
    const uint32_t subElems = PRESTAGE_SUB_ROWS * d;
    const uint32_t subNum =
        (static_cast<uint32_t>(constInfo_.s2BaseSize) + PRESTAGE_SUB_ROWS - 1U) / PRESTAGE_SUB_ROWS;
    const uint32_t half = static_cast<uint32_t>(blockId_ % 2U);
    LocalTensor<K_T> ub = stageBuf_.template Get<K_T>();
    Duplicate<K_T>(ub, static_cast<K_T>(0), chunkElems);

    SetFlag<HardEvent::V_MTE3>(EVENTID_KEY_STAGE_V_TO_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EVENTID_KEY_STAGE_V_TO_MTE3);
    for (uint32_t s = 0U; s < IndexerRefineCommon::ConstInfo::KEY_STAGING_RING_DEPTH; ++s) {
        for (uint32_t sub = half; sub < subNum; sub += 2U) {
            const uint32_t subBase = s * slotElems + sub * subElems;
            uint32_t elems = slotElems - sub * subElems;
            if (elems > subElems) { elems = subElems; }
            for (uint32_t off = 0U; off < elems; off += chunkElems) {
                uint32_t n = elems - off;
                if (n > chunkElems) { n = chunkElems; }
                DataCopy(stageGm_[subBase + off], ub, n);
            }
        }
    }

    SetFlag<HardEvent::MTE3_MTE2>(EVENTID_KEY_STAGE_MTE3_TO_MTE2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENTID_KEY_STAGE_MTE3_TO_MTE2);
}

template <typename LIT>
__aicore__ __attribute__((noinline)) void
IndexerRefineServiceVector<LIT>::PrestageKeys(const IndexerRefineCommon::RunInfo &info, uint32_t slabSlot)
{
    using K_T = typename LIT::keyType;
    const uint64_t s2ProcessSize = info.actualSingleProcessSInnerSize;
    if (s2ProcessSize == 0ULL) {
        return;
    }
    const uint64_t s2GmBaseOffset = static_cast<uint64_t>(info.s2Idx) * constInfo_.s2BaseSize;
    const uint64_t candRowBase = static_cast<uint64_t>(info.bIdx) * constInfo_.kSeqSize;
    const uint32_t blkSize = constInfo_.kCacheBlockSize;
    const uint32_t maxBlk = static_cast<uint32_t>(constInfo_.maxBlockNumPerBatch);

    const bool blkPow2 = (blkSize != 0U) && ((blkSize & (blkSize - 1U)) == 0U);
    uint32_t blkShift = 0U;
    if (blkPow2) {
        while ((1U << blkShift) < blkSize) {
            blkShift++;
        }
    }
    const uint32_t blkMask = blkSize - 1U;
    const uint32_t d = static_cast<uint32_t>(constInfo_.headDim);
    const uint32_t half = static_cast<uint32_t>(blockId_ % 2U);
    // 两个UB槽交替搬运候选K。
    const uint32_t rowsPerChunk = stageUbBytes_ / (2U * d * static_cast<uint32_t>(sizeof(K_T)));
    const uint32_t slotElems = rowsPerChunk * d;
    const uint64_t slabRowBase = static_cast<uint64_t>(slabSlot) * constInfo_.s2BaseSize;
    LocalTensor<K_T> ub = stageBuf_.template Get<K_T>();
    const uint32_t reduceInt32Cap = static_cast<uint32_t>(s2BaseSize_) * 5U;

    for (uint64_t s2GmOffset = 0ULL; s2GmOffset < s2ProcessSize; s2GmOffset += PRESTAGE_SUB_ROWS) {
        uint64_t subRows = s2ProcessSize - s2GmOffset;
        if (subRows > static_cast<uint64_t>(PRESTAGE_SUB_ROWS)) {
            subRows = static_cast<uint64_t>(PRESTAGE_SUB_ROWS);
        }

        const uint64_t subIdx = s2GmOffset / static_cast<uint64_t>(PRESTAGE_SUB_ROWS);
        const bool lead = ((subIdx & 1ULL) == static_cast<uint64_t>(half));
        if (!lead) { continue; }
        const uint64_t rowBegin = 0ULL;
        const uint64_t rowEnd = subRows;
        if (rowBegin >= rowEnd) {
            continue;
        }

        // Vectorized UB block_table lookup: batch-load candidates & block_table into dead scratch reduceOutBuf_,
        // compute all physical slots via Vector Gather once per sub-block (<=256 rows), eliminating GM scalar reads.
        const uint32_t subAligned = IndexerRefineCommon::Align<uint32_t>(static_cast<uint32_t>(subRows), 8U);
        const uint32_t maxBlkAligned = IndexerRefineCommon::Align<uint32_t>(maxBlk, 8U);
        const bool useVecSlotLookup =
            blkPow2 && (maxBlk > 0U) && (subRows >= 64ULL) &&
            (3U * subAligned + maxBlkAligned <= reduceInt32Cap);
        const bool dPow2 = (d != 0U) && ((d & (d - 1U)) == 0U);
        uint32_t dShift = 0U;
        if (dPow2) {
            while ((1U << dShift) < d) {
                dShift++;
            }
        }
        const bool useVecElemOff = dPow2 && (static_cast<uint64_t>(maxBlk) * blkSize * d <= 0x7FFFFFFFULL);
        LocalTensor<int32_t> slotUb;
        if (useVecSlotLookup) {
            LocalTensor<int32_t> scratchI32 = reduceOutBuf_.Get<int32_t>();
            LocalTensor<int32_t> candsUb = scratchI32[0];
            LocalTensor<int32_t> biUb = scratchI32[subAligned];
            LocalTensor<int32_t> offUb = scratchI32[2U * subAligned];
            LocalTensor<int32_t> blkTblUb = scratchI32[3U * subAligned];
            slotUb = candsUb;

            SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
            DataCopyPad(candsUb, candidatesGm_[candRowBase + s2GmBaseOffset + s2GmOffset],
                        {1, static_cast<uint16_t>(subRows * sizeof(int32_t)), 0, 0}, {false, 0, 0, 0});
            DataCopyPad(blkTblUb, blkTableGm_[static_cast<uint64_t>(info.bIdx) * maxBlk],
                        {1, static_cast<uint16_t>(maxBlk * sizeof(int32_t)), 0, 0}, {false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);

            // cu = max(candRaw, 0)
            Maxs<int32_t>(candsUb, candsUb, 0, subAligned);
            PipeBarrier<PIPE_V>();
            // bi = cu >> blkShift; off = cu - (bi << blkShift)
            ShiftRight<int32_t>(biUb, candsUb, static_cast<int32_t>(blkShift), subAligned);
            PipeBarrier<PIPE_V>();
            ShiftLeft<int32_t>(offUb, biUb, static_cast<int32_t>(blkShift), subAligned);
            PipeBarrier<PIPE_V>();
            Sub<int32_t>(offUb, candsUb, offUb, subAligned);
            // bi = min(bi, maxBlk - 1), convert to byte offset (bi << 2) for Gather
            Mins<int32_t>(biUb, biUb, static_cast<int32_t>(maxBlk - 1U), subAligned);
            PipeBarrier<PIPE_V>();
            ShiftLeft<int32_t>(biUb, biUb, 2, subAligned);
            PipeBarrier<PIPE_V>();
            // base = blkTblUb[bi]
            Gather<int32_t>(candsUb, blkTblUb, biUb.template ReinterpretCast<uint32_t>(), 0U, subAligned);
            PipeBarrier<PIPE_V>();
            // slot = max((base << blkShift) + off, 0): exact for base >= 0 and gives 0 when base < 0
            ShiftLeft<int32_t>(candsUb, candsUb, static_cast<int32_t>(blkShift), subAligned);
            PipeBarrier<PIPE_V>();
            Add<int32_t>(candsUb, candsUb, offUb, subAligned);
            PipeBarrier<PIPE_V>();
            Maxs<int32_t>(slotUb, candsUb, 0, subAligned);
            if (useVecElemOff) {
                PipeBarrier<PIPE_V>();
                ShiftLeft<int32_t>(slotUb, slotUb, static_cast<int32_t>(dShift), subAligned);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
        }

        uint32_t chunkSeq = 0U;
        uint32_t pendSlot = 0U;
        uint64_t pendR = 0ULL;
        uint32_t pendN = 0U;
        for (uint64_t r = rowBegin; r < rowEnd; r += rowsPerChunk) {
            uint64_t n = rowEnd - r;
            if (n > static_cast<uint64_t>(rowsPerChunk)) {
                n = static_cast<uint64_t>(rowsPerChunk);
            }

            if (chunkSeq >= 1U) {
                WaitFlag<HardEvent::MTE2_MTE3>(EVENTID_KEY_STAGE_MTE2_TO_MTE3);
                DataCopy(stageGm_[(slabRowBase + s2GmOffset + pendR) * d],
                         ub[pendSlot * slotElems], pendN);
                SetFlag<HardEvent::MTE3_MTE2>(EVENTID_KEY_STAGE_MTE3_TO_MTE2 + pendSlot);
            }
            const uint32_t chunkSlot = chunkSeq & 1U;
            if (chunkSeq >= 2U) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENTID_KEY_STAGE_MTE3_TO_MTE2 + chunkSlot);
            }
            LocalTensor<K_T> ubSlot = ub[chunkSlot * slotElems];

            if (useVecSlotLookup) {
                uint64_t j = 0ULL;
                const uint32_t rBase = static_cast<uint32_t>(r);
                if (useVecElemOff) {
                    for (; j + 3ULL < n; j += 4ULL) {
                        const uint32_t idx = rBase + static_cast<uint32_t>(j);
                        const uint32_t off0 = static_cast<uint32_t>(slotUb.GetValue(idx + 0U));
                        const uint32_t off1 = static_cast<uint32_t>(slotUb.GetValue(idx + 1U));
                        const uint32_t off2 = static_cast<uint32_t>(slotUb.GetValue(idx + 2U));
                        const uint32_t off3 = static_cast<uint32_t>(slotUb.GetValue(idx + 3U));
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 0ULL) * d], paKeyGm_[off0], d);
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 1ULL) * d], paKeyGm_[off1], d);
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 2ULL) * d], paKeyGm_[off2], d);
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 3ULL) * d], paKeyGm_[off3], d);
                    }
                    for (; j < n; ++j) {
                        const uint32_t off = static_cast<uint32_t>(slotUb.GetValue(rBase + static_cast<uint32_t>(j)));
                        DataCopy(ubSlot[static_cast<uint32_t>(j) * d], paKeyGm_[off], d);
                    }
                } else {
                    for (; j + 3ULL < n; j += 4ULL) {
                        const uint32_t idx = rBase + static_cast<uint32_t>(j);
                        const uint64_t slot0 = static_cast<uint64_t>(static_cast<uint32_t>(slotUb.GetValue(idx + 0U)));
                        const uint64_t slot1 = static_cast<uint64_t>(static_cast<uint32_t>(slotUb.GetValue(idx + 1U)));
                        const uint64_t slot2 = static_cast<uint64_t>(static_cast<uint32_t>(slotUb.GetValue(idx + 2U)));
                        const uint64_t slot3 = static_cast<uint64_t>(static_cast<uint32_t>(slotUb.GetValue(idx + 3U)));
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 0ULL) * d], paKeyGm_[slot0 * d], d);
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 1ULL) * d], paKeyGm_[slot1 * d], d);
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 2ULL) * d], paKeyGm_[slot2 * d], d);
                        DataCopy(ubSlot[static_cast<uint32_t>(j + 3ULL) * d], paKeyGm_[slot3 * d], d);
                    }
                    for (; j < n; ++j) {
                        const uint64_t slot = static_cast<uint64_t>(
                            static_cast<uint32_t>(slotUb.GetValue(rBase + static_cast<uint32_t>(j))));
                        DataCopy(ubSlot[static_cast<uint32_t>(j) * d], paKeyGm_[slot * d], d);
                    }
                }
            } else if (!blkPow2) {
                for (uint64_t j = 0ULL; j < n; ++j) {
                    const int32_t candRaw = candidatesGm_.GetValue(
                        candRowBase + s2GmBaseOffset + s2GmOffset + r + j);
                    const uint32_t cu = (candRaw < 0) ? 0U : static_cast<uint32_t>(candRaw);
                    uint32_t blockIdx = cu / blkSize;
                    const uint32_t offsetInBlock = cu % blkSize;
                    blockIdx = (blockIdx >= maxBlk) ? (maxBlk - 1U) : blockIdx;
                    const int32_t base = blkTableGm_.GetValue(
                        static_cast<uint64_t>(info.bIdx) * maxBlk + blockIdx);
                    const uint64_t slot = (base < 0) ? 0ULL
                        : (static_cast<uint64_t>(base) * blkSize + offsetInBlock);
                    DataCopy(ubSlot[static_cast<uint32_t>(j) * d], paKeyGm_[slot * d], d);
                }
            } else {
                uint64_t j = 0ULL;
                const uint64_t rowBase = static_cast<uint64_t>(info.bIdx) * maxBlk;
                for (; j + 3ULL < n; j += 4ULL) {
                    const uint64_t candOff = candRowBase + s2GmBaseOffset + s2GmOffset + r + j;
                    const int32_t candRaw0 = candidatesGm_.GetValue(candOff + 0ULL);
                    const uint32_t cu0 = (candRaw0 < 0) ? 0U : static_cast<uint32_t>(candRaw0);
                    uint32_t bi0 = cu0 >> blkShift;
                    const uint32_t off0 = cu0 & blkMask;
                    bi0 = (bi0 >= maxBlk) ? (maxBlk - 1U) : bi0;
                    const int32_t candRaw1 = candidatesGm_.GetValue(candOff + 1ULL);
                    const uint32_t cu1 = (candRaw1 < 0) ? 0U : static_cast<uint32_t>(candRaw1);
                    uint32_t bi1 = cu1 >> blkShift;
                    const uint32_t off1 = cu1 & blkMask;
                    bi1 = (bi1 >= maxBlk) ? (maxBlk - 1U) : bi1;
                    const int32_t candRaw2 = candidatesGm_.GetValue(candOff + 2ULL);
                    const uint32_t cu2 = (candRaw2 < 0) ? 0U : static_cast<uint32_t>(candRaw2);
                    uint32_t bi2 = cu2 >> blkShift;
                    const uint32_t off2 = cu2 & blkMask;
                    bi2 = (bi2 >= maxBlk) ? (maxBlk - 1U) : bi2;
                    const int32_t candRaw3 = candidatesGm_.GetValue(candOff + 3ULL);
                    const uint32_t cu3 = (candRaw3 < 0) ? 0U : static_cast<uint32_t>(candRaw3);
                    uint32_t bi3 = cu3 >> blkShift;
                    const uint32_t off3 = cu3 & blkMask;
                    bi3 = (bi3 >= maxBlk) ? (maxBlk - 1U) : bi3;
                    const int32_t base0 = blkTableGm_.GetValue(rowBase + bi0);
                    const int32_t base1 = blkTableGm_.GetValue(rowBase + bi1);
                    const int32_t base2 = blkTableGm_.GetValue(rowBase + bi2);
                    const int32_t base3 = blkTableGm_.GetValue(rowBase + bi3);
                    const uint64_t slot0 = (base0 < 0) ? 0ULL
                        : (static_cast<uint64_t>(base0) * blkSize + off0);
                    const uint64_t slot1 = (base1 < 0) ? 0ULL
                        : (static_cast<uint64_t>(base1) * blkSize + off1);
                    const uint64_t slot2 = (base2 < 0) ? 0ULL
                        : (static_cast<uint64_t>(base2) * blkSize + off2);
                    const uint64_t slot3 = (base3 < 0) ? 0ULL
                        : (static_cast<uint64_t>(base3) * blkSize + off3);
                    DataCopy(ubSlot[static_cast<uint32_t>(j + 0ULL) * d], paKeyGm_[slot0 * d], d);
                    DataCopy(ubSlot[static_cast<uint32_t>(j + 1ULL) * d], paKeyGm_[slot1 * d], d);
                    DataCopy(ubSlot[static_cast<uint32_t>(j + 2ULL) * d], paKeyGm_[slot2 * d], d);
                    DataCopy(ubSlot[static_cast<uint32_t>(j + 3ULL) * d], paKeyGm_[slot3 * d], d);
                }

                for (; j < n; ++j) {
                    const int32_t candRaw = candidatesGm_.GetValue(
                        candRowBase + s2GmBaseOffset + s2GmOffset + r + j);
                    const uint32_t cu = (candRaw < 0) ? 0U : static_cast<uint32_t>(candRaw);
                    uint32_t blockIdx = cu >> blkShift;
                    const uint32_t offsetInBlock = cu & blkMask;
                    blockIdx = (blockIdx >= maxBlk) ? (maxBlk - 1U) : blockIdx;
                    const int32_t base = blkTableGm_.GetValue(rowBase + blockIdx);
                    const uint64_t slot = (base < 0) ? 0ULL
                        : (static_cast<uint64_t>(base) * blkSize + offsetInBlock);
                    DataCopy(ubSlot[static_cast<uint32_t>(j) * d], paKeyGm_[slot * d], d);
                }
            }

            SetFlag<HardEvent::MTE2_MTE3>(EVENTID_KEY_STAGE_MTE2_TO_MTE3);
            pendR = r;
            pendN = static_cast<uint32_t>(n) * d;
            pendSlot = chunkSlot;
            ++chunkSeq;
        }

        if (chunkSeq >= 1U) {
            WaitFlag<HardEvent::MTE2_MTE3>(EVENTID_KEY_STAGE_MTE2_TO_MTE3);
            DataCopy(stageGm_[(slabRowBase + s2GmOffset + pendR) * d],
                     ub[pendSlot * slotElems], pendN);
            SetFlag<HardEvent::MTE3_MTE2>(EVENTID_KEY_STAGE_MTE3_TO_MTE2 + pendSlot);
        }
        const uint32_t drainWaits = (chunkSeq >= 2U) ? 2U : chunkSeq;
        for (uint32_t q = 0U; q < drainWaits; ++q) {
            const uint32_t slot = (chunkSeq - drainWaits + q) & 1U;
            WaitFlag<HardEvent::MTE3_MTE2>(EVENTID_KEY_STAGE_MTE3_TO_MTE2 + slot);
        }
        if (useVecSlotLookup) {
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
        }
    }
}
}
#endif
