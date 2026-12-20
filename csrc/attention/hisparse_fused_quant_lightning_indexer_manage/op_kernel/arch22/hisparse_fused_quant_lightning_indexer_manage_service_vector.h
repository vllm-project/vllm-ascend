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
 * \file hisparse_fused_quant_lightning_indexer_manage_service_vector.h
 * \brief
 */
#ifndef HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_SERVICE_VECTOR_H
#define HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_SERVICE_VECTOR_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "hisparse_fused_quant_lightning_indexer_manage_common.h"
#include "hisparse_fused_quant_lightning_indexer_manage_constants.h"
#include "hisparse_fused_quant_lightning_indexer_manage_vector.h"
#include "hisparse_fused_quant_lightning_indexer_manage_workspace.h"

namespace LIMtpC8Kernel {
using namespace LIMtpC8Common;
using namespace LIMtpC8ServiceVec;
constexpr uint32_t BASE_TOPK = 2048;
constexpr uint32_t LD_PARAM_NUM = 16;
constexpr uint32_t EXACT_PACKED_SOURCE_TOKENS = 1U << PACKED_SOURCE_BITS;
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
constexpr uint32_t MTP_THRESHOLD_STRIDE = 8U;
#endif
constexpr uint32_t MTP_ROUTE_COUNT_STRIDE = 8U;
constexpr uint32_t MTP_MISS_KEY_BASE_BITS = 0x40000000U;

template <typename LIT>
class LIVectorMtpC8 {
public:
    // =================================类型定义区=================================
    // 中间计算数据类型为float，高精度模式
    using K_T = typename LIT::keyType;
    using W_T = typename LIT::weightType;
    static constexpr LI_LAYOUT LAYOUT_T = LIT::layout;

    // MM输出数据类型, 当前只支持float
    using MM1_OUT_T = float;

    __aicore__ inline LIVectorMtpC8(){};
    __aicore__ inline void ProcessVec(const LIMtpC8Common::RunInfo &info);
    __aicore__ inline void ProcessVec0(const LIMtpC8Common::RunInfo &info);
    __aicore__ inline void ProcessLD();
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct LIMtpC8Common::ConstInfo &constInfo,
                                      const HisparseFusedQuantLightningIndexerManageTilingData *__restrict tilingData);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<float> vec1ResGm,
                                                GlobalTensor<int64_t> vec1ParamGm,
                                                GlobalTensor<int32_t> indiceOutGm, GlobalTensor<int32_t> valueOutGm,
                                                GlobalTensor<int32_t> reqPoolEntriesGm,
                                                GlobalTensor<int32_t> cacheSlotsGm,
                                                GlobalTensor<int32_t> slotOutGm,
                                                GlobalTensor<uint32_t> actualSeqLengthsQueryGm,
                                                GlobalTensor<uint32_t> offloadLengthsGm,
                                                GlobalTensor<int32_t> requestStateGm,
                                                uint32_t batchSize,
                                                GM_ADDR offloadBitmap, GM_ADDR cacheTokens, GM_ADDR offloadStarts,
                                                __gm__ uint8_t *unionPair0, __gm__ uint8_t *unionPair1,
                                                __gm__ uint8_t *scoreScratch,
                                                __gm__ uint8_t *thresholdScratch,
                                                __gm__ uint8_t *routeMissCounts);
    // C8 quant tensors: fp16 dequant scales, block table (k_scale gather),
    // per-core brcb'd weight workspace and the bf16 index weights.
    __aicore__ inline void InitC8GlobalTensor(GlobalTensor<half> queryScaleGm, GlobalTensor<half> keyScaleGm,
                                              GlobalTensor<int32_t> blockTableGm, GlobalTensor<half> weightWorkspaceGm,
                                              GlobalTensor<W_T> weightsGm);
    __aicore__ inline void CleanInvalidOutput(int64_t invalidS1offset);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitLDBuffers(TPipe *pipe);

protected:
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<float> vec1ResGm;
    GlobalTensor<int64_t> vec1ParamGm;
    // C8: query/key are int8, index weights stay bf16 (W_T).
    GlobalTensor<W_T> weightsGm;
    GlobalTensor<half> queryScaleGm_;
    GlobalTensor<half> keyScaleGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<half> weightWorkspaceGm_;
    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<int32_t> valueOutGm;
    GlobalTensor<int32_t> reqPoolEntriesGm;
    GlobalTensor<int32_t> cacheSlotsGm;
    GlobalTensor<int32_t> slotOutGm;
    GlobalTensor<uint32_t> actualSeqLengthsQueryGm;
    GlobalTensor<int32_t> requestStateGm;
    GlobalTensor<uint32_t> offloadLengthsGm;
    GlobalTensor<uint32_t> offloadStartsGm;
    GlobalTensor<uint32_t> offloadBitmapGm;
    GlobalTensor<int32_t> cacheTokensGm;
#ifdef HISPARSE_QLIH_ARCH22_KERNEL
    GlobalTensor<uint16_t> scoreKeysGm_;
#else
    GlobalTensor<float> unionPair0Gm;
    GlobalTensor<float> unionPair1Gm;
    GlobalTensor<float> scoreScratchGm;
    GlobalTensor<float> thresholdScratchGm;
#endif
    GlobalTensor<int32_t> routeMissCountsGm;
    // =================================常量区=================================

private:
    // ================================Local Buffer区====================================
    // queue
    TQue<QuePosition::VECOUT, 1> outQueue_;

    // tmp buff for vector
    TBuf<TPosition::VECCALC> sortOutBuf_;
    TBuf<TPosition::VECCALC> indexBuf_;
    TBuf<TPosition::VECCALC> reduceOutBuf_;
    // C8: k_scale elements + fp32 view (per s2 chunk, block-table gather) and the
    // vec0 w*q_scale fold staging.
    TBuf<TPosition::VECCALC> keyScaleBuf_;
    TBuf<TPosition::VECCALC> vec0Buf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> payloadBuf_;
    TBuf<TPosition::VECCALC> offloadBitmapBuf_;

    // tmp buff for LD
    TBuf<> ldToBeMrgBuf_;
    TBuf<> ldTmpBuf_;
    TBuf<> ldOutValueBuf_;
    TBuf<> ldOutIdxBuf_;

    LocalTensor<int32_t> globalTopkIndice_;
    LocalTensor<float> globalTopkUb_;
    LocalTensor<float> SortedBasicBlock_;

    int32_t blockId_ = -1;
    // para for vector
    int32_t groupInner_ = 0;
    int32_t globalTopkNum_ = 0;
    int64_t blockS2StartIdx_ = 0;
    int32_t gSize_ = 0;
    int32_t kHeadNum_ = 0;
    int32_t s1BaseSize_ = 0;
    int32_t s2BaseSize_ = 0;
    // SortedBasicBlock_ 缓存深度: 槽宽 s2BaseSize_*2 floats、行距 BASE_TOPK*2,
    // 故深度 = BASE_TOPK/s2BaseSize (512→4 原布局; 2048→1, 每 chunk 精排后直接
    // 并入 globalTopkUb_, 与 lightning_indexer_quant 逐 chunk merge 同构)。
    uint32_t sortCacheDepth_ = 4;
    // C8 k_scale gather (PA block table)
    uint32_t maxBlockNumPerBatch_ = 0;
    uint32_t blockSize_ = 0;
    uint32_t scaleBlockStride_ = 0;

    // para for LD
    uint32_t mrgListNum_ = 4;
    uint32_t paramNum_ = 16;

    constexpr static uint32_t REDUCE_BANK_CONFLICT_OFFSETS = 256;
    constexpr static uint32_t REDUCE_BANK_CONFLICT_NUM = REDUCE_BANK_CONFLICT_OFFSETS / sizeof(float);

    struct LIMtpC8Common::ConstInfo constInfo_;
    uint32_t cacheSlotsSize_ = 0;
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
    uint32_t scoreStride_ = 0;
#endif
    uint32_t batchSize_ = 0;
    static constexpr uint32_t BITMAP_WINDOW_WORDS = MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS;
    uint32_t bitmapStride_ = 0;
    uint32_t bitmapBatch_ = UINT32_MAX;
    uint32_t bitmapWindow_ = 0;
    uint32_t kvBlockShift_ = 0;

    __aicore__ inline void PrepareChunkPayload(const LocalTensor<int32_t> &payloadLocal,
                                               uint32_t batchIdx, int32_t sourceBase,
                                               int32_t validLen, int32_t alignedLen,
                                               int32_t state, int32_t offloadStart, int32_t offloadEnd);
    __aicore__ inline void LoadMixedSlots(const LocalTensor<int32_t> &slots,
                                          uint32_t batch, uint32_t sourceBase, uint32_t valid, bool firstFill);
    __aicore__ inline void LoadMixedSlotTile(const LocalTensor<int32_t> &slots,
                                             GlobalTensor<int32_t> pool, LocalTensor<uint32_t> bitmap,
                                             uint32_t sourceInWindow, uint32_t valid, int32_t capacity);
    __aicore__ inline void NormalizeHotSlots(const LocalTensor<int32_t> &slots,
                                             const LocalTensor<int32_t> &scratch, uint32_t count, int32_t capacity);
    __aicore__ inline void LoadSlotRange(const LocalTensor<int32_t> &slots,
                                         GlobalTensor<int32_t> pool, uint32_t start, uint32_t end,
                                         int32_t capacity, bool firstFill);
    __aicore__ inline void GatherKeyScaleRange(uint32_t bIdx, uint32_t s2Idx, uint32_t copyLen,
                                               const LocalTensor<half> &dst);
    __aicore__ inline void LoadKeyScaleChunk(const LIMtpC8Common::RunInfo &info,
                                             const LocalTensor<half> &dst);
    __aicore__ inline void TagLongIndex(const LocalTensor<float> &scoreLocal,
                                       int32_t sourceBase, int32_t validLen);
    __aicore__ inline void DecodeTopkHitMiss(const LocalTensor<float> &pairLocal,
                                             const LocalTensor<int32_t> &indexLocal,
                                             const LocalTensor<int32_t> &slotLocal,
                                             const LocalTensor<int32_t> &scratchLocal,
                                             int64_t outputOffset, bool hasLongIndexTag,
                                             uint32_t batch, uint32_t routeInBatch,
                                             uint32_t routeCount, int64_t visibleKeyCount);
    __aicore__ inline void SortTopkBySlotIndex(const LocalTensor<float> &pairLocal,
                                               const LocalTensor<float> &workspaceLocal,
                                               bool hasLongIndexTag, uint32_t validCount);
};

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::InitBuffers(TPipe *pipe)
{
    // outQueue_ 实际消费者(全量盘点): InitBuffers 尾部 vec1ParamGm 初始化
    // (<=1KB)、ProcessVec 的 tmpSortBuf(sort 临时区 <= BASE_TOPK*2 floats=16KB)、
    // DecodeTopkHitMiss 的 slot/index/scratch 三段 (3*BASE_TOPK int32 = 24KB)、
    // CleanInvalidOutput/ProcessVec0 (<= BASE_TOPK half)。统一上界
    // (BASE_TOPK*2)*2 floats = 32KB, 与 s2 无关 —— 原 bf16 血统的
    // groupInner_*s2BaseSize_*4 reduceCache 项在 C8 头归约进 cube 后已无消费者,
    // 且 s2=2048 时会膨胀到 ~128KB 挤爆 UB, 故删除 (2026-09-07 s2 粒度 512→2048)。
    uint32_t outNeedBufSize = (BASE_TOPK * 2) * 2 * sizeof(float);
    const uint32_t topkRowElements = BASE_TOPK * 2;
    const uint32_t topkElements = CeilDiv(s1BaseSize_, 2) * topkRowElements;

    pipe->InitBuffer(outQueue_, 1, outNeedBufSize);                                         // 32KB  extract
    // Keep the accumulated TopK and the Q<=4 chunk-sort output in separate regions.
    pipe->InitBuffer(sortOutBuf_, 2 * topkElements * sizeof(float));
    pipe->InitBuffer(indexBuf_, s2BaseSize_ * sizeof(int32_t));                             // 2KB
    // Two blocks are reserved for the generic TopK pair output; two disjoint
    // raw-score blocks ping-pong so an MTE3 score-scratch write can overlap
    // the current TopK sort/merge and the next route's vector work.
    pipe->InitBuffer(reduceOutBuf_, s2BaseSize_ * 4 * sizeof(float));
    // C8: k_scale chunk elements + fp32 cast view (512*(2+4)B) and the vec0
    // w*q_scale fold staging (<= 4 * mBaseSize floats).
    pipe->InitBuffer(keyScaleBuf_, s2BaseSize_ * sizeof(half) + s2BaseSize_ * sizeof(float));
    pipe->InitBuffer(vec0Buf_, 4 * constInfo_.mBaseSize * sizeof(float));
    pipe->InitBuffer(paramBuf_, LD_PARAM_NUM * sizeof(int64_t));
    pipe->InitBuffer(payloadBuf_, (s2BaseSize_ + B32_BLOCK_ALIGN_NUM) * sizeof(int32_t));
    pipe->InitBuffer(offloadBitmapBuf_, BITMAP_WINDOW_WORDS * sizeof(uint32_t));

    //
    globalTopkIndice_ = indexBuf_.Get<int32_t>();
    globalTopkUb_ = sortOutBuf_.Get<float>();
    SortedBasicBlock_ = globalTopkUb_[topkElements];
    globalTopkNum_ = 0;

    // 基本块执行前初始化UB和GM
    // step1. 初始化一个有序索引 0 - s2BaseSize_
    ArithProgression<int32_t>(globalTopkIndice_, 0, 1, s2BaseSize_);
    // step2. globalTopkUb_ [CeilDiv(s1BaseSize_, 2), BASE_TOPK, 2]   -inf,-1
    InitSortOutBuf(globalTopkUb_, topkElements);

    // step3. 初始化vec1ParamGm，是否进行LD的标志位设为-1(needFd=-1)
    // vec1ResIn32Gm = [aic, 2, s1BaseSize_, 16] int32
    // ws清零 [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, ......]
    LocalTensor<float> tmpfBuff = outQueue_.AllocTensor<float>();
    Duplicate(tmpfBuff.template ReinterpretCast<int32_t>(), -1, 2 * (s1BaseSize_ / 2) * paramNum_ * 2);
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +      // 2个AIV共同地址偏移
                           (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_; // 每个AIV的地址偏移，S1方向
    DataCopyPad(vec1ParamGm[wsInfoOffset], tmpfBuff.template ReinterpretCast<int64_t>(),
                {1, static_cast<uint16_t>((s1BaseSize_ / 2) * 2 * paramNum_ * sizeof(int64_t)), 0, 0});
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    outQueue_.FreeTensor(tmpfBuff);
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::InitLDBuffers(TPipe *pipe)
{
    pipe->Reset();
    pipe->InitBuffer(ldToBeMrgBuf_, 2 * BASE_TOPK * mrgListNum_ * sizeof(float)); // 2：value + index
    pipe->InitBuffer(ldTmpBuf_, 2 * BASE_TOPK * mrgListNum_ * sizeof(float));     // 2：value + index
    pipe->InitBuffer(ldOutValueBuf_, BASE_TOPK * sizeof(float));
    pipe->InitBuffer(ldOutIdxBuf_, BASE_TOPK * sizeof(int32_t));
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::InitParams(const struct LIMtpC8Common::ConstInfo &constInfo,
                                                 const HisparseFusedQuantLightningIndexerManageTilingData *__restrict tilingData)
{
    this->constInfo_ = constInfo;
    blockS2StartIdx_ = 0;
    gSize_ = constInfo.gSize;
    // define N2 para
    kHeadNum_ = constInfo.kHeadNum;
    // define MMBase para
    s1BaseSize_ = constInfo.s1BaseSize;
    s2BaseSize_ = constInfo.s2BaseSize;
    sortCacheDepth_ = s2BaseSize_ >= static_cast<int32_t>(BASE_TOPK)
                          ? 1U
                          : BASE_TOPK / static_cast<uint32_t>(s2BaseSize_);
    cacheSlotsSize_ = tilingData->cacheSlotsSize;
    bitmapStride_ = MtpC8Workspace::OffloadBitmapStride(cacheSlotsSize_, tilingData->kvBlockSize);
    kvBlockShift_ = 63U - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(tilingData->kvBlockSize));
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
    // Match the uint32 stride used by the eviction reader.  The generic
    // uint64 CeilDiv path produced a zero stride on Ascend910_93.
    const uint32_t scoreBlock = static_cast<uint32_t>(s2BaseSize_);
    scoreStride_ = ((tilingData->s2Size + scoreBlock - 1U) / scoreBlock) * scoreBlock;
#endif

    // group ub 切分因子当前按照UB空间强制为16
    groupInner_ = 16;

    // C8 k_scale gather (PA)
    maxBlockNumPerBatch_ = constInfo.maxBlockNumPerBatch;
    blockSize_ = constInfo.kCacheBlockSize;
    scaleBlockStride_ = tilingData->scaleStride;

    blockId_ = GetBlockIdx();
}

template <typename LIT>
__aicore__ inline void
LIVectorMtpC8<LIT>::InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<float> vec1ResGm,
                                    GlobalTensor<int64_t> vec1ParamGm,
                                    GlobalTensor<int32_t> indiceOutGm, GlobalTensor<int32_t> valueOutGm,
                                    GlobalTensor<int32_t> reqPoolEntriesGm,
                                    GlobalTensor<int32_t> cacheSlotsGm,
                                    GlobalTensor<int32_t> slotOutGm,
                                    GlobalTensor<uint32_t> actualSeqLengthsQueryGm,
                                    GlobalTensor<uint32_t> offloadLengthsGm,
                                    GlobalTensor<int32_t> requestStateGm,
                                    uint32_t batchSize,
                                    GM_ADDR offloadBitmap, GM_ADDR cacheTokens, GM_ADDR offloadStarts,
                                    __gm__ uint8_t *unionPair0, __gm__ uint8_t *unionPair1,
                                    __gm__ uint8_t *scoreScratch,
                                    __gm__ uint8_t *thresholdScratch,
                                    __gm__ uint8_t *routeMissCounts)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->vec1ParamGm = vec1ParamGm;
    this->indiceOutGm = indiceOutGm;
    this->valueOutGm = valueOutGm;
    this->reqPoolEntriesGm = reqPoolEntriesGm;
    this->cacheSlotsGm = cacheSlotsGm;
    this->slotOutGm = slotOutGm;
    this->actualSeqLengthsQueryGm = actualSeqLengthsQueryGm;
    this->requestStateGm = requestStateGm;
    this->offloadLengthsGm = offloadLengthsGm;
    offloadStartsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(offloadStarts));
    this->batchSize_ = batchSize;
    offloadBitmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(offloadBitmap));
    cacheTokensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cacheTokens));
#ifdef HISPARSE_QLIH_ARCH22_KERNEL
    (void)unionPair0;
    (void)unionPair1;
    (void)thresholdScratch;
    scoreKeysGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(scoreScratch));
#else
    this->unionPair0Gm.SetGlobalBuffer((__gm__ float *)unionPair0);
    this->unionPair1Gm.SetGlobalBuffer((__gm__ float *)unionPair1);
    this->scoreScratchGm.SetGlobalBuffer((__gm__ float *)scoreScratch);
    this->thresholdScratchGm.SetGlobalBuffer((__gm__ float *)thresholdScratch);
#endif
    this->routeMissCountsGm.SetGlobalBuffer((__gm__ int32_t *)routeMissCounts);
}

template <typename LIT>
__aicore__ inline void
LIVectorMtpC8<LIT>::InitC8GlobalTensor(GlobalTensor<half> queryScaleGm, GlobalTensor<half> keyScaleGm,
                                       GlobalTensor<int32_t> blockTableGm, GlobalTensor<half> weightWorkspaceGm,
                                       GlobalTensor<W_T> weightsGm)
{
    this->queryScaleGm_ = queryScaleGm;
    this->keyScaleGm_ = keyScaleGm;
    this->blockTableGm_ = blockTableGm;
    this->weightWorkspaceGm_ = weightWorkspaceGm;
    this->weightsGm = weightsGm;
}

// The two contiguous-cache states use the existing packed TopK and union format.
__aicore__ inline bool UsesContiguousCache(int32_t state)
{
    return state == HisparseLIMQuantConfig::REQUEST_STATE_FIRST_DECODE ||
           state == HisparseLIMQuantConfig::REQUEST_STATE_STEADY;
}

__aicore__ inline bool UsesMixedCache(int32_t state)
{
    return state == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_FIRST_FILL ||
           state == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY;
}

constexpr int32_t PACKED_RESIDENT_SLOT = 32766;
static_assert(PACKED_RESIDENT_SLOT >= HisparseLIMQuantConfig::MAX_CACHE_TOKENS);

__aicore__ inline void FillTopkSuffix(const LocalTensor<int32_t> &values, uint32_t first, int32_t value)
{
    const uint32_t aligned = (first + B32_BLOCK_ALIGN_NUM - 1U) & ~(B32_BLOCK_ALIGN_NUM - 1U);
    if (aligned < BASE_TOPK) {
        Duplicate(values[aligned], value, BASE_TOPK - aligned);
        PipeBarrier<PIPE_V>();
    }
    if (first < aligned) {
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        for (uint32_t i = first; i < aligned; ++i) {
            values.SetValue(i, value);
        }
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    }
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::NormalizeHotSlots(
    const LocalTensor<int32_t> &slots, const LocalTensor<int32_t> &scratch, uint32_t count, int32_t capacity)
{
    Maxs(slots, slots, -1, count);
    PipeBarrier<PIPE_V>();
    Mins(slots, slots, capacity, count);
    PipeBarrier<PIPE_V>();
    Maxs(scratch, slots, capacity - 1, count);
    PipeBarrier<PIPE_V>();
    Adds(scratch, scratch, 1 - capacity, count);
    PipeBarrier<PIPE_V>();
    Muls(scratch, scratch, -1 - capacity, count);
    PipeBarrier<PIPE_V>();
    Add(slots, slots, scratch, count);
    PipeBarrier<PIPE_V>();
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::LoadSlotRange(
    const LocalTensor<int32_t> &slots, GlobalTensor<int32_t> pool, uint32_t start,
    uint32_t end, int32_t capacity, bool firstFill)
{
    constexpr uint32_t lanes = B32_BLOCK_ALIGN_NUM;
    const auto edge = payloadBuf_.Get<int32_t>()[s2BaseSize_];
    for (uint32_t cursor = start; cursor < end;) {
        const uint32_t lane = cursor & (lanes - 1U);
        const uint32_t remaining = end - cursor;
        if (firstFill) {
            const uint32_t count = lane == 0U && remaining >= lanes
                ? remaining & ~(lanes - 1U) : Min(remaining, lanes - lane);
            if (lane == 0U && count >= lanes) {
                Duplicate(slots[cursor], -1, count);
                PipeBarrier<PIPE_V>();
            } else {
                SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                for (uint32_t i = 0U; i < count; ++i) {
                    slots.SetValue(cursor + i, -1);
                }
                SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            }
            cursor += count;
            continue;
        }
        if (lane == 0U && remaining >= lanes) {
            const uint32_t aligned = remaining & ~(lanes - 1U);
            auto values = slots[cursor];
            DataCopyPad(values, pool[cursor],
                        {1, static_cast<uint16_t>(aligned * sizeof(int32_t)), 0, 0},
                        {false, 0, 0, 0});
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            // Clip invalid slots, then turn the upper clipping point into -1.
            NormalizeHotSlots(values, reduceOutBuf_.Get<int32_t>(), aligned, capacity);
            cursor += aligned;
        } else {
            // Stage the unaligned edge at an aligned address. Copying only
            // its valid lanes in UB keeps adjacent resident slots intact.
            const uint32_t count = Min(remaining, lanes - lane);
            DataCopyPad(edge, pool[cursor],
                        {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0},
                        {false, 0, 0, 0});
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (uint32_t i = 0U; i < count; ++i) {
                const int32_t slot = edge.GetValue(i);
                slots.SetValue(cursor + i, slot >= 0 && slot < capacity ? slot : -1);
            }
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            cursor += count;
        }
    }
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::LoadMixedSlotTile(
    const LocalTensor<int32_t> &slots, GlobalTensor<int32_t> pool, LocalTensor<uint32_t> bitmap,
    uint32_t sourceInWindow, uint32_t valid, int32_t capacity)
{
    // ProcessVec can reuse these four rows before the key scales and scores
    // arrive. Keep the normalized slots in the existing payload buffer.
    auto scratch = reduceOutBuf_.Get<int32_t>();
    auto indices = scratch.template ReinterpretCast<uint32_t>();
    auto offsets = scratch[s2BaseSize_].template ReinterpretCast<uint32_t>();
    auto bits = scratch[2U * s2BaseSize_];
    auto bitTable = scratch[3U * s2BaseSize_].template ReinterpretCast<uint32_t>();
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    for (uint32_t bit = 0; bit < 32U; ++bit) {
        bitTable.SetValue(bit, 1U << bit);
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);

    SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    DataCopyPad(slots, pool,
                AscendC::DataCopyExtParams{1, static_cast<uint32_t>(valid * sizeof(int32_t)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<int32_t>{
                    true, 0, static_cast<uint8_t>((B32_BLOCK_ALIGN_NUM - valid % B32_BLOCK_ALIGN_NUM) %
                                                  B32_BLOCK_ALIGN_NUM), -1});
    SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    NormalizeHotSlots(slots, scratch, valid, capacity);

    Adds(scratch, globalTopkIndice_, static_cast<int32_t>(sourceInWindow), valid);
    PipeBarrier<PIPE_V>();
    if (kvBlockShift_ != 0U) {
        ShiftRight(indices, indices, kvBlockShift_, valid);
        PipeBarrier<PIPE_V>();
    }
    ShiftRight(offsets, indices, 5U, valid);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offsets, offsets, 2U, valid);
    PipeBarrier<PIPE_V>();
    Gather(bits.template ReinterpretCast<float>(), bitmap.template ReinterpretCast<float>(), offsets, 0U, valid);
    PipeBarrier<PIPE_V>();

    ShiftLeft(indices, indices, 27U, valid);
    PipeBarrier<PIPE_V>();
    ShiftRight(indices, indices, 25U, valid);
    PipeBarrier<PIPE_V>();
    Gather(offsets.template ReinterpretCast<float>(), bitTable.template ReinterpretCast<float>(), indices, 0U, valid);
    PipeBarrier<PIPE_V>();
    auto bitHalves = bits.template ReinterpretCast<uint16_t>();
    And(bitHalves, bitHalves, offsets.template ReinterpretCast<uint16_t>(), 2U * valid);
    PipeBarrier<PIPE_V>();

    // A nonzero bitmap bit sets the sign bit of x | -x, including bit 31.
    // Expand the flag into a word mask for the slot's delta from resident.
    Muls(scratch, bits, -1, valid);
    PipeBarrier<PIPE_V>();
    auto halves = scratch.template ReinterpretCast<uint16_t>();
    Or(halves, halves, bitHalves, 2U * valid);
    PipeBarrier<PIPE_V>();
    ShiftRight(indices, indices, 31U, valid);
    PipeBarrier<PIPE_V>();
    Muls(scratch, scratch, -1, valid);
    PipeBarrier<PIPE_V>();
    Adds(slots, slots, -PACKED_RESIDENT_SLOT, valid);
    PipeBarrier<PIPE_V>();
    auto slotHalves = slots.template ReinterpretCast<uint16_t>();
    And(slotHalves, slotHalves, halves, 2U * valid);
    PipeBarrier<PIPE_V>();
    Adds(slots, slots, PACKED_RESIDENT_SLOT, valid);
    PipeBarrier<PIPE_V>();
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::LoadMixedSlots(
    const LocalTensor<int32_t> &slots, uint32_t batch, uint32_t sourceBase, uint32_t valid, bool firstFill)
{
    const uint32_t firstBlock = sourceBase >> kvBlockShift_;
    const uint32_t endBlock = ((sourceBase + valid - 1U) >> kvBlockShift_) + 1U;
    const uint32_t window = firstBlock / (BITMAP_WINDOW_WORDS * 32U) * BITMAP_WINDOW_WORDS;
    auto bitmap = offloadBitmapBuf_.Get<uint32_t>();
    // Tile starts are aligned to S2_BASE_SIZE and K is a power of two,
    // so a tile's logical blocks fit entirely in a single bitmap window.
    if (bitmapBatch_ != batch || bitmapWindow_ != window) {
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        DataCopy(bitmap, offloadBitmapGm[uint64_t(batch) * bitmapStride_ + window],
                 Min(BITMAP_WINDOW_WORDS, bitmapStride_ - window));
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        bitmapBatch_ = batch;
        bitmapWindow_ = window;
    }
    const uint32_t base = window * 32U;
    const uint32_t limit = endBlock - base;
    uint32_t begin = FindOffloadBlock(bitmap, firstBlock - base, limit, true);
    uint32_t end = begin == limit ? limit : FindOffloadBlock(bitmap, begin, limit, false);
    uint32_t next = end == limit ? limit : FindOffloadBlock(bitmap, end, limit, true);
    if (!firstFill && next != limit) {
        const uint64_t poolBase = uint64_t(reqPoolEntriesGm.GetValue(batch)) * cacheSlotsSize_ + sourceBase;
        LoadMixedSlotTile(slots, cacheSlotsGm[poolBase], bitmap, sourceBase - (base << kvBlockShift_),
                          valid, cacheTokensGm.GetValue(batch));
        return;
    }

    Duplicate(slots, PACKED_RESIDENT_SLOT, valid);
    SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    if (begin != limit) {
        const uint64_t poolBase = uint64_t(reqPoolEntriesGm.GetValue(batch)) * cacheSlotsSize_ + sourceBase;
        const int32_t capacity = cacheTokensGm.GetValue(batch);
        while (begin != limit) {
            const uint32_t startToken = Max(sourceBase, (base + begin) << kvBlockShift_);
            const uint32_t endToken = Min(sourceBase + valid, (base + end) << kvBlockShift_);
            LoadSlotRange(slots, cacheSlotsGm[poolBase], startToken - sourceBase,
                          endToken - sourceBase, capacity, firstFill);
            begin = next;
            if (begin != limit) {
                end = FindOffloadBlock(bitmap, begin, limit, false);
                next = end == limit ? limit : FindOffloadBlock(bitmap, end, limit, true);
            }
        }
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::PrepareChunkPayload(
    const LocalTensor<int32_t> &payloadLocal, uint32_t batchIdx, int32_t sourceBase,
    int32_t validLen, int32_t alignedLen, int32_t state, int32_t offloadStart, int32_t offloadEnd)
{
    const int32_t sourceLow = sourceBase & static_cast<int32_t>(PACKED_SOURCE_MASK);
    if (UsesMixedCache(state)) {
        if (validLen < alignedLen) {
            Duplicate(payloadLocal, constInfo_.INVALID_IDX, alignedLen);
            PipeBarrier<PIPE_V>();
        }
        LoadMixedSlots(payloadLocal, batchIdx, sourceBase, validLen,
                       state == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_FIRST_FILL);
        ShiftLeft(payloadLocal.template ReinterpretCast<uint32_t>(),
                  payloadLocal.template ReinterpretCast<uint32_t>(), INDEX_BITS, validLen);
        PipeBarrier<PIPE_V>();
        Add(payloadLocal, payloadLocal, globalTopkIndice_, validLen);
        PipeBarrier<PIPE_V>();
        Adds(payloadLocal, payloadLocal, sourceLow, validLen);
        PipeBarrier<PIPE_V>();
        return;
    }
    if (!UsesContiguousCache(state)) {
        // Full 512-token chunks overwrite every sort payload entry.  Only a
        // partial tail needs INVALID_IDX padding for the aligned sort range.
        if (validLen < alignedLen) {
            Duplicate(payloadLocal, constInfo_.INVALID_IDX, alignedLen);
            PipeBarrier<PIPE_V>();
        }
        // The source-only path retains the full logical ID.
        Adds(payloadLocal, globalTopkIndice_, sourceBase, validLen);
        PipeBarrier<PIPE_V>();
        return;
    }
    const int32_t begin = Min(validLen, Max(0, offloadStart - sourceBase));
    const int32_t end = Max(begin, Min(validLen, offloadEnd - sourceBase));
    const int32_t offloaded = end - begin;
    if (validLen < alignedLen) {
        Duplicate(payloadLocal, constInfo_.INVALID_IDX, alignedLen);
        PipeBarrier<PIPE_V>();
    }
    const auto residentBase = static_cast<int32_t>(
        (static_cast<uint32_t>(PACKED_RESIDENT_SLOT) << INDEX_BITS) | sourceLow);
    if (begin > 0) {
        Adds(payloadLocal, globalTopkIndice_, residentBase, begin);
        PipeBarrier<PIPE_V>();
    }
    if (offloaded > 0) {
        auto offloadPayload = payloadLocal[begin];
        if (state == HisparseLIMQuantConfig::REQUEST_STATE_STEADY) {
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            const auto cacheRow = static_cast<uint32_t>(reqPoolEntriesGm.GetValue(batchIdx));
            const uint64_t cacheBase = static_cast<uint64_t>(cacheRow) * cacheSlotsSize_ + sourceBase + begin;
            DataCopyPad(offloadPayload, cacheSlotsGm[cacheBase],
                        AscendC::DataCopyExtParams{1, static_cast<uint32_t>(offloaded * sizeof(int32_t)), 0, 0, 0},
                        AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            Maxs(offloadPayload, offloadPayload, constInfo_.INVALID_IDX, offloaded);
        } else {
            Duplicate(offloadPayload, constInfo_.INVALID_IDX, offloaded);
        }
        PipeBarrier<PIPE_V>();
        ShiftLeft(offloadPayload.template ReinterpretCast<uint32_t>(),
                  offloadPayload.template ReinterpretCast<uint32_t>(), INDEX_BITS, offloaded);
        PipeBarrier<PIPE_V>();
        Add(offloadPayload, offloadPayload, globalTopkIndice_[begin], offloaded);
        PipeBarrier<PIPE_V>();
        Adds(offloadPayload, offloadPayload, sourceLow, offloaded);
        PipeBarrier<PIPE_V>();
    }
    if (end < validLen) {
        // Eligible main KV blocks keep the vector offset 32-byte aligned.
        Adds(payloadLocal[end], globalTopkIndice_[end], residentBase, validLen - end);
        PipeBarrier<PIPE_V>();
    }
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::TagLongIndex(
    const LocalTensor<float> &scoreLocal, int32_t sourceBase, int32_t validLen)
{
    LocalTensor<uint32_t> scoreBits = scoreLocal.template ReinterpretCast<uint32_t>();
    ShiftRight(scoreBits, scoreBits, SCORE_TAG_CLEAR_SHIFT, validLen);
    PipeBarrier<PIPE_V>();
    ShiftLeft(scoreBits, scoreBits, SCORE_TAG_CLEAR_SHIFT, validLen);
    PipeBarrier<PIPE_V>();
    Adds(scoreBits.template ReinterpretCast<int32_t>(), scoreBits.template ReinterpretCast<int32_t>(),
         (sourceBase >> INDEX_BITS) & ((1 << INDEX_HIGH_BITS) - 1), validLen);
    PipeBarrier<PIPE_V>();
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::SortTopkBySlotIndex(
    const LocalTensor<float> &pairLocal, const LocalTensor<float> &workspaceLocal,
    bool hasLongIndexTag, uint32_t validCount)
{
    constexpr int32_t HIT_KEY_BASE_BITS = static_cast<int32_t>(0x3F800000U);
    constexpr int32_t MISS_KEY_DELTA_BITS = static_cast<int32_t>(0x00800000U);
    constexpr int32_t SHORT_INDEX_MASK =
        static_cast<int32_t>(PACKED_SOURCE_MASK);
    constexpr int32_t LONG_INDEX_MASK =
        static_cast<int32_t>(LONG_SOURCE_MASK);
    LocalTensor<float> keyLocal = workspaceLocal;
    LocalTensor<uint32_t> payloadLocal = workspaceLocal[BASE_TOPK].template ReinterpretCast<uint32_t>();
    LocalTensor<int32_t> missFlagLocal = workspaceLocal[BASE_TOPK * 2].template ReinterpretCast<int32_t>();
    LocalTensor<float> sortTmpLocal = workspaceLocal[BASE_TOPK * 2];

    ExtractIndex(payloadLocal, pairLocal.template ReinterpretCast<uint32_t>(), BASE_TOPK);
    ShiftLeft(keyLocal.template ReinterpretCast<uint32_t>(), payloadLocal,
              32U - INDEX_BITS, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    ShiftRight(keyLocal.template ReinterpretCast<uint32_t>(),
               keyLocal.template ReinterpretCast<uint32_t>(),
               32U - INDEX_BITS, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    if (hasLongIndexTag) {
        ExtractScoreBits(missFlagLocal.template ReinterpretCast<uint32_t>(),
                         pairLocal.template ReinterpretCast<uint32_t>(), BASE_TOPK);
        ShiftLeft(missFlagLocal.template ReinterpretCast<uint32_t>(),
                  missFlagLocal.template ReinterpretCast<uint32_t>(),
                  SCORE_TAG_EXTRACT_SHIFT, BASE_TOPK);
        PipeBarrier<PIPE_V>();
        ShiftRight(missFlagLocal.template ReinterpretCast<uint32_t>(),
                   missFlagLocal.template ReinterpretCast<uint32_t>(),
                   SCORE_TAG_EXTRACT_SHIFT, BASE_TOPK);
        PipeBarrier<PIPE_V>();
        ShiftLeft(missFlagLocal.template ReinterpretCast<uint32_t>(),
                  missFlagLocal.template ReinterpretCast<uint32_t>(), INDEX_BITS, BASE_TOPK);
        PipeBarrier<PIPE_V>();
        Add(keyLocal.template ReinterpretCast<int32_t>(),
            keyLocal.template ReinterpretCast<int32_t>(), missFlagLocal, BASE_TOPK);
        PipeBarrier<PIPE_V>();
    }
    Muls(keyLocal.template ReinterpretCast<int32_t>(),
         keyLocal.template ReinterpretCast<int32_t>(), -1, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Adds(keyLocal.template ReinterpretCast<int32_t>(),
         keyLocal.template ReinterpretCast<int32_t>(),
         hasLongIndexTag ? LONG_INDEX_MASK : SHORT_INDEX_MASK, BASE_TOPK);
    PipeBarrier<PIPE_V>();

    ShiftRight(missFlagLocal.template ReinterpretCast<uint32_t>(), payloadLocal,
               INDEX_BITS, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Adds(missFlagLocal, missFlagLocal, 1, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    ShiftRight(missFlagLocal.template ReinterpretCast<uint32_t>(),
               missFlagLocal.template ReinterpretCast<uint32_t>(),
               INVALID_FLAG_SHIFT, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Muls(missFlagLocal, missFlagLocal, MISS_KEY_DELTA_BITS, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Add(keyLocal.template ReinterpretCast<int32_t>(),
        keyLocal.template ReinterpretCast<int32_t>(), missFlagLocal, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Adds(keyLocal.template ReinterpretCast<int32_t>(),
         keyLocal.template ReinterpretCast<int32_t>(), HIT_KEY_BASE_BITS, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    FillTopkSuffix(keyLocal.template ReinterpretCast<int32_t>(), validCount, 0);

    LocalTensor<float> sortedPair = pairLocal;
    LIMtpC8ServiceVec::SortAll(sortedPair, keyLocal, payloadLocal, sortTmpLocal, BASE_TOPK);
    PipeBarrier<PIPE_V>();
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::DecodeTopkHitMiss(
    const LocalTensor<float> &pairLocal, const LocalTensor<int32_t> &indexLocal,
    const LocalTensor<int32_t> &slotLocal, const LocalTensor<int32_t> &scratchLocal,
    int64_t outputOffset, bool hasLongIndexTag, uint32_t batch,
    uint32_t routeInBatch, uint32_t routeCount, int64_t visibleKeyCount)
{
    const int32_t requestState = batch < batchSize_
        ? requestStateGm.GetValue(batch) : 0;
    ExtractIndex(indexLocal.template ReinterpretCast<uint32_t>(),
                 pairLocal.template ReinterpretCast<uint32_t>(), constInfo_.sparseCount);
    if (requestState == HisparseLIMQuantConfig::REQUEST_STATE_NON_OFFLOAD) {
        // Preserve LI score order. Masked positions are padding in the public ABI.
        if (visibleKeyCount < static_cast<int64_t>(constInfo_.sparseCount)) {
            const uint32_t validCount = visibleKeyCount > 0
                ? static_cast<uint32_t>(visibleKeyCount) : 0U;
            PipeBarrier<PIPE_V>();
            FillTopkSuffix(indexLocal, validCount, -1);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        }
        Duplicate(slotLocal, -1, constInfo_.sparseCount);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        LIMtpC8ServiceVec::CopyOut(slotOutGm[outputOffset], slotLocal,
                                  constInfo_.sparseCount);
        return;
    }
    DecodePackedSlot(slotLocal, indexLocal.template ReinterpretCast<uint32_t>(),
                     scratchLocal, constInfo_.sparseCount);
    DecodePackedIndex(indexLocal.template ReinterpretCast<uint32_t>(),
                      scratchLocal.template ReinterpretCast<uint32_t>(),
                      constInfo_.sparseCount, false);
    if (hasLongIndexTag) {
        ExtractScoreBits(scratchLocal.template ReinterpretCast<uint32_t>(),
                         pairLocal.template ReinterpretCast<uint32_t>(), constInfo_.sparseCount);
        ShiftLeft(scratchLocal.template ReinterpretCast<uint32_t>(),
                  scratchLocal.template ReinterpretCast<uint32_t>(),
                  32U - INDEX_BITS - INDEX_HIGH_BITS, constInfo_.sparseCount);
        PipeBarrier<PIPE_V>();
        ShiftRight(scratchLocal.template ReinterpretCast<uint32_t>(),
                   scratchLocal.template ReinterpretCast<uint32_t>(),
                   32U - INDEX_HIGH_BITS, constInfo_.sparseCount);
        PipeBarrier<PIPE_V>();
        Muls(scratchLocal, scratchLocal, -1, constInfo_.sparseCount);
        PipeBarrier<PIPE_V>();
        Adds(scratchLocal, scratchLocal, (1 << INDEX_HIGH_BITS) - 1, constInfo_.sparseCount);
        PipeBarrier<PIPE_V>();
        ShiftLeft(scratchLocal.template ReinterpretCast<uint32_t>(),
                  scratchLocal.template ReinterpretCast<uint32_t>(), INDEX_BITS,
                  constInfo_.sparseCount);
        PipeBarrier<PIPE_V>();
        Add(indexLocal, indexLocal, scratchLocal, constInfo_.sparseCount);
        PipeBarrier<PIPE_V>();
    }
    // DecodePackedSlot maps packed misses to -1. Map the reserved resident
    // hit to the same public sentinel while preserving every valid hot slot.
    Maxs(scratchLocal, slotLocal, PACKED_RESIDENT_SLOT - 1, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Adds(scratchLocal, scratchLocal, 1 - PACKED_RESIDENT_SLOT, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Muls(scratchLocal, scratchLocal, -(PACKED_RESIDENT_SLOT + 1), BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Add(slotLocal, slotLocal, scratchLocal, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    const uint32_t validCount = LIMtpC8Common::Min<uint32_t>(visibleKeyCount, BASE_TOPK);
    FillTopkSuffix(indexLocal, validCount, -1);
    FillTopkSuffix(slotLocal, validCount, -1);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    LocalTensor<uint32_t> pairBits = pairLocal.ReinterpretCast<uint32_t>();
    uint32_t low = 0U;
    uint32_t high = validCount;
    while (low < high) {
        const uint32_t middle = (low + high) >> 1U;
        if (pairBits.GetValue(middle * 2U) >= MTP_MISS_KEY_BASE_BITS) {
            low = middle + 1U;
        } else {
            high = middle;
        }
    }
    const uint32_t routeMissCount = low;
    const uint32_t route = static_cast<uint32_t>(outputOffset / BASE_TOPK);
#ifdef HISPARSE_QLIH_ARCH22_KERNEL
    // QLIH joins the public source rows directly, without QLIM's pair scratch.
    (void)routeInBatch;
    (void)routeCount;
    if (validCount == BASE_TOPK) {
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }
#else
    const uint64_t pairOffset = static_cast<uint64_t>(batch) * BASE_TOPK * 4U +
                                (routeInBatch % 2U) * BASE_TOPK * 2U;
    const bool publishMissPairs = batch < batchSize_ && routeCount >= 1U && routeCount <= 4U &&
        (requestState == HisparseLIMQuantConfig::REQUEST_STATE_STEADY || UsesMixedCache(requestState));
    if (routeMissCount != 0U && publishMissPairs) {
        // The union stage only consumes the source-sorted key word.  Preserve
        // the final route/position of every miss in the otherwise-dead payload
        // word, so it can distribute the assigned union slot directly instead
        // of reading topk_src_ids back from GM and joining by source again.
        if (requestState == HisparseLIMQuantConfig::REQUEST_STATE_STEADY ||
            requestState == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY) {
            constexpr uint32_t MTP_ROUTE_POSITION_BITS = 11U;
            for (uint32_t position = 0U; position < routeMissCount; ++position) {
                pairBits.SetValue(
                    position * 2U + 1U,
                    (static_cast<uint32_t>(routeInBatch) << MTP_ROUTE_POSITION_BITS) |
                        position);
            }
        }
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (routeInBatch < 2U) {
            LIMtpC8ServiceVec::CopyOut(unionPair0Gm[pairOffset], pairLocal,
                                  routeMissCount * 2U);
        } else {
            LIMtpC8ServiceVec::CopyOut(unionPair1Gm[pairOffset], pairLocal,
                                  routeMissCount * 2U);
        }
    }
#endif
    if (validCount < BASE_TOPK) {
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }
    LIMtpC8ServiceVec::CopyOut(slotOutGm[outputOffset], slotLocal,
                          constInfo_.sparseCount);
    scratchLocal.SetValue(0U, static_cast<int32_t>(routeMissCount));
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopyPad(routeMissCountsGm[route * MTP_ROUTE_COUNT_STRIDE], scratchLocal,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);

    // Misses form the prefix and hits form the suffix.  Keep the complete
    // decoded source-ID row for both, matching the non-MTP LIM interface.
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::AllocEventID()
{
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::FreeEventID()
{
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::CleanInvalidOutput(int64_t invalidS1offset)
{
    // init -1 and copy to output
    LocalTensor<float> valueULocal = outQueue_.AllocTensor<float>();
    LocalTensor<int32_t> idxULocal1 = valueULocal.template ReinterpretCast<int32_t>();
    Duplicate(idxULocal1, constInfo_.INVALID_IDX, constInfo_.sparseCount);
    outQueue_.EnQue<float>(valueULocal);
    valueULocal = outQueue_.DeQue<float>();
    LIMtpC8ServiceVec::CopyOut(indiceOutGm[invalidS1offset], idxULocal1, constInfo_.sparseCount);
    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    idxULocal1.SetValue(0U, 0);
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    const uint64_t route =
        static_cast<uint64_t>(invalidS1offset) / BASE_TOPK;
    DataCopyPad(routeMissCountsGm[route * MTP_ROUTE_COUNT_STRIDE], idxULocal1,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    outQueue_.FreeTensor(valueULocal);

    if (constInfo_.returnValue) {
        uint16_t negInf = 0;
        if constexpr(std::is_same<K_T, float16_t>::value) {
            negInf = 0xFC00;
        } else {
            negInf = 0xFF80;
        }
        LocalTensor<uint16_t> valueULocal = outQueue_.AllocTensor<uint16_t>();
        Duplicate(valueULocal, negInf, constInfo_.sparseCount);
        outQueue_.EnQue<uint16_t>(valueULocal);
        valueULocal = outQueue_.DeQue<uint16_t>();
        GlobalTensor<uint16_t> valueOutGmTmp;
        valueOutGmTmp.SetGlobalBuffer((__gm__ uint16_t *)valueOutGm.GetPhyAddr());
        LIMtpC8ServiceVec::CopyOut(valueOutGmTmp[invalidS1offset], valueULocal, constInfo_.sparseCount);
        outQueue_.FreeTensor(valueULocal);
    }
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::GatherKeyScaleRange(uint32_t bIdx, uint32_t s2Idx,
                                                               uint32_t copyLen,
                                                               const LocalTensor<half> &dst)
{
    uint64_t s2BaseOffset = static_cast<uint64_t>(s2Idx) * s2BaseSize_;
    uint64_t remaining = copyLen;
    uint64_t dstOffset = 0;
    while (remaining > 0) {
        uint64_t blockId = (s2BaseOffset + dstOffset) / blockSize_;
        uint64_t blockOffset = (s2BaseOffset + dstOffset) % blockSize_;
        uint64_t blockRemain = blockSize_ - blockOffset;
        uint64_t copyLenBlk = Min(remaining, blockRemain);
        int32_t physicalBlock = blockTableGm_.GetValue(bIdx * maxBlockNumPerBatch_ + blockId);
        uint64_t gmOffset = static_cast<uint64_t>(physicalBlock) * scaleBlockStride_ + blockOffset;
        AscendC::DataCopyPad(dst[dstOffset], keyScaleGm_[gmOffset],
                             AscendC::DataCopyExtParams{1, static_cast<uint32_t>(copyLenBlk * sizeof(half)), 0, 0, 0},
                             AscendC::DataCopyPadExtParams<half>{false, 0, 0, 0});
        dstOffset += copyLenBlk;
        remaining -= copyLenBlk;
    }
    SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::LoadKeyScaleChunk(const LIMtpC8Common::RunInfo &info,
                                                             const LocalTensor<half> &dst)
{
    GatherKeyScaleRange(static_cast<uint32_t>(info.bIdx), static_cast<uint32_t>(info.s2Idx),
                        static_cast<uint32_t>(info.actualSingleProcessSInnerSize), dst);
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::ProcessVec0(const LIMtpC8Common::RunInfo &info)
{
    if ((GetBlockIdx() & 1U) != 0) {
        return;
    }
    // 把整个 gS1 块的 w * q_scale (actMBaseSize = actS1Size * gSize 个) 折成
    // cube 头归约的 fp16 A 操作数: 每个 half 广播成完整 BLOCK_CUBE 块 (Brcb),
    // 由 cube 的 WeightDmaCopy/LoadWeightToL0a 消费。weights 是 bf16 且本架构
    // 无直接 bf16->half Cast, 因此在 fp32 中相乘后一次性舍入到 fp16。
    // 输入偏移必须含本 gS1 块的行基址 (gS1Idx * mBaseSize 个 [T,H] 元素)——
    // 否则第二组 query 会用到第一组的权重。
    uint32_t foldNum = info.actMBaseSize;
    const int64_t foldGmOffset = info.tensorWeightsOffset +
        static_cast<int64_t>(info.gS1Idx) * constInfo_.mBaseSize;
    LocalTensor<float> bufUb = vec0Buf_.Get<float>();
    LocalTensor<float> scaleFloatUb = bufUb;
    LocalTensor<float> weightFloatUb = bufUb[foldNum];
    LocalTensor<half> scaleHalfUb = bufUb[foldNum * 2].template ReinterpretCast<half>();
    LocalTensor<bfloat16_t> weightBf16Ub = bufUb[foldNum * 2 + foldNum / 2].template ReinterpretCast<bfloat16_t>();
    LocalTensor<half> resHalfUb = bufUb[foldNum * 3].template ReinterpretCast<half>();

    AscendC::DataCopyExtParams copyInParams{1, static_cast<uint32_t>(foldNum * sizeof(half)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padTParams{false, 0, 0, 0};
    AscendC::DataCopyPad(scaleHalfUb, queryScaleGm_[foldGmOffset], copyInParams, padParams);
    AscendC::DataCopyPad(weightBf16Ub, weightsGm[foldGmOffset], copyInParams, padTParams);
    SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);

    AscendC::Cast(scaleFloatUb, scaleHalfUb, RoundMode::CAST_NONE, foldNum);
    AscendC::Cast(weightFloatUb, weightBf16Ub, RoundMode::CAST_NONE, foldNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(scaleFloatUb, scaleFloatUb, weightFloatUb, foldNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(resHalfUb, scaleFloatUb, RoundMode::CAST_RINT, foldNum);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<half> resUb = outQueue_.AllocTensor<half>();
    AscendC::Brcb(resUb, resHalfUb, static_cast<uint8_t>(foldNum / B32_BLOCK_ALIGN_NUM),
                  {1, B32_VEC_REPEAT_STRIDE});
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    const uint64_t weightOffset = MtpC8Workspace::WeightBufferOffset(info.loop, constInfo_.qHeadNum);
    AscendC::DataCopyPad(weightWorkspaceGm_[weightOffset], resUb,
                         AscendC::DataCopyExtParams{1, static_cast<uint32_t>(foldNum * BLOCK_CUBE * sizeof(half)),
                                                    0, 0, 0});
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    outQueue_.FreeTensor(resUb);
}

#ifdef HISPARSE_QLIH_ARCH22_KERNEL
// Use three disjoint 4 KiB lanes of the existing 32 KiB sort workspace.
// Leave both the full-precision TopK input and its long-index tags intact.
__aicore__ inline void PublishQlihScoreKeys(const GlobalTensor<uint16_t> &dst,
                                           const LocalTensor<float> &scores,
                                           const LocalTensor<float> &sortScratch, uint32_t count)
{
    constexpr uint32_t TILE = MtpC8Workspace::S2_BASE_SIZE;
    static_assert(3U * TILE * sizeof(int16_t) <= 4U * BASE_TOPK * sizeof(float));
    LocalTensor<int16_t> bits = sortScratch.ReinterpretCast<int16_t>();
    LocalTensor<int16_t> mask = bits[TILE];
    LocalTensor<int16_t> tmp = bits[2U * TILE];
    Cast(bits.ReinterpretCast<bfloat16_t>(), scores, RoundMode::CAST_ROUND, count);
    PipeBarrier<PIPE_V>();

    // Match A5 Bf16ToSortable. The sign of ~(x - n) & (x - n - 1)
    // selects x == n. Replace 0x7fc0 with 0xffff so its key becomes zero.
    Adds(mask, bits, static_cast<int16_t>(-0x7fc0), count);
    Adds(tmp, bits, static_cast<int16_t>(-0x7fc1), count);
    PipeBarrier<PIPE_V>();
    Not(mask, mask, count);
    PipeBarrier<PIPE_V>();
    And(mask, mask, tmp, count);
    PipeBarrier<PIPE_V>();
    ShiftRight(mask, mask, static_cast<int16_t>(15), count);
    PipeBarrier<PIPE_V>();
    Or(bits, bits, mask, count);
    PipeBarrier<PIPE_V>();

    // Negative values flip all bits and nonnegative values flip only
    // the sign bit. Use (a | b) & ~(a & b) for XOR on arch22.
    ShiftRight(mask, bits, static_cast<int16_t>(15), count);
    Duplicate(tmp, static_cast<int16_t>(-32768), count);
    PipeBarrier<PIPE_V>();
    Or(mask, mask, tmp, count);
    PipeBarrier<PIPE_V>();
    Or(tmp, bits, mask, count);
    PipeBarrier<PIPE_V>();
    And(mask, bits, mask, count);
    PipeBarrier<PIPE_V>();
    Not(mask, mask, count);
    PipeBarrier<PIPE_V>();
    And(bits, tmp, mask, count);
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    LIMtpC8ServiceVec::CopyOut(dst, bits.ReinterpretCast<uint16_t>(), count);
    // DataCopyPad publishes just the causal tail. Sort immediately reuses UB.
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
}
#endif

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::ProcessVec(const LIMtpC8Common::RunInfo &info)
{
    int32_t cuBaseS1Idx = info.gS1Idx * s1BaseSize_;
    int32_t cuBaseS2Idx = info.s2Idx * s2BaseSize_;

    // C8 两段mma后 mm1Res 已是最终 fp32 分数行 [s1, s2], 每核 [s1BaseSize, s2BaseSize]
    // 偶数循环 -> 0  奇数循环 -> s1BaseSize*s2BaseSize
    int64_t mmGmOffset = (info.loop % 2) * (s1BaseSize_ * s2BaseSize_);

    PipeBarrier<PIPE_V>();
    // cuS1BeginIdxPerAiv: 每个AIV的S1起始偏移
    int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
    int32_t cuS1ProcNum =
        cuS1BeginIdxPerAiv + s1BaseSize_ > info.actS1Size ? info.actS1Size % s1BaseSize_ : s1BaseSize_;
    // cuS1ProcNumPerAiv: 每个AIv的S1计算量
    int32_t cuS1ProcNumPerAiv = blockId_ % 2 == 0 ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
    cuS1BeginIdxPerAiv += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);

    // 基本块基地址偏移奇数核加一个S1地址偏移
    mmGmOffset += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * s2BaseSize_;

    // 非首个基本块, M(S1)轴发生切换需要初始化
    if (info.loop != 0 && info.s2Idx == 0) {
        // globalTopkUb_ value,index=-inf,-1
        InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * BASE_TOPK * 2);
        blockS2StartIdx_ = 0;
    } else if (info.loop == 0) {
        blockS2StartIdx_ = info.s2Idx;
    }
    // Each successive route sees one more key in the request.
    int32_t cuRealAcSeq = info.actS2Size - (info.actS1Size - cuS1BeginIdxPerAiv);
    int32_t sharedS2Len = cuBaseS2Idx + s2BaseSize_ >= info.actS2Size
                              ? info.actS2Size - cuBaseS2Idx
                              : s2BaseSize_;
    LocalTensor<int32_t> payloadLocal = payloadBuf_.Get<int32_t>();
    const int32_t requestState = requestStateGm.GetValue(info.bIdx);
    const bool contiguousCache = UsesContiguousCache(requestState);
    const bool packedSlots = contiguousCache || UsesMixedCache(requestState);
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
    const bool mixedSteady = requestState == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY;
#endif
    const int32_t offloadStart = contiguousCache ? offloadStartsGm.GetValue(info.bIdx) : 0;
    const int32_t offloadEnd = contiguousCache ? offloadStart + offloadLengthsGm.GetValue(info.bIdx) : 0;
    const bool hasLongIndexTag = packedSlots && info.actS2Size > EXACT_PACKED_SOURCE_TOKENS;
    if (sharedS2Len > 0) {
        PrepareChunkPayload(payloadLocal, info.bIdx, cuBaseS2Idx,
                            sharedS2Len, s2BaseSize_, requestState, offloadStart, offloadEnd);
    }
    LocalTensor<float> reduceOutBuff = reduceOutBuf_.Get<float>();
    // C8: 本 chunk 的 k_scale 按 block_table 逐块 gather 成 half 再转 fp32,
    // 该 chunk 内所有 s1 行复用
    LocalTensor<half> keyScaleHalfUb = keyScaleBuf_.Get<half>();
    LocalTensor<float> keyScaleFloatUb =
        keyScaleBuf_.Get<half>()[s2BaseSize_].template ReinterpretCast<float>();
    // The next tile's DMA reuses this UB across calls. Order it after the
    // previous tile's vector reads before queuing either scale or score loads.
    SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    LoadKeyScaleChunk(info, keyScaleHalfUb);
    AscendC::Cast(keyScaleFloatUb, keyScaleHalfUb, RoundMode::CAST_NONE,
                  info.actualSingleProcessSInnerSizeAlign);
    AscendC::PipeBarrier<PIPE_V>();
    // LD输出S1方向偏移，保证2个Vector输出的内容连续
    uint32_t ldS1Offset = (blockId_ % 2 == 0) ? s1BaseSize_ / 2 - cuS1ProcNumPerAiv : 0;
    // Each AIV has at most two routes per tile and a raw-score buffer for each.
    static_assert(MtpC8Workspace::S1_BASE_SIZE <= 4,
                  "Deferred score writes require one raw-score buffer per AIV route");
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
    bool scoreWritePending = false;
#endif
    for (int innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; innerS1Idx++) {
        ++cuRealAcSeq;
        int32_t cuS2Len = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : s2BaseSize_;
        int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
        if (cuRealAcSeq > 0 && cuS2Len > 0) {
            int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, s2BaseSize_) * s2BaseSize_;
            const uint32_t scoreBufferIndex =
                static_cast<uint32_t>(innerS1Idx) & 1U;
            LocalTensor<float> reduceOutInner =
                reduceOutBuff[s2BaseSize_ * (2U + scoreBufferIndex)];
            PipeBarrier<PIPE_V>();
            // C8: cube 已完成反量化+头归约, mm1ResGm 存本 chunk 的最终 fp32 分数行
            // (两段mma流程), 向量侧只剩乘 k_scale 后进 sort/topk
            AscendC::DataCopyExtParams scoreCopyParams{1, static_cast<uint32_t>(cuS2Len * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> scorePadParams{false, 0, 0, 0};
            if (innerS1Idx != 0) {
                SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            }
            AscendC::DataCopyPad(reduceOutInner, mm1ResGm[mmGmOffset + innerS1Idx * s2BaseSize_],
                                 scoreCopyParams, scorePadParams);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            AscendC::Mul(reduceOutInner, reduceOutInner, keyScaleFloatUb, cuS2Len);
            AscendC::PipeBarrier<PIPE_V>();

            bool isS2End = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq;

            // Materialize the TopK input before publishing the immutable raw
            // score.  The following sort uses this disjoint first block while
            // MTE3 drains one of the two raw-score blocks.
            LocalTensor<float> sortScoreUb = reduceOutBuff;
            PipeBarrier<PIPE_V>();
            Duplicate(sortScoreUb.template ReinterpretCast<int32_t>(), LIMtpC8ServiceVec::NEG_INF, cuS2LenVecAlign);
            PipeBarrier<PIPE_V>();
            Adds(sortScoreUb, reduceOutInner, 0.0f, cuS2Len);
            PipeBarrier<PIPE_V>();
            // Standard (-3) payloads keep the complete source ID directly.
            // Tagging their float score would overwrite its low bits and can
            // perturb the order of otherwise-close TopK scores.  Packed
            // offload payloads alone need the score-side high source bits.
            if (hasLongIndexTag) {
                TagLongIndex(sortScoreUb, cuBaseS2Idx, cuS2Len);
            }

#ifndef HISPARSE_QLIH_ARCH22_KERNEL
            // Raw scores are consumed only by offload eviction.  Avoid the
            // full L-float GM write for state=-3.
            const uint64_t routeIndex =
                static_cast<uint64_t>(info.indiceOutOffset) /
                    static_cast<uint64_t>(constInfo_.sparseCount) +
                static_cast<uint32_t>(cuS1Idx);
            const int32_t scratchStart = mixedSteady ? cuBaseS2Idx : Max(cuBaseS2Idx, offloadStart);
            const int32_t scratchEnd = mixedSteady ? cuBaseS2Idx + cuS2Len : Min(cuBaseS2Idx + cuS2Len, offloadEnd);
            if ((requestState == HisparseLIMQuantConfig::REQUEST_STATE_STEADY || mixedSteady) && scratchStart < scratchEnd) {
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                LIMtpC8ServiceVec::CopyOut(
                    scoreScratchGm[static_cast<uint64_t>(routeIndex) * scoreStride_ +
                                   static_cast<uint32_t>(scratchStart)],
                    reduceOutInner[scratchStart - cuBaseS2Idx], scratchEnd - scratchStart);
                scoreWritePending = true;
            }
#endif
            LocalTensor<float> tmpSortBuf = outQueue_.AllocTensor<float>();
#ifdef HISPARSE_QLIH_ARCH22_KERNEL
            // FE indexes [batch, 4, sourceCapacity], even for ragged TND
            // rows and initial fill. Copy before Sort borrows tmpSortBuf.
            constexpr uint32_t SCORE_ROUTES = 4U;
            if (static_cast<uint32_t>(cuS1Idx) < SCORE_ROUTES) {
                const uint64_t row = static_cast<uint64_t>(info.bIdx) * SCORE_ROUTES + cuS1Idx;
                PublishQlihScoreKeys(scoreKeysGm_[row * cacheSlotsSize_ + cuBaseS2Idx],
                                     reduceOutInner, tmpSortBuf, static_cast<uint32_t>(cuS2Len));
            }
#endif
            if (info.actS1Size > 4) {
                // info.actS1Size > 4 则单个vector核内处理的 s1>2，缓存方案无法处理
                // The in-place SortAll overload consumes [score, source-id].
                // Q<=4 passes payloadLocal to Sort directly; materialize the
                // same source IDs in the second half for the Q=5..7 path.
                DataCopy(
                    reduceOutBuff[cuS2LenVecAlign]
                        .template ReinterpretCast<int32_t>(),
                    payloadLocal, cuS2LenVecAlign);
                PipeBarrier<PIPE_V>();
                LIMtpC8ServiceVec::SortAll(reduceOutBuff, tmpSortBuf,
                                      cuS2LenVecAlign); //  cuS2LenVecAlign <= s2BaseSize_, fill -inf
                PipeBarrier<PIPE_V>();
                LIMtpC8ServiceVec::MergeSortExistingFirst(
                    globalTopkUb_[innerS1Idx * BASE_TOPK * 2], BASE_TOPK, reduceOutBuff,
                    cuS2LenVecAlign, tmpSortBuf);
            } else {
                int64_t globalTopkUbCacheIdx = (info.s2Idx - blockS2StartIdx_) % sortCacheDepth_;
                Sort<float, true>(
                    SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2 + globalTopkUbCacheIdx * s2BaseSize_ * 2],
                    reduceOutBuff, payloadLocal.template ReinterpretCast<uint32_t>(), tmpSortBuf,
                    cuS2LenVecAlign / 32);
                // 缓存满 sortCacheDepth_ 块或者S2结束, 需要进行精排
                if (globalTopkUbCacheIdx == sortCacheDepth_ - 1 || isS2End || info.isAllLoopEnd) {
                    LocalTensor<float> tt = SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2];
                    // 首组块直接精排覆盖到globalTopkUb_ (深度1时每chunk都走此形态)
                    if (info.s2Idx - blockS2StartIdx_ < sortCacheDepth_) {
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

            PipeBarrier<PIPE_V>();
            outQueue_.FreeTensor(tmpSortBuf);

            bool needCopyOutGm = blockS2StartIdx_ == 0 && isS2End;

            // 中间结果保存
            bool needCopyWsGm = info.isAllLoopEnd || isS2End;

            if (needCopyOutGm) {
                if (!constInfo_.returnValue) {
                    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                    LocalTensor<float> valueULocal = outQueue_.AllocTensor<float>();
                    if (packedSlots) {
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
                        if (requestState == HisparseLIMQuantConfig::REQUEST_STATE_STEADY || mixedSteady) {
                            valueULocal.SetValue(
                                0U, globalTopkUb_[innerS1Idx * BASE_TOPK * 2]
                                        .GetValue((BASE_TOPK - 1U) * 2U));
                            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                            DataCopyPad(
                                thresholdScratchGm[
                                    (static_cast<uint64_t>(info.indiceOutOffset) / BASE_TOPK +
                                     static_cast<uint32_t>(cuS1Idx)) * MTP_THRESHOLD_STRIDE],
                                valueULocal, {1, static_cast<uint16_t>(sizeof(float)), 0, 0});
                            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                        }
#endif
                        SortTopkBySlotIndex(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], valueULocal,
                                            hasLongIndexTag, LIMtpC8Common::Min<uint32_t>(cuRealAcSeq, BASE_TOPK));
                    }
                    LocalTensor<int32_t> slotLocal = valueULocal.template ReinterpretCast<int32_t>();
                    LocalTensor<int32_t> indexLocal = valueULocal.template ReinterpretCast<int32_t>()[BASE_TOPK];
                    LocalTensor<int32_t> scratchLocal = valueULocal.template ReinterpretCast<int32_t>()[BASE_TOPK * 2];
                    int64_t outputOffset = info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount;
                    DecodeTopkHitMiss(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], indexLocal,
                                      slotLocal, scratchLocal, outputOffset,
                                      hasLongIndexTag,
                                      info.bIdx, static_cast<uint32_t>(cuS1Idx),
                                      info.actS1Size, cuRealAcSeq);
                    InitSortOutBuf(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], BASE_TOPK * 2);
                    outQueue_.EnQue<float>(valueULocal);
                    valueULocal = outQueue_.DeQue<float>();
                    LocalTensor<int32_t> idxULocal1 = valueULocal.template ReinterpretCast<int32_t>()[BASE_TOPK];
                    LIMtpC8ServiceVec::CopyOut(indiceOutGm[outputOffset], idxULocal1, constInfo_.sparseCount);
                    outQueue_.FreeTensor(valueULocal);
                } else if constexpr (std::is_same_v<K_T, half> || std::is_same_v<K_T, bfloat16_t>) {
                    // C8 (K_T=int8) 恒走 returnValue=false 分支; Cast float->int8
                    // 本架构不支持, 该死分支按类型直接裁剪
                    LocalTensor<float> outValueUb = outQueue_.AllocTensor<float>();
                    LocalTensor<uint32_t> outIdxUb = outValueUb[BASE_TOPK].template ReinterpretCast<uint32_t>();
                    Extract(outValueUb, outIdxUb, globalTopkUb_[innerS1Idx * BASE_TOPK * 2], (BASE_TOPK / 32));
                    PipeBarrier<PIPE_V>();
                    LocalTensor<K_T> valueULocal1 = outValueUb.template ReinterpretCast<K_T>();
                    Cast(valueULocal1, outValueUb, RoundMode::CAST_ROUND, constInfo_.sparseCount);
                    PipeBarrier<PIPE_V>();
                    outQueue_.EnQue<float>(outValueUb);
                    outValueUb = outQueue_.DeQue<float>();
                    LocalTensor<int32_t> idxULocal1 = outValueUb[BASE_TOPK].template ReinterpretCast<int32_t>();
                    LIMtpC8ServiceVec::CopyOut(indiceOutGm[info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount],
                                        idxULocal1, constInfo_.sparseCount);
                    LIMtpC8ServiceVec::CopyOut(valueOutGm[info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount],
                                        valueULocal1, constInfo_.sparseCount);
                    outQueue_.FreeTensor(outValueUb);
                }
            } else if (needCopyWsGm) {
                // vec1Res Gm = [aic, s1BaseSize_, 2, 2, topkOut_] float32
                // vec1Param Gm = [aic, s1BaseSize_, 2, 16] int64
                //     16 = [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, S1ProcNum, ......]

                int64_t wsOffset = (blockId_ / 2) * s1BaseSize_ * 2 * 2 * BASE_TOPK +       // 2个AIV共同地址偏移
                                   (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * 2 * BASE_TOPK + // 每个AIV的地址偏移，S1方向
                                   (ldS1Offset + innerS1Idx) * 2 * 2 * BASE_TOPK;
                int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +       // 2个AIV共同地址偏移
                                       (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_ + // 每个AIV的地址偏移，S1方向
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
                tmpiBuff.SetValue(9, static_cast<int64_t>(info.actS1Size));
                tmpiBuff.SetValue(10, static_cast<int64_t>(hasLongIndexTag));
                // 写入头尾判断
                // [head, tail]
                // head: 与前面规约，与前后规约
                // tail: 与后面规约
                bool isTailReduce = blockS2StartIdx_ == 0; // 一定是isLastTile
                // WS偏移规则 blockS2StartIdx_ != 0
                // 跟前面块做规约 写到0偏移 不用做计算 blockS2StartIdx_ == 0 and !isS2End
                // 跟后面块做规约 写到1偏移  需要 + s1BaseSize_, BASE_TOPK*2
                if (isTailReduce) { // S2不是最后结束的数据就需要往后做规约，放入第二块ws
                    wsInfoOffset += paramNum_;
                    wsOffset += 2 * BASE_TOPK;
                }
                SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                LIMtpC8ServiceVec::CopyOut(vec1ParamGm[wsInfoOffset], tmpiBuff, 16);
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                LIMtpC8ServiceVec::CopyOut(vec1ResGm[wsOffset], globalTopkUb_[innerS1Idx * BASE_TOPK * 2], 2 * BASE_TOPK);
                SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
        } else if (cuRealAcSeq <= 0) {
            CleanInvalidOutput(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount);
        }
    }

#ifndef HISPARSE_QLIH_ARCH22_KERNEL
    // Drain after TopK so the next tile can reuse both buffers and the
    // subsequent cross-core eviction stage can read the published scores.
    if (scoreWritePending) {
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }
#endif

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
        if (invalidS1Num2 > 0 && isS1LoopEnd && blockS2StartIdx_ == 0) {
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
}

template <typename LIT>
__aicore__ inline void LIVectorMtpC8<LIT>::ProcessLD()
{
    int32_t curCubeId = blockId_ / 2;
    int32_t tmpCubeId = curCubeId;

    int64_t s2ActSeq;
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
    int64_t routeCount = 0;

    LocalTensor<float> curValueIdxUb = ldToBeMrgBuf_.Get<float>();
    LocalTensor<float> tmpUb = ldTmpBuf_.Get<float>();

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

        // 获取下一个核规约信息（设计上末核必置 isS2End；越界防御先于自增）
        if (tmpCubeId + 1 >= static_cast<int32_t>(GetBlockNum())) {
            break;
        }
        tmpCubeId++;
        wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
        needFd = vec1ParamGm.GetValue(wsInfoOffset);
        s2ActSeq = vec1ParamGm.GetValue(wsInfoOffset + 1);
        isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        s1Idx = vec1ParamGm.GetValue(wsInfoOffset + 6);
        outOffset = vec1ParamGm.GetValue(wsInfoOffset + 8);
        bIdx = vec1ParamGm.GetValue(wsInfoOffset + 5) /
               static_cast<int64_t>(constInfo_.kHeadNum);
        routeCount = vec1ParamGm.GetValue(wsInfoOffset + 9);
        const bool hasLongIndexTag = vec1ParamGm.GetValue(wsInfoOffset + 10) != 0;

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
            // 越界防御先于自增（设计上末核必置 isS2End）
            if (tmpCubeId + 1 >= static_cast<int32_t>(GetBlockNum())) {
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
        LocalTensor<float> outValueUb = ldOutValueBuf_.Get<float>();
        LocalTensor<uint32_t> outIdxUb = ldOutIdxBuf_.Get<uint32_t>();
        if (!constInfo_.returnValue) {
            const int32_t requestState = requestStateGm.GetValue(bIdx);
#ifndef HISPARSE_QLIH_ARCH22_KERNEL
            if (requestState == HisparseLIMQuantConfig::REQUEST_STATE_STEADY ||
                requestState == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY) {
                SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                // The final LD owner may differ from the later eviction owner.
                // Publish through DMA before the following outer SyncAll.
                outValueUb.SetValue(
                    0U, curValueIdxUb.GetValue((BASE_TOPK - 1U) * 2U));
                SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(
                    thresholdScratchGm[
                        (static_cast<uint64_t>(outOffset) / BASE_TOPK) *
                        MTP_THRESHOLD_STRIDE],
                    outValueUb,
                    {1, static_cast<uint16_t>(sizeof(float)), 0, 0});
                SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
#endif
            if (requestState != HisparseLIMQuantConfig::REQUEST_STATE_NON_OFFLOAD) {
                SortTopkBySlotIndex(curValueIdxUb, tmpUb, hasLongIndexTag,
                                    LIMtpC8Common::Min<uint32_t>(s2ActSeq, BASE_TOPK));
            }
            LocalTensor<int32_t> idxULocal1 = outIdxUb.template ReinterpretCast<int32_t>();
            DecodeTopkHitMiss(curValueIdxUb, idxULocal1,
                              outValueUb.template ReinterpretCast<int32_t>(),
                              tmpUb.template ReinterpretCast<int32_t>(), outOffset,
                              hasLongIndexTag,
                              static_cast<uint32_t>(bIdx),
                              static_cast<uint32_t>(s1Idx),
                              static_cast<uint32_t>(routeCount), s2ActSeq);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(indiceOutGm[outOffset], idxULocal1,
                        {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        } else if constexpr (std::is_same_v<K_T, half> || std::is_same_v<K_T, bfloat16_t>) {
            // 同 ProcessVec: C8 下裁剪 float->int8 的 returnValue 死分支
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
} // namespace LIMtpC8Kernel
#endif
