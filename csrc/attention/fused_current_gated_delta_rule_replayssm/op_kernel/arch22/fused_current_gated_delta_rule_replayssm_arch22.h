/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_ARCH22_H
#define FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_ARCH22_H

#include "kernel_operator.h"
#include "../fused_current_gated_delta_rule_replayssm_tiling_data.h"

namespace FusedCurrentGatedDeltaRuleReplayssm {

using namespace AscendC;

constexpr uint32_t FUSED_TOKEN_CHUNK = 4;
constexpr uint32_t FUSED_META_CHUNK = 32;
constexpr uint32_t BF16_PER_BLOCK = 16;
constexpr uint32_t FP16_PER_BLOCK = 16;
constexpr uint32_t FP32_PER_BLOCK = 8;
constexpr uint32_t INT32_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LEN = 64;
constexpr uint32_t MAX_REPEAT_TIME = 255;
constexpr uint32_t UB_ALIGN_BYTES = 256;
constexpr uint32_t BLOCK_ALIGN_BYTES = 32;

struct FusedInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR beta;
    GM_ADDR state;
    GM_ADDR dWindow;
    GM_ADDR kWindow;
    GM_ADDR decayWindow;
    GM_ADDR actualSeqLengths;
    GM_ADDR ssmStateIndices;
    GM_ADDR bufStateIndices;
    GM_ADDR prevAcceptedTokens;
    GM_ADDR prevBank;
    GM_ADDR g;
    GM_ADDR gk;
    GM_ADDR a;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR out;
    GM_ADDR stateOut;
    GM_ADDR dWindowOut;
    GM_ADDR kWindowOut;
    GM_ADDR decayWindowOut;
};

struct FusedTaskDesc {
    uint32_t batchIdx{0};
    uint32_t headIdx{0};
    uint32_t kHeadIdx{0};
    uint32_t vStart{0};
    uint32_t curV{0};
    uint32_t seq0{0};
    uint32_t curSeq{0};
    uint32_t prevAcc{0};
    uint32_t pBank{0};
    uint32_t cBank{0};
    uint64_t slot{0};
    uint64_t bufSlot{0};
    bool valid{false};
    bool invalidWithOut{false};
    bool writeK{false};
    bool writeDecay{false};
    bool loadK{true};
};

template <typename StateType, bool STATE_FP32, bool FAST_GDN_FUSED = false>
class FusedReplaySSMArch22 {
public:
    __aicore__ inline explicit FusedReplaySSMArch22(const FusedCurrentGatedDeltaRuleReplayssmTilingData *tilingData)
        : td_(tilingData)
    {
        B_ = td_->b;
        T_ = td_->t;
        NK_ = td_->nk;
        realK_ = FAST_GDN_FUSED ? 128U : td_->dk;
        NV_ = td_->nv;
        realV_ = td_->dv;
        sBlockNum_ = td_->sBlockNum;
        bufSlots_ = td_->bufSlots;
        headRatio_ = NV_ / NK_;
        windowLen_ = td_->windowLen;
        vStep_ = td_->vStep;
        numVTiles_ = td_->numVTiles;
        totalTasks_ = td_->totalTasks;
        workMatElems_ = td_->workMatElems;
        stateBufNum_ = (td_->stateBufNum >= 2U) ? 2U : 1U;
        dotRowChunk_ = (td_->dotRowChunk >= 64U) ? 64U : 32U;
        scale_ = td_->scale;
        hasG_ = FAST_GDN_FUSED ? false : (td_->hasG == 1U);
        hasGk_ = FAST_GDN_FUSED ? false : (td_->hasGk == 1U);
        useQkL2Norm_ = FAST_GDN_FUSED ? true : (td_->useQkL2Norm == 1U);
        useGateInKernel_ = FAST_GDN_FUSED ? true : (td_->useGateInKernel == 1U);
        useBetaSigmoid_ = FAST_GDN_FUSED ? true : (td_->useBetaSigmoid == 1U);
        dtBiasFp32_ = (td_->dtBiasFp32 == 1U);
        decayMode_ = FAST_GDN_FUSED ? FUSED_DECAY_MODE_SCALAR : td_->decayMode;
        stateStride0_ = td_->stateStride0;
        stateStride1_ = td_->stateStride1;
        qStride0_ = td_->qStride0;
        kStride0_ = td_->kStride0;
        vStride0_ = td_->vStride0;
        betaStride0_ = td_->betaStride0;
        aStride0_ = td_->aStride0;
        alignNv_ = CeilU32(NV_, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        alignK_ = FAST_GDN_FUSED ? 128U : (CeilU32(realK_, BF16_PER_BLOCK) * BF16_PER_BLOCK);
        alignVStep_ = CeilU32(vStep_, BF16_PER_BLOCK) * BF16_PER_BLOCK;
    }

    __aicore__ inline void Init(const FusedInitParams &params, TPipe *pipe)
    {
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();
        pipe_ = pipe;

        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.query));
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.key));
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.value));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.beta));
        stateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateType *>(params.state));
        dWindowGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(params.dWindow));
        kWindowGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(params.kWindow));
        decayWindowGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.decayWindow));
        seqLenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.actualSeqLengths));
        stateIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ssmStateIndices));
        bufIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.bufStateIndices));
        prevAccGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.prevAcceptedTokens));
        prevBankGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.prevBank));
        if constexpr (!FAST_GDN_FUSED) {
            if (hasG_) {
                gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.g));
            }
            if (hasGk_) {
                gkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.gk));
            }
        }
        if (FAST_GDN_FUSED || useGateInKernel_) {
            aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.a));
            aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.aLog));
            if (dtBiasFp32_) {
                dtBiasFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.dtBias));
            } else {
                dtBiasBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.dtBias));
            }
        }

        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.out));
        stateOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateType *>(params.stateOut));
        dWindowOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(params.dWindowOut));
        kWindowOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(params.kWindowOut));
        decayWindowOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params.decayWindowOut));

        InitLocalBuffers();
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= blockNum_) {
            ReleaseEventIDs();
            return;
        }
        const uint32_t baseTasks = totalTasks_ / blockNum_;
        const uint32_t remTasks = totalTasks_ % blockNum_;
        const uint32_t taskCount = baseTasks + (blockIdx_ < remTasks ? 1U : 0U);
        if (taskCount == 0U) {
            ReleaseEventIDs();
            return;
        }
        const uint32_t taskStart = blockIdx_ * baseTasks + MinU32(blockIdx_, remTasks);
        const uint32_t taskEnd = taskStart + taskCount;

        if (FAST_GDN_FUSED || useGateInKernel_) {
            InitGateConstants();
        }

        // Prefix sum seq0 up to first batch owned by this core without GM scalar reads.
        const uint32_t firstBatch = (taskStart / numVTiles_) / NV_;
        trackedBatch_ = 0U;
        trackedSeq0_ = 0U;
        metaLoaded_ = false;
        metaChunkStart_ = 0U;
        prevPrefetchValid_ = false;
        prevPrefetchBatch_ = 0U;
        prevPrefetchKHead_ = 0U;
        hasPendingSmallOutMte3_ = false;
        for (uint32_t p = 0U; p < 2U; ++p) {
            slotHasMte2S_[p] = false;
            slotHasPendingV_[p] = false;
            slotHasPendingS_[p] = false;
            slotHasPendingStateMte3_[p] = false;
            slotHasPendingStateMte3V_[p] = false;
        }

        while (trackedBatch_ < firstBatch) {
            int32_t sl = GetSeqLen(trackedBatch_);
            if (sl > 0) {
                const uint32_t slU = static_cast<uint32_t>(sl);
                trackedSeq0_ = (slU >= T_ - trackedSeq0_) ? T_ : (trackedSeq0_ + slU);
            }
            trackedBatch_++;
        }

        // Single unified task loop (zero duplicate ComputeTask code generation, uniform initial prefetch across cores).
        const bool db = (stateBufNum_ == 2U);
        FusedTaskDesc curDesc = BuildTaskDesc(taskStart);
        uint32_t curSlot = 0U;
        if (curDesc.valid) {
            PrefetchTask(curDesc, 0U);
        }
        for (uint32_t t = taskStart; t < taskEnd; ++t) {
            FusedTaskDesc nextDesc{};
            const uint32_t nextSlot = db ? (1U - curSlot) : 0U;
            const bool hasNext = (t + 1U < taskEnd);
            if (db && hasNext) {
                nextDesc = BuildTaskDesc(t + 1U);
                if (nextDesc.valid) {
                    PrefetchTask(nextDesc, nextSlot);
                }
            }
            if (curDesc.valid) {
                ComputeTask(curDesc, curSlot);
            } else if (curDesc.invalidWithOut) {
                ProcessInvalidTask(curDesc);
            }
            if (!db && hasNext) {
                nextDesc = BuildTaskDesc(t + 1U);
                if (nextDesc.valid) {
                    PrefetchTask(nextDesc, 0U);
                }
            }
            curDesc = nextDesc;
            curSlot = nextSlot;
        }

        // Drain every armed hardware event before kernel exit so Set/Wait counts match 1:1.
        if (hasPendingSmallOutMte3_) {
            WaitFlag<HardEvent::MTE3_V>(evtSmallOutMte3V_);
            hasPendingSmallOutMte3_ = false;
        }
        for (uint32_t p = 0U; p < 2U; ++p) {
            if (slotHasPendingStateMte3_[p]) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2_[p]);
                slotHasPendingStateMte3_[p] = false;
            }
            if (slotHasPendingStateMte3V_[p]) {
                WaitFlag<HardEvent::MTE3_V>(evtMte3V_[p]);
                slotHasPendingStateMte3V_[p] = false;
            }
            if (slotHasPendingV_[p]) {
                WaitFlag<HardEvent::V_MTE2>(evtVMte2_[p]);
                slotHasPendingV_[p] = false;
            }
            if (slotHasPendingS_[p]) {
                WaitFlag<HardEvent::S_MTE2>(evtSMte2_[p]);
                slotHasPendingS_[p] = false;
            }
        }
        ReleaseEventIDs();
    }

private:
    __aicore__ inline static uint32_t CeilU32(uint32_t x, uint32_t y)
    {
        return x / y + static_cast<uint32_t>(x % y != 0U);
    }

    __aicore__ inline static uint32_t MinU32(uint32_t x, uint32_t y)
    {
        return x < y ? x : y;
    }

    __aicore__ inline static uint32_t AlignBytes(uint32_t x)
    {
        return CeilU32(x, UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
    }

    __aicore__ inline static uint32_t AlignBlock(uint32_t x)
    {
        return CeilU32(x, BLOCK_ALIGN_BYTES) * BLOCK_ALIGN_BYTES;
    }

    __aicore__ inline static uint32_t AlignPhase512(uint32_t x, uint32_t phase256)
    {
        x = AlignBytes(x);
        if ((x & 511U) != phase256) {
            x += UB_ALIGN_BYTES;
        }
        return x;
    }

    __aicore__ inline void InitGateConstants()
    {
        const uint32_t alignNvFp32 = CeilU32(NV_, FP32_PER_BLOCK) * FP32_PER_BLOCK;
        DataCopyExtParams aLogParams{1, static_cast<uint32_t>(static_cast<uint64_t>(NV_) * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> aLogPad{true, 0, static_cast<uint8_t>(alignNvFp32 - NV_), 0.0f};
        DataCopyPad(aLogUb_, aLogGm_, aLogParams, aLogPad);
        if (dtBiasFp32_) {
            DataCopyPad(dtBiasUb_, dtBiasFp32Gm_, aLogParams, aLogPad);
        } else {
            DataCopyExtParams dtParams{1, static_cast<uint32_t>(static_cast<uint64_t>(NV_) * sizeof(bfloat16_t)), 0, 0,
                                       0};
            DataCopyPadExtParams<bfloat16_t> dtPad{true, 0, static_cast<uint8_t>(alignNv_ - NV_), 0};
            DataCopyPad(dtBiasBf16Ub_, dtBiasBf16Gm_, dtParams, dtPad);
        }
        SetFlag<HardEvent::MTE2_V>(evtChunkMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evtChunkMte2V_);
        Exp(aLogUb_, aLogUb_, alignNvFp32);
        if (!dtBiasFp32_) {
            Cast(dtBiasUb_, dtBiasBf16Ub_, RoundMode::CAST_NONE, alignNv_);
        }
        PipeBarrier<PIPE_V>();
        Muls(aLogUb_, aLogUb_, -1.0f, alignNvFp32);
        SetFlag<HardEvent::V_S>(evtVS_);
        WaitFlag<HardEvent::V_S>(evtVS_);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        pipe_->InitBuffer(tmpBuf_, td_->ubTmpBytes);
        uint32_t offset = 0U;

        // 1. Metadata arrays (5 * 32 * 4 = 640 B)
        offset = AlignBytes(offset);
        seqLenUb_ = tmpBuf_.GetWithOffset<int32_t>(FUSED_META_CHUNK, offset);
        offset += FUSED_META_CHUNK * sizeof(int32_t);
        stateIdxUb_ = tmpBuf_.GetWithOffset<int32_t>(FUSED_META_CHUNK, offset);
        offset += FUSED_META_CHUNK * sizeof(int32_t);
        bufIdxUb_ = tmpBuf_.GetWithOffset<int32_t>(FUSED_META_CHUNK, offset);
        offset += FUSED_META_CHUNK * sizeof(int32_t);
        prevAccUb_ = tmpBuf_.GetWithOffset<int32_t>(FUSED_META_CHUNK, offset);
        offset += FUSED_META_CHUNK * sizeof(int32_t);
        prevBankUb_ = tmpBuf_.GetWithOffset<int32_t>(FUSED_META_CHUNK, offset);
        offset += FUSED_META_CHUNK * sizeof(int32_t);
        if (useGateInKernel_) {
            offset = AlignBlock(offset);
            aLogUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
            offset += alignNv_ * sizeof(float);

            offset = AlignBlock(offset);
            dtBiasUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
            offset += alignNv_ * sizeof(float);

            if (!dtBiasFp32_) {
                offset = AlignBlock(offset);
                dtBiasBf16Ub_ = tmpBuf_.GetWithOffset<bfloat16_t>(alignNv_, offset);
                offset += alignNv_ * sizeof(bfloat16_t);
            }
        }

        // 2. Ping-pong state buffers (always 512B phase=0 for bank-group disjointness)
        if constexpr (STATE_FP32) {
            for (uint32_t p = 0U; p < stateBufNum_; ++p) {
                offset = AlignPhase512(offset, 0U);
                stateFp32Slot_[p] = tmpBuf_.GetWithOffset<float>(alignVStep_ * alignK_, offset);
                offset += alignVStep_ * alignK_ * sizeof(float);
            }
        } else {
            for (uint32_t p = 0U; p < stateBufNum_; ++p) {
                offset = AlignBytes(offset);
                stateIoSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(alignVStep_ * alignK_, offset);
                offset += alignVStep_ * alignK_ * sizeof(bfloat16_t);
            }
            offset = AlignPhase512(offset, 0U);
            stateFp32WorkUb_ = tmpBuf_.GetWithOffset<float>(alignVStep_ * alignK_, offset);
            offset += alignVStep_ * alignK_ * sizeof(float);
        }

        // 3. Bank-staggered workMatUb_ on 512B phase=256 (dual tmp0/tmp1 + blkTmp)
        offset = AlignPhase512(offset, UB_ALIGN_BYTES);
        workMatUb_ = tmpBuf_.GetWithOffset<float>(workMatElems_, offset);
        offset += workMatElems_ * sizeof(float);

        // 4. Persistent FP32 compute vectors (qUb_/kUb_/prevKUb_/vecTmp1Ub_ on 512B phase=256)
        offset = AlignPhase512(offset, UB_ALIGN_BYTES);
        qUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignK_, offset);
        offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(float);

        offset = AlignPhase512(offset, UB_ALIGN_BYTES);
        kUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignK_, offset);
        offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(float);

        offset = AlignPhase512(offset, UB_ALIGN_BYTES);
        prevKUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignK_, offset);
        offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(float);

        if constexpr (!FAST_GDN_FUSED) {
            if (hasGk_ || decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                offset = AlignPhase512(offset, UB_ALIGN_BYTES);
                vecTmp1Ub_ = tmpBuf_.GetWithOffset<float>(alignK_, offset);
                offset += alignK_ * sizeof(float);

                offset = AlignBytes(offset);
                vecTmp0Ub_ = tmpBuf_.GetWithOffset<float>(alignK_, offset);
                offset += alignK_ * sizeof(float);
            }
        }

        offset = AlignBytes(offset);
        betaUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * BF16_PER_BLOCK, offset);
        offset += FUSED_TOKEN_CHUNK * BF16_PER_BLOCK * sizeof(float);
        if (useGateInKernel_) {
            offset = AlignBytes(offset);
            aUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * BF16_PER_BLOCK, offset);
            offset += FUSED_TOKEN_CHUNK * BF16_PER_BLOCK * sizeof(float);

            offset = AlignBytes(offset);
            gTmpUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * BF16_PER_BLOCK, offset);
            offset += FUSED_TOKEN_CHUNK * BF16_PER_BLOCK * sizeof(float);
        }

        offset = AlignBytes(offset);
        vUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignVStep_, offset);
        offset += FUSED_TOKEN_CHUNK * alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        attnChunkUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignVStep_, offset);
        offset += FUSED_TOKEN_CHUNK * alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        projUb_ = tmpBuf_.GetWithOffset<float>(alignVStep_, offset);
        offset += alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        kkDotUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * FP32_PER_BLOCK, offset);
        offset += FUSED_TOKEN_CHUNK * FP32_PER_BLOCK * sizeof(float);

        offset = AlignBytes(offset);
        kqDotUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * FP32_PER_BLOCK, offset);
        offset += FUSED_TOKEN_CHUNK * FP32_PER_BLOCK * sizeof(float);

        // 5. Per-slot MTE2 input staging buffers
        offset = AlignBytes(offset);
        for (uint32_t p = 0U; p < stateBufNum_; ++p) {
            offset = AlignBlock(offset);
            prevUInSlot_[p] = tmpBuf_.GetWithOffset<half>(FUSED_TOKEN_CHUNK * alignVStep_, offset);
            offset += FUSED_TOKEN_CHUNK * alignVStep_ * sizeof(half);

            offset = AlignBlock(offset);
            prevKInSlot_[p] = tmpBuf_.GetWithOffset<half>(FUSED_TOKEN_CHUNK * alignK_, offset);
            offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(half);

            if constexpr (FAST_GDN_FUSED) {
                offset = AlignBlock(offset);
                prevDecInSlot_[p] = tmpBuf_.GetWithOffset<float>(FP32_PER_BLOCK, offset);
                offset += FP32_PER_BLOCK * sizeof(float);
            } else if (decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                offset = AlignBlock(offset);
                prevDecInSlot_[p] = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignK_, offset);
                offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(float);
            } else if (decayMode_ == FUSED_DECAY_MODE_SCALAR) {
                offset = AlignBlock(offset);
                prevDecInSlot_[p] = tmpBuf_.GetWithOffset<float>(FP32_PER_BLOCK, offset);
                offset += FP32_PER_BLOCK * sizeof(float);
            }

            offset = AlignBlock(offset);
            qInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(FUSED_TOKEN_CHUNK * alignK_, offset);
            offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            kInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(FUSED_TOKEN_CHUNK * alignK_, offset);
            offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            vInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(FUSED_TOKEN_CHUNK * alignVStep_, offset);
            offset += FUSED_TOKEN_CHUNK * alignVStep_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            betaInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(FUSED_TOKEN_CHUNK * BF16_PER_BLOCK, offset);
            offset += FUSED_TOKEN_CHUNK * BF16_PER_BLOCK * sizeof(bfloat16_t);

            if constexpr (!FAST_GDN_FUSED) {
                if (hasG_) {
                    offset = AlignBlock(offset);
                    gInSlot_[p] = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * FP32_PER_BLOCK, offset);
                    offset += FUSED_TOKEN_CHUNK * FP32_PER_BLOCK * sizeof(float);
                }
            }
            if (FAST_GDN_FUSED || useGateInKernel_) {
                offset = AlignBlock(offset);
                aInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(FUSED_TOKEN_CHUNK * BF16_PER_BLOCK, offset);
                offset += FUSED_TOKEN_CHUNK * BF16_PER_BLOCK * sizeof(bfloat16_t);
            }
            if constexpr (!FAST_GDN_FUSED) {
                if (hasGk_) {
                    offset = AlignBlock(offset);
                    gkInSlot_[p] = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignK_, offset);
                    offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(float);
                }
            }
        }

        // 6. Small MTE3 output staging buffers
        offset = AlignBytes(offset);
        offset = AlignBlock(offset);
        outBufUb_ = tmpBuf_.GetWithOffset<bfloat16_t>(FUSED_TOKEN_CHUNK * alignVStep_, offset);
        offset += FUSED_TOKEN_CHUNK * alignVStep_ * sizeof(bfloat16_t);

        offset = AlignBlock(offset);
        dOutBufUb_ = tmpBuf_.GetWithOffset<half>(FUSED_TOKEN_CHUNK * alignVStep_, offset);
        offset += FUSED_TOKEN_CHUNK * alignVStep_ * sizeof(half);

        offset = AlignBlock(offset);
        kOutUb_ = tmpBuf_.GetWithOffset<half>(FUSED_TOKEN_CHUNK * alignK_, offset);
        offset += FUSED_TOKEN_CHUNK * alignK_ * sizeof(half);

        if constexpr (FAST_GDN_FUSED) {
            offset = AlignBlock(offset);
            decOutUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * FP32_PER_BLOCK, offset);
        } else if (decayMode_ == FUSED_DECAY_MODE_VECTOR) {
            offset = AlignBlock(offset);
            decOutUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * alignK_, offset);
        } else if (decayMode_ == FUSED_DECAY_MODE_SCALAR) {
            offset = AlignBlock(offset);
            decOutUb_ = tmpBuf_.GetWithOffset<float>(FUSED_TOKEN_CHUNK * FP32_PER_BLOCK, offset);
        }

        // Pre-allocate reusable hardware event IDs once per kernel invocation (zero FetchEventID overhead in loops).
        for (uint32_t p = 0U; p < 2U; ++p) {
            evtMte2V_[p] = pipe_->AllocEventID<HardEvent::MTE2_V>();
            evtMte2S_[p] = pipe_->AllocEventID<HardEvent::MTE2_S>();
            evtVMte2_[p] = pipe_->AllocEventID<HardEvent::V_MTE2>();
            evtSMte2_[p] = pipe_->AllocEventID<HardEvent::S_MTE2>();
            evtMte3Mte2_[p] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
            evtMte3V_[p] = pipe_->AllocEventID<HardEvent::MTE3_V>();
        }
        evtMetaMte2S_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evtMetaSMte2_ = pipe_->AllocEventID<HardEvent::S_MTE2>();
        evtZeroVMte2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtVS_ = pipe_->AllocEventID<HardEvent::V_S>();
        evtSV_ = pipe_->AllocEventID<HardEvent::S_V>();
        evtStateVMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtSmallOutVMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtSmallOutMte3V_ = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evtChunkMte2V_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtChunkMte2S_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evtChunkVMte2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtChunkSMte2_ = pipe_->AllocEventID<HardEvent::S_MTE2>();
    }

    __aicore__ inline void ReleaseEventIDs()
    {
        pipe_->ReleaseEventID<HardEvent::S_MTE2>(evtChunkSMte2_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evtChunkVMte2_);
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evtChunkMte2S_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evtChunkMte2V_);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evtSmallOutMte3V_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evtSmallOutVMte3_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evtStateVMte3_);
        pipe_->ReleaseEventID<HardEvent::S_V>(evtSV_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evtVS_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evtZeroVMte2_);
        pipe_->ReleaseEventID<HardEvent::S_MTE2>(evtMetaSMte2_);
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evtMetaMte2S_);
        for (uint32_t p = 0U; p < 2U; ++p) {
            pipe_->ReleaseEventID<HardEvent::MTE3_V>(evtMte3V_[p]);
            pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evtMte3Mte2_[p]);
            pipe_->ReleaseEventID<HardEvent::S_MTE2>(evtSMte2_[p]);
            pipe_->ReleaseEventID<HardEvent::V_MTE2>(evtVMte2_[p]);
            pipe_->ReleaseEventID<HardEvent::MTE2_S>(evtMte2S_[p]);
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(evtMte2V_[p]);
        }
    }

    __aicore__ inline void EnsureMetaLoaded(uint32_t batchIdx)
    {
        if (metaLoaded_ && batchIdx >= metaChunkStart_ && batchIdx < metaChunkStart_ + FUSED_META_CHUNK) {
            return;
        }
        if (metaLoaded_) {
            SetFlag<HardEvent::S_MTE2>(evtMetaSMte2_);
            WaitFlag<HardEvent::S_MTE2>(evtMetaSMte2_);
        }
        metaChunkStart_ = (batchIdx / FUSED_META_CHUNK) * FUSED_META_CHUNK;
        const uint32_t count = MinU32(FUSED_META_CHUNK, B_ - metaChunkStart_);
        const uint32_t alignedCount = CeilU32(count, INT32_PER_BLOCK) * INT32_PER_BLOCK;
        DataCopyExtParams metaParams{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> metaPad{true, 0, static_cast<uint8_t>(alignedCount - count), 0};
        DataCopyPad(seqLenUb_, seqLenGm_[metaChunkStart_], metaParams, metaPad);
        DataCopyPad(stateIdxUb_, stateIdxGm_[metaChunkStart_], metaParams, metaPad);
        DataCopyPad(bufIdxUb_, bufIdxGm_[metaChunkStart_], metaParams, metaPad);
        DataCopyPad(prevAccUb_, prevAccGm_[metaChunkStart_], metaParams, metaPad);
        DataCopyPad(prevBankUb_, prevBankGm_[metaChunkStart_], metaParams, metaPad);
        SetFlag<HardEvent::MTE2_S>(evtMetaMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evtMetaMte2S_);
        metaLoaded_ = true;
    }

    __aicore__ inline int32_t GetSeqLen(uint32_t batchIdx)
    {
        EnsureMetaLoaded(batchIdx);
        return seqLenUb_.GetValue(batchIdx - metaChunkStart_);
    }

    __aicore__ inline FusedTaskDesc BuildTaskDesc(uint32_t taskId)
    {
        FusedTaskDesc d{};
        const uint32_t vTileIdx = taskId % numVTiles_;
        const uint32_t bhIdx = taskId / numVTiles_;
        d.batchIdx = bhIdx / NV_;
        d.headIdx = bhIdx % NV_;
        d.kHeadIdx = d.headIdx / headRatio_;
        d.vStart = vTileIdx * vStep_;
        d.curV = MinU32(vStep_, realV_ - d.vStart);

        while (trackedBatch_ < d.batchIdx) {
            int32_t sl = GetSeqLen(trackedBatch_);
            if (sl > 0) {
                const uint32_t slU = static_cast<uint32_t>(sl);
                trackedSeq0_ = (slU >= T_ - trackedSeq0_) ? T_ : (trackedSeq0_ + slU);
            }
            trackedBatch_++;
        }
        d.seq0 = trackedSeq0_;

        EnsureMetaLoaded(d.batchIdx);
        const uint32_t localB = d.batchIdx - metaChunkStart_;
        const int32_t curSeqRaw = seqLenUb_.GetValue(localB);
        d.curSeq = (curSeqRaw > 0) ? static_cast<uint32_t>(curSeqRaw) : 0U;
        if (d.seq0 >= T_) {
            d.curSeq = 0U;
        } else if (d.curSeq > T_ - d.seq0) {
            d.curSeq = T_ - d.seq0;
        }
        const int32_t slot = stateIdxUb_.GetValue(localB);
        const int32_t bufSlot = bufIdxUb_.GetValue(localB);
        int32_t prevAccRaw = prevAccUb_.GetValue(localB);
        if (prevAccRaw < 0) {
            prevAccRaw = 0;
        } else if (static_cast<uint32_t>(prevAccRaw) > windowLen_) {
            prevAccRaw = static_cast<int32_t>(windowLen_);
        }
        d.prevAcc = static_cast<uint32_t>(prevAccRaw);
        d.pBank = static_cast<uint32_t>(prevBankUb_.GetValue(localB)) & 1U;
        d.cBank = 1U - d.pBank;
        d.writeK = (vTileIdx == 0U) && ((d.headIdx % headRatio_) == 0U);
        d.writeDecay = (vTileIdx == 0U);

        if (slot < 0 || static_cast<uint32_t>(slot) >= sBlockNum_ || bufSlot < 0 ||
            static_cast<uint32_t>(bufSlot) >= bufSlots_) {
            d.valid = false;
            d.invalidWithOut = (d.curSeq > 0U);
            prevPrefetchValid_ = false;
            return d;
        }
        if (d.prevAcc == 0U && d.curSeq == 0U) {
            d.valid = false;
            d.invalidWithOut = false;
            prevPrefetchValid_ = false;
            return d;
        }

        d.valid = true;
        d.slot = static_cast<uint64_t>(slot);
        d.bufSlot = static_cast<uint64_t>(bufSlot);

        // Reuse q, k, prev_k, and K@K^T / K@Q^T dots across GQA value heads & V-tiles for single-chunk !hasGk_ tasks.
        const bool singleChunk = (d.prevAcc <= FUSED_TOKEN_CHUNK) && (d.curSeq <= FUSED_TOKEN_CHUNK);
        if (!hasGk_ && singleChunk && prevPrefetchValid_ && d.batchIdx == prevPrefetchBatch_ &&
            d.kHeadIdx == prevPrefetchKHead_) {
            d.loadK = false;
        } else {
            d.loadK = true;
            prevPrefetchValid_ = (!hasGk_ && singleChunk);
            prevPrefetchBatch_ = d.batchIdx;
            prevPrefetchKHead_ = d.kHeadIdx;
        }
        return d;
    }

    __aicore__ inline void WaitPendingSmallOutMte3()
    {
        if (hasPendingSmallOutMte3_) {
            WaitFlag<HardEvent::MTE3_V>(evtSmallOutMte3V_);
            hasPendingSmallOutMte3_ = false;
        }
    }

    // Interleaved preprocessing: overlaps beta sigmoid, softplus gating, and Q/K L2Norm
    // across shared PipeBarriers (8 barriers total instead of 24) with zero extra V_S/S_V fences.
    // In FAST_GDN_FUSED mode, also batches all <=24 raw dot products (qSq, kSq, K@K^T, K@Q^T)
    // into stages 1-4 via a single Add + single WholeReduceSum, eliminating 28 serial MatVecDot barriers!
    __aicore__ inline void RunInterleavedPreprocess(uint32_t curTok, uint32_t headIdx, bool doL2Norm)
    {
        const uint32_t elemCount = curTok * BF16_PER_BLOCK;
        if constexpr (FAST_GDN_FUSED) {
            constexpr uint32_t ak = 128U;
            constexpr uint8_t kBlocks = static_cast<uint8_t>(ak / FP32_PER_BLOCK);
            constexpr uint8_t cStride = REPEAT_LEN / FP32_PER_BLOCK;
            const uint32_t totalRows = curTok * (curTok + 2U); // <= 24 rows (12 KB in workMatUb_)
            LocalTensor<float> h0 = workMatUb_;
            LocalTensor<float> h1 = workMatUb_[totalRows * REPEAT_LEN];
            const float negA = aLogUb_.GetValue(headIdx);
            const float dtBias = dtBiasUb_.GetValue(headIdx);

            // Stage 1: a+dtBias | beta clamp | Half-0 Mul for all (qSq, kSq, kk_raw, kq_raw)
            Adds(aUb_, aUb_, dtBias, elemCount);
            Maxs(betaUb_, betaUb_, -80.0f, elemCount);
            if (doL2Norm) {
                Mul(h0, qUb_, qUb_, REPEAT_LEN, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, kBlocks, kBlocks});
                Mul(h0[curTok * REPEAT_LEN], kUb_, kUb_, REPEAT_LEN, static_cast<uint8_t>(curTok),
                    {1, 1, 1, cStride, kBlocks, kBlocks});
                uint32_t row = 2U * curTok;
                for (uint32_t t = 1U; t < curTok; ++t) {
                    Mul(h0[row * REPEAT_LEN], kUb_, kUb_[t * ak], REPEAT_LEN, static_cast<uint8_t>(t),
                        {1, 1, 1, cStride, kBlocks, 0});
                    row += t;
                }
                for (uint32_t t = 0U; t < curTok; ++t) {
                    Mul(h0[row * REPEAT_LEN], kUb_, qUb_[t * ak], REPEAT_LEN, static_cast<uint8_t>(t + 1U),
                        {1, 1, 1, cStride, kBlocks, 0});
                    row += (t + 1U);
                }
            }
            PipeBarrier<PIPE_V>();

            // Stage 2: abs(x), max(x,0) | -beta | Half-1 Mul for all (qSq, kSq, kk_raw, kq_raw)
            Abs(gTmpUb_, aUb_, elemCount);
            Maxs(aUb_, aUb_, 0.0f, elemCount);
            Muls(betaUb_, betaUb_, -1.0f, elemCount);
            if (doL2Norm) {
                Mul(h1, qUb_[REPEAT_LEN], qUb_[REPEAT_LEN], REPEAT_LEN, static_cast<uint8_t>(curTok),
                    {1, 1, 1, cStride, kBlocks, kBlocks});
                Mul(h1[curTok * REPEAT_LEN], kUb_[REPEAT_LEN], kUb_[REPEAT_LEN], REPEAT_LEN,
                    static_cast<uint8_t>(curTok), {1, 1, 1, cStride, kBlocks, kBlocks});
                uint32_t row = 2U * curTok;
                for (uint32_t t = 1U; t < curTok; ++t) {
                    Mul(h1[row * REPEAT_LEN], kUb_[REPEAT_LEN], kUb_[t * ak + REPEAT_LEN], REPEAT_LEN,
                        static_cast<uint8_t>(t), {1, 1, 1, cStride, kBlocks, 0});
                    row += t;
                }
                for (uint32_t t = 0U; t < curTok; ++t) {
                    Mul(h1[row * REPEAT_LEN], kUb_[REPEAT_LEN], qUb_[t * ak + REPEAT_LEN], REPEAT_LEN,
                        static_cast<uint8_t>(t + 1U), {1, 1, 1, cStride, kBlocks, 0});
                    row += (t + 1U);
                }
            }
            PipeBarrier<PIPE_V>();

            // Stage 3: -|x| | exp(-beta) | Single batched Add across all <=24 rows
            Muls(gTmpUb_, gTmpUb_, -1.0f, elemCount);
            Exp(betaUb_, betaUb_, elemCount);
            if (doL2Norm) {
                Add(h0, h0, h1, REPEAT_LEN, static_cast<uint8_t>(totalRows), {1, 1, 1, cStride, cStride, cStride});
            }
            PipeBarrier<PIPE_V>();

            // Stage 4: exp(-|x|) | 1+exp(-beta) | Single batched WholeReduceSum -> kqDotUb_[0..totalRows-1]
            Exp(gTmpUb_, gTmpUb_, elemCount);
            Adds(betaUb_, betaUb_, 1.0f, elemCount);
            if (doL2Norm) {
                WholeReduceSum(kqDotUb_, h0, REPEAT_LEN, static_cast<int32_t>(totalRows), 1, 1, cStride);
            }
            PipeBarrier<PIPE_V>();

            // Stage 5: 1+exp(-|x|) | 1/(1+exp(-beta)) | [qSq, kSq] + 1e-6 -> kkDotUb_[0..2*curTok-1]
            Adds(gTmpUb_, gTmpUb_, 1.0f, elemCount);
            Reciprocal(betaUb_, betaUb_, elemCount);
            if (doL2Norm) {
                Adds(kkDotUb_, kqDotUb_, 1e-6f, 2U * curTok);
            }
            PipeBarrier<PIPE_V>();

            // Stage 6: ln(1+exp(-|x|)) | sqrt([qSq, kSq])
            Ln(gTmpUb_, gTmpUb_, elemCount);
            if (doL2Norm) {
                Sqrt(kkDotUb_, kkDotUb_, 2U * curTok);
            }
            PipeBarrier<PIPE_V>();

            // Stage 7: softplus | rsqrt([qSq, kSq])
            Add(aUb_, aUb_, gTmpUb_, elemCount);
            if (doL2Norm) {
                Reciprocal(kkDotUb_, kkDotUb_, 2U * curTok);
            }
            PipeBarrier<PIPE_V>();

            // Stage 8: negA * softplus | qRstd * scale -> kkDotUb_[8..8+curTok-1] (separate 32B block from kRstd)
            Muls(aUb_, aUb_, negA, elemCount);
            if (doL2Norm) {
                Muls(kkDotUb_[FP32_PER_BLOCK], kkDotUb_, scale_, curTok);
            }
            PipeBarrier<PIPE_V>();

            // Stage 9: exp(negA * softplus)
            Exp(aUb_, aUb_, elemCount);
            return;
        }
        const uint32_t ak = alignK_;
        const uint8_t kBlocks = static_cast<uint8_t>(ak / FP32_PER_BLOCK);
        const bool wideK = (ak > REPEAT_LEN);
        const bool doGate = useGateInKernel_;
        const bool doBeta = useBetaSigmoid_;
        const uint32_t sqChunk = wideK ? (curTok * REPEAT_LEN) : (curTok * ak);
        LocalTensor<float> qSq0 = workMatUb_;
        LocalTensor<float> qSq1 = workMatUb_[sqChunk];
        LocalTensor<float> kSq0 = workMatUb_[wideK ? (2U * sqChunk) : sqChunk];
        LocalTensor<float> kSq1 = workMatUb_[3U * sqChunk];

        float negA = 0.0f;
        float dtBias = 0.0f;
        if (doGate) {
            negA = aLogUb_.GetValue(headIdx);
            dtBias = dtBiasUb_.GetValue(headIdx);
        }

        // Stage 1: a+dtBias | beta clamp | Q/K sq chunk 0
        if (doGate) {
            Adds(aUb_, aUb_, dtBias, elemCount);
        }
        if (doBeta) {
            Maxs(betaUb_, betaUb_, -80.0f, elemCount);
        }
        if (doL2Norm) {
            if (wideK) {
                constexpr uint8_t cStride = REPEAT_LEN / FP32_PER_BLOCK;
                Mul(qSq0, qUb_, qUb_, REPEAT_LEN, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, kBlocks, kBlocks});
                Mul(kSq0, kUb_, kUb_, REPEAT_LEN, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, kBlocks, kBlocks});
            } else {
                Mul(qSq0, qUb_, qUb_, ak, static_cast<uint8_t>(curTok), {1, 1, 1, kBlocks, kBlocks, kBlocks});
                Mul(kSq0, kUb_, kUb_, ak, static_cast<uint8_t>(curTok), {1, 1, 1, kBlocks, kBlocks, kBlocks});
            }
        }
        PipeBarrier<PIPE_V>();

        // Stage 2: abs(x), max(x,0) | -beta | Q/K sq chunk 1 (for alignK > 64)
        if (doGate) {
            Abs(gTmpUb_, aUb_, elemCount);
            Maxs(aUb_, aUb_, 0.0f, elemCount);
        }
        if (doBeta) {
            Muls(betaUb_, betaUb_, -1.0f, elemCount);
        }
        if (doL2Norm && wideK) {
            constexpr uint8_t cStride = REPEAT_LEN / FP32_PER_BLOCK;
            const uint64_t mask1 = FAST_GDN_FUSED ? REPEAT_LEN : MinU32(REPEAT_LEN, ak - REPEAT_LEN);
            Mul(qSq1, qUb_[REPEAT_LEN], qUb_[REPEAT_LEN], mask1, static_cast<uint8_t>(curTok),
                {1, 1, 1, cStride, kBlocks, kBlocks});
            Mul(kSq1, kUb_[REPEAT_LEN], kUb_[REPEAT_LEN], mask1, static_cast<uint8_t>(curTok),
                {1, 1, 1, cStride, kBlocks, kBlocks});
        }
        PipeBarrier<PIPE_V>();

        // Stage 3: -|x| | exp(-beta) | sum sq chunk 0+1
        if (doGate) {
            Muls(gTmpUb_, gTmpUb_, -1.0f, elemCount);
        }
        if (doBeta) {
            Exp(betaUb_, betaUb_, elemCount);
        }
        if (doL2Norm && wideK) {
            constexpr uint8_t cStride = REPEAT_LEN / FP32_PER_BLOCK;
            const uint64_t mask1 = FAST_GDN_FUSED ? REPEAT_LEN : MinU32(REPEAT_LEN, ak - REPEAT_LEN);
            Add(qSq0, qSq0, qSq1, mask1, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, cStride, cStride});
            Add(kSq0, kSq0, kSq1, mask1, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, cStride, cStride});
        }
        PipeBarrier<PIPE_V>();

        // Rare tail chunks for dk > 128
        if constexpr (!FAST_GDN_FUSED) {
            if (doL2Norm && ak > 2U * REPEAT_LEN) {
                constexpr uint8_t cStride = REPEAT_LEN / FP32_PER_BLOCK;
                for (uint32_t off = 2U * REPEAT_LEN; off < ak; off += REPEAT_LEN) {
                    const uint64_t mask = MinU32(REPEAT_LEN, ak - off);
                    Mul(qSq1, qUb_[off], qUb_[off], mask, static_cast<uint8_t>(curTok),
                        {1, 1, 1, cStride, kBlocks, kBlocks});
                    Mul(kSq1, kUb_[off], kUb_[off], mask, static_cast<uint8_t>(curTok),
                        {1, 1, 1, cStride, kBlocks, kBlocks});
                    PipeBarrier<PIPE_V>();
                    Add(qSq0, qSq0, qSq1, mask, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, cStride, cStride});
                    Add(kSq0, kSq0, kSq1, mask, static_cast<uint8_t>(curTok), {1, 1, 1, cStride, cStride, cStride});
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        // Stage 4: exp(-|x|) | 1+exp(-beta) | WholeReduceSum(qSq0)->kkDotUb_[0..curTok-1], (kSq0)->projUb_[0..curTok-1]
        if (doGate) {
            Exp(gTmpUb_, gTmpUb_, elemCount);
        }
        if (doBeta) {
            Adds(betaUb_, betaUb_, 1.0f, elemCount);
        }
        if (doL2Norm) {
            const uint32_t redMask = wideK ? REPEAT_LEN : ak;
            const uint8_t redStride = wideK ? static_cast<uint8_t>(REPEAT_LEN / FP32_PER_BLOCK) : kBlocks;
            WholeReduceSum(kkDotUb_, qSq0, redMask, static_cast<int32_t>(curTok), 1, 1, redStride);
            WholeReduceSum(projUb_, kSq0, redMask, static_cast<int32_t>(curTok), 1, 1, redStride);
        }
        PipeBarrier<PIPE_V>();

        // Stage 5: 1+exp(-|x|) | 1/(1+exp(-beta)) | sqSum + 1e-6
        if (doGate) {
            Adds(gTmpUb_, gTmpUb_, 1.0f, elemCount);
        }
        if (doBeta) {
            Reciprocal(betaUb_, betaUb_, elemCount);
        }
        if (doL2Norm) {
            Adds(kkDotUb_, kkDotUb_, 1e-6f, curTok);
            Adds(projUb_, projUb_, 1e-6f, curTok);
        }
        if (!doGate && !doL2Norm) {
            return;
        }
        PipeBarrier<PIPE_V>();

        // Stage 6: ln(1+exp(-|x|)) | sqrt(qSqSum), sqrt(kSqSum)
        if (doGate) {
            Ln(gTmpUb_, gTmpUb_, elemCount);
        }
        if (doL2Norm) {
            Sqrt(kkDotUb_, kkDotUb_, curTok);
            Sqrt(projUb_, projUb_, curTok);
        }
        PipeBarrier<PIPE_V>();

        // Stage 7: softplus = max(x,0)+ln(...) | rsqrt = 1/sqrt(...)
        if (doGate) {
            Add(aUb_, aUb_, gTmpUb_, elemCount);
        }
        if (doL2Norm) {
            Reciprocal(kkDotUb_, kkDotUb_, curTok);
            Reciprocal(projUb_, projUb_, curTok);
        }
        if (!doGate && scale_ == 1.0f) {
            return;
        }
        PipeBarrier<PIPE_V>();

        // Stage 8: negA * softplus | qRstd * scale
        if (doGate) {
            Muls(aUb_, aUb_, negA, elemCount);
        }
        if (doL2Norm && scale_ != 1.0f) {
            Muls(kkDotUb_, kkDotUb_, scale_, curTok);
        }
        if (doGate) {
            PipeBarrier<PIPE_V>();
            Exp(aUb_, aUb_, elemCount);
        }
    }

    // Adaptive row-chunked bank-conflict-free MatVecDot with tmp1/blkTmp aliasing.
    __aicore__ inline void MatVecDot(const LocalTensor<float> &mat, const LocalTensor<float> &vec,
                                     const LocalTensor<float> &dst, uint32_t rows)
    {
        if constexpr (FAST_GDN_FUSED) {
            constexpr uint32_t ak = 128U;
            constexpr uint8_t kBlocks = static_cast<uint8_t>(ak / FP32_PER_BLOCK);
            constexpr uint8_t compactRepStride = REPEAT_LEN / FP32_PER_BLOCK;
            const uint32_t dotRows = MinU32(alignVStep_, dotRowChunk_);
            LocalTensor<float> tmp1 = workMatUb_[dotRows * REPEAT_LEN + REPEAT_LEN];
            for (uint32_t j = 0U; j < rows; j += dotRowChunk_) {
                const uint32_t rep = MinU32(dotRowChunk_, rows - j);
                Mul(workMatUb_, mat[j * ak], vec, REPEAT_LEN, static_cast<uint8_t>(rep),
                    {1, 1, 1, compactRepStride, kBlocks, 0});
                Mul(tmp1, mat[j * ak + REPEAT_LEN], vec[REPEAT_LEN], REPEAT_LEN, static_cast<uint8_t>(rep),
                    {1, 1, 1, compactRepStride, kBlocks, 0});
                PipeBarrier<PIPE_V>();
                Add(workMatUb_, workMatUb_, tmp1, REPEAT_LEN, static_cast<uint8_t>(rep),
                    {1, 1, 1, compactRepStride, compactRepStride, compactRepStride});
                PipeBarrier<PIPE_V>();
                BlockReduceSum(tmp1, workMatUb_, static_cast<int32_t>(rep), REPEAT_LEN, 1, 1, compactRepStride);
                PipeBarrier<PIPE_V>();
                const uint32_t full8 = rep / FP32_PER_BLOCK;
                const uint32_t rem8 = rep % FP32_PER_BLOCK;
                if (full8 > 0U) {
                    BlockReduceSum(dst[j], tmp1, static_cast<int32_t>(full8), REPEAT_LEN, 1, 1, compactRepStride);
                }
                if (rem8 > 0U) {
                    BlockReduceSum(dst[j + full8 * FP32_PER_BLOCK], tmp1[full8 * REPEAT_LEN], 1,
                                   static_cast<int32_t>(rem8 * FP32_PER_BLOCK), 1, 1, compactRepStride);
                }
                PipeBarrier<PIPE_V>();
            }
        } else {
            const uint8_t kBlocks = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
            if (alignK_ < REPEAT_LEN) {
                for (uint32_t j = 0U; j < rows; j += dotRowChunk_) {
                    const uint8_t rep = static_cast<uint8_t>(MinU32(dotRowChunk_, rows - j));
                    Mul(workMatUb_, mat[j * alignK_], vec, alignK_, rep, {1, 1, 1, kBlocks, kBlocks, 0});
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(dst[j], workMatUb_, alignK_, rep, 1, 1, kBlocks);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                constexpr uint8_t compactRepStride = REPEAT_LEN / FP32_PER_BLOCK;
                const uint32_t dotRows = MinU32(alignVStep_, dotRowChunk_);
                // tmp1 sits on opposite 256B bank-group half from tmp0 and is reused as stage-1 blkTmp after Add.
                LocalTensor<float> tmp1 = workMatUb_[dotRows * REPEAT_LEN + REPEAT_LEN];
                for (uint32_t j = 0U; j < rows; j += dotRowChunk_) {
                    const uint32_t rep = MinU32(dotRowChunk_, rows - j);
                    Mul(workMatUb_, mat[j * alignK_], vec, REPEAT_LEN, static_cast<uint8_t>(rep),
                        {1, 1, 1, compactRepStride, kBlocks, 0});
                    for (uint32_t off = REPEAT_LEN; off < alignK_; off += REPEAT_LEN) {
                        const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - off);
                        Mul(tmp1, mat[j * alignK_ + off], vec[off], mask, static_cast<uint8_t>(rep),
                            {1, 1, 1, compactRepStride, kBlocks, 0});
                        PipeBarrier<PIPE_V>();
                        Add(workMatUb_, workMatUb_, tmp1, mask, static_cast<uint8_t>(rep),
                            {1, 1, 1, compactRepStride, compactRepStride, compactRepStride});
                        if (off + REPEAT_LEN < alignK_) {
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum(tmp1, workMatUb_, static_cast<int32_t>(rep), REPEAT_LEN, 1, 1, compactRepStride);
                    PipeBarrier<PIPE_V>();
                    const uint32_t full8 = rep / FP32_PER_BLOCK;
                    const uint32_t rem8 = rep % FP32_PER_BLOCK;
                    if (full8 > 0U) {
                        BlockReduceSum(dst[j], tmp1, static_cast<int32_t>(full8), REPEAT_LEN, 1, 1, compactRepStride);
                    }
                    if (rem8 > 0U) {
                        BlockReduceSum(dst[j + full8 * FP32_PER_BLOCK], tmp1[full8 * REPEAT_LEN], 1,
                                       static_cast<int32_t>(rem8 * FP32_PER_BLOCK), 1, 1, compactRepStride);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }

    __aicore__ inline void MatVecMul(const LocalTensor<float> &mat, const LocalTensor<float> &vec,
                                     LocalTensor<float> &dst, uint32_t rows)
    {
        const uint8_t repeatStride = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
        for (uint32_t i = 0U; i < alignK_; i += REPEAT_LEN) {
            const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - i);
            for (uint32_t j = 0U; j < rows; j += MAX_REPEAT_TIME) {
                const uint8_t repeatTime = static_cast<uint8_t>(MinU32(MAX_REPEAT_TIME, rows - j));
                Mul(dst[j * alignK_ + i], mat[j * alignK_ + i], vec[i], mask, repeatTime,
                    {1, 1, 1, repeatStride, repeatStride, 0});
            }
        }
    }

    __aicore__ inline void RankOneUpdate(LocalTensor<float> &dst, const LocalTensor<float> &vec,
                                         const LocalTensor<float> &rowScalars, uint32_t rows)
    {
        if constexpr (FAST_GDN_FUSED) {
            constexpr uint8_t dstRepStride = static_cast<uint8_t>(128U / FP32_PER_BLOCK);
            for (uint32_t j = 0U; j < rows; j += MAX_REPEAT_TIME) {
                const uint8_t repeatTime = static_cast<uint8_t>(MinU32(MAX_REPEAT_TIME, rows - j));
                const uint32_t dstOff = j * 128U;
                const uint32_t scalarOff = j * FP32_PER_BLOCK;
                MulAddDst(dst[dstOff], vec, rowScalars[scalarOff], REPEAT_LEN, repeatTime, {1, 1, 0, dstRepStride, 0, 1});
                MulAddDst(dst[dstOff + REPEAT_LEN], vec[REPEAT_LEN], rowScalars[scalarOff], REPEAT_LEN, repeatTime,
                          {1, 1, 0, dstRepStride, 0, 1});
            }
        } else {
            const uint8_t dstRepStride = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
            for (uint32_t i = 0U; i < alignK_; i += REPEAT_LEN) {
                const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - i);
                for (uint32_t j = 0U; j < rows; j += MAX_REPEAT_TIME) {
                    const uint8_t repeatTime = static_cast<uint8_t>(MinU32(MAX_REPEAT_TIME, rows - j));
                    MulAddDst(dst[j * alignK_ + i], vec[i], rowScalars[j * FP32_PER_BLOCK], mask, repeatTime,
                              {1, 1, 0, dstRepStride, 0, 1});
                }
            }
        }
    }

    __aicore__ __attribute__((noinline)) void ProcessInvalidTask(const FusedTaskDesc &d)
    {
        const uint32_t alignCurV = CeilU32(d.curV, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        for (uint32_t tokOff = 0U; tokOff < d.curSeq; tokOff += FUSED_TOKEN_CHUNK) {
            const uint32_t curTok = MinU32(FUSED_TOKEN_CHUNK, d.curSeq - tokOff);
            const uint32_t tokStart = d.seq0 + tokOff;
            WaitPendingSmallOutMte3();
            Duplicate<float>(attnChunkUb_, 0.0f, curTok * alignCurV);
            PipeBarrier<PIPE_V>();
            Cast(outBufUb_, attnChunkUb_, RoundMode::CAST_RINT, curTok * alignCurV);
            SetFlag<HardEvent::V_MTE3>(evtSmallOutVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evtSmallOutVMte3_);
            const uint64_t outBase = (static_cast<uint64_t>(tokStart) * NV_ + d.headIdx) * realV_ + d.vStart;
            DataCopyExtParams outParams{
                static_cast<uint16_t>(curTok), static_cast<uint32_t>(static_cast<uint64_t>(d.curV) * sizeof(bfloat16_t)),
                static_cast<uint32_t>((alignCurV - d.curV) / BF16_PER_BLOCK),
                static_cast<uint32_t>((static_cast<uint64_t>(NV_) * realV_ - d.curV) * sizeof(bfloat16_t)), 0};
            DataCopyPad(outGm_[outBase], outBufUb_, outParams);
            SetFlag<HardEvent::MTE3_V>(evtSmallOutMte3V_);
            hasPendingSmallOutMte3_ = true;
        }
    }

    __aicore__ inline void IssuePrevChunkMte2(const FusedTaskDesc &d, uint32_t p, uint32_t tokOff,
                                              uint32_t curTok, uint32_t alignCurV, bool loadPrevK)
    {
        const uint32_t rk = FAST_GDN_FUSED ? 128U : realK_;
        const uint32_t ak = FAST_GDN_FUSED ? 128U : alignK_;
        const uint64_t dBankBase = ((d.bufSlot * 2ULL + d.pBank) * NV_ + d.headIdx) * windowLen_;
        const uint64_t kBankBase = ((d.bufSlot * 2ULL + d.pBank) * NK_ + d.kHeadIdx) * windowLen_;

        const uint64_t ruBase = (dBankBase + tokOff) * realV_ + d.vStart;
        DataCopyExtParams ruParams{static_cast<uint16_t>(curTok),
                                   static_cast<uint32_t>(static_cast<uint64_t>(d.curV) * sizeof(half)),
                                   static_cast<uint32_t>(static_cast<uint64_t>(realV_ - d.curV) * sizeof(half)), 0, 0};
        DataCopyPadExtParams<half> ruPad{true, 0, static_cast<uint8_t>(alignCurV - d.curV), 0};
        DataCopyPad(prevUInSlot_[p], dWindowGm_[ruBase], ruParams, ruPad);

        if (loadPrevK) {
            const uint64_t rkBase = (kBankBase + tokOff) * rk;
            DataCopyExtParams rkParams{static_cast<uint16_t>(curTok),
                                       static_cast<uint32_t>(static_cast<uint64_t>(rk) * sizeof(half)), 0, 0, 0};
            DataCopyPadExtParams<half> rkPad{true, 0, static_cast<uint8_t>(ak - rk), 0};
            DataCopyPad(prevKInSlot_[p], kWindowGm_[rkBase], rkParams, rkPad);
        }

        if (FAST_GDN_FUSED || decayMode_ == FUSED_DECAY_MODE_SCALAR) {
            const uint32_t alignTok = CeilU32(curTok, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            const uint64_t rdBase = dBankBase + tokOff;
            DataCopyExtParams rdParams{1, static_cast<uint32_t>(curTok * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> rdPad{true, 0, static_cast<uint8_t>(alignTok - curTok), 1.0f};
            DataCopyPad(prevDecInSlot_[p], decayWindowGm_[rdBase], rdParams, rdPad);
        } else if constexpr (!FAST_GDN_FUSED) {
            if (decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                const uint32_t alignKD = CeilU32(rk, FP32_PER_BLOCK) * FP32_PER_BLOCK;
                const uint32_t dstStride = (ak - alignKD) / FP32_PER_BLOCK;
                const uint64_t rdBase = (dBankBase + tokOff) * rk;
                DataCopyExtParams rdParams{static_cast<uint16_t>(curTok),
                                           static_cast<uint32_t>(static_cast<uint64_t>(rk) * sizeof(float)), 0,
                                           dstStride, 0};
                DataCopyPadExtParams<float> rdPad{true, 0, static_cast<uint8_t>(alignKD - rk), 1.0f};
                DataCopyPad(prevDecInSlot_[p], decayWindowGm_[rdBase], rdParams, rdPad);
            }
        }
    }

    __aicore__ inline void IssueCurChunkMte2(const FusedTaskDesc &d, uint32_t p, uint32_t tokOff,
                                             uint32_t curTok, uint32_t alignCurV, bool loadCurK)
    {
        const uint32_t rk = FAST_GDN_FUSED ? 128U : realK_;
        const uint32_t ak = FAST_GDN_FUSED ? 128U : alignK_;
        const uint32_t tokStart = d.seq0 + tokOff;
        if (loadCurK) {
            const uint64_t qBase =
                static_cast<uint64_t>(tokStart) * qStride0_ + static_cast<uint64_t>(d.kHeadIdx) * rk;
            const uint64_t kBase =
                static_cast<uint64_t>(tokStart) * kStride0_ + static_cast<uint64_t>(d.kHeadIdx) * rk;
            DataCopyExtParams qParams{
                static_cast<uint16_t>(curTok), static_cast<uint32_t>(static_cast<uint64_t>(rk) * sizeof(bfloat16_t)),
                static_cast<uint32_t>((qStride0_ - rk) * sizeof(bfloat16_t)), 0, 0};
            DataCopyExtParams kParams{
                static_cast<uint16_t>(curTok), static_cast<uint32_t>(static_cast<uint64_t>(rk) * sizeof(bfloat16_t)),
                static_cast<uint32_t>((kStride0_ - rk) * sizeof(bfloat16_t)), 0, 0};
            DataCopyPadExtParams<bfloat16_t> qkPad{true, 0, static_cast<uint8_t>(ak - rk), 0};
            DataCopyPad(qInSlot_[p], queryGm_[qBase], qParams, qkPad);
            DataCopyPad(kInSlot_[p], keyGm_[kBase], kParams, qkPad);
        }

        const uint64_t vBase =
            static_cast<uint64_t>(tokStart) * vStride0_ + static_cast<uint64_t>(d.headIdx) * realV_ + d.vStart;
        const uint64_t betaBase = static_cast<uint64_t>(tokStart) * betaStride0_ + d.headIdx;

        DataCopyExtParams vParams{
            static_cast<uint16_t>(curTok), static_cast<uint32_t>(static_cast<uint64_t>(d.curV) * sizeof(bfloat16_t)),
            static_cast<uint32_t>((vStride0_ - d.curV) * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadExtParams<bfloat16_t> vPad{true, 0, static_cast<uint8_t>(alignCurV - d.curV), 0};
        DataCopyPad(vInSlot_[p], valueGm_[vBase], vParams, vPad);

        DataCopyExtParams betaParams{static_cast<uint16_t>(curTok), sizeof(bfloat16_t),
                                     static_cast<uint32_t>((betaStride0_ - 1ULL) * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadExtParams<bfloat16_t> betaPad{true, 0, static_cast<uint8_t>(BF16_PER_BLOCK - 1U), 0};
        DataCopyPad(betaInSlot_[p], betaGm_[betaBase], betaParams, betaPad);

        if constexpr (!FAST_GDN_FUSED) {
            if (hasG_) {
                const uint64_t gBase = static_cast<uint64_t>(tokStart) * NV_ + d.headIdx;
                DataCopyExtParams gParams{static_cast<uint16_t>(curTok), sizeof(float),
                                          static_cast<uint32_t>(static_cast<uint64_t>(NV_ - 1U) * sizeof(float)), 0, 0};
                DataCopyPadExtParams<float> gPad{true, 0, static_cast<uint8_t>(FP32_PER_BLOCK - 1U), 0.0f};
                DataCopyPad(gInSlot_[p], gGm_[gBase], gParams, gPad);
            }
        }
        if (FAST_GDN_FUSED || useGateInKernel_) {
            const uint64_t aBase = static_cast<uint64_t>(tokStart) * aStride0_ + d.headIdx;
            DataCopyExtParams aParams{static_cast<uint16_t>(curTok), sizeof(bfloat16_t),
                                      static_cast<uint32_t>((aStride0_ - 1ULL) * sizeof(bfloat16_t)), 0, 0};
            DataCopyPadExtParams<bfloat16_t> aPad{true, 0, static_cast<uint8_t>(BF16_PER_BLOCK - 1U), 0};
            DataCopyPad(aInSlot_[p], aGm_[aBase], aParams, aPad);
        }
        if constexpr (!FAST_GDN_FUSED) {
            if (hasGk_) {
                const uint32_t alignKGk = CeilU32(rk, FP32_PER_BLOCK) * FP32_PER_BLOCK;
                const uint32_t dstStride = (ak - alignKGk) / FP32_PER_BLOCK;
                const uint64_t gkBase = (static_cast<uint64_t>(tokStart) * NV_ + d.headIdx) * rk;
                DataCopyExtParams gkParams{
                    static_cast<uint16_t>(curTok), static_cast<uint32_t>(static_cast<uint64_t>(rk) * sizeof(float)),
                    static_cast<uint32_t>(static_cast<uint64_t>(NV_ - 1U) * rk * sizeof(float)), dstStride, 0};
                DataCopyPadExtParams<float> gkPad{true, 0, static_cast<uint8_t>(alignKGk - rk), 0.0f};
                DataCopyPad(gkInSlot_[p], gkGm_[gkBase], gkParams, gkPad);
            }
        }
    }

    __aicore__ inline void PrefetchTask(const FusedTaskDesc &d, uint32_t p)
    {
        const uint32_t rk = FAST_GDN_FUSED ? 128U : realK_;
        const uint32_t ak = FAST_GDN_FUSED ? 128U : alignK_;
        const uint32_t alignCurV = CeilU32(d.curV, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        constexpr uint32_t stateBlockElems = STATE_FP32 ? FP32_PER_BLOCK : BF16_PER_BLOCK;
        const uint32_t alignKState = FAST_GDN_FUSED ? 128U : (CeilU32(rk, stateBlockElems) * stateBlockElems);
        const uint32_t stateDstStride = FAST_GDN_FUSED ? 0U : ((ak - alignKState) / stateBlockElems);

        // Release slot p before MTE2 writes into it.
        if (slotHasPendingStateMte3_[p]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2_[p]);
            slotHasPendingStateMte3_[p] = false;
            if constexpr (STATE_FP32 && !FAST_GDN_FUSED) {
                if (stateDstStride != 0U && slotHasPendingStateMte3V_[p]) {
                    WaitFlag<HardEvent::MTE3_V>(evtMte3V_[p]);
                    slotHasPendingStateMte3V_[p] = false;
                }
            }
        }
        if (slotHasPendingV_[p]) {
            WaitFlag<HardEvent::V_MTE2>(evtVMte2_[p]);
            slotHasPendingV_[p] = false;
        }
        if (slotHasPendingS_[p]) {
            WaitFlag<HardEvent::S_MTE2>(evtSMte2_[p]);
            slotHasPendingS_[p] = false;
        }

        if constexpr (!FAST_GDN_FUSED) {
            const uint32_t alignKFp32 = CeilU32(rk, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            const uint32_t fp32DstStride = (ak - alignKFp32) / FP32_PER_BLOCK;
            bool needZeroFence = false;
            if constexpr (STATE_FP32) {
                if (stateDstStride != 0U) {
                    Duplicate<float>(stateFp32Slot_[p], 0.0f, ak * d.curV);
                    needZeroFence = true;
                }
            }
            if (fp32DstStride != 0U) {
                if (d.prevAcc > 0U && decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                    const uint32_t prevTok0 = MinU32(FUSED_TOKEN_CHUNK, d.prevAcc);
                    Duplicate<float>(prevDecInSlot_[p], 1.0f, prevTok0 * ak);
                    needZeroFence = true;
                }
                if (d.curSeq > 0U && hasGk_) {
                    const uint32_t curTok0 = MinU32(FUSED_TOKEN_CHUNK, d.curSeq);
                    Duplicate<float>(gkInSlot_[p], 0.0f, curTok0 * ak);
                    needZeroFence = true;
                }
            }
            if (needZeroFence) {
                SetFlag<HardEvent::V_MTE2>(evtZeroVMte2_);
                WaitFlag<HardEvent::V_MTE2>(evtZeroVMte2_);
            }
        }

        // Single continuous MTE2 burst for checkpoint state + prev-commit chunk 0 + cur-verify chunk 0.
        const uint64_t stateOffset = d.slot * stateStride0_ + static_cast<uint64_t>(d.headIdx) * stateStride1_ +
                                     static_cast<uint64_t>(d.vStart) * rk;
        DataCopyExtParams stateParams{static_cast<uint16_t>(d.curV), static_cast<uint32_t>(rk * sizeof(StateType)), 0,
                                      static_cast<uint32_t>(stateDstStride), 0};
        DataCopyPadExtParams<StateType> statePad{true, 0, static_cast<uint8_t>(alignKState - rk), 0};
        if constexpr (STATE_FP32) {
            DataCopyPad(stateFp32Slot_[p], stateGm_[stateOffset], stateParams, statePad);
        } else {
            DataCopyPad(stateIoSlot_[p], stateGm_[stateOffset], stateParams, statePad);
        }

        if (d.prevAcc > 0U) {
            const uint32_t prevTok0 = MinU32(FUSED_TOKEN_CHUNK, d.prevAcc);
            IssuePrevChunkMte2(d, p, 0U, prevTok0, alignCurV, d.loadK);
        }
        if (d.curSeq > 0U) {
            const uint32_t curTok0 = MinU32(FUSED_TOKEN_CHUNK, d.curSeq);
            IssueCurChunkMte2(d, p, 0U, curTok0, alignCurV, d.loadK);
        }

        SetFlag<HardEvent::MTE2_V>(evtMte2V_[p]);
        if (d.prevAcc > 0U && (FAST_GDN_FUSED || decayMode_ == FUSED_DECAY_MODE_SCALAR)) {
            SetFlag<HardEvent::MTE2_S>(evtMte2S_[p]);
            slotHasMte2S_[p] = true;
        }
    }

    __aicore__ __attribute__((noinline)) void ReloadPrevChunk(const FusedTaskDesc &d, uint32_t p, uint32_t tokOff,
                                                              uint32_t curTok, uint32_t alignCurV,
                                                              uint32_t fp32DstStride)
    {
        (void)fp32DstStride;
        SetFlag<HardEvent::V_MTE2>(evtChunkVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evtChunkVMte2_);
        if (FAST_GDN_FUSED || decayMode_ == FUSED_DECAY_MODE_SCALAR) {
            SetFlag<HardEvent::S_MTE2>(evtChunkSMte2_);
            WaitFlag<HardEvent::S_MTE2>(evtChunkSMte2_);
        } else if constexpr (!FAST_GDN_FUSED) {
            if (decayMode_ == FUSED_DECAY_MODE_VECTOR && fp32DstStride != 0U) {
                Duplicate<float>(prevDecInSlot_[p], 1.0f, curTok * alignK_);
                SetFlag<HardEvent::V_MTE2>(evtZeroVMte2_);
                WaitFlag<HardEvent::V_MTE2>(evtZeroVMte2_);
            }
        }
        IssuePrevChunkMte2(d, p, tokOff, curTok, alignCurV, true);
        SetFlag<HardEvent::MTE2_V>(evtChunkMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evtChunkMte2V_);
        if (FAST_GDN_FUSED || decayMode_ == FUSED_DECAY_MODE_SCALAR) {
            SetFlag<HardEvent::MTE2_S>(evtChunkMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evtChunkMte2S_);
        }
    }

    __aicore__ __attribute__((noinline)) void ReloadCurChunk(const FusedTaskDesc &d, uint32_t p, uint32_t tokOff,
                                                             uint32_t curTok, uint32_t alignCurV,
                                                             uint32_t fp32DstStride)
    {
        (void)fp32DstStride;
        SetFlag<HardEvent::V_MTE2>(evtChunkVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evtChunkVMte2_);
        if constexpr (!FAST_GDN_FUSED) {
            if (hasG_) {
                SetFlag<HardEvent::S_MTE2>(evtChunkSMte2_);
                WaitFlag<HardEvent::S_MTE2>(evtChunkSMte2_);
            }
            if (hasGk_ && fp32DstStride != 0U) {
                Duplicate<float>(gkInSlot_[p], 0.0f, curTok * alignK_);
                SetFlag<HardEvent::V_MTE2>(evtZeroVMte2_);
                WaitFlag<HardEvent::V_MTE2>(evtZeroVMte2_);
            }
        }
        IssueCurChunkMte2(d, p, tokOff, curTok, alignCurV, true);
        SetFlag<HardEvent::MTE2_V>(evtChunkMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evtChunkMte2V_);
    }

    __aicore__ __attribute__((noinline)) void MaterializePathAChunk(LocalTensor<float> &workState, uint32_t curTok,
                                                                    uint32_t curV, uint32_t alignCurV,
                                                                    uint8_t brcbRepeats, bool effectiveHasG,
                                                                    const float prefixP[FUSED_TOKEN_CHUNK],
                                                                    const float decayPair[FUSED_TOKEN_CHUNK][FUSED_TOKEN_CHUNK])
    {
        const uint32_t ak = FAST_GDN_FUSED ? 128U : alignK_;
        PipeBarrier<PIPE_V>();
        if (effectiveHasG) {
            Muls(workState, workState, prefixP[curTok - 1U], ak * curV);
            for (uint32_t j = 0U; j + 1U < curTok; ++j) {
                Muls(vUb_[j * alignCurV], vUb_[j * alignCurV], decayPair[j][curTok - 1U], curV);
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t j = 0U; j < curTok; ++j) {
            Brcb(workMatUb_, vUb_[j * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            RankOneUpdate(workState, kUb_[j * ak], workMatUb_, curV);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeTask(const FusedTaskDesc &d, uint32_t p)
    {
        const uint32_t rk = FAST_GDN_FUSED ? 128U : realK_;
        const uint32_t ak = FAST_GDN_FUSED ? 128U : alignK_;
        const uint32_t alignCurV = CeilU32(d.curV, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        const uint8_t brcbRepeats = static_cast<uint8_t>(CeilU32(d.curV, FP32_PER_BLOCK));
        constexpr uint32_t stateBlockElems = STATE_FP32 ? FP32_PER_BLOCK : BF16_PER_BLOCK;
        const uint32_t alignKState = FAST_GDN_FUSED ? 128U : (CeilU32(rk, stateBlockElems) * stateBlockElems);
        const uint32_t stateDstStride = FAST_GDN_FUSED ? 0U : ((ak - alignKState) / stateBlockElems);
        const uint32_t alignKFp32 = FAST_GDN_FUSED ? 128U : (CeilU32(rk, FP32_PER_BLOCK) * FP32_PER_BLOCK);
        const uint32_t fp32DstStride = FAST_GDN_FUSED ? 0U : ((ak - alignKFp32) / FP32_PER_BLOCK);
        (void)alignKState;
        (void)alignKFp32;
        const uint64_t stateOffset = d.slot * stateStride0_ + static_cast<uint64_t>(d.headIdx) * stateStride1_ +
                                     static_cast<uint64_t>(d.vStart) * rk;

        bool usedSlotS = false;

        // Wait for slot p's single prefetched MTE2 burst.
        WaitFlag<HardEvent::MTE2_V>(evtMte2V_[p]);
        if (slotHasMte2S_[p]) {
            WaitFlag<HardEvent::MTE2_S>(evtMte2S_[p]);
            slotHasMte2S_[p] = false;
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<float> workState;
        if constexpr (STATE_FP32) {
            workState = stateFp32Slot_[p];
        } else {
            Cast(stateFp32WorkUb_, stateIoSlot_[p], RoundMode::CAST_NONE, ak * d.curV);
            PipeBarrier<PIPE_V>();
            workState = stateFp32WorkUb_;
        }

        // ==================== Phase 1: Fused Prev-Commit (Suffix-Decay Fusion) ====================
        if (d.prevAcc > 0U) {
            for (uint32_t tokOff = 0U; tokOff < d.prevAcc; tokOff += FUSED_TOKEN_CHUNK) {
                const uint32_t curTok = MinU32(FUSED_TOKEN_CHUNK, d.prevAcc - tokOff);
                const bool needLoadPrevK = (tokOff == 0U) ? d.loadK : true;

                if (tokOff > 0U) {
                    ReloadPrevChunk(d, p, tokOff, curTok, alignCurV, fp32DstStride);
                }

                Cast(vUb_, prevUInSlot_[p], RoundMode::CAST_NONE, curTok * alignCurV);
                if (needLoadPrevK) {
                    Cast(prevKUb_, prevKInSlot_[p], RoundMode::CAST_NONE, curTok * ak);
                }
                PipeBarrier<PIPE_V>();

                if (FAST_GDN_FUSED || decayMode_ == FUSED_DECAY_MODE_SCALAR) {
                    float scalarAlpha[FUSED_TOKEN_CHUNK];
                    for (uint32_t s = 0U; s < curTok; ++s) {
                        scalarAlpha[s] = prevDecInSlot_[p].GetValue(s);
                    }
                    usedSlotS = true;
                    float suf[FUSED_TOKEN_CHUNK];
                    suf[curTok - 1U] = 1.0f;
                    for (int32_t s = static_cast<int32_t>(curTok) - 2; s >= 0; --s) {
                        suf[s] = suf[s + 1] * scalarAlpha[s + 1];
                    }
                    const float alphaTotal = suf[0] * scalarAlpha[0];
                    // Scale per-head vUb_[s] (NOT prevKUb_) so prevKUb_ stays 100% immutable for GQA reuse!
                    Muls(workState, workState, alphaTotal, ak * d.curV);
                    for (uint32_t s = 0U; s + 1U < curTok; ++s) {
                        Muls(vUb_[s * alignCurV], vUb_[s * alignCurV], suf[s], d.curV);
                    }
                    PipeBarrier<PIPE_V>();
                    const uint32_t brcbFloats = static_cast<uint32_t>(brcbRepeats) * REPEAT_LEN;
                    if (curTok * brcbFloats <= workMatElems_) {
                        // Batch all curTok Brcb broadcasts upfront with a single PipeBarrier!
                        for (uint32_t s = 0U; s < curTok; ++s) {
                            Brcb(workMatUb_[s * brcbFloats], vUb_[s * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
                        }
                        PipeBarrier<PIPE_V>();
                        for (uint32_t s = 0U; s < curTok; ++s) {
                            RankOneUpdate(workState, prevKUb_[s * ak], workMatUb_[s * brcbFloats], d.curV);
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        for (uint32_t s = 0U; s < curTok; ++s) {
                            Brcb(workMatUb_, vUb_[s * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
                            PipeBarrier<PIPE_V>();
                            RankOneUpdate(workState, prevKUb_[s * ak], workMatUb_, d.curV);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                } else if constexpr (!FAST_GDN_FUSED) {
                    if (decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                        // Backward suffix product in vecTmp0Ub_, scaling k_s into vecTmp1Ub_ so prevKUb_ stays immutable.
                        DataCopy(vecTmp0Ub_, prevDecInSlot_[p][(curTok - 1U) * ak], ak);
                        PipeBarrier<PIPE_V>();
                        for (int32_t s = static_cast<int32_t>(curTok) - 2; s >= 0; --s) {
                            const uint32_t su = static_cast<uint32_t>(s);
                            Mul(vecTmp0Ub_, vecTmp0Ub_, prevDecInSlot_[p][su * ak], ak);
                            PipeBarrier<PIPE_V>();
                        }
                        MatVecMul(workState, vecTmp0Ub_, workState, d.curV);
                        PipeBarrier<PIPE_V>();

                        Brcb(workMatUb_, vUb_[(curTok - 1U) * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
                        PipeBarrier<PIPE_V>();
                        RankOneUpdate(workState, prevKUb_[(curTok - 1U) * ak], workMatUb_, d.curV);
                        PipeBarrier<PIPE_V>();
                        if (curTok > 1U) {
                            DataCopy(vecTmp0Ub_, prevDecInSlot_[p][(curTok - 1U) * ak], ak);
                            PipeBarrier<PIPE_V>();
                            for (int32_t s = static_cast<int32_t>(curTok) - 2; s >= 0; --s) {
                                const uint32_t su = static_cast<uint32_t>(s);
                                Mul(vecTmp1Ub_, prevKUb_[su * ak], vecTmp0Ub_, ak);
                                Brcb(workMatUb_, vUb_[su * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
                                PipeBarrier<PIPE_V>();
                                RankOneUpdate(workState, vecTmp1Ub_, workMatUb_, d.curV);
                                PipeBarrier<PIPE_V>();
                                if (s > 0) {
                                    Mul(vecTmp0Ub_, vecTmp0Ub_, prevDecInSlot_[p][su * ak], ak);
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                        }
                    } else {
                        for (uint32_t s = 0U; s < curTok; ++s) {
                            Brcb(workMatUb_, vUb_[s * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
                            PipeBarrier<PIPE_V>();
                            RankOneUpdate(workState, prevKUb_[s * ak], workMatUb_, d.curV);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }

            // Persist materialized S_eff in-place to the single state slot (1W) — overlapped with Verify!
            DataCopyExtParams outParams{static_cast<uint16_t>(d.curV), static_cast<uint32_t>(rk * sizeof(StateType)),
                                        static_cast<uint32_t>(stateDstStride), 0, 0};
            if constexpr (STATE_FP32) {
                SetFlag<HardEvent::V_MTE3>(evtStateVMte3_);
                WaitFlag<HardEvent::V_MTE3>(evtStateVMte3_);
                DataCopyPad(stateOutGm_[stateOffset], stateFp32Slot_[p], outParams);
                if (d.curSeq > FUSED_TOKEN_CHUNK) {
                    SetFlag<HardEvent::MTE3_V>(evtMte3V_[p]);
                    WaitFlag<HardEvent::MTE3_V>(evtMte3V_[p]);
                } else {
                    SetFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2_[p]);
                    slotHasPendingStateMte3_[p] = true;
                    if constexpr (!FAST_GDN_FUSED) {
                        if (stateDstStride != 0U) {
                            SetFlag<HardEvent::MTE3_V>(evtMte3V_[p]);
                            slotHasPendingStateMte3V_[p] = true;
                        }
                    }
                }
            } else {
                Cast(stateIoSlot_[p], stateFp32WorkUb_, RoundMode::CAST_RINT, ak * d.curV);
                SetFlag<HardEvent::V_MTE3>(evtStateVMte3_);
                WaitFlag<HardEvent::V_MTE3>(evtStateVMte3_);
                DataCopyPad(stateOutGm_[stateOffset], stateIoSlot_[p], outParams);
                SetFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2_[p]);
                slotHasPendingStateMte3_[p] = true;
            }
        }

        // Flush-only request (curSeq == 0): release slot p and return!
        if (d.curSeq == 0U) {
            SetFlag<HardEvent::V_MTE2>(evtVMte2_[p]);
            slotHasPendingV_[p] = true;
            if (usedSlotS) {
                SetFlag<HardEvent::S_MTE2>(evtSMte2_[p]);
                slotHasPendingS_[p] = true;
            }
            return;
        }

        // ==================== Phase 2: Read-Only S_eff Replay Verify ====================
        const uint64_t dCurBankBase = ((d.bufSlot * 2ULL + d.cBank) * NV_ + d.headIdx) * windowLen_;

        for (uint32_t tokOff = 0U; tokOff < d.curSeq; tokOff += FUSED_TOKEN_CHUNK) {
            const uint32_t curTok = MinU32(FUSED_TOKEN_CHUNK, d.curSeq - tokOff);
            const uint32_t tokStart = d.seq0 + tokOff;
            const uint32_t storeTok = (tokOff < windowLen_) ? MinU32(curTok, windowLen_ - tokOff) : 0U;
            const bool needMaterialize = (tokOff + curTok < d.curSeq);
            const bool needLoadCurK = (tokOff == 0U) ? d.loadK : true;

            if (tokOff > 0U) {
                ReloadCurChunk(d, p, tokOff, curTok, alignCurV, fp32DstStride);
            }

            // Cast prefetched cur inputs; skip q/k cast+norm+scale when reused from GQA sibling head!
            const bool effectiveHasG = FAST_GDN_FUSED ? true : (hasG_ || useGateInKernel_);
            Cast(vUb_, vInSlot_[p], RoundMode::CAST_NONE, curTok * alignCurV);
            Cast(betaUb_, betaInSlot_[p], RoundMode::CAST_NONE, curTok * BF16_PER_BLOCK);
            if (needLoadCurK) {
                Cast(qUb_, qInSlot_[p], RoundMode::CAST_NONE, curTok * ak);
                Cast(kUb_, kInSlot_[p], RoundMode::CAST_NONE, curTok * ak);
            }
            if (FAST_GDN_FUSED || useGateInKernel_) {
                Cast(aUb_, aInSlot_[p], RoundMode::CAST_NONE, curTok * BF16_PER_BLOCK);
            }
            if constexpr (!FAST_GDN_FUSED) {
                if (hasG_) {
                    Exp(gInSlot_[p], gInSlot_[p], curTok * FP32_PER_BLOCK);
                }
                if (hasGk_) {
                    Exp(gkInSlot_[p], gkInSlot_[p], curTok * ak);
                }
            }
            PipeBarrier<PIPE_V>();

            const bool doL2Norm = needLoadCurK && (FAST_GDN_FUSED || useQkL2Norm_);
            if (FAST_GDN_FUSED || useBetaSigmoid_ || useGateInKernel_ || doL2Norm) {
                RunInterleavedPreprocess(curTok, d.headIdx, doL2Norm);
                if constexpr (!FAST_GDN_FUSED) {
                    if (!hasGk_ && needLoadCurK) {
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            if constexpr (!FAST_GDN_FUSED) {
                if (needLoadCurK && hasGk_ && !doL2Norm && scale_ != 1.0f) {
                    Muls(qUb_, qUb_, scale_, curTok * ak);
                    PipeBarrier<PIPE_V>();
                }
            }

            // For non-fast !hasGk_, compute raw K@K^T & K@Q^T BEFORE the single V_S fence.
            // (FAST_GDN_FUSED already computed all <=24 raw Gram dots inside RunInterleavedPreprocess!)
            if constexpr (!FAST_GDN_FUSED) {
                if (!hasGk_ && needLoadCurK) {
                    for (uint32_t t = 1U; t < curTok; ++t) {
                        MatVecDot(kUb_, kUb_[t * ak], kkDotUb_[t * FP32_PER_BLOCK], t);
                    }
                    for (uint32_t t = 0U; t < curTok; ++t) {
                        MatVecDot(kUb_, qUb_[t * ak], kqDotUb_[t * FP32_PER_BLOCK], t + 1U);
                    }
                }
            }

            // Single V_S fence for betaUb_, g/aUb_, qRstd, kRstd, and raw kkDotUb_/kqDotUb_.
            SetFlag<HardEvent::V_S>(evtVS_);
            WaitFlag<HardEvent::V_S>(evtVS_);

            float betaVals[FUSED_TOKEN_CHUNK];
            float alphaVals[FUSED_TOKEN_CHUNK];
            float qRstd[FUSED_TOKEN_CHUNK];
            float kRstd[FUSED_TOKEN_CHUNK];
            for (uint32_t t = 0U; t < curTok; ++t) {
                betaVals[t] = betaUb_.GetValue(t * BF16_PER_BLOCK);
                if constexpr (FAST_GDN_FUSED) {
                    alphaVals[t] = aUb_.GetValue(t * BF16_PER_BLOCK);
                } else {
                    alphaVals[t] = useGateInKernel_ ? aUb_.GetValue(t * BF16_PER_BLOCK)
                                                    : (hasG_ ? gInSlot_[p].GetValue(t * FP32_PER_BLOCK) : 1.0f);
                }
            }
            if constexpr (!FAST_GDN_FUSED) {
                if (hasG_) {
                    usedSlotS = true;
                }
            }
            if (needLoadCurK) {
                if constexpr (FAST_GDN_FUSED) {
                    for (uint32_t t = 0U; t < curTok; ++t) {
                        qRstd[t] = kkDotUb_.GetValue(FP32_PER_BLOCK + t);
                        kRstd[t] = kkDotUb_.GetValue(curTok + t);
                        cachedQRstd_[t] = qRstd[t];
                    }
                    uint32_t gramIdx = 2U * curTok;
                    for (uint32_t t = 1U; t < curTok; ++t) {
                        for (uint32_t j = 0U; j < t; ++j) {
                            cachedKkDot_[t][j] = kqDotUb_.GetValue(gramIdx++) * kRstd[j] * kRstd[t];
                        }
                    }
                    for (uint32_t t = 0U; t < curTok; ++t) {
                        for (uint32_t j = 0U; j <= t; ++j) {
                            cachedKqDot_[t][j] = kqDotUb_.GetValue(gramIdx++) * kRstd[j] * qRstd[t];
                        }
                    }
                } else {
                    for (uint32_t t = 0U; t < curTok; ++t) {
                        qRstd[t] = useQkL2Norm_ ? kkDotUb_.GetValue(t) : scale_;
                        kRstd[t] = useQkL2Norm_ ? projUb_.GetValue(t) : 1.0f;
                        cachedQRstd_[t] = qRstd[t];
                    }
                    if (!hasGk_) {
                        for (uint32_t t = 0U; t < curTok; ++t) {
                            for (uint32_t j = 0U; j < t; ++j) {
                                cachedKkDot_[t][j] = kkDotUb_.GetValue(t * FP32_PER_BLOCK + j) * kRstd[j] * kRstd[t];
                            }
                            for (uint32_t j = 0U; j <= t; ++j) {
                                cachedKqDot_[t][j] = kqDotUb_.GetValue(t * FP32_PER_BLOCK + j) * kRstd[j] * qRstd[t];
                            }
                        }
                    }
                }
            }
            // Release PIPE_S reads on betaUb_ / aUb_ / kkDotUb_ / kqDotUb_ / projUb_ before PIPE_V writes.
            SetFlag<HardEvent::S_V>(evtSV_);
            WaitFlag<HardEvent::S_V>(evtSV_);

            // Normalize kUb_ in-place (for MatVecDot + k_window). Path A folds qRstd into 1D attnChunkUb_!
            if (doL2Norm) {
                for (uint32_t t = 0U; t < curTok; ++t) {
                    Muls(kUb_[t * ak], kUb_[t * ak], kRstd[t], ak);
                    if constexpr (!FAST_GDN_FUSED) {
                        if (hasGk_) {
                            Muls(qUb_[t * ak], qUb_[t * ak], qRstd[t], ak);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            if constexpr (!FAST_GDN_FUSED) {
                if (hasGk_ && effectiveHasG) {
                    for (uint32_t s = 0U; s < curTok; ++s) {
                        Muls(gkInSlot_[p][s * ak], gkInSlot_[p][s * ak], alphaVals[s], ak);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            if (FAST_GDN_FUSED || !hasGk_) {
                // Path A: no_gate or scalar g. Read-only S_eff + tiny 1D Axpy replay!
                float prefixP[FUSED_TOKEN_CHUNK];
                float decayPair[FUSED_TOKEN_CHUNK][FUSED_TOKEN_CHUNK];
                for (uint32_t t = 0U; t < curTok; ++t) {
                    prefixP[t] = (t == 0U) ? alphaVals[0] : (prefixP[t - 1U] * alphaVals[t]);
                    decayPair[t][t] = 1.0f;
                    for (int32_t j = static_cast<int32_t>(t) - 1; j >= 0; --j) {
                        decayPair[j][t] = decayPair[j + 1][t] * alphaVals[j + 1];
                    }
                }

                for (uint32_t t = 0U; t < curTok; ++t) {
                    const uint32_t qkOff = t * ak;
                    const uint32_t vOff = t * alignCurV;

                    MatVecDot(workState, kUb_[qkOff], projUb_, d.curV);
                    if (effectiveHasG) {
                        Muls(projUb_, projUb_, prefixP[t], d.curV);
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t j = 0U; j < t; ++j) {
                        const float aTj = decayPair[j][t] * cachedKkDot_[t][j];
                        Axpy(projUb_, vUb_[j * alignCurV], aTj, d.curV);
                        PipeBarrier<PIPE_V>();
                    }

                    Sub(vUb_[vOff], vUb_[vOff], projUb_, d.curV);
                    PipeBarrier<PIPE_V>();
                    Muls(vUb_[vOff], vUb_[vOff], betaVals[t], d.curV);
                    PipeBarrier<PIPE_V>();

                    MatVecDot(workState, qUb_[qkOff], attnChunkUb_[vOff], d.curV);
                    const float qMul = effectiveHasG ? (prefixP[t] * cachedQRstd_[t]) : cachedQRstd_[t];
                    if (FAST_GDN_FUSED || qMul != 1.0f) {
                        Muls(attnChunkUb_[vOff], attnChunkUb_[vOff], qMul, d.curV);
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t j = 0U; j <= t; ++j) {
                        const float bTj = decayPair[j][t] * cachedKqDot_[t][j];
                        Axpy(attnChunkUb_[vOff], vUb_[j * alignCurV], bTj, d.curV);
                        PipeBarrier<PIPE_V>();
                    }
                }

                // Batch all small MTE3 outputs (out, d_window, k_window, decay_window) in ONE V_MTE3 burst!
                WaitPendingSmallOutMte3();
                Cast(outBufUb_, attnChunkUb_, RoundMode::CAST_RINT, curTok * alignCurV);
                if (storeTok > 0U) {
                    Cast(dOutBufUb_, vUb_, RoundMode::CAST_ROUND, storeTok * alignCurV);
                    if (d.writeK) {
                        Cast(kOutUb_, kUb_, RoundMode::CAST_ROUND, storeTok * ak);
                    }
                    if constexpr (FAST_GDN_FUSED) {
                        if (d.writeDecay) {
                            DataCopy(decOutUb_, aUb_, {static_cast<uint16_t>(storeTok), 1, 1, 0});
                        }
                    } else if (d.writeDecay && decayMode_ != FUSED_DECAY_MODE_NONE) {
                        if (decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                            if (effectiveHasG) {
                                for (uint32_t s = 0U; s < storeTok; ++s) {
                                    Duplicate<float>(decOutUb_[s * ak], alphaVals[s], ak);
                                }
                            } else {
                                Duplicate<float>(decOutUb_, 1.0f, storeTok * ak);
                            }
                        } else {
                            if (useGateInKernel_) {
                                DataCopy(decOutUb_, aUb_, {static_cast<uint16_t>(storeTok), 1, 1, 0});
                            } else if (hasG_) {
                                DataCopy(decOutUb_, gInSlot_[p], storeTok * FP32_PER_BLOCK);
                            } else {
                                Duplicate<float>(decOutUb_, 1.0f, storeTok * FP32_PER_BLOCK);
                            }
                        }
                    }
                }

                if (needMaterialize) {
                    MaterializePathAChunk(workState, curTok, d.curV, alignCurV, brcbRepeats, effectiveHasG, prefixP,
                                          decayPair);
                }
            } else if constexpr (!FAST_GDN_FUSED) {
                // Path B: vector gk (or g + gk). Prepare kOutUb_ & decOutUb_ BEFORE kUb_ is decayed in-place!
                WaitPendingSmallOutMte3();
                if (storeTok > 0U) {
                    if (d.writeK) {
                        Cast(kOutUb_, kUb_, RoundMode::CAST_ROUND, storeTok * ak);
                    }
                    if (d.writeDecay && decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                        DataCopy(decOutUb_, gkInSlot_[p], storeTok * ak);
                    }
                }

                for (uint32_t t = 0U; t < curTok; ++t) {
                    const uint32_t qkOff = t * ak;
                    const uint32_t vOff = t * alignCurV;

                    if (t == 0U) {
                        DataCopy(vecTmp0Ub_, gkInSlot_[p], ak);
                    } else {
                        Mul(vecTmp0Ub_, vecTmp0Ub_, gkInSlot_[p][qkOff], ak);
                        MatVecMul(kUb_, gkInSlot_[p][qkOff], kUb_, t);
                    }
                    PipeBarrier<PIPE_V>();

                    if (t > 0U) {
                        MatVecDot(kUb_, kUb_[qkOff], kkDotUb_, t);
                    }
                    MatVecDot(kUb_, qUb_[qkOff], kqDotUb_, t + 1U);
                    SetFlag<HardEvent::V_S>(evtVS_);
                    WaitFlag<HardEvent::V_S>(evtVS_);
                    float aVec[FUSED_TOKEN_CHUNK];
                    float bVec[FUSED_TOKEN_CHUNK];
                    for (uint32_t j = 0U; j < t; ++j) {
                        aVec[j] = kkDotUb_.GetValue(j);
                    }
                    for (uint32_t j = 0U; j <= t; ++j) {
                        bVec[j] = kqDotUb_.GetValue(j);
                    }
                    SetFlag<HardEvent::S_V>(evtSV_);
                    WaitFlag<HardEvent::S_V>(evtSV_);

                    Mul(vecTmp1Ub_, vecTmp0Ub_, kUb_[qkOff], ak);
                    PipeBarrier<PIPE_V>();
                    MatVecDot(workState, vecTmp1Ub_, projUb_, d.curV);
                    for (uint32_t j = 0U; j < t; ++j) {
                        Axpy(projUb_, vUb_[j * alignCurV], aVec[j], d.curV);
                        PipeBarrier<PIPE_V>();
                    }

                    Sub(vUb_[vOff], vUb_[vOff], projUb_, d.curV);
                    PipeBarrier<PIPE_V>();
                    Muls(vUb_[vOff], vUb_[vOff], betaVals[t], d.curV);
                    PipeBarrier<PIPE_V>();

                    Mul(vecTmp1Ub_, vecTmp0Ub_, qUb_[qkOff], ak);
                    PipeBarrier<PIPE_V>();
                    MatVecDot(workState, vecTmp1Ub_, attnChunkUb_[vOff], d.curV);
                    for (uint32_t j = 0U; j <= t; ++j) {
                        Axpy(attnChunkUb_[vOff], vUb_[j * alignCurV], bVec[j], d.curV);
                        PipeBarrier<PIPE_V>();
                    }
                }

                Cast(outBufUb_, attnChunkUb_, RoundMode::CAST_RINT, curTok * alignCurV);
                if (storeTok > 0U) {
                    Cast(dOutBufUb_, vUb_, RoundMode::CAST_ROUND, storeTok * alignCurV);
                }

                if (needMaterialize) {
                    PipeBarrier<PIPE_V>();
                    MatVecMul(workState, vecTmp0Ub_, workState, d.curV);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t j = 0U; j < curTok; ++j) {
                        Brcb(workMatUb_, vUb_[j * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
                        PipeBarrier<PIPE_V>();
                        RankOneUpdate(workState, kUb_[j * ak], workMatUb_, d.curV);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            // Issue ONE batched MTE3 burst for all small outputs (overlapped with next task!).
            SetFlag<HardEvent::V_MTE3>(evtSmallOutVMte3_);
            WaitFlag<HardEvent::V_MTE3>(evtSmallOutVMte3_);

            const uint64_t outBase = (static_cast<uint64_t>(tokStart) * NV_ + d.headIdx) * realV_ + d.vStart;
            DataCopyExtParams outParams{
                static_cast<uint16_t>(curTok), static_cast<uint32_t>(static_cast<uint64_t>(d.curV) * sizeof(bfloat16_t)),
                static_cast<uint32_t>((alignCurV - d.curV) / BF16_PER_BLOCK),
                static_cast<uint32_t>((static_cast<uint64_t>(NV_) * realV_ - d.curV) * sizeof(bfloat16_t)), 0};
            DataCopyPad(outGm_[outBase], outBufUb_, outParams);

            if (storeTok > 0U) {
                const uint64_t ruBase =
                    (((d.bufSlot * 2ULL + d.cBank) * NV_ + d.headIdx) * windowLen_ + tokOff) * realV_ + d.vStart;
                DataCopyExtParams ruParams{static_cast<uint16_t>(storeTok),
                                           static_cast<uint32_t>(static_cast<uint64_t>(d.curV) * sizeof(half)),
                                           static_cast<uint32_t>((alignCurV - d.curV) / FP16_PER_BLOCK),
                                           static_cast<uint32_t>(static_cast<uint64_t>(realV_ - d.curV) * sizeof(half)),
                                           0};
                DataCopyPad(dWindowOutGm_[ruBase], dOutBufUb_, ruParams);

                if (d.writeK) {
                    const uint64_t rkBase =
                        (((d.bufSlot * 2ULL + d.cBank) * NK_ + d.kHeadIdx) * windowLen_ + tokOff) * rk;
                    const uint32_t alignKHalf = FAST_GDN_FUSED ? 128U : (CeilU32(rk, FP16_PER_BLOCK) * FP16_PER_BLOCK);
                    DataCopyExtParams rkParams{static_cast<uint16_t>(storeTok),
                                               static_cast<uint32_t>(rk * sizeof(half)),
                                               static_cast<uint32_t>((ak - alignKHalf) / FP16_PER_BLOCK), 0, 0};
                    DataCopyPad(kWindowOutGm_[rkBase], kOutUb_, rkParams);
                }
                if constexpr (FAST_GDN_FUSED) {
                    if (d.writeDecay) {
                        const uint64_t rdBase = dCurBankBase + tokOff;
                        DataCopyExtParams rdParams{static_cast<uint16_t>(storeTok), sizeof(float), 0, 0, 0};
                        DataCopyPad(decayWindowOutGm_[rdBase], decOutUb_, rdParams);
                    }
                } else if (d.writeDecay && decayMode_ != FUSED_DECAY_MODE_NONE) {
                    if (decayMode_ == FUSED_DECAY_MODE_VECTOR) {
                        const uint64_t rdBase = (dCurBankBase + tokOff) * rk;
                        const uint32_t alignKD = CeilU32(rk, FP32_PER_BLOCK) * FP32_PER_BLOCK;
                        DataCopyExtParams rdParams{static_cast<uint16_t>(storeTok),
                                                   static_cast<uint32_t>(rk * sizeof(float)),
                                                   static_cast<uint32_t>((ak - alignKD) / FP32_PER_BLOCK), 0, 0};
                        DataCopyPad(decayWindowOutGm_[rdBase], decOutUb_, rdParams);
                    } else {
                        const uint64_t rdBase = dCurBankBase + tokOff;
                        DataCopyExtParams rdParams{static_cast<uint16_t>(storeTok), sizeof(float), 0, 0, 0};
                        DataCopyPad(decayWindowOutGm_[rdBase], decOutUb_, rdParams);
                    }
                }
            }
            SetFlag<HardEvent::MTE3_V>(evtSmallOutMte3V_);
            hasPendingSmallOutMte3_ = true;
        }

        // Release slot p for the next PrefetchTask(p).
        SetFlag<HardEvent::V_MTE2>(evtVMte2_[p]);
        slotHasPendingV_[p] = true;
        if (usedSlotS) {
            SetFlag<HardEvent::S_MTE2>(evtSMte2_[p]);
            slotHasPendingS_[p] = true;
        }
    }

private:
    const FusedCurrentGatedDeltaRuleReplayssmTilingData *td_;
    TPipe *pipe_{nullptr};

    GlobalTensor<bfloat16_t> queryGm_;
    GlobalTensor<bfloat16_t> keyGm_;
    GlobalTensor<bfloat16_t> valueGm_;
    GlobalTensor<bfloat16_t> betaGm_;
    GlobalTensor<StateType> stateGm_;
    GlobalTensor<half> dWindowGm_;
    GlobalTensor<half> kWindowGm_;
    GlobalTensor<float> decayWindowGm_;
    GlobalTensor<int32_t> seqLenGm_;
    GlobalTensor<int32_t> stateIdxGm_;
    GlobalTensor<int32_t> bufIdxGm_;
    GlobalTensor<int32_t> prevAccGm_;
    GlobalTensor<int32_t> prevBankGm_;
    GlobalTensor<float> gGm_;
    GlobalTensor<float> gkGm_;
    GlobalTensor<bfloat16_t> aGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasFp32Gm_;
    GlobalTensor<bfloat16_t> dtBiasBf16Gm_;

    GlobalTensor<bfloat16_t> outGm_;
    GlobalTensor<StateType> stateOutGm_;
    GlobalTensor<half> dWindowOutGm_;
    GlobalTensor<half> kWindowOutGm_;
    GlobalTensor<float> decayWindowOutGm_;

    TBuf<TPosition::VECCALC> tmpBuf_;
    LocalTensor<int32_t> seqLenUb_;
    LocalTensor<int32_t> stateIdxUb_;
    LocalTensor<int32_t> bufIdxUb_;
    LocalTensor<int32_t> prevAccUb_;
    LocalTensor<int32_t> prevBankUb_;
    LocalTensor<float> aLogUb_;
    LocalTensor<float> dtBiasUb_;
    LocalTensor<bfloat16_t> dtBiasBf16Ub_;

    // Ping-pong state buffers
    LocalTensor<float> stateFp32Slot_[2];
    LocalTensor<bfloat16_t> stateIoSlot_[2];
    LocalTensor<float> stateFp32WorkUb_;
    LocalTensor<float> workMatUb_;

    // Persistent FP32 compute vectors
    LocalTensor<float> qUb_;
    LocalTensor<float> kUb_;
    LocalTensor<float> prevKUb_;
    LocalTensor<float> vecTmp1Ub_;
    LocalTensor<float> vecTmp0Ub_;
    LocalTensor<float> betaUb_;
    LocalTensor<float> aUb_;
    LocalTensor<float> gTmpUb_;
    LocalTensor<float> vUb_;
    LocalTensor<float> attnChunkUb_;
    LocalTensor<float> projUb_;
    LocalTensor<float> kkDotUb_;
    LocalTensor<float> kqDotUb_;

    // Per-slot MTE2 input staging buffers
    LocalTensor<half> prevUInSlot_[2];
    LocalTensor<half> prevKInSlot_[2];
    LocalTensor<float> prevDecInSlot_[2];
    LocalTensor<bfloat16_t> qInSlot_[2];
    LocalTensor<bfloat16_t> kInSlot_[2];
    LocalTensor<bfloat16_t> vInSlot_[2];
    LocalTensor<bfloat16_t> betaInSlot_[2];
    LocalTensor<float> gInSlot_[2];
    LocalTensor<bfloat16_t> aInSlot_[2];
    LocalTensor<float> gkInSlot_[2];

    // Small MTE3 output staging buffers
    LocalTensor<bfloat16_t> outBufUb_;
    LocalTensor<half> dOutBufUb_;
    LocalTensor<half> kOutUb_;
    LocalTensor<float> decOutUb_;

    // Pre-allocated hardware event IDs (auto-sync=off)
    TEventID evtMte2V_[2]{};
    TEventID evtMte2S_[2]{};
    TEventID evtVMte2_[2]{};
    TEventID evtSMte2_[2]{};
    TEventID evtMte3Mte2_[2]{};
    TEventID evtMte3V_[2]{};
    TEventID evtMetaMte2S_{};
    TEventID evtMetaSMte2_{};
    TEventID evtZeroVMte2_{};
    TEventID evtVS_{};
    TEventID evtSV_{};
    TEventID evtStateVMte3_{};
    TEventID evtSmallOutVMte3_{};
    TEventID evtSmallOutMte3V_{};
    TEventID evtChunkMte2V_{};
    TEventID evtChunkMte2S_{};
    TEventID evtChunkVMte2_{};
    TEventID evtChunkSMte2_{};

    // Event tracking state
    bool slotHasMte2S_[2]{false, false};
    bool slotHasPendingV_[2]{false, false};
    bool slotHasPendingS_[2]{false, false};
    bool slotHasPendingStateMte3_[2]{false, false};
    bool slotHasPendingStateMte3V_[2]{false, false};
    bool hasPendingSmallOutMte3_{false};

    // GQA cached dot products & q rstd*scale (reused across value heads sharing kHeadIdx)
    float cachedKkDot_[FUSED_TOKEN_CHUNK][FUSED_TOKEN_CHUNK]{};
    float cachedKqDot_[FUSED_TOKEN_CHUNK][FUSED_TOKEN_CHUNK]{};
    float cachedQRstd_[FUSED_TOKEN_CHUNK]{};
    bool prevPrefetchValid_{false};
    uint32_t prevPrefetchBatch_{0};
    uint32_t prevPrefetchKHead_{0};

    uint32_t blockIdx_{0};
    uint32_t blockNum_{1};
    uint32_t B_{0};
    uint32_t T_{0};
    uint32_t NK_{0};
    uint32_t realK_{0};
    uint32_t alignK_{0};
    uint32_t NV_{0};
    uint32_t alignNv_{0};
    uint32_t realV_{0};
    uint32_t sBlockNum_{0};
    uint32_t bufSlots_{0};
    uint32_t headRatio_{1};
    uint32_t windowLen_{4};
    uint32_t vStep_{0};
    uint32_t alignVStep_{0};
    uint32_t numVTiles_{1};
    uint32_t totalTasks_{0};
    uint32_t workMatElems_{0};
    uint32_t stateBufNum_{1};
    uint32_t dotRowChunk_{32};
    uint32_t decayMode_{FUSED_DECAY_MODE_NONE};
    uint64_t stateStride0_{0};
    uint64_t stateStride1_{0};
    uint64_t qStride0_{0};
    uint64_t kStride0_{0};
    uint64_t vStride0_{0};
    uint64_t betaStride0_{0};
    uint64_t aStride0_{0};
    float scale_{1.0f};
    bool hasG_{false};
    bool hasGk_{false};
    bool useQkL2Norm_{false};
    bool useGateInKernel_{false};
    bool useBetaSigmoid_{false};
    bool dtBiasFp32_{true};
    bool metaLoaded_{false};
    uint32_t metaChunkStart_{0};
    uint32_t trackedBatch_{0};
    uint32_t trackedSeq0_{0};
};

} // namespace FusedCurrentGatedDeltaRuleReplayssm

#endif // FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_ARCH22_H
