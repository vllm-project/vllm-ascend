/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_fused_recurrent_quant.h
 * \brief Fused GDN decode recurrent kernel with int8 state pool.
 *
 * Node 2.2 self-built operator (workflow3). The recurrent math below is a
 * verbatim clone of the vendor recurrent_gated_delta_rule kernel (fla_npu
 * wheel, 628-line variant) with the fp32/bf16 state tensor replaced by an
 * int8 pool plus a per-(slot, head, Dv-row) fp32 scale pool:
 *
 *   dequant (once per v-block, before the token loop):
 *       state_f32[j,k] = int8_state[j,k] * scale[j]            (j over Dv rows)
 *   recurrent math (per token, order pinned to the vendor kernel):
 *       decay -> k_state -> delta -> attn=v-delta -> delta*=beta
 *       -> state += delta (x) k -> attn = state . q
 *   requant (per token, after the math):
 *       amax[j] = max_k |state_f32[j,k]|
 *       scale[j] = amax[j] > 0 ? amax[j] / 127 : 1.0
 *       q[j,k]   = clamp(round_half_away(state_f32[j,k] / scale[j]), +-127)
 *
 * round_half_away(d) = sign(d) * floor(|d| + 0.5), which is bit-identical to
 * the golden formula where(d >= 0, floor(d + 0.5), ceil(d - 0.5)) (exact
 * identity for IEEE fp32: floor(-x) = -ceil(x) and fl(-a-b) = -fl(a+b)).
 *
 * Deviations from the vendor kernel (all documented in the 2.2 report):
 *  1. sBlockNum bounds check on every state-pool index (507057 immunization):
 *     an out-of-range slot drops that token's/slot's state+scale GM access;
 *     attn is still produced. The calling wrapper is responsible for logging.
 *  2. V->S sync before the beta_/gama_ GetValue reads (spike finding N1: the
 *     vendor kernel reads UB written on the V pipeline from the S pipeline
 *     without a HardEvent::V_S handshake).
 *  3. int8/int32/fp32 mixed dtypes: state queues are int8, scale queues fp32.
 */

#ifndef __GDN_FUSED_RECURRENT_QUANT_KERNEL_H_
#define __GDN_FUSED_RECURRENT_QUANT_KERNEL_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "gdn_fused_recurrent_quant_tiling_data.h"

namespace GdnFusedRecurrentQuant {

using namespace matmul;
using namespace AscendC;
constexpr uint64_t BUFFER_NUM = 1;
constexpr uint32_t MAX_OUT_BUFFER_NUM = 2;
constexpr uint64_t MAX_MTP = 8;
constexpr uint64_t BF16_NUM_PER_BLOCK = 16;
constexpr uint64_t FP32_NUM_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LENTH = 64; // 256Byte for float
constexpr uint32_t MAX_REPEAT_TIME = 255;
constexpr uint32_t ADD_FOLD_REDUCE_MIN_K = 128;

// Row-count padding for the mask-domain invariant (see the note at
// RequantState): every V op must be issued with a mask whose lowered
// set_vector_mask has ALL 64 low bits set, i.e. the element count per repeat
// is exactly 64 (-> (0, FULL)) or 128 (-> (FULL, FULL), what Brcb's internal
// ResetMask writes).  A partial count c < 64 would program mask-low =
// (1 << c) - 1, and ANY vector op that executes while that value is live
// processes only c lanes -- the scalar pipe runs arbitrarily far ahead, so
// the victim can be any later op, not just the partial one.  Row counts are
// therefore padded up to a full repeat: the op over-processes into pad lanes
// that are never consumed (callers guarantee ceil-64 buffer padding and that
// only [0, rows) is read back).
constexpr __aicore__ uint32_t RGDRQPadRows(uint32_t rows)
{
    return (rows + REPEAT_LENTH - 1) / REPEAT_LENTH * REPEAT_LENTH;
}
constexpr float QUANT_QMAX = 127.0f;

#ifndef RGDRQ_ENABLE_ADD_FOLD_REDUCE
#define RGDRQ_ENABLE_ADD_FOLD_REDUCE 1
#endif

struct RGDRQInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR gama;
    GM_ADDR gamaK;
    GM_ADDR beta;
    GM_ADDR initState;        // int8 state pool [sBlock, Nv, Dv, Dk]
    GM_ADDR initScale;        // fp32 scale pool [sBlock, Nv, Dv, 1]
    GM_ADDR cuSeqlens;
    GM_ADDR ssmStateIndices;
    GM_ADDR numAcceptedTokens;
    GM_ADDR attnOut;          // bf16 out [T, Nv, Dv]
    GM_ADDR finalState;       // int8 state pool (in-place with initState)
    GM_ADDR finalScale;       // fp32 scale pool (in-place with initScale)
    GM_ADDR workspace;        // aclnn workspace (unused functionally; entry convention)
};

class RGDRQ {
public:
    __aicore__ inline RGDRQ(const GdnFusedRecurrentQuantTilingData *tilingData)
    {
        B_ = tilingData->b;
        T_ = tilingData->t;
        NK_ = tilingData->nk;
        realK_ = tilingData->dk;
        NV_ = tilingData->nv;
        realV_ = tilingData->dv;
        scale_ = tilingData->scale;
        sBlockNum_ = tilingData->sBlockNum;
        stateStride0_ = tilingData->stateStride0;
        stateStride1_ = tilingData->stateStride1;
        stateStride2_ = tilingData->stateStride2;
        scaleStride0_ = tilingData->scaleStride0;
        scaleStride1_ = tilingData->scaleStride1;
        scaleStride2_ = tilingData->scaleStride2;
        hasAcceptedTokens_ = (tilingData->hasAcceptedTokens == 1);
        hasGama_ = (tilingData->hasGama == 1);
        hasGamaK_ = (tilingData->hasGamaK == 1);
        useAddFoldReduce_ = (RGDRQ_ENABLE_ADD_FOLD_REDUCE != 0);
        vStep_ = tilingData->vStep;
        stateOutBufferNum_ = (tilingData->stateOutBufferNum == MAX_OUT_BUFFER_NUM) ? MAX_OUT_BUFFER_NUM : BUFFER_NUM;
        attnOutBufferNum_ = (tilingData->attnOutBufferNum == MAX_OUT_BUFFER_NUM) ? MAX_OUT_BUFFER_NUM : BUFFER_NUM;
        restUbSize_ = tilingData->ubRestBytes;
        alignK_ = Ceil(tilingData->dk, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        alignV_ = Ceil(tilingData->dv, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        load = 0;
        usedblk = 0;
        // 3.1 TUNING: per-head q/k/v prefetch bookkeeping.  No issue is
        // pending before Process() runs; the first assigned head of the
        // first window issues inline (ProcessHead's !qkvIssued_ path).
        qkvIssued_ = false;
        pendVOffset_ = 0;
        pendQkOffset_ = 0;
    }

    __aicore__ inline void Init(const RGDRQInitParams &initParams, TPipe *pipe)
    {
        uint64_t blockDim = GetBlockNum();
        blockIdx = GetBlockIdx();
        if (blockIdx >= blockDim) {
            return;
        }
        pipe_ = pipe;
        SetGlobalTensors(initParams);
        InitLocalBuffers();
    }

    __aicore__ inline void SetGlobalTensors(const RGDRQInitParams &initParams)
    {
        queryGm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.query);
        keyGm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.key);
        valueGm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.value);
        gamaGm_.SetGlobalBuffer((__gm__ float *)initParams.gama);
        gamaKGm_.SetGlobalBuffer((__gm__ float *)initParams.gamaK);
        betaGm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.beta);
        initStateGm_.SetGlobalBuffer((__gm__ int8_t *)initParams.initState);
        initScaleGm_.SetGlobalBuffer((__gm__ float *)initParams.initScale);        cuSeqlensGm_.SetGlobalBuffer((__gm__ int32_t *)initParams.cuSeqlens);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t *)initParams.ssmStateIndices);
        numAcceptedTokensGm_.SetGlobalBuffer((__gm__ int32_t *)initParams.numAcceptedTokens);
        finalStateGm_.SetGlobalBuffer((__gm__ int8_t *)initParams.finalState);
        finalScaleGm_.SetGlobalBuffer((__gm__ float *)initParams.finalScale);
        attnOutGm_.SetGlobalBuffer((__gm__ bfloat16_t *)initParams.attnOut);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        uint32_t cubeSize = alignK_ * vStep_ * sizeof(float);
        // Row-scratch regions are padded to one full 64-lane repeat
        // (RGDRQPadRows; mask-domain note at RequantState).  With the tiling
        // clamping vStep_ <= 64 the pad is exactly 256B per region.
        uint32_t padVSize = RGDRQPadRows(vStep_) * sizeof(float);
        uint32_t vSize = MAX_MTP * alignV_ * sizeof(float);
        uint32_t kSize = MAX_MTP * alignK_ * sizeof(float);
        uint32_t betaUbSize =
            Ceil(MAX_MTP * NV_, REPEAT_LENTH) * REPEAT_LENTH * sizeof(float);
        pipe_->InitBuffer(qInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(kInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(vInQueue_, BUFFER_NUM, MAX_MTP * alignV_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(stateInQueue_, BUFFER_NUM, alignK_ * vStep_ * sizeof(int8_t));
        pipe_->InitBuffer(scaleInQueue_, BUFFER_NUM, vStep_ * sizeof(float));
        if (hasGama_) {
            // padded so the ExpMasked over-process (full-64 repeat) stays
            // inside the queue slot
            pipe_->InitBuffer(gamaInQueue_, BUFFER_NUM,
                              RGDRQPadRows(MAX_MTP * NV_) * sizeof(float));
        }
        if (hasGamaK_) {
            pipe_->InitBuffer(gamaKInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(float));
        }
        pipe_->InitBuffer(betaInQueue_, BUFFER_NUM,
                          RGDRQPadRows(MAX_MTP * NV_) * sizeof(bfloat16_t));
        // stateOut slot carries a +REPEAT_LENTH pad: the half->int8 requant
        // cast may over-process one extra 64-lane chunk end when it executes
        // with a (FULL, FULL) mask (mask-domain note at RequantState); the
        // pad keeps that write inside the slot instead of a pending
        // ping-pong slot.  The GM store is exact-count either way.
        pipe_->InitBuffer(stateOutQueue_, stateOutBufferNum_, alignK_ * vStep_ * sizeof(int8_t) + REPEAT_LENTH);
        pipe_->InitBuffer(attnOutQueue_, attnOutBufferNum_,
                          RGDRQPadRows(vStep_) * sizeof(bfloat16_t));
        pipe_->InitBuffer(scaleOutQueue_, stateOutBufferNum_,
                          RGDRQPadRows(vStep_) * sizeof(float));
        pipe_->InitBuffer(tmpBuff, restUbSize_);
        uint32_t buffOffset = 0;
        deltaInUb = tmpBuff.GetWithOffset<float>(RGDRQPadRows(vStep_), buffOffset);
        buffOffset += padVSize;
        attnInUb = tmpBuff.GetWithOffset<float>(RGDRQPadRows(vStep_), buffOffset);
        buffOffset += padVSize;
        rowTmpInUb = tmpBuff.GetWithOffset<float>(RGDRQPadRows(vStep_), buffOffset);
        buffOffset += padVSize;
        vInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(MAX_MTP * alignV_), buffOffset);
        buffOffset += vSize;
        qInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(MAX_MTP * alignK_), buffOffset);
        buffOffset += kSize;
        kInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(MAX_MTP * alignK_), buffOffset);
        buffOffset += kSize;
        stateInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        broadTmpInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        quantTmpInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        betaInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(betaUbSize), buffOffset);
        buffOffset += betaUbSize;
        maskUb = tmpBuff.GetWithOffset<uint8_t>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        // 6.2 OPT: hoisted requant constant rows (zero / +0.5 / -0.5, one
        // 64-lane fp32 row each = 768B; mirrored in op_host fixedBytesFor and
        // ubRestBytes).  RequantState reads them with srcRepStride=0
        // broadcast repeats instead of rebuilding a count-wide zero vector
        // (one full Duplicate pass) every token.
        buffOffset += static_cast<uint32_t>(alignK_ * vStep_);
        conZeroUb = tmpBuff.GetWithOffset<float>(REPEAT_LENTH, buffOffset);
        buffOffset += REPEAT_LENTH * sizeof(float);
        conPosHalfUb = tmpBuff.GetWithOffset<float>(REPEAT_LENTH, buffOffset);
        buffOffset += REPEAT_LENTH * sizeof(float);
        conNegHalfUb = tmpBuff.GetWithOffset<float>(REPEAT_LENTH, buffOffset);
        buffOffset += REPEAT_LENTH * sizeof(float);

        // NORM-MASK DOMAIN PIN (race-hardening, see RequantState).  The whole
        // kernel is restricted to norm-mask ops: program the scalar mask
        // registers once, before any V op has been issued (so the config
        // cannot race anything), and never leave that domain.  Every norm
        // overload with a 64-lane mask lowers to the identical
        // set_vector_mask(0, full64) pair, so their unbarriered scalar writes
        // are no-ops against the value below: whatever the scalar pipe's
        // run-ahead depth, every V op always reads (norm, high=0, low=full).
        SetMaskNorm();
        SetVectorMask<uint16_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        // 6.2 OPT: write the requant constant rows once, after the pin -- the
        // pin's scalar mask writes are unbarriered, so any V op issued before
        // them could race the config (mask-domain note above).  These are the
        // kernel's first V ops, so nothing can race them either way; the
        // trailing barrier keeps the rows defined before any consumer runs.
        // The rows must survive the whole kernel lifetime (all per-unit
        // scratch regions are recycled every token), hence the dedicated
        // slices above rather than a scratch reuse.
        Duplicate(conZeroUb, 0.0f, REPEAT_LENTH, 1, 1, 8);
        Duplicate(conPosHalfUb, 0.5f, REPEAT_LENTH, 1, 1, 8);
        Duplicate(conNegHalfUb, -0.5f, REPEAT_LENTH, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeAvgload()
    {
        // actual_seq_lengths is the production hybrid table built by
        // vllm_ascend::ops::gdn_attn_builder::_build_actual_seq_lengths and
        // consumed identically by the vendor recurrent_gated_delta_rule
        // kernel: entry 0 is the global token start offset
        // (query_start_loc[0]) and entries 1..B are the PER-SEQUENCE token
        // counts (diff of query_start_loc).  It is NOT a prefix-sum table,
        // so the total token count is the sum of entries 1..B.
        uint64_t realT = 0;
        for (uint64_t batch_i = 1; batch_i < B_ + 1; batch_i++) {
            realT += cuSeqlensGm_.GetValue(batch_i);
        }
        avgload = Ceil(realT * NV_, GetBlockNum());
    }

    __aicore__ inline void Process()
    {
        ComputeAvgload();
        int32_t seq1 = cuSeqlensGm_.GetValue(0);
        for (uint64_t batch_i = 0; batch_i < B_; batch_i++) {
            // actual_seq_lengths format (see ComputeAvgload): cu[i+1] is the
            // token count of sequence i, not its end offset; seq1 walks the
            // token dimension by accumulating the lengths, matching
            // vllm_ascend::_build_actual_seq_lengths and the vendor kernel.
            // Feeding a prefix-sum table instead makes every later sequence
            // over-long, trips the (seq0 + seqLen) > T_ guard and silently
            // aborts Process(), leaving the later batches unwritten.
            int32_t seqLen = cuSeqlensGm_.GetValue(batch_i+1);
            if (seqLen <= 0) {
                continue;
            }
            if (seqLen > static_cast<int32_t>(MAX_MTP)) {
                return;
            }
            if (seq1 < 0 || seq1 > static_cast<int32_t>(T_) || (seq1 + seqLen) > static_cast<int32_t>(T_)) {
                return;
            }
            int32_t seq0 = seq1;
            seq1 += seqLen;
            uint32_t copyFlag = 0;
            uint64_t stateOffset = 0;
            bool seqStateValid = true;
            bool gamaLoaded = false;
            for (uint64_t head_i = 0; head_i < NV_; head_i++) {
                if (!IsCurrentBlock(seq1 - seq0)) {
                    continue;
                }
                copyFlag++;
                if (copyFlag == 1) {
                    int32_t stateTokenIdx = seq0;
                    if (hasAcceptedTokens_) {
                        int32_t acceptedTokenNum = numAcceptedTokensGm_.GetValue(batch_i);
                        if (acceptedTokenNum <= 0 || acceptedTokenNum > seqLen) {
                            return;
                        }
                        stateTokenIdx = seq0 + acceptedTokenNum - 1;
                    }
                    int32_t initSlot = ssmStateIndicesGm_.GetValue(stateTokenIdx);
                    if (initSlot < 0 || static_cast<uint32_t>(initSlot) >= sBlockNum_) {
                        // Deviation 1 (507057 immunization): the init state slot of this
                        // sequence is out of the pool range; drop the whole sequence's
                        // state/scale GM access (and its out rows, which stay
                        // unwritten) instead of OOB-reading like the stock
                        // kernel. Deterministic on every block; the wrapper logs it.
                        // Skip the remaining heads through the flag instead of
                        // break: an early break fell through to the gama
                        // FreeTensor below with a gamaInUb that was never
                        // allocated for this batch (g path), corrupting the
                        // queue accounting and hanging the vector pipe.
                        seqStateValid = false;
                    } else {
                        stateOffset = static_cast<uint64_t>(initSlot);
                        CopyInGamaBeta(seq0, seq1);
                        gamaLoaded = hasGama_;
                    }
                }
                if (!seqStateValid) {
                    continue;
                }
                ProcessHead(seq0, seq1, head_i, stateOffset);
            }
            if (hasGama_ && gamaLoaded) {
                gamaInQueue_.FreeTensor(gamaInUb);
            }
        }
    }

private:
    __aicore__ inline void IssueQKV(uint64_t vOffset, uint64_t qkOffset, int32_t seqLen)
    {
        // 3.1 TUNING: async half of the former CopyInQKV.  Issues the q/k/v
        // GM->UB copies and enqueues them WITHOUT waiting, so the MTE2
        // transfers for the next processed head fly under the current head's
        // vector compute (msprof bs32: vec pipe 81% busy, MTE2 only 2% -- the
        // copies are cheap but their LATENCY sat on the per-head critical
        // path).  The sync half (DeQue + cast) is CastQKV below; the
        // hasGamaK_ path stays fully synchronous inside CastQKV (its queue is
        // BUFFER_NUM=1 and the tensor is held until the end of the head, so
        // prefetching it across heads would deadlock the single slot; the
        // production g-only path never takes that branch).
        LocalTensor<bfloat16_t> qLocal = qInQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> kLocal = kInQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> vLocal = vInQueue_.AllocTensor<bfloat16_t>();
        DataCopyExtParams qkInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((NK_ - 1) * realK_ * sizeof(bfloat16_t)), 0, 0};
        DataCopyExtParams vInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realV_ * sizeof(bfloat16_t)),
                                    static_cast<uint32_t>((NV_ - 1) * realV_ * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadExtParams<bfloat16_t> qkPadParams{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
        DataCopyPadExtParams<bfloat16_t> vPadParams{true, 0, static_cast<uint8_t>(alignV_ - realV_), 0};
        DataCopyPad(qLocal, queryGm_[qkOffset], qkInParams, qkPadParams);
        DataCopyPad(kLocal, keyGm_[qkOffset], qkInParams, qkPadParams);
        DataCopyPad(vLocal, valueGm_[vOffset], vInParams, vPadParams);
        qInQueue_.EnQue<bfloat16_t>(qLocal);
        kInQueue_.EnQue<bfloat16_t>(kLocal);
        vInQueue_.EnQue<bfloat16_t>(vLocal);
    }

    __aicore__ inline void CastQKV(uint64_t vOffset, uint64_t qkOffset, int32_t seqLen)
    {
        // 3.1 TUNING: sync half of the former CopyInQKV (DeQue + cast +
        // free).  vOffset/qkOffset are kept for signature parity and the
        // hasGamaK_ path below; the queued tensors are the ones issued by the
        // matching IssueQKV (same call site, one head of prefetch distance).
        if (hasGamaK_) {
            uint32_t alignKGamma = Ceil(realK_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK;
            uint32_t stride = alignKGamma < alignK_ ? 1 : 0;
            // gk lives as [T, NK, Dk] fp32 and is SHARED by the NV_/NK_ v-heads
            // of each k-head: the per-token GM stride is (NK_-1)*realK_ bytes,
            // and the (token, k-head) base offset is exactly qkOffset (which
            // already applies the kh = head_i / (NV_/NK_) mapping).  The
            // historical form derived both from vOffset, i.e. per v-head
            // layout [T, NV_, Dk]: for NV_ == NK_ it coincided, and for
            // NV_ > NK_ (e.g. the 27B shape NV_=8/NK_=2) every head >= NK_
            // read the wrong row of exp(gk) and corrupted the state.
            DataCopyExtParams gkInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realK_ * sizeof(float)),
                                         static_cast<uint32_t>((NK_ - 1) * realK_ * sizeof(float)), stride, 0};
            DataCopyPadExtParams<float> gkPadParams{true, 0, static_cast<uint8_t>(alignKGamma - realK_), 0};
            LocalTensor<float> gamaKLocal = gamaKInQueue_.AllocTensor<float>();
            // Mask-form Duplicate (mask-domain note at RequantState): the
            // count-form overload switches the vector unit into mask-counter
            // mode, and that scalar mode switch races backwards onto any V op
            // still in flight.  alignK_ * seqLen is a multiple of
            // REPEAT_LENTH, so plain repeat batches suffice.
            uint32_t gkZeroCount = alignK_ * seqLen;
            Duplicate<float>(gamaKLocal, 0, REPEAT_LENTH,
                             static_cast<uint8_t>(gkZeroCount / REPEAT_LENTH), 1, 8);
            TEventID evevtIdVtoMte2 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(evevtIdVtoMte2);
            WaitFlag<HardEvent::V_MTE2>(evevtIdVtoMte2);
            DataCopyPad(gamaKLocal, gamaKGm_[qkOffset], gkInParams, gkPadParams);
            gamaKInQueue_.EnQue<float>(gamaKLocal);
            gamaKInUb = gamaKInQueue_.DeQue<float>();
            ExpMasked(gamaKInUb, gamaKInUb, alignK_ * seqLen);
            AscendC::PipeBarrier<PIPE_V>();
        }
        LocalTensor<bfloat16_t> qLocal = qInQueue_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> kLocal = kInQueue_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> vLocal = vInQueue_.DeQue<bfloat16_t>();
        // Norm-mask repeat form (mask-domain pin: see InitLocalBuffers /
        // RequantState).  bf16->fp32 vconv consumes 64 bf16 (srcRepStride = 4
        // blocks) and produces 64 fp32 (dstRepStride = 8 blocks) per repeat;
        // the mask is a 64-lane fp32 bitmask, all-ones for a full repeat.
        // The cast length is padded to a full repeat: a repeat-form cast with
        // rep = count/64 silently DROPS the whole tail when count < 64
        // (rep == 0) -- for seqLen == 1 that disabled the v cast entirely for
        // dv < 64 and made every downstream read consume stale UB (the
        // intermittent jitter / catastrophic-scale signature).  Pad lanes read
        // queue-slot garbage (slots are not zero-filled) and are never
        // consumed: pad rows beyond the last token's region only feed pad
        // rows of the per-token outputs, which the exact-count GM stores
        // drop; rowTmp's historical over-extension covers the rest.
        UnaryRepeatParams castCon{1, 1, 8, 4}; // fp32 dst / bf16 src, contiguous
        UnaryRepeatParams uniCon{1, 1, 8, 8};  // fp32/fp32 contiguous
        uint32_t qkCastLen = RGDRQPadRows(alignK_ * seqLen);
        uint8_t qkReps = static_cast<uint8_t>(qkCastLen / REPEAT_LENTH);
        Cast(qInUb, qLocal, AscendC::RoundMode::CAST_NONE, REPEAT_LENTH, qkReps, castCon);
        Cast(kInUb, kLocal, AscendC::RoundMode::CAST_NONE, REPEAT_LENTH, qkReps, castCon);
        uint32_t vCastLen = RGDRQPadRows(alignV_ * seqLen);
        uint8_t vReps = static_cast<uint8_t>(vCastLen / REPEAT_LENTH);
        Cast(vInUb, vLocal, AscendC::RoundMode::CAST_NONE, REPEAT_LENTH, vReps, castCon);
        AscendC::PipeBarrier<PIPE_V>();
        Muls(qInUb, qInUb, scale_, REPEAT_LENTH, qkReps, uniCon);
        qInQueue_.FreeTensor(qLocal);
        kInQueue_.FreeTensor(kLocal);
        vInQueue_.FreeTensor(vLocal);
    }

    __aicore__ inline void CopyInQKV(uint64_t vOffset, uint64_t qkOffset, int32_t seqLen)
    {
        // 3.1 TUNING: legacy synchronous path, now IssueQKV + CastQKV.  Kept
        // as one function so any future caller keeps the old semantics.
        IssueQKV(vOffset, qkOffset, seqLen);
        CastQKV(vOffset, qkOffset, seqLen);
    }

    __aicore__ inline void PrefetchState(uint64_t stateOffest, uint64_t scaleOffset, uint32_t curSingleV)
    {
        LocalTensor<int8_t> stateLocal = stateInQueue_.AllocTensor<int8_t>();
        DataCopyExtParams stateInParams{static_cast<uint16_t>(curSingleV),
                                        static_cast<uint16_t>(realK_ * sizeof(int8_t)), 0, 0, 0};
        DataCopyPadExtParams<int8_t> padParams{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
        DataCopyPad(stateLocal, initStateGm_[stateOffest], stateInParams, padParams);
        stateInQueue_.EnQue<int8_t>(stateLocal);
        LocalTensor<float> scaleLocal = scaleInQueue_.AllocTensor<float>();
        // per-(block, nv) scale rows are contiguous ([Dv, 1] fp32); copy as ONE
        // block.  A multi-block {curSingleV, 4B} layout hits the MTE2 <32B
        // blockLen hazard: the multi-block form replicates every value 8x
        // (observed during bring-up; rows must be copied as one block).
        DataCopyExtParams scaleInParams{1, static_cast<uint32_t>(curSingleV * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> scalePadParams{true, 0, 0, 0.0f};
        DataCopyPad(scaleLocal, initScaleGm_[scaleOffset], scaleInParams, scalePadParams);
        scaleInQueue_.EnQue<float>(scaleLocal);
    }

    __aicore__ inline void LoadPrefetchedState(uint32_t curSingleV)
    {
        // fused dequant-on-read: state_f32 = int8 * scale (golden: triton
        // _dequant_gather_ssm_states_kernel, values.to(fp32) * scale[:, None]).
        // dav_c220 has no direct int8->fp32 vconv; int8 values are exactly
        // representable in half, so the two-step int8->half->fp32 cast is
        // bit-exact (halfTmp aliases quantTmpInUb: 2 bytes/elem needed,
        // 4 bytes/elem available).
        //
        // 3.1 TUNING (profiling: vec pipe 81% busy at bs32, driven by the
        // per-64-lane cast loops): the historical per-chunk loop issued
        // 2 * count/64 repeat-1 casts plus one barrier per chunk pair.
        // Both casts are pure repeat-form instructions -- stCount is always
        // a multiple of REPEAT_LENTH (alignK_ is a multiple of 16 and
        // curSingleV a multiple of 8, so stCount/64 >= 1) -- so the whole
        // dequant lowers to TWO repeat-batched casts.  Per-element math,
        // rounding modes and the int8->half->fp32 two-step identity are
        // unchanged (same instructions, more repeats; the element index
        // mapping below is 1:1 in every dtype pair).
        LocalTensor<int8_t> stateLocal = stateInQueue_.DeQue<int8_t>();
        LocalTensor<float> scaleLocal = scaleInQueue_.DeQue<float>();
        LocalTensor<half> halfTmp = quantTmpInUb.ReinterpretCast<half>();
        // Norm-mask repeat form (mask-domain pin: see InitLocalBuffers /
        // RequantState).  stCount = alignK_ * curSingleV is always a multiple
        // of REPEAT_LENTH, so no tail block exists.
        // int8->half: dst 64 half = 128B = 4 blocks, src 64 int8 = 64B = 2 blocks.
        // half->fp32: dst 64 fp32 = 256B = 8 blocks, src 64 half = 4 blocks.
        UnaryRepeatParams castI8H{1, 1, 4, 2};
        UnaryRepeatParams castH32F{1, 1, 8, 4};
        uint32_t stCount = alignK_ * curSingleV;
        uint8_t stReps = static_cast<uint8_t>(stCount / REPEAT_LENTH);
        Cast(halfTmp, stateLocal, AscendC::RoundMode::CAST_NONE, REPEAT_LENTH, stReps, castI8H);
        AscendC::PipeBarrier<PIPE_V>();
        Cast(stateInUb, halfTmp, AscendC::RoundMode::CAST_NONE, REPEAT_LENTH, stReps, castH32F);
        AscendC::PipeBarrier<PIPE_V>();
        BcastRowTo2D(scaleLocal, broadTmpInUb, quantTmpInUb, curSingleV);
        BinaryRepeatParams binCon{1, 1, 1, 8, 8, 8};
        Mul(stateInUb, stateInUb, broadTmpInUb, REPEAT_LENTH, stReps, binCon);
        AscendC::PipeBarrier<PIPE_V>();
        stateInQueue_.FreeTensor(stateLocal);
        scaleInQueue_.FreeTensor(scaleLocal);
    }

    /*!
     * \brief Deterministic {rows,1} -> {rows, alignK_} row broadcast.
     *
     * Replaces adv_api Broadcast<float,2,1>: the high-level API switches the
     * vector unit into mask-counter mode (SetMaskCount / SetVectorMask /
     * SetMaskNorm / ResetMask are SCALAR-pipe config ops interleaved with
     * V-pipe Brcb/Copy ops).  During bring-up that race left some rows of the
     * destination unwritten, and the stale rows (zeros left by the previous
     * token's q*state) zeroed whole dequant state rows -> amax=0 -> the
     * zero-amax fallback wrote scale=1.0.  This version uses only basic ops
     * in normal mask mode with an explicit element mask: Brcb replicates
     * each row value into one 32B block, then Copy passes widen every row
     * from 8 floats to alignK_ in REPEAT_LENTH steps.
     * wide8 must hold rows*8 floats (32B per row) of scratch.
     */
    __aicore__ inline void BcastRowTo2D(const LocalTensor<float> &vec, LocalTensor<float> &dst,
                                        LocalTensor<float> &wide8, uint32_t rows)
    {
        const uint32_t brcbReps = (rows + 7) / 8;
        Brcb(wide8, vec, static_cast<uint8_t>(brcbReps), {1, DEFAULT_REPEAT_STRIDE});
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t step = alignK_ < REPEAT_LENTH ? alignK_ : REPEAT_LENTH;
        // MASK-DOMAIN (mask-domain note at RequantState): the scalar-mask Copy
        // overload is MASK-COUNTER mode -- AscendCUtils::SetMask<T>(count)
        // programs set_mask_count + set_vector_mask(0, count) as unbarriered
        // scalar writes, and the vcopy underneath executes with whatever
        // mask/counter the scalar pipe has programmed at issue time.  That is
        // the exact race documented at RequantState step 1; with seqLen > 1
        // the longer op stream makes it near-deterministic: token t+1's
        // broadcast copy raced against the restores of the surrounding ops and
        // issued as a partial-lane vcopy, leaving stale lanes in broadTmpInUb
        // rows.  The rank-1 state update survived only because its reduce and
        // update consumed the same stale lanes symmetrically (verified: final
        // state bit-exact), while the out reduce consumed the asymmetry --
        // alternating even/odd rows corrupt, with the run-to-run signature
        // flipping depending on the previous launch's UB residue.
        // Fix: use the mask-BIT-mode overload.  A single SetMask(norm, 0,
        // FULL) per call programs all 64 low bits set, and the vcopy layout is
        // unchanged (same 64 lanes = 8 blocks per repeat, same
        // dstRepeatSize/alignK_/8 blocks per row, same srcRepeatSize=1 block
        // stepping through the Brcb broadcast blocks).
        if (alignK_ >= REPEAT_LENTH) {
            const uint64_t fullMask[2] = {0xFFFFFFFFFFFFFFFFULL, 0ULL}; // (lo, hi); SetMask(hi, lo) => (0, FULL)
            for (uint32_t off = 0; off < alignK_; off += step) {
                Copy<float, true>(dst[off], wide8, fullMask, static_cast<uint8_t>(rows),
                                  {1, 0, static_cast<uint16_t>(alignK_ / 8), 1});
            }
        } else {
            // Exotic alignK_ < 64: a partial counter is unavoidable for this
            // layout; isolate each count-form copy between V->S drains and
            // re-pin the norm full mask afterwards, exactly like the exotic
            // branch of ReduceSumAddFold (mask-domain note there).
            for (uint32_t off = 0; off < alignK_; off += step) {
                DrainVectorPipe();
                Copy<float, true>(dst[off], wide8, static_cast<uint64_t>(step), static_cast<uint8_t>(rows),
                                  {1, 0, static_cast<uint16_t>(alignK_ / 8), 1});
                DrainVectorPipe();
                SetVectorMask<uint16_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MatVecMul(const LocalTensor<float> &cubeTensor, const LocalTensor<float> &vecTensor,
                                          LocalTensor<float> &dstTensor, uint32_t cols, bool isAdd)
    {
        uint8_t repeatStride = alignK_ / FP32_NUM_PER_BLOCK;
        for (uint32_t i = 0; i < alignK_; i += REPEAT_LENTH) {
            uint64_t mask = Std::min(REPEAT_LENTH, alignK_ - i);
            for (uint32_t j = 0; j < cols; j += MAX_REPEAT_TIME) {
                uint64_t repeatTime = Std::min(MAX_REPEAT_TIME, cols - j);
                if (isAdd) {
                    MulAddDst(dstTensor[j * alignK_ + i], cubeTensor[j * alignK_ + i], vecTensor[i], mask, repeatTime,
                              {1, 1, 1, repeatStride, repeatStride, 0});
                } else {
                    Mul(dstTensor[j * alignK_ + i], cubeTensor[j * alignK_ + i], vecTensor[i], mask, repeatTime,
                        {1, 1, 1, repeatStride, repeatStride, 0});
                }
            }
        }
    }

    __aicore__ inline void ReduceSumBaseline(LocalTensor<float> &dstTensor, const LocalTensor<float> &srcTensor,
                                             uint32_t rows)
    {
        // The pattern-API reduce programs mask-COUNTER mode internally; that
        // scalar mode switch must not land while earlier V ops are still
        // executing (mask-domain note at RequantState), so drain first.  Its
        // exit path is V_S-barriered inside the library, so no exit drain is
        // needed.
        DrainVectorPipe();
        uint32_t stateShape[2] = {rows, alignK_};
        ReduceSum<float, Pattern::Reduce::AR, true>(dstTensor, srcTensor, stateShape, true);
    }

    __aicore__ inline bool CanUseK128AddFoldFastPath(uint32_t rows) const
    {
        if (alignK_ != ADD_FOLD_REDUCE_MIN_K) {
            return false;
        }
        if (rows == 0 || rows > MAX_REPEAT_TIME) {
            return false;
        }
        return true;
    }

    __aicore__ inline void ReduceSumAddFoldK128(LocalTensor<float> &dstTensor, LocalTensor<float> &srcTensor,
                                                uint32_t rows)
    {
        const uint8_t repeatTime = static_cast<uint8_t>(rows);
        const uint8_t rowRepStride = static_cast<uint8_t>(alignK_ / FP32_NUM_PER_BLOCK);

        // Write the folded result to the upper half to avoid the multi-repeat src0/dst overlap case.
        Add(srcTensor[REPEAT_LENTH], srcTensor, srcTensor[REPEAT_LENTH], REPEAT_LENTH, repeatTime,
            {1, 1, 1, rowRepStride, rowRepStride, rowRepStride});
        AscendC::PipeBarrier<PIPE_V>();
        WholeReduceSum(dstTensor, srcTensor[REPEAT_LENTH], REPEAT_LENTH, repeatTime, 1, 1, rowRepStride);
    }

    __aicore__ inline void ReduceSumAddFold(LocalTensor<float> &dstTensor, LocalTensor<float> &srcTensor,
                                            uint32_t rows)
    {
        if (CanUseK128AddFoldFastPath(rows)) {
            ReduceSumAddFoldK128(dstTensor, srcTensor, rows);
            return;
        }

        for (uint32_t row = 0; row < rows; ++row) {
            uint32_t rowOffset = row * alignK_;
            uint32_t activeLen = alignK_;
            while (activeLen > REPEAT_LENTH) {
                uint32_t half = activeLen >> 1;
                if (half % REPEAT_LENTH == 0) {
                    // Mask-form Add (mask-domain note at RequantState): the
                    // count-form overload toggles mask-COUNTER mode with
                    // unbarriered scalar writes on both sides.
                    Add(srcTensor[rowOffset], srcTensor[rowOffset], srcTensor[rowOffset + half], REPEAT_LENTH,
                        static_cast<uint8_t>(half / REPEAT_LENTH), {1, 1, 1, FP32_NUM_PER_BLOCK,
                        FP32_NUM_PER_BLOCK, FP32_NUM_PER_BLOCK});
                } else {
                    // Exotic alignK_ (not a power-of-two multiple of 64): the
                    // only remaining sub-64 mask site.  Isolate the count-form
                    // op between V-pipe drains and re-pin afterwards.
                    DrainVectorPipe();
                    Add(srcTensor[rowOffset], srcTensor[rowOffset], srcTensor[rowOffset + half], half);
                    DrainVectorPipe();
                    SetVectorMask<uint16_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
                AscendC::PipeBarrier<PIPE_V>();
                activeLen = half;
            }

            WholeReduceSum(dstTensor[row], srcTensor[rowOffset], activeLen, 1, 1, 1, FP32_NUM_PER_BLOCK);
        }
    }

    __aicore__ inline void ReduceSumDispatch(LocalTensor<float> &dstTensor, LocalTensor<float> &srcTensor,
                                             uint32_t rows)
    {
        if (useAddFoldReduce_) {
            ReduceSumAddFold(dstTensor, srcTensor, rows);
            return;
        }
        ReduceSumBaseline(dstTensor, srcTensor, rows);
    }

    __aicore__ inline void SubMasked(LocalTensor<float> &dstTensor, const LocalTensor<float> &src0Tensor,
                                    const LocalTensor<float> &src1Tensor, uint32_t count)
    {
        BinaryRepeatParams repeatParams{1, 1, 1, FP32_NUM_PER_BLOCK, FP32_NUM_PER_BLOCK, FP32_NUM_PER_BLOCK};
        uint8_t repeatTime = static_cast<uint8_t>(count / REPEAT_LENTH);
        uint32_t tailCount = count % REPEAT_LENTH;
        if (repeatTime > 0) {
            Sub(dstTensor, src0Tensor, src1Tensor, static_cast<uint64_t>(REPEAT_LENTH), repeatTime, repeatParams);
        }
        if (tailCount > 0) {
            uint32_t tailOffset = count - tailCount;
            // norm-mask op overloads take the element COUNT per repeat; this
            // tail is unreachable on the fixed paths (all callers pass
            // multiples of REPEAT_LENTH after row-padding) and only exists
            // as a defensive fallback.
            Sub(dstTensor[tailOffset], src0Tensor[tailOffset], src1Tensor[tailOffset],
                static_cast<uint64_t>(tailCount), 1, repeatParams);
        }
    }

    __aicore__ inline void MulsMasked(LocalTensor<float> &dstTensor, const LocalTensor<float> &srcTensor,
                                     float scalar, uint32_t count)
    {
        UnaryRepeatParams repeatParams{1, 1, FP32_NUM_PER_BLOCK, FP32_NUM_PER_BLOCK};
        uint8_t repeatTime = static_cast<uint8_t>(count / REPEAT_LENTH);
        uint32_t tailCount = count % REPEAT_LENTH;
        if (repeatTime > 0) {
            Muls(dstTensor, srcTensor, scalar, static_cast<uint64_t>(REPEAT_LENTH), repeatTime, repeatParams);
        }
        if (tailCount > 0) {
            uint32_t tailOffset = count - tailCount;
            // norm-mask op overloads take the element COUNT per repeat; this
            // tail is unreachable on the fixed paths (all callers pass
            // multiples of REPEAT_LENTH after row-padding) and only exists
            // as a defensive fallback.
            Muls(dstTensor[tailOffset], srcTensor[tailOffset], scalar, static_cast<uint64_t>(tailCount), 1,
                 repeatParams);
        }
    }

    __aicore__ inline void ExpMasked(LocalTensor<float> &dstTensor, const LocalTensor<float> &srcTensor,
                                    uint32_t count)
    {
        UnaryRepeatParams repeatParams{1, 1, FP32_NUM_PER_BLOCK, FP32_NUM_PER_BLOCK};
        uint8_t repeatTime = static_cast<uint8_t>(count / REPEAT_LENTH);
        uint32_t tailCount = count % REPEAT_LENTH;
        if (repeatTime > 0) {
            Exp(dstTensor, srcTensor, static_cast<uint64_t>(REPEAT_LENTH), repeatTime, repeatParams);
        }
        if (tailCount > 0) {
            uint32_t tailOffset = count - tailCount;
            // norm-mask op overloads take the element COUNT per repeat; this
            // tail is unreachable on the fixed paths (all callers pass
            // multiples of REPEAT_LENTH after row-padding) and only exists
            // as a defensive fallback.
            Exp(dstTensor[tailOffset], srcTensor[tailOffset], static_cast<uint64_t>(tailCount), 1, repeatParams);
        }
    }

    /*!
     * \brief Fused requant-on-write (golden: triton _quant_scatter_ssm_states_kernel).
     * amax per (head, Dv-row) over Dk in fp32; scale = amax/127 with zero-amax
     * rows kept at 1.0; q = clamp(round_half_away(state/scale), +-127).
     * The scale row is computed straight into the VECOUT queue tensor (V-pipe
     * ops on it, then EnQue, then the MTE3 GM write in CopyOutScale) so no
     * UB->UB copy and no partial-copy edge cases exist. Consumes only
     * broadTmpInUb / quantTmpInUb / deltaInUb / rowTmpInUb / maskUb; the fp32
     * working state in stateInUb is left untouched for the next token.
     */
    /*!
     * \brief Scalar-pipe drain: stall the scalar pipe until every vector
     * op issued so far has completed.
     *
     * SetMask and the count/mode switches are scalar-pipe config ops and
     * may execute arbitrarily far ahead of the vector ops they configure
     * (vector ops read the mask registers at EXECUTION time).  This sync
     * makes later mask programming land on an idle vector pipe, so it can
     * never race an in-flight V op.  Same idiom the library itself uses in
     * ReduceSumImpl before reading the reduce accumulator.
     */
    __aicore__ inline void DrainVectorPipe()
    {
        TEventID evtVToS = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(evtVToS);
        WaitFlag<HardEvent::V_S>(evtVToS);
    }

    /*!
     * \brief Per-row max over {rows, alignK_} using only basic ops.
     *
     * Kept on the norm-mask basic path (SetMask bitmask immediately before
     * each vcmax, NO mask-mode toggles): race-free by construction.  The
     * pattern-API reduce (ReduceMax<Pattern::Reduce::AR>) was originally
     * suspected because it also toggles mask modes with an unbarriered
     * trailing restore -- but replacing it did NOT fix the dv=8
     * intermittent scale==1.0 bug; the true corruption source was the
     * count-mode Abs feeding this reduce (count = alignK_*curSingleV > 64;
     * full analysis and the chunking fix live at RequantState).  This
     * basic reduce stays as defense in depth.
     *
     * Stage 1 reduces the first REPEAT_LENTH columns per row into dst,
     * later stages reduce the remaining column chunks into a scratch and a
     * basic Max combines them.  No dst overlaps any src.  Requires
     * rows <= MAX_REPEAT_TIME and alignK_ to be a multiple of
     * REPEAT_LENTH; both hold for every supported shape (vStep_ <= 64,
     * alignK_ == 128).
     */
    __aicore__ inline void RowMaxBasic(LocalTensor<float> &dst, LocalTensor<float> &src, uint32_t rows)
    {
        const uint8_t rowRepStride = static_cast<uint8_t>(alignK_ / FP32_NUM_PER_BLOCK);
        const uint32_t nChunks = alignK_ / REPEAT_LENTH;
        // Half-max into dst, half-max into scratch (quantTmp), then combine.
        // Deliberately alias-free: no dst overlaps any src, and each
        // WholeReduceMax is a tight mask-programme -> vcmax pair in norm
        // mask mode.
        WholeReduceMax(dst, src, static_cast<int32_t>(REPEAT_LENTH), static_cast<int32_t>(rows), 1, 1,
                       rowRepStride, ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();
        if (nChunks > 1) {
            // scratch needs rows floats; quantTmpInUb holds alignK_*vStep_
            LocalTensor<float> scratch = quantTmpInUb;
            for (uint32_t c = 1; c < nChunks; ++c) {
                WholeReduceMax(scratch, src[c * REPEAT_LENTH], static_cast<int32_t>(REPEAT_LENTH),
                               static_cast<int32_t>(rows), 1, 1, rowRepStride, ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_V>();
                // Full-lane mask (mask-domain note at RequantState): dst/scratch
                // pads hold garbage that is never read back, so combining a
                // full repeat instead of exactly `rows` elements is safe and
                // avoids programming a partial mask-low.
                Max(dst, dst, scratch, REPEAT_LENTH, 1, {1, 1, 1, 1, 1, 1});
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void RequantState(uint32_t curSingleV)
    {
        uint32_t count = alignK_ * curSingleV;
        LocalTensor<float> scaleOutLocal = scaleOutQueue_.AllocTensor<float>();
        // 1) amax = max_k |state[j,k]| over the (zero-padded) alignK columns;
        //    padding entries are |0| so the result matches a realK-only reduce.
        //
        //    NORM-MASK DOMAIN (root cause fix for the dv=8 intermittent
        //    scale==1.0 / finalState==127 bug).
        //
        //    Mechanism: every library count-overload op (Abs(dst,src,count)
        //    and friends) lowers to
        //        set_mask_count(); set_vector_mask(0, count);
        //        vop(dst, src, repeat=1, ...);
        //        set_mask_norm(); set_vector_mask(-1, -1);   // unbarriered!
        //    where set_vector_mask writes the 128-bit mask register as TWO
        //    separate scalar instructions (high half first).  Vector ops read
        //    the mask registers at EXECUTION time and the restores carry no
        //    vector-pipe drain, so a V op that executes while the scalar pipe
        //    sits inside the restore -- between svm_hi(-1) and svm_lo(-1) --
        //    sees (norm mode, mask-low = the op's own counter value 64 ==
        //    0x40): interpreted as a norm BITMASK, 0x40 selects exactly ONE
        //    lane (lane 6) and leaves the other 63 lanes of dst stale.  A
        //    raced Abs#1 therefore left almost all of broadTmp stale
        //    (broadTmp's last writer is MatVecMul(state, q==0) == 0), RowMax
        //    read the stale zeros, rowTmp==0 tripped the zero-amax fallback
        //    -> scale == 1.0, and the requant divided the intact
        //    dequantized state by 1.0 -> clamp to +-127 -- exactly the
        //    observed signature.  The window is ~1 scalar instruction wide
        //    per op, which is why it reproduces only intermittently
        //    (~1/12 runs) and why the count>64 chunking fix reduced but did
        //    not eliminate it.
        //
        //    Fix (two halves):
        //    (1) No mask-COUNTER mode, ever.  Count-form overloads and the
        //        pattern-API reduce both switch modes with unbarriered scalar
        //        writes; the ENTRY switch races backwards onto in-flight V ops
        //        exactly like the restore does.  Every remaining op uses a
        //        mask/repeat overload; the one pattern-API reduce still
        //        reachable (ReduceSumBaseline, env opt-out path) is preceded
        //        by a V->S drain.
        //    (2) Every mask write has ALL 64 low bits set.  A partial count
        //        c < 64 would program mask-low = (1 << c) - 1, and since the
        //        scalar pipe runs arbitrarily far ahead, ANY later V op --
        //        not just the partial one -- can execute with that value and
        //        process only c of its 64 lanes (fp32 ops select lanes by
        //        mask-low alone; mask-high only matters to 128-lane half/int8
        //        ops).  Two register values satisfy the invariant:
        //        (0, FULL) from every mask=64 op, and (FULL, FULL) from
        //        Brcb's internal ResetMask -- they are functionally
        //        IDENTICAL for every fp32 op (mask-low full), and for the
        //        half/int8 casts issued at 64-element granularity a
        //        (FULL, FULL) execution over-processes one extra 64-lane
        //        chunk into padded, never-read scratch (idempotent for
        //        interior chunks; the queue slots carry +64/-pad slack).
        //        Row-count ops are padded to a full repeat via RGDRQPadRows
        //        (deltaIn/attnIn/rowTmp/scaleOut/attnOut/beta/gama regions
        //        are ceil-64 padded; tiling clamps vStep_ <= 64 so the pad
        //        is exactly one repeat), so NO partial mask-low is ever
        //        programmed.  InitLocalBuffers pins (norm, 0, FULL) before
        //        any V op exists.
        UnaryRepeatParams uniCon{1, 1, 8, 8};  // fp32/fp32 contiguous
        BinaryRepeatParams binCon{1, 1, 1, 8, 8, 8};
        uint8_t reps = static_cast<uint8_t>(count / REPEAT_LENTH);
        Abs(broadTmpInUb, stateInUb, REPEAT_LENTH, reps, uniCon);
        AscendC::PipeBarrier<PIPE_V>();
        RowMaxBasic(rowTmpInUb, broadTmpInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        // 2) scale = amax / 127.  NOTE: the dav_c220 vector Div lowers to a
    //    reciprocal-multiply sequence, so results can differ from IEEE fp32
    //    division by 1 ulp for a few operand values (e.g. amax in
    //    {1017,1019,1021,1023}); relative error ~1.2e-7, far inside the
    //    1/254 spec tolerance.  The operation ORDER below (amax first, then
    //    scale, then requantize) matches the golden exactly.
        //    zero-amax rows keep scale = 1.0 (amax > 0 check, same as the
        //    golden quant_torch -- see the note at the Compare below).
        // Full-lane pad (mask-domain note at step 1): every op below runs one
        // full 64-lane repeat; rows beyond curSingleV hold garbage that no
        // consumer reads (deltaIn/rowTmp/scaleOut pads are written and then
        // either overwritten or dropped by the exact-count GM stores).
        const uint64_t rowMask = REPEAT_LENTH;
        Duplicate(quantTmpInUb, QUANT_QMAX, rowMask, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        Div(deltaInUb, rowTmpInUb, quantTmpInUb, rowMask, 1, binCon);
        AscendC::PipeBarrier<PIPE_V>();
        // Zero/fallback check matches the golden quant exactly:
        // quant_torch uses where(amax > 0, amax/127, 1.0).  A strict
        // ==0 check gives the same result for +0.0 amax but propagates
        // NaN when the state row itself overflowed to inf/NaN (measured on
        // the repeat100 chain: the per-step requant renormalization grows
        // the state magnitude ~x127 per step until fp32 overflows at step
        // 19; both the fused op and the references overflow faithfully
        // there).  With ==0 the fused op then poisons every later step
        // (0 * inf -> NaN -> amax NaN -> scale NaN forever) while the
        // golden falls back to scale 1.0 on the NaN amax and recovers the
        // chain at the next step.  GT keeps the zero-amax -> 1.0 spec
        // behavior and reproduces the golden's NaN recovery bit-exactly.
        Duplicate(quantTmpInUb, 0.0f, rowMask, 1, 1, 8);
        Compare(maskUb, deltaInUb, quantTmpInUb, CMPMODE::GT, rowMask, 1, binCon);
        AscendC::PipeBarrier<PIPE_V>();
        Duplicate(quantTmpInUb, 1.0f, rowMask, 1, 1, 8);
        // mask = (scale > 0): keep the computed scale, else the 1.0 fallback
        // held in quantTmpInUb (src1).
        Select(scaleOutLocal, maskUb, deltaInUb, quantTmpInUb, SELMODE::VSEL_TENSOR_TENSOR_MODE,
               rowMask, 1, binCon);
        AscendC::PipeBarrier<PIPE_V>();
        scaleOutQueue_.EnQue<float>(scaleOutLocal);
        // 3) d = state / scale_bcast per element (same HW-div semantics as step 2)
        BcastRowTo2D(scaleOutLocal, broadTmpInUb, quantTmpInUb, curSingleV);
        // 4) round half away from zero: sign(d) * floor(|d| + 0.5)
        //    = where(d >= 0, floor(d + 0.5), ceil(d - 0.5)) for IEEE fp32.
        // 5) clamp to +-qmax (values are exact integers), then
        //    fp32->half->int8 (both CAST_RINT): integers in [-127,127] are
        //    exactly representable in half, so the two-step cast is
        //    bit-exact.  halfTmp aliases quantTmpInUb (dead after the clamp
        //    moved into broadTmpInUb): the fp32->half cast reads broadTmpInUb
        //    (a different tensor) and writes quantTmpInUb; the half->int8
        //    cast then reads quantTmpInUb and writes the queue tensor.
        // All steps are norm-mask repeat form (mask-domain note at step 1).
        //
        // 3.1 TUNING: the historical per-64-lane loops here were repeat-
        // batched (reps = count/64 in [1, 255]; count = alignK_ * curSingleV
        // is always a multiple of REPEAT_LENTH), with the canonical repeat-
        // form tensor-mask pattern (Compare writes one 64-byte mask line per
        // repeat into maskUb, Select consumes the same lines).
        //
        // 6.2 OPT: trunc-form requant -- 8 elementwise passes, was 11:
        //   mask = (d < 0): Compare vs the hoisted zero row (conZeroUb,
        //      src1RepStride = 0 broadcast row; vcmpv passes the src rep
        //      strides straight through to the hardware intrinsic).
        //   signHalf = d < 0 ? -0.5 : +0.5: Select from the hoisted -/+0.5
        //      rows (both srcs broadcast; vsel likewise passes them through).
        //   t = d + signHalf (in-place dst==src0, same class as the in-place
        //      Div/Abs forms already in this kernel).
        //   q = trunc(t): fp32->fp32 CAST_TRUNC (vconv_f322f32z, supported on
        //      dav_c220; a direct f32->i8 vconv is NOT, so the fp32->half->i8
        //      pair stays).
        //   Math identity vs the golden half-away-from-zero form
        //   q = where(d >= 0, floor(d + 0.5), ceil(d - 0.5)), per case:
        //     d >= 0 (incl +0.0): t > 0 -> trunc(t) = floor(d + 0.5);
        //     d < 0: t < 0 -> trunc(t) = ceil(d - 0.5);
        //     d = -0.0: (-0.0 < 0) is false -> +0.5 branch, matching the
        //        golden's d >= 0 test (-0.0 >= 0 is true);
        //     |d| < 0.5: trunc(+/-small + 0.5) -> -/+0 -> int8 0 == golden;
        //     d = -/+0.5/1.5/2.5: t is an exact integer, trunc == floor/ceil;
        //     subnormals: |d| << ulp(0.5) so t rounds to -/+0.5 exactly,
        //        trunc -> -/+0 -> int8 0 == golden;
        //     NaN (scale == 1.0 fallback rows, the repeat100 step-20 window):
        //        (NaN < 0) is false -> NaN + 0.5 = NaN, and the f32->f32
        //        vconv propagates NaN identically for every rounding mode, so
        //        Mins/Maxs/the casts see the same NaN the old Abs/floor chain
        //        produced; L1 repeat100 (step-19 inf -> step-20 NaN amax ->
        //        step-21 recovery) is the empirical parity gate (6.1 §6-G);
        //     -/+inf: trunc(inf) = inf, Mins/Maxs clamp to -/+127 exactly
        //        like the golden clamp of floor/ceil(inf).
        //   The clamp stays: 6.1 §4.2 bounds |d| <= 127.00005 only for
        //   finite-amax rows; NaN-amax rows take the scale = 1.0 fallback
        //   where d is the raw state (up to ~3e38) and clamp is spec.
        Div(broadTmpInUb, stateInUb, broadTmpInUb, REPEAT_LENTH, reps, binCon);
        AscendC::PipeBarrier<PIPE_V>();
        // sign mask: one 64-byte line per 64-lane repeat, contiguous in
        // maskUb; src1 is the hoisted zero row broadcast (rep stride 0).
        BinaryRepeatParams binConSrc1Bcast{1, 1, 1, 8, 8, 0};
        Compare(maskUb, broadTmpInUb, conZeroUb, CMPMODE::LT, REPEAT_LENTH, reps, binConSrc1Bcast);
        AscendC::PipeBarrier<PIPE_V>();
        // signHalf = d<0 ? -0.5 : +0.5 from the hoisted constant rows (both
        // srcs broadcast, rep stride 0); dst = quantTmpInUb, free since the
        // old chain's per-token zero vector moved to conZeroUb.
        BinaryRepeatParams binConSrcsBcast{1, 1, 1, 8, 0, 0};
        Select(quantTmpInUb, maskUb, conNegHalfUb, conPosHalfUb, SELMODE::VSEL_TENSOR_TENSOR_MODE,
               REPEAT_LENTH, reps, binConSrcsBcast);
        // 6.2 measured barrier topology (optPath diag matrix, all L1 11/11):
        // the four back-to-back RAW pairs below issue with no explicit
        // drain, each in the class of an existing 3.1 precedent:
        //   Select->Add reads quantTmpInUb = the Select dst (same class as
        //     the 3.1 Dup0->Compare back-to-back RAW pair);
        //   Add->CastTrunc reads broadTmpInUb = the Add dst (in-place, same
        //     class as Div);
        //   CastTrunc->Mins reads quantTmpInUb = the trunc dst;
        //   Mins->Maxs is the verbatim 3.1 in-place clamp pair.
        // The three retained barriers keep their 3.1 precedents verbatim:
        // after Compare (WAR on broadTmpInUb vs Add), after Maxs (clamp
        // -> cast-tail), after the fp32->half cast.
        // t = d + signHalf into broadTmpInUb (in-place dst==src0; d is dead
        // afterwards).
        Add(broadTmpInUb, broadTmpInUb, quantTmpInUb, REPEAT_LENTH, reps, binCon);
        // q = trunc(t) via the fp32->fp32 CAST_TRUNC vconv directly
        // (vconv_f322f32z); the adv_api Trunc() would wrap the same cast in
        // count-mode mask toggles with unbarriered restores (race note at
        // step 1).
        // dst = quantTmpInUb (dead signHalf); src broadTmpInUb -- no overlap.
        // NOTE: an fp32->half CAST_TRUNC variant was tried and REJECTED:
        // RTZ f32->f16 truncates onto the f16 grid, not to integers
        // (126.99995 -> 126.9375), so the follow-up RINT cast flips
        // 126.99995 to 127 vs the golden 126 -- recursion16/repeat100 FAIL.
        Cast(quantTmpInUb, broadTmpInUb, AscendC::RoundMode::CAST_TRUNC, REPEAT_LENTH, reps, uniCon);
        // clamp into broadTmpInUb (dst != src on the Mins: the fp32->half
        // cast below needs dst=quantTmp-alias vs src=broadTmp to stay
        // overlap-free, so the clamped value must end up in broadTmpInUb).
        Mins(broadTmpInUb, quantTmpInUb, QUANT_QMAX, REPEAT_LENTH, reps, uniCon);
        Maxs(broadTmpInUb, broadTmpInUb, -QUANT_QMAX, REPEAT_LENTH, reps, uniCon);
        AscendC::PipeBarrier<PIPE_V>();
        // fp32 -> half: dst quantTmpInUb (2B/elem, holds the dead sign/trunc
        // result), src broadTmpInUb (4B/elem) -- regions do not overlap.
        // strides: dst 64 half = 4 blocks, src 64 fp32 = 8 blocks.
        LocalTensor<half> halfTmp = quantTmpInUb.ReinterpretCast<half>();
        UnaryRepeatParams castF32H{1, 1, 4, 8};
        Cast(halfTmp, broadTmpInUb, AscendC::RoundMode::CAST_RINT, REPEAT_LENTH, reps, castF32H);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<int8_t> stateOutLocal = stateOutQueue_.AllocTensor<int8_t>();
        // half -> int8: dst 64 int8 = 2 blocks, src 64 half = 4 blocks.
        UnaryRepeatParams castH8{1, 1, 2, 4};
        Cast(stateOutLocal, halfTmp, AscendC::RoundMode::CAST_RINT, REPEAT_LENTH, reps, castH8);
        stateOutQueue_.EnQue<int8_t>(stateOutLocal);
    }

    __aicore__ inline void Compute(uint32_t curSingleV, uint64_t curQKOffset, uint64_t curVOffset)
    {
        if (hasGama_) {
            // Norm-mask repeat form (mask-domain note at RequantState).
            // alignK_ * curSingleV is always a multiple of REPEAT_LENTH.
            UnaryRepeatParams uniCon{1, 1, 8, 8};
            uint32_t gCount = alignK_ * curSingleV;
            uint8_t gReps = static_cast<uint8_t>(gCount / REPEAT_LENTH);
            Muls(stateInUb, stateInUb, gama_, REPEAT_LENTH, gReps, uniCon);
        }
        if (hasGamaK_) {
            MatVecMul(stateInUb, gamaKInUb[curQKOffset], stateInUb, curSingleV, false);
        }
        if (hasGama_ || hasGamaK_) {
            AscendC::PipeBarrier<PIPE_V>();
        }
        MatVecMul(stateInUb, kInUb[curQKOffset], broadTmpInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumDispatch(deltaInUb, broadTmpInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        // Row-count ops are padded to one full repeat (mask-domain note at
        // RequantState): attnIn/deltaIn hold RGDRQPadRows(curSingleV) floats
        // of which only [0, curSingleV) is consumed downstream; the pad lanes
        // of vInUb beyond the last token's region are dead scratch.
        const uint32_t paddedRows = RGDRQPadRows(curSingleV);
        SubMasked(attnInUb, vInUb[curVOffset], deltaInUb, paddedRows);
        AscendC::PipeBarrier<PIPE_V>();
        MulsMasked(deltaInUb, attnInUb, beta_, paddedRows);
        AscendC::PipeBarrier<PIPE_V>();
        BcastRowTo2D(deltaInUb, broadTmpInUb, quantTmpInUb, curSingleV);
        MatVecMul(broadTmpInUb, kInUb[curQKOffset], stateInUb, curSingleV, true);
        AscendC::PipeBarrier<PIPE_V>();
        MatVecMul(stateInUb, qInUb[curQKOffset], broadTmpInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSumDispatch(attnInUb, broadTmpInUb, curSingleV);
        LocalTensor<bfloat16_t> attnOutLocal = attnOutQueue_.AllocTensor<bfloat16_t>();
        // Norm-mask repeat form (mask-domain note at RequantState): fp32 ->
        // bf16, one full 64-lane repeat covers the {curSingleV,1} reduce rows
        // plus never-read pad lanes (attnOutQueue slot is padded to 64 bf16;
        // the GM store below copies exactly curSingleV rows).
        uint64_t attnMask = RGDRQPadRows(curSingleV);
        UnaryRepeatParams attnCon{1, 1, 8, 8};
        Cast(attnOutLocal, attnInUb, AscendC::RoundMode::CAST_RINT, attnMask, 1, attnCon);
        attnOutQueue_.EnQue<bfloat16_t>(attnOutLocal);
        RequantState(curSingleV);
    }

    __aicore__ inline void CopyOutAttn(uint64_t attnOffset, uint32_t curSingleV)
    {
        LocalTensor<bfloat16_t> attnLocal = attnOutQueue_.DeQue<bfloat16_t>();
        DataCopyParams attnOutParams{1, static_cast<uint16_t>(curSingleV * sizeof(bfloat16_t)), 0, 0};
        DataCopyPad(attnOutGm_[attnOffset], attnLocal, attnOutParams);
        attnOutQueue_.FreeTensor(attnLocal);
    }

    __aicore__ inline void CopyOutState(uint64_t stateOffset, uint32_t curSingleV)
    {
        LocalTensor<int8_t> stateOutLocal = stateOutQueue_.DeQue<int8_t>();
        DataCopyParams stateOutParams{static_cast<uint16_t>(curSingleV),
                                      static_cast<uint16_t>(realK_ * sizeof(int8_t)), 0, 0};
        DataCopyPad(finalStateGm_[stateOffset], stateOutLocal, stateOutParams);
        stateOutQueue_.FreeTensor(stateOutLocal);
    }

    __aicore__ inline void CopyOutScale(uint64_t scaleOffset, uint32_t curSingleV)
    {
        LocalTensor<float> scaleOutLocal = scaleOutQueue_.DeQue<float>();
        DataCopyParams scaleOutParams{1, static_cast<uint16_t>(curSingleV * sizeof(float)), 0, 0};
        DataCopyPad(finalScaleGm_[scaleOffset], scaleOutLocal, scaleOutParams);
        scaleOutQueue_.FreeTensor(scaleOutLocal);
    }

    __aicore__ inline void DropQueuedStateScale()
    {
        LocalTensor<int8_t> stateOutLocal = stateOutQueue_.DeQue<int8_t>();
        stateOutQueue_.FreeTensor(stateOutLocal);
        LocalTensor<float> scaleOutLocal = scaleOutQueue_.DeQue<float>();
        scaleOutQueue_.FreeTensor(scaleOutLocal);
    }

    __aicore__ inline void CopyInGamaBeta(int32_t seq0, int32_t seq1)
    {
        int32_t seqLen = seq1 - seq0;
        uint64_t bBatchSize = Ceil(seqLen * NV_, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        LocalTensor<bfloat16_t> betaLocal = betaInQueue_.AllocTensor<bfloat16_t>();
        DataCopyParams betaInParams{1, static_cast<uint16_t>(seqLen * NV_ * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadParams padParams;
        DataCopyPad(betaLocal, betaGm_[seq0 * NV_], betaInParams, padParams);
        betaInQueue_.EnQue<bfloat16_t>(betaLocal);
        betaLocal = betaInQueue_.DeQue<bfloat16_t>();
        // Norm-mask repeat form (mask-domain note at RequantState): bf16 ->
        // fp32, one full 64-lane repeat per iteration.  bBatchSize is
        // ceil-16 padded and <= 64 for every supported shape (seqLen, NV <=
        // 8), so this is a single over-processing repeat: lanes beyond
        // seqLen * NV_ read queue-slot pad garbage and are never read back
        // (beta_/gama_ come from GetValue at valid offsets only).
        UnaryRepeatParams castCon{1, 1, 8, 4};
        for (uint64_t off = 0; off < bBatchSize; off += REPEAT_LENTH) {
            Cast(betaInUb[off], betaLocal[off], AscendC::RoundMode::CAST_NONE, REPEAT_LENTH, 1, castCon);
        }
        betaInQueue_.FreeTensor(betaLocal);
        if (hasGama_) {
            LocalTensor<float> gamaLocal = gamaInQueue_.AllocTensor<float>();
            DataCopyParams gamaInParams{1, static_cast<uint16_t>(seqLen * NV_ * sizeof(float)), 0, 0};
            DataCopyPad(gamaLocal, gamaGm_[seq0 * NV_], gamaInParams, padParams);
            gamaInQueue_.EnQue<float>(gamaLocal);
            gamaInUb = gamaInQueue_.DeQue<float>();
            // Padded to a full repeat (mask-domain note at RequantState):
            // exp() of the pad lanes is garbage but those lanes are never
            // read (gama_ = GetValue at valid offsets only).
            ExpMasked(gamaInUb, gamaInUb, RGDRQPadRows(static_cast<uint32_t>(seqLen * NV_)));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Deviation 2 (spike finding N1): beta_/gama_ are read via GetValue on
        // the S pipeline after being written on the V pipeline above; publish
        // the V-side results before the first scalar read (vendor kernel lacks
        // this handshake on the beta/gama path).
        TEventID eventIdVToS = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
    }

    /*!
     * \brief Pure query: will the NEXT head of this batch be assigned to
     * this block?
     *
     * IsCurrentBlock(h+1) evaluates ret = (blockIdx == usedblk) with the
     * counter state as it stands at call time: it increments load first but
     * reads usedblk for ret BEFORE any increment, and the usedblk++ (if any)
     * of the current head's call has already committed.  So the answer is
     * exactly (blockIdx == usedblk) with the current counters -- computable
     * without mutating load/usedblk.  Used by the 3.1 q/k/v prefetch: only
     * issue a copy for a head this block will actually process (an unused
     * issue would strand a BUFFER_NUM=1 queue slot and deadlock).
     */
    __aicore__ inline bool WouldProcessNextHead(int32_t seqLen) const
    {
        return seqLen > 0 && blockIdx == usedblk;
    }

    __aicore__ inline void ProcessHead(int32_t seq0, int32_t seq1, uint64_t head_i, uint64_t stateOffset)
    {
        // 3.1 TUNING (per-head input pipeline):
        // 1) consume the pending q/k/v issue for THIS head.  The pending
        //    issue was made by the previous processed head (its MTE2 latency
        //    then overlapped that head's vector compute); at the FIRST
        //    assigned head of a window no issue is pending, so this head's
        //    copy is issued inline and consumed immediately (old behavior).
        // 2) issue q/k/v for the NEXT head this block will process, so its
        //    MTE2 latency hides under THIS head's vector compute.
        //    WouldProcessNextHead keeps the issue strictly inside the heads
        //    this block actually processes: a speculative issue for a head
        //    another block takes would strand its BUFFER_NUM=1 queue slot
        //    (the next AllocTensor would hang on a full queue).  The
        //    counter state at this point is exactly what IsCurrentBlock(h+1)
        //    will read, so the prediction is exact, not speculative.
        // 3) the state chunk-0 prefetch moves ahead of the q/k/v wait, so
        //    both MTE2 streams queue back-to-back instead of serializing.
        uint64_t vOffset = (seq0 * NV_ + head_i) * realV_;
        uint64_t qkOffset = (seq0 * NK_ + head_i / (NV_ / NK_)) * realK_;
        if (!qkvIssued_) {
            // 3.1 R2 (C1): q/k/v cross-head prefetch ON, PrefetchState kept at
            // its historical position (after CastQKV).  At the first assigned
            // head of a window no issue is pending, so issue THIS head inline
            // and consume it immediately (CastQKV below) -- the old synchronous
            // behavior.  (R1 hung here: pend was assigned without an issue, so
            // CastQKV DeQue'd a never-EnQue'd tensor and the MTE2_V flag never
            // fired.)
            pendVOffset_ = vOffset;
            pendQkOffset_ = qkOffset;
            IssueQKV(vOffset, qkOffset, seq1 - seq0);
        }
        CastQKV(pendVOffset_, pendQkOffset_, seq1 - seq0);
        qkvIssued_ = false;
        if (head_i + 1 < NV_ && WouldProcessNextHead(seq1 - seq0)) {
            uint64_t nHead = head_i + 1;
            pendVOffset_ = (seq0 * NV_ + nHead) * realV_;
            pendQkOffset_ = (seq0 * NK_ + nHead / (NV_ / NK_)) * realK_;
            IssueQKV(pendVOffset_, pendQkOffset_, seq1 - seq0);
            qkvIssued_ = true;
        }
        uint64_t nextVOffset = 0;
        uint32_t nextSingleV = realV_ > vStep_ ? vStep_ : realV_;
        uint64_t nextStateOffset = stateStride0_ * stateOffset + stateStride1_ * head_i;
        uint64_t nextScaleOffset = scaleStride0_ * stateOffset + scaleStride1_ * head_i;
        // 3.1 R3 (C2): state chunk-0 prefetch moved ahead of the q/k/v wait,
        // so the state and q/k/v MTE2 streams queue back-to-back instead of
        // serializing behind the previous head's compute.  Data-independent:
        // PrefetchState only issues GM->UB copies into its own queue slots
        // (slot reuse is guarded by the TQue V_MTE2 free-buf event chain).
        PrefetchState(nextStateOffset, nextScaleOffset, nextSingleV);
        if (realV_ == 0) {
            if (hasGamaK_) {
                gamaKInQueue_.FreeTensor(gamaKInUb);
            }
            return;
        }
        for (uint64_t v_i = 0; v_i < realV_; v_i += vStep_) {
            uint32_t curSingleV = v_i + vStep_ > realV_ ? realV_ - v_i : vStep_;
            LoadPrefetchedState(curSingleV);
            nextVOffset = v_i + vStep_;
            if (nextVOffset < realV_) {
                nextSingleV = nextVOffset + vStep_ > realV_ ? realV_ - nextVOffset : vStep_;
                nextStateOffset = stateStride0_ * stateOffset + stateStride1_ * head_i + stateStride2_ * nextVOffset;
                nextScaleOffset = scaleStride0_ * stateOffset + scaleStride1_ * head_i + scaleStride2_ * nextVOffset;
                PrefetchState(nextStateOffset, nextScaleOffset, nextSingleV);
            }
            uint64_t pendingAttnOffset = 0;
            uint64_t pendingStateOffset = 0;
            uint64_t pendingScaleOffset = 0;
            bool hasPendingAttn = false;
            bool hasPendingState = false;
            for (uint64_t seq_i = seq0; seq_i < seq1; seq_i++) {
                uint64_t gbOffset = head_i + (seq_i - seq0) * NV_;
                uint64_t curQKOffset = (seq_i - seq0) * alignK_;
                uint64_t curVOffset = (seq_i - seq0) * alignV_ + v_i;
                uint64_t attnOffset = (seq_i * NV_ + head_i) * realV_ + v_i;
                int32_t slotIdx = ssmStateIndicesGm_.GetValue(seq_i);
                bool slotValid = (slotIdx >= 0) && (static_cast<uint32_t>(slotIdx) < sBlockNum_);
                uint64_t curStateOutOffset =
                    stateStride0_ * static_cast<uint64_t>(slotIdx) +
                    stateStride1_ * head_i + stateStride2_ * v_i;
                uint64_t curScaleOutOffset =
                    scaleStride0_ * static_cast<uint64_t>(slotIdx) +
                    scaleStride1_ * head_i + scaleStride2_ * v_i;
                gama_ = hasGama_ ? gamaInUb.GetValue(gbOffset) : 1;
                beta_ = betaInUb.GetValue(gbOffset);
                Compute(curSingleV, curQKOffset, curVOffset);
                if (!slotValid) {
                    // Deviation 1 (507057 immunization): out-of-range per-token
                    // slot -> flush any earlier pending write, drop this token's
                    // queued state/scale tensors, keep the attn write.
                    if (stateOutBufferNum_ != BUFFER_NUM && hasPendingState) {
                        CopyOutState(pendingStateOffset, curSingleV);
                        CopyOutScale(pendingScaleOffset, curSingleV);
                        hasPendingState = false;
                    }
                    DropQueuedStateScale();
                } else if (stateOutBufferNum_ == BUFFER_NUM) {
                    CopyOutState(curStateOutOffset, curSingleV);
                    CopyOutScale(curScaleOutOffset, curSingleV);
                } else {
                    if (hasPendingState) {
                        CopyOutState(pendingStateOffset, curSingleV);
                        CopyOutScale(pendingScaleOffset, curSingleV);
                    }
                    pendingStateOffset = curStateOutOffset;
                    pendingScaleOffset = curScaleOutOffset;
                    hasPendingState = true;
                }
                if (attnOutBufferNum_ == BUFFER_NUM) {
                    CopyOutAttn(attnOffset, curSingleV);
                } else {
                    if (hasPendingAttn) {
                        CopyOutAttn(pendingAttnOffset, curSingleV);
                    }
                    pendingAttnOffset = attnOffset;
                    hasPendingAttn = true;
                }
            }
            if (hasPendingState) {
                CopyOutState(pendingStateOffset, curSingleV);
                CopyOutScale(pendingScaleOffset, curSingleV);
            }
            if (hasPendingAttn) {
                CopyOutAttn(pendingAttnOffset, curSingleV);
            }
        }
        if (hasGamaK_) {
            gamaKInQueue_.FreeTensor(gamaKInUb);
        }
    }

    __aicore__ inline bool IsCurrentBlock(int32_t seqlen)
    {
        load += seqlen;
        bool ret = (blockIdx == usedblk && seqlen > 0);
        if (load >= avgload) {
            load = 0;
            usedblk++;
        }
        return ret;
    }

private:
    GlobalTensor<bfloat16_t> queryGm_;
    GlobalTensor<bfloat16_t> keyGm_;
    GlobalTensor<bfloat16_t> valueGm_;
    GlobalTensor<bfloat16_t> betaGm_;
    GlobalTensor<float> gamaGm_;
    GlobalTensor<float> gamaKGm_;
    GlobalTensor<int8_t> initStateGm_;
    GlobalTensor<float> initScaleGm_;
    GlobalTensor<int32_t> cuSeqlensGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<int32_t> numAcceptedTokensGm_;
    GlobalTensor<int8_t> finalStateGm_;
    GlobalTensor<float> finalScaleGm_;
    GlobalTensor<bfloat16_t> attnOutGm_;
    TPipe *pipe_;
    TQue<QuePosition::VECIN, 1> qInQueue_;
    TQue<QuePosition::VECIN, 1> kInQueue_;
    TQue<QuePosition::VECIN, 1> vInQueue_;
    TQue<QuePosition::VECIN, 1> gamaInQueue_;
    TQue<QuePosition::VECIN, 1> gamaKInQueue_;
    TQue<QuePosition::VECIN, 1> betaInQueue_;
    TQue<QuePosition::VECIN, 1> stateInQueue_;
    TQue<QuePosition::VECIN, 1> scaleInQueue_;
    TQue<QuePosition::VECOUT, MAX_OUT_BUFFER_NUM> attnOutQueue_;
    TQue<QuePosition::VECOUT, MAX_OUT_BUFFER_NUM> stateOutQueue_;
    TQue<QuePosition::VECOUT, MAX_OUT_BUFFER_NUM> scaleOutQueue_;
    TBuf<TPosition::VECCALC> tmpBuff;
    LocalTensor<float> qInUb;
    LocalTensor<float> kInUb;
    LocalTensor<float> vInUb;
    LocalTensor<float> gamaInUb;
    LocalTensor<float> gamaKInUb;
    LocalTensor<float> betaInUb;
    LocalTensor<float> deltaInUb;
    LocalTensor<float> broadTmpInUb;
    LocalTensor<float> quantTmpInUb;
    LocalTensor<float> attnInUb;
    LocalTensor<float> rowTmpInUb;
    LocalTensor<float> stateInUb;
    LocalTensor<uint8_t> maskUb;
    // 6.2 OPT: hoisted requant constants, one 64-lane fp32 row each (768B
    // total, mirrored in op_host fixedBytesFor/ubRestBytes).  Written once in
    // InitLocalBuffers after the norm-mask pin; read every RequantState via
    // srcRepStride=0 broadcast rows.
    LocalTensor<float> conZeroUb;
    LocalTensor<float> conPosHalfUb;
    LocalTensor<float> conNegHalfUb;
    uint32_t B_;
    uint32_t T_;
    uint32_t NK_;
    uint32_t alignK_;
    uint32_t realK_;
    uint32_t NV_;
    uint32_t alignV_;
    uint32_t realV_;
    uint32_t vStep_;
    uint32_t stateOutBufferNum_;
    uint32_t attnOutBufferNum_;
    uint32_t restUbSize_;

    uint32_t load;
    uint32_t usedblk;
    // 3.1 TUNING: pending q/k/v issue state (see ProcessHead).  pend* hold
    // the GM offsets of the already-issued (or inline-to-issue) head; the
    // matching CastQKV consumes exactly one issue per call, keeping the
    // BUFFER_NUM=1 queue slots balanced.
    uint64_t pendVOffset_;
    uint64_t pendQkOffset_;
    bool qkvIssued_;
    uint32_t avgload;
    bool hasAcceptedTokens_;
    bool hasGama_;
    bool hasGamaK_;
    bool useAddFoldReduce_;
    float gama_;
    float beta_;
    float scale_;
    uint64_t blockIdx;
    uint32_t sBlockNum_;
    uint32_t stateStride0_;
    uint32_t stateStride1_;
    uint32_t stateStride2_;
    uint32_t scaleStride0_;
    uint32_t scaleStride1_;
    uint32_t scaleStride2_;
};
} // namespace GdnFusedRecurrentQuant
#endif
