// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Pure-AIV 3-in-1 Vertical KDA Super-Kernel for GLM-5.3-Flash Ascend 910C Decode.
//
// Fuses all three sequential per-layer KDA decode kernels into ONE Pure-AIV launch:
//   Stage 1: DirectCausalConv1d + SiLU + paged conv_state in-place writeback
//   Stage 2: DirectRecurrentKda (L2Norm(Q,K) + Sigmoid(beta) + SafeGate + V-first FP32 state update)
//   Stage 3: FusedRMSNormGated (RMSNorm(attn, o_norm.weight, eps) * sigmoid(g2), replaces Triton o_norm)
//
// Architectural highlights:
//  - KERNEL_TYPE_AIV_ONLY (0 AIC, zero SyncAll, zero GM workspace, zero intermediate GM round-trips).
//  - Runtime local head count 1 <= H <= 64 (covering TP=1/2/4/8/16 and general H), K=128, V=128,
//    supporting non-32B-aligned packed GM pitches (e.g., TP=8 stride=3336, TP=16 stride=1796)
//    via DataCopyPad byte-stride DMA and full 64-bit GM addressing.
//  - Full V=128 owned per AIV core (vStripes=1, subTiles=2 with curV=64): zero cross-core
//    reduction needed for o_norm.
//  - Total UB = 162,624 B (~158.8 KiB << 192 KiB; allocated 162 KiB, verified by static_assert):
//      * Stage 1 Conv1d scratch (31,488 B + 21,504 B) aliases cleanly inside stateBuf1_ + tmpUb_ BEFORE Stage 2 starts.
//      * Stage 1 runs 100% OVERLAPPED behind the 64 KiB initial recurrent-state
//        MTE2 prefetch (stateBuf0_ + statePref_).
//      * Stage 1 conv_state MTE3 writeback (3 components x (2+seqLen) rows) overlaps
//        with Conv1d + L2Norm + SafeGate math.
//      * Stage 2 keeps attnFullFp32_[seqLen, 128] (<= 2 KiB) in UB across subtiles
//        0 & 1 (ZERO core_attn_out GM round-trip).
//      * Stage 3 FusedRMSNormGated runs directly in UB and emits ONE 2D MTE3 burst per head directly to outGm_,
//        plus direct in-kernel padding zero-fill [zeroStart, outTokens).
//  - BF16 boundary emulation in UB (Conv1d->BF16->FP32 and Recurrent->BF16->FP32, ~40 ns total in UB)
//    preserves tight numerical parity with the separate conv1d + recurrent + FusedRMSNormGated path.
//  - Automatic device-side same-slot hazard detection: when all active requests have distinct conv & ssm slots (100% of
//    production serving), tasks parallelize across (b, h); if duplicate valid slots appear in an adversarial test,
//    cores parallelize across heads h=0..H-1 and loop b sequentially with
//    PipeBarrier<PIPE_ALL>() (100% race-free, zero host sync).

#ifdef ASCENDC_DEBUG
#error "ASCENDC_DEBUG must not be enabled when overflow_status is disabled"
#endif

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr uint32_t kMaxH = 64;
constexpr uint32_t kMaxP = 64;               // round_up(kMaxH, 16)
constexpr uint32_t kK = 128;
constexpr uint32_t kV = 128;
constexpr uint32_t kWidth = 4;
constexpr uint32_t kHistLen = kWidth - 1;    // 3
constexpr uint32_t kMaxMtp = 4;              // 1..4 tokens/req (MTP <= 3)
constexpr uint32_t kWinLen = kHistLen + kMaxMtp; // 7
constexpr uint32_t kMaxB = 32;
constexpr uint32_t kMaxMetaIdx = 256;
constexpr uint32_t kSubV = 64;               // 2 subtiles of 64 V-rows each -> 32 KiB per FP32 tile
constexpr uint32_t kSubTiles = 2;            // kV / kSubV
constexpr uint32_t kRepLen = 64;             // 256 B = 64 FP32
constexpr uint32_t kRowRepStride = 16;       // 128 FP32 / 8 = 16 blocks
constexpr uint32_t kCompBlockLen = (kK * 2U) / 32U;  // 8 blocks (256 B)
constexpr uint32_t kUbAllocBytes = 162U * 1024U;
constexpr bool kMatchBf16Boundaries = true;

constexpr uint32_t RoundUp32(uint32_t bytes) {
    return (bytes + 31U) & ~31U;
}

constexpr uint32_t kStage1ConvSt1Bytes =
    RoundUp32(3U * kWinLen * kK * 2U) +
    RoundUp32(3U * kWidth * kK * 2U) +
    RoundUp32(3U * kWinLen * kK * 4U) +
    RoundUp32(3U * kWidth * kK * 4U) +
    RoundUp32(3U * kMaxMtp * kK * 4U);

constexpr uint32_t kStage1ConvTmpBytes =
    3U * RoundUp32(3U * kMaxMtp * kK * 4U) +
    RoundUp32(3U * kMaxMtp * kK * 2U);

constexpr uint32_t kExpectedUbBytes =
    4U * RoundUp32(kSubV * kK * 4U) +          // stateBuf0/1, statePref, tmpUb
    RoundUp32(2U * kMaxMtp * kK * 4U) +        // qkUb
    RoundUp32(kMaxMtp * kV * 4U) +             // vUb
    RoundUp32(kMaxMtp * kK * 4U) +             // g1Ub
    RoundUp32(kMaxMtp * kK * 4U) +             // kgUb
    RoundUp32(kMaxMtp * kV * 4U) +             // g2Ub
    RoundUp32(kMaxMtp * kK * 2U) +             // g1InBf16
    RoundUp32(kMaxMtp * kV * 2U) +             // g2InBf16
    RoundUp32(kMaxMtp * kMaxP * 2U) +          // betaInBf16
    RoundUp32(kMaxMtp * kMaxP * 4U) +          // betaFp32
    RoundUp32(kMaxH * 4U) +                    // aLogUb
    RoundUp32(kK * 4U) +                       // dtBiasUb
    RoundUp32(kV * 4U) +                       // oNormWFp32
    RoundUp32(kV * 2U) +                       // oNormWBf16
    RoundUp32(kSubV * 8U * 4U) +               // redMidUb
    RoundUp32(kSubV * 4U) +                    // deltaUb
    RoundUp32(kSubV * 8U * 4U) +               // deltaBrcbUb
    RoundUp32(kMaxMtp * kV * 4U) +             // attnFullFp32
    RoundUp32(kMaxMtp * kV * 2U) +             // attnOutBf16
    RoundUp32(2U * kMaxMtp * 4U) +             // normsUb
    RoundUp32(kMaxMtp * kK * 4U) +             // onesUb
    RoundUp32((kMaxB + 1U) * 8U) +             // cuUb
    RoundUp32(kMaxMetaIdx * 8U) +              // convIdxUb
    RoundUp32(kMaxMetaIdx * 8U) +              // ssmIdxUb
    RoundUp32(kMaxB * 8U);                     // accUb

static_assert(kStage1ConvSt1Bytes <= kSubV * kK * 4U, "Stage 1 conv buffers exceed stateBuf1_ alias region");
static_assert(kStage1ConvTmpBytes <= kSubV * kK * 4U, "Stage 1 conv temps exceed tmpUb_ alias region");
static_assert(kExpectedUbBytes <= kUbAllocBytes, "DirectKda3in1A3 UB layout exceeds 162 KiB TBuf");
static_assert(kMaxMtp * kMaxP <= kMaxMtp * kK, "onesUb_ must cover betaElems for vectorized sigmoid");

class DirectKda3in1A3 {
public:
    __aicore__ inline static uint32_t AllocOff(uint32_t& off, uint32_t bytes) {
        uint32_t cur = off;
        off += ((bytes + 31U) & ~31U);
        return cur;
    }

    __aicore__ inline void Init(
        GM_ADDR qkvRaw, GM_ADDR convWeight, GM_ADDR convState,
        GM_ADDR rawGate1, GM_ADDR rawBeta, GM_ADDR gate2,
        GM_ADDR ssmState, GM_ADDR cuSeqlens, GM_ADDR convIndices, GM_ADDR ssmIndices,
        GM_ADDR numAccepted, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR oNormW, GM_ADDR out,
        int64_t H, int64_t B, int64_t T, int64_t outTokens,
        int64_t convStateCap, int64_t convStateLen, int64_t convStateSlotStride,
        int64_t ssmStateCap, int64_t convIdxStride0, int64_t convIdxSpan,
        int64_t ssmIdxStride, int64_t ssmIdxCount,
        int64_t qkvRowStride, int64_t g1TokStride, int64_t betaTokStride, int64_t g2TokStride,
        int64_t ssmStride0, int64_t ssmStride1,
        float scale, float lowerBound, float normEps,
        int32_t hasAccepted, int32_t cuIsI64, int32_t convIdxIsI64,
        int32_t ssmIdxIsI64, int32_t accIsI64, int32_t oNormWIsBf16,
        TPipe* pipe)
    {
        qkvGmAddr_ = qkvRaw;
        convWGmAddr_ = convWeight;
        convStateGmAddr_ = convState;
        g1GmAddr_ = rawGate1;
        betaGmAddr_ = rawBeta;
        g2GmAddr_ = gate2;
        ssmStateGmAddr_ = ssmState;
        cuGmAddr_ = cuSeqlens;
        convIdxGmAddr_ = convIndices;
        ssmIdxGmAddr_ = ssmIndices;
        accGmAddr_ = numAccepted;
        aLogGmAddr_ = aLog;
        dtBiasGmAddr_ = dtBias;
        oNormWGmAddr_ = oNormW;
        outGmAddr_ = out;

        H_ = static_cast<uint32_t>(H);
        betaP_ = (H_ + 15U) & ~15U;
        proj_ = H_ * kK;
        dim_ = 3U * proj_;
        convDimStrideBlk_ = (H_ >= 1U) ? (((dim_ - kK) * 2U) / 32U) : 0U;
        outTokStrideBlk_ = (H_ >= 1U) ? (((proj_ - kV) * 2U) / 32U) : 0U;

        B_ = static_cast<uint32_t>(B);
        T_ = static_cast<uint32_t>(T);
        outTokens_ = static_cast<uint64_t>(outTokens);
        convStateCap_ = static_cast<uint64_t>(convStateCap);
        convStateLen_ = static_cast<uint32_t>(convStateLen);
        convStateSlotStride_ = static_cast<uint64_t>(convStateSlotStride);
        ssmStateCap_ = static_cast<uint64_t>(ssmStateCap);
        convIdxStride0_ = static_cast<uint32_t>(convIdxStride0);
        convIdxSpan_ = static_cast<uint32_t>(convIdxSpan);
        ssmIdxStride_ = static_cast<uint64_t>(ssmIdxStride);
        ssmIdxCount_ = static_cast<uint32_t>(ssmIdxCount);
        qkvRowStride_ = static_cast<uint64_t>(qkvRowStride);
        g1TokStride_ = static_cast<uint64_t>(g1TokStride);
        betaTokStride_ = static_cast<uint64_t>(betaTokStride);
        g2TokStride_ = static_cast<uint64_t>(g2TokStride);
        ssmStride0_ = static_cast<uint64_t>(ssmStride0);
        ssmStride1_ = static_cast<uint64_t>(ssmStride1);
        scale_ = scale;
        lowerBound_ = lowerBound;
        normEps_ = normEps;
        hasAccepted_ = (hasAccepted != 0);
        cuIsI64_ = (cuIsI64 != 0);
        convIdxIsI64_ = (convIdxIsI64 != 0);
        ssmIdxIsI64_ = (ssmIdxIsI64 != 0);
        accIsI64_ = (accIsI64 != 0);
        oNormWIsBf16_ = (oNormWIsBf16 != 0);
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();

        // Single flat TBuf: exact usage = 162,624 B (~158.8 KiB) inside 162 KiB allocation << 192 KiB UB.
        pipe->InitBuffer(ubBuf_, kUbAllocBytes);
        uint32_t off = 0;

        uint32_t st0Off  = AllocOff(off, kSubV * kK * 4U);  // 32,768 B
        uint32_t st1Off  = AllocOff(off, kSubV * kK * 4U);  // 32,768 B (aliases Stage-1 conv buffers before Stage 2!)
        uint32_t prefOff = AllocOff(off, kSubV * kK * 4U);  // 32,768 B
        uint32_t tmpOff  = AllocOff(off, kSubV * kK * 4U);  // 32,768 B (aliases Stage-1 conv temps before Stage 2!)

        stateBuf0_ = ubBuf_.GetWithOffset<float>(kSubV * kK, st0Off);
        stateBuf1_ = ubBuf_.GetWithOffset<float>(kSubV * kK, st1Off);
        statePref_ = ubBuf_.GetWithOffset<float>(kSubV * kK, prefOff);
        tmpUb_     = ubBuf_.GetWithOffset<float>(kSubV * kK, tmpOff);

        // Stage-1 Conv1d non-overlapping sub-slices inside stateBuf1_ (31,488 B <= 32,768 B):
        uint32_t cOff = st1Off;
        convStX_   = ubBuf_.GetWithOffset<bfloat16_t>(3U * kWinLen * kK, AllocOff(cOff, 3U * kWinLen * kK * 2U));
        convWBf16_ = ubBuf_.GetWithOffset<bfloat16_t>(3U * kWidth * kK,  AllocOff(cOff, 3U * kWidth * kK * 2U));
        convWinF_  = ubBuf_.GetWithOffset<float>(3U * kWinLen * kK,      AllocOff(cOff, 3U * kWinLen * kK * 4U));
        convWF_    = ubBuf_.GetWithOffset<float>(3U * kWidth * kK,       AllocOff(cOff, 3U * kWidth * kK * 4U));
        convAccF_  = ubBuf_.GetWithOffset<float>(3U * kMaxMtp * kK,      AllocOff(cOff, 3U * kMaxMtp * kK * 4U));

        // Stage-1 Conv1d non-overlapping sub-slices inside tmpUb_ (21,504 B <= 32,768 B):
        uint32_t tOff = tmpOff;
        convT1F_       = ubBuf_.GetWithOffset<float>(3U * kMaxMtp * kK,      AllocOff(tOff, 3U * kMaxMtp * kK * 4U));
        convT2F_       = ubBuf_.GetWithOffset<float>(3U * kMaxMtp * kK,      AllocOff(tOff, 3U * kMaxMtp * kK * 4U));
        convT3F_       = ubBuf_.GetWithOffset<float>(3U * kMaxMtp * kK,      AllocOff(tOff, 3U * kMaxMtp * kK * 4U));
        convRoundBf16_ = ubBuf_.GetWithOffset<bfloat16_t>(3U * kMaxMtp * kK, AllocOff(tOff, 3U * kMaxMtp * kK * 2U));

        // Persistent small buffers (31,552 B):
        qkUb_         = ubBuf_.GetWithOffset<float>(2U * kMaxMtp * kK,  AllocOff(off, 2U * kMaxMtp * kK * 4U));
        vUb_          = ubBuf_.GetWithOffset<float>(kMaxMtp * kV,       AllocOff(off, kMaxMtp * kV * 4U));
        g1Ub_         = ubBuf_.GetWithOffset<float>(kMaxMtp * kK,       AllocOff(off, kMaxMtp * kK * 4U));
        kgUb_         = ubBuf_.GetWithOffset<float>(kMaxMtp * kK,       AllocOff(off, kMaxMtp * kK * 4U));
        g2Ub_         = ubBuf_.GetWithOffset<float>(kMaxMtp * kV,       AllocOff(off, kMaxMtp * kV * 4U));
        g1InBf16_     = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kK,  AllocOff(off, kMaxMtp * kK * 2U));
        g2InBf16_     = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kV,  AllocOff(off, kMaxMtp * kV * 2U));
        betaInBf16_   = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kMaxP, AllocOff(off, kMaxMtp * kMaxP * 2U));
        betaFp32_     = ubBuf_.GetWithOffset<float>(kMaxMtp * kMaxP,    AllocOff(off, kMaxMtp * kMaxP * 4U));
        aLogUb_       = ubBuf_.GetWithOffset<float>(kMaxH,              AllocOff(off, kMaxH * 4U));
        dtBiasUb_     = ubBuf_.GetWithOffset<float>(kK,                 AllocOff(off, kK * 4U));
        oNormWFp32_   = ubBuf_.GetWithOffset<float>(kV,                 AllocOff(off, kV * 4U));
        oNormWBf16_   = ubBuf_.GetWithOffset<bfloat16_t>(kV,            AllocOff(off, kV * 2U));
        redMidUb_     = ubBuf_.GetWithOffset<float>(kSubV * 8U,         AllocOff(off, kSubV * 8U * 4U));
        deltaUb_      = ubBuf_.GetWithOffset<float>(kSubV,              AllocOff(off, kSubV * 4U));
        deltaBrcbUb_  = ubBuf_.GetWithOffset<float>(kSubV * 8U,         AllocOff(off, kSubV * 8U * 4U));
        attnFullFp32_ = ubBuf_.GetWithOffset<float>(kMaxMtp * kV,       AllocOff(off, kMaxMtp * kV * 4U));
        attnOutBf16_  = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kV,  AllocOff(off, kMaxMtp * kV * 2U));
        normsUb_      = ubBuf_.GetWithOffset<float>(2U * kMaxMtp,       AllocOff(off, 2U * kMaxMtp * 4U));
        onesUb_       = ubBuf_.GetWithOffset<float>(kMaxMtp * kK,       AllocOff(off, kMaxMtp * kK * 4U));

        uint32_t cuOff      = AllocOff(off, (kMaxB + 1U) * 8U);
        uint32_t convIdxOff = AllocOff(off, kMaxMetaIdx * 8U);
        uint32_t ssmIdxOff  = AllocOff(off, kMaxMetaIdx * 8U);
        uint32_t accOff     = AllocOff(off, kMaxB * 8U);
        cuI32Ub_      = ubBuf_.GetWithOffset<int32_t>(kMaxB + 1U,  cuOff);
        cuI64Ub_      = ubBuf_.GetWithOffset<int64_t>(kMaxB + 1U,  cuOff);
        convIdxI32Ub_ = ubBuf_.GetWithOffset<int32_t>(kMaxMetaIdx, convIdxOff);
        convIdxI64Ub_ = ubBuf_.GetWithOffset<int64_t>(kMaxMetaIdx, convIdxOff);
        ssmIdxI32Ub_  = ubBuf_.GetWithOffset<int32_t>(kMaxMetaIdx, ssmIdxOff);
        ssmIdxI64Ub_  = ubBuf_.GetWithOffset<int64_t>(kMaxMetaIdx, ssmIdxOff);
        accI32Ub_     = ubBuf_.GetWithOffset<int32_t>(kMaxB,       accOff);
        accI64Ub_     = ubBuf_.GetWithOffset<int64_t>(kMaxB,       accOff);

        pipe_           = pipe;
        evMte2V_        = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evMte2V_st_     = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evConvMte2Mte3_ = pipe_->AllocEventID<HardEvent::MTE2_MTE3>();
        evMte2S_        = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evVMte2_        = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evVS_           = pipe_->AllocEventID<HardEvent::V_S>();
        evVMte3_[0]     = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evVMte3_[1]     = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evOutVMte3_     = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evMte3V_[0]     = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evMte3V_[1]     = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evConvMte3V_    = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evOutMte3V_     = pipe_->AllocEventID<HardEvent::MTE3_V>();
    }

    __aicore__ inline void ReleaseEvents() {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_st_);
        pipe_->ReleaseEventID<HardEvent::MTE2_MTE3>(evConvMte2Mte3_);
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evMte2S_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_[0]);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_[1]);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evOutVMte3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evMte3V_[0]);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evMte3V_[1]);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evConvMte3V_);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evOutMte3V_);
    }

    __aicore__ inline int64_t GetCu(uint32_t i) const {
        return cuIsI64_ ? cuI64Ub_.GetValue(i) : static_cast<int64_t>(cuI32Ub_.GetValue(i));
    }
    __aicore__ inline int64_t GetConvIdx(uint32_t i) const {
        return convIdxIsI64_ ? convIdxI64Ub_.GetValue(i) : static_cast<int64_t>(convIdxI32Ub_.GetValue(i));
    }
    __aicore__ inline int64_t GetSsmIdx(uint32_t i) const {
        return ssmIdxIsI64_ ? ssmIdxI64Ub_.GetValue(i) : static_cast<int64_t>(ssmIdxI32Ub_.GetValue(i));
    }
    __aicore__ inline int64_t GetAcc(uint32_t i) const {
        return accIsI64_ ? accI64Ub_.GetValue(i) : static_cast<int64_t>(accI32Ub_.GetValue(i));
    }

    __aicore__ inline uint64_t ResolveSsmMetaOff(uint32_t b, int64_t seq0, uint32_t s) const {
        // Stock recurrent_kda indexes 1D ssm_indices by packed token offset (bos + s)
        // and 2D ssm_indices by [b, s] for every step s in [0, seqLen).
        if (ssmIdxStride_ == 0U) {
            return static_cast<uint64_t>(seq0) + static_cast<uint64_t>(s);
        }
        return static_cast<uint64_t>(b) * ssmIdxStride_ + static_cast<uint64_t>(s);
    }

    __aicore__ inline void ReduceSumK128Fast(LocalTensor<float> dst, LocalTensor<float>& src, uint32_t rows) {
        const uint8_t rep = static_cast<uint8_t>(rows);
        Add(src[kRepLen], src, src[kRepLen], kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, kRowRepStride});
        PipeBarrier<PIPE_V>();
        BlockReduceSum(redMidUb_, src[kRepLen], rep, kRepLen, 1, 1, kRowRepStride);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(dst, redMidUb_, static_cast<uint8_t>(rows / 8U), kRepLen, 1, 1, 8);
    }

    __aicore__ inline void ReduceSumK128Small(LocalTensor<float> dst, LocalTensor<float>& src, uint32_t rows) {
        const uint8_t rep = static_cast<uint8_t>(rows);
        Add(src[kRepLen], src, src[kRepLen], kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, kRowRepStride});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, src[kRepLen], kRepLen, rep, 1, 1, kRowRepStride);
    }

    __aicore__ inline void MatVecMulK128(const LocalTensor<float>& mat, const LocalTensor<float>& vec,
                                         LocalTensor<float>& dst, uint32_t rows) {
        const uint8_t rep = static_cast<uint8_t>(rows);
        Mul(dst[0],       mat[0],       vec[0],       kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        Mul(dst[kRepLen], mat[kRepLen], vec[kRepLen], kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, 0});
    }

    __aicore__ inline void ZeroPaddingRows(uint64_t startToken) {
        if (outTokens_ <= startToken) {
            return;
        }
        const uint64_t padRows = outTokens_ - startToken;
        const uint32_t rowElems = H_ * kV;  // <= 64 * 128 = 8,192 BF16 = 16 KiB <= 32 KiB stateBuf0_
        LocalTensor<uint16_t> zeroBufU16 = stateBuf0_.ReinterpretCast<uint16_t>();
        Duplicate(zeroBufU16, static_cast<uint16_t>(0U), rowElems);
        LocalTensor<bfloat16_t> zeroBuf = stateBuf0_.ReinterpretCast<bfloat16_t>();
        SetFlag<HardEvent::V_MTE3>(evVMte3_[0]);
        WaitFlag<HardEvent::V_MTE3>(evVMte3_[0]);
        for (uint64_t r = static_cast<uint64_t>(blockIdx_); r < padRows; r += static_cast<uint64_t>(blockNum_)) {
            uint64_t off = (startToken + r) * static_cast<uint64_t>(rowElems);
            GlobalTensor<bfloat16_t> gOutRow;
            gOutRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGmAddr_) + off);
            DataCopy(gOutRow, zeroBuf, rowElems);
        }
        SetFlag<HardEvent::MTE3_V>(evMte3V_[0]);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_[0]);
    }

    __aicore__ inline void RunConvOnlyTail(uint32_t b, uint32_t h, bool writeConvState) {
        if (!writeConvState) {
            return;
        }
        int64_t seq0 = GetCu(b);
        int64_t seq1 = GetCu(b + 1U);
        uint32_t seqLen = static_cast<uint32_t>(seq1 - seq0);
        if (seqLen == 0U) {
            return;
        }
        int64_t convSlot = GetConvIdx(b * convIdxStride0_);
        // Stock causal_conv1d.py passes null_block_id=0 for all SD layouts: slot 0 is reserved null.
        if (convSlot <= 0 || static_cast<uint64_t>(convSlot) >= convStateCap_) {
            return;
        }
        uint32_t initOff = 0U;
        if (hasAccepted_) {
            int64_t acc = GetAcc(b);
            int64_t io = (acc > 1) ? (acc - 1) : 0;
            int64_t maxIo = static_cast<int64_t>(convStateLen_ - kHistLen);
            if (io > maxIo) io = maxIo;
            initOff = static_cast<uint32_t>(io);
        }
        DataCopyParams cpStIn{static_cast<uint16_t>(kHistLen), static_cast<uint16_t>(kCompBlockLen),
                              static_cast<uint16_t>(convDimStrideBlk_), 0U};
        DataCopyExtParams cpXIn{static_cast<uint16_t>(seqLen), kK * 2U,
                                static_cast<uint32_t>((qkvRowStride_ - kK) * 2U), 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> noPad{false, 0U, 0U, static_cast<bfloat16_t>(0.0f)};
        for (uint32_t comp = 0U; comp < 3U; ++comp) {
            uint64_t cOff = static_cast<uint64_t>(comp) * static_cast<uint64_t>(proj_) +
                            static_cast<uint64_t>(h) * kK;
            GlobalTensor<bfloat16_t> gSlotInit;
            gSlotInit.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(convStateGmAddr_) +
                static_cast<uint64_t>(convSlot) * convStateSlotStride_ +
                static_cast<uint64_t>(initOff) * static_cast<uint64_t>(dim_) + cOff);
            DataCopy(convStX_[comp * kWinLen * kK], gSlotInit, cpStIn);
            GlobalTensor<bfloat16_t> gQkv;
            gQkv.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(qkvGmAddr_) +
                static_cast<uint64_t>(seq0) * qkvRowStride_ + cOff);
            DataCopyPad(convStX_[(comp * kWinLen + kHistLen) * kK], gQkv, cpXIn, noPad);
        }
        SetFlag<HardEvent::MTE2_MTE3>(evConvMte2Mte3_);
        WaitFlag<HardEvent::MTE2_MTE3>(evConvMte2Mte3_);
        const uint32_t stOutRows = hasAccepted_ ? (2U + seqLen) : kHistLen;
        const uint32_t stOutSrcOff = hasAccepted_ ? 1U : seqLen;
        DataCopyParams cpStOut{static_cast<uint16_t>(stOutRows), static_cast<uint16_t>(kCompBlockLen),
                               0U, static_cast<uint16_t>(convDimStrideBlk_)};
        for (uint32_t comp = 0U; comp < 3U; ++comp) {
            uint64_t cOff = static_cast<uint64_t>(comp) * static_cast<uint64_t>(proj_) +
                            static_cast<uint64_t>(h) * kK;
            GlobalTensor<bfloat16_t> gSlotDst;
            gSlotDst.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(convStateGmAddr_) +
                static_cast<uint64_t>(convSlot) * convStateSlotStride_ + cOff);
            DataCopy(gSlotDst, convStX_[(comp * kWinLen + stOutSrcOff) * kK], cpStOut);
        }
        SetFlag<HardEvent::MTE3_V>(evConvMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evConvMte3V_);
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
    }

    __aicore__ inline void RunOneTask(uint32_t b, uint32_t h, float expAh, bool writeConvState) {
        int64_t seq0 = GetCu(b);
        int64_t seq1 = GetCu(b + 1U);
        uint32_t seqLen = static_cast<uint32_t>(seq1 - seq0);
        if (seqLen == 0U) {
            return;
        }

        // Resolve conv_state slot + initOff (null_block_id=0 is reserved null in causal_conv1d.py)
        int64_t convSlot = GetConvIdx(b * convIdxStride0_);
        bool convValid = (convSlot > 0) && (static_cast<uint64_t>(convSlot) < convStateCap_);
        uint32_t initOff = 0U;
        if (hasAccepted_) {
            int64_t acc = GetAcc(b);
            int64_t io = (acc > 1) ? (acc - 1) : 0;
            int64_t maxIo = static_cast<int64_t>(convStateLen_ - kHistLen);
            if (io > maxIo) io = maxIo;
            initOff = static_cast<uint32_t>(io);
        }

        // Resolve recurrent_state slots + initial slot (MTP rollback via num_accepted_tokens).
        uint64_t stepSlots[kMaxMtp];
        for (uint32_t s = 0U; s < seqLen; ++s) {
            uint32_t metaOff = static_cast<uint32_t>(ResolveSsmMetaOff(b, seq0, s));
            stepSlots[s] = static_cast<uint64_t>(GetSsmIdx(metaOff));
        }
        uint64_t initSsmSlot = stepSlots[0];
        if (hasAccepted_) {
            initSsmSlot = stepSlots[static_cast<uint32_t>(GetAcc(b) - 1)];
        }

        const uint8_t betaRightPad = static_cast<uint8_t>(betaP_ - H_);
        const uint32_t betaElems = seqLen * betaP_;

        // =====================================================================
        // MERGED MTE2 BURST:
        //  1) Small tensors (conv_state[3], qkv_raw[seqLen], conv_w[4], g1, g2, beta, dtBias)
        //  2) Immediately followed by 64 KiB initial recurrent state (stateBuf0_ + statePref_)
        // While 64 KiB recurrent state streams from HBM, PIPE_V + MTE3 execute 100% of
        // Stage 1 (Conv1d + SiLU + conv_state writeback + L2Norm + Sigmoid(beta) + SafeGate)!
        // =====================================================================
        {
            DataCopyPadExtParams<bfloat16_t> noPad{false, 0U, 0U, static_cast<bfloat16_t>(0.0f)};
            DataCopyPadExtParams<bfloat16_t> betaPad{
                betaRightPad > 0U, 0U, betaRightPad, static_cast<bfloat16_t>(0.0f)};
            if (convValid) {
                DataCopyParams cpStIn{static_cast<uint16_t>(kHistLen), static_cast<uint16_t>(kCompBlockLen),
                                      static_cast<uint16_t>(convDimStrideBlk_), 0U};
                DataCopyExtParams cpXIn{static_cast<uint16_t>(seqLen), kK * 2U,
                                        static_cast<uint32_t>((qkvRowStride_ - kK) * 2U), 0U, 0U};
                DataCopyParams cpW{static_cast<uint16_t>(kWidth), static_cast<uint16_t>(kCompBlockLen),
                                   static_cast<uint16_t>(convDimStrideBlk_), 0U};
                for (uint32_t comp = 0U; comp < 3U; ++comp) {
                    uint64_t cOff = static_cast<uint64_t>(comp) * static_cast<uint64_t>(proj_) +
                                    static_cast<uint64_t>(h) * kK;
                    GlobalTensor<bfloat16_t> gSlotInit;
                    gSlotInit.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(convStateGmAddr_) +
                        static_cast<uint64_t>(convSlot) * convStateSlotStride_ +
                        static_cast<uint64_t>(initOff) * static_cast<uint64_t>(dim_) + cOff);
                    DataCopy(convStX_[comp * kWinLen * kK], gSlotInit, cpStIn);
                    GlobalTensor<bfloat16_t> gQkv;
                    gQkv.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(qkvGmAddr_) +
                        static_cast<uint64_t>(seq0) * qkvRowStride_ + cOff);
                    DataCopyPad(convStX_[(comp * kWinLen + kHistLen) * kK], gQkv, cpXIn, noPad);
                }
                if (writeConvState) {
                    SetFlag<HardEvent::MTE2_MTE3>(evConvMte2Mte3_);
                }
                for (uint32_t comp = 0U; comp < 3U; ++comp) {
                    uint64_t cOff = static_cast<uint64_t>(comp) * static_cast<uint64_t>(proj_) +
                                    static_cast<uint64_t>(h) * kK;
                    GlobalTensor<bfloat16_t> gW;
                    gW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(convWGmAddr_) + cOff);
                    DataCopy(convWBf16_[comp * kWidth * kK], gW, cpW);
                }
            }

            uint64_t g1Off = static_cast<uint64_t>(seq0) * g1TokStride_ + static_cast<uint64_t>(h) * kK;
            uint64_t g2Off = static_cast<uint64_t>(seq0) * g2TokStride_ + static_cast<uint64_t>(h) * kV;
            uint64_t bOff  = static_cast<uint64_t>(seq0) * betaTokStride_;
            GlobalTensor<bfloat16_t> gG1, gG2, gB;
            gG1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g1GmAddr_) + g1Off);
            gG2.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g2GmAddr_) + g2Off);
            gB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(betaGmAddr_) + bOff);
            DataCopyExtParams g1P{static_cast<uint16_t>(seqLen), kK * 2U,
                                  static_cast<uint32_t>((g1TokStride_ - kK) * 2U), 0U, 0U};
            DataCopyExtParams g2P{static_cast<uint16_t>(seqLen), kV * 2U,
                                  static_cast<uint32_t>((g2TokStride_ - kV) * 2U), 0U, 0U};
            DataCopyExtParams bP{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(H_ * 2U),
                                 static_cast<uint32_t>((betaTokStride_ - static_cast<uint64_t>(H_)) * 2U), 0U, 0U};
            DataCopyPad(g1InBf16_, gG1, g1P, noPad);
            DataCopyPad(g2InBf16_, gG2, g2P, noPad);
            DataCopyPad(betaInBf16_, gB, bP, betaPad);
            GlobalTensor<float> gDt;
            gDt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBiasGmAddr_) + static_cast<uint64_t>(h) * kK);
            DataCopyExtParams dtP{1U, kK * 4U, 0U, 0U, 0U};
            DataCopyPadExtParams<float> noPadF{false, 0U, 0U, 0.0f};
            DataCopyPad(dtBiasUb_, gDt, dtP, noPadF);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);

            // Prefetch FULL V=128 initial FP32 recurrent state (2 subtiles x 32 KiB = 64 KiB)
            uint64_t st0GmOff = initSsmSlot * ssmStride0_ + static_cast<uint64_t>(h) * ssmStride1_;
            uint64_t st1GmOff = st0GmOff + static_cast<uint64_t>(kSubV) * kK;
            GlobalTensor<float> gSt0, gSt1;
            gSt0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssmStateGmAddr_) + st0GmOff);
            gSt1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssmStateGmAddr_) + st1GmOff);
            DataCopy(stateBuf0_, gSt0, kSubV * kK);
            DataCopy(statePref_, gSt1, kSubV * kK);
            SetFlag<HardEvent::MTE2_V>(evMte2V_st_);
        }

        // Immediately emit conv_state 2D MTE3 writeback while Stage-1 PIPE_V & 64 KiB state MTE2 run!
        // Skip writeback for earlier requests sharing a live convSlot so later requests read the
        // original pre-step conv_state history identically to stock copy_conv_state gather semantics.
        bool convMte3Issued = false;
        if (convValid && writeConvState) {
            WaitFlag<HardEvent::MTE2_MTE3>(evConvMte2Mte3_);
            const uint32_t stOutRows = hasAccepted_ ? (2U + seqLen) : kHistLen;
            const uint32_t stOutSrcOff = hasAccepted_ ? 1U : seqLen;
            DataCopyParams cpStOut{static_cast<uint16_t>(stOutRows), static_cast<uint16_t>(kCompBlockLen),
                                   0U, static_cast<uint16_t>(convDimStrideBlk_)};
            for (uint32_t comp = 0U; comp < 3U; ++comp) {
                uint64_t cOff = static_cast<uint64_t>(comp) * static_cast<uint64_t>(proj_) +
                                static_cast<uint64_t>(h) * kK;
                GlobalTensor<bfloat16_t> gSlotDst;
                gSlotDst.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(convStateGmAddr_) +
                    static_cast<uint64_t>(convSlot) * convStateSlotStride_ + cOff);
                DataCopy(gSlotDst, convStX_[(comp * kWinLen + stOutSrcOff) * kK], cpStOut);
            }
            SetFlag<HardEvent::MTE3_V>(evConvMte3V_);
            convMte3Issued = true;
        }

        // =====================================================================
        // STAGE 1: DirectCausalConv1d + SiLU (exact left-to-right FP32)
        //          producing q, k directly into qkUb_ and v directly into vUb_!
        // =====================================================================
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        const uint32_t skElems = seqLen * kK;
        const uint32_t totConv = 3U * skElems;

        Cast(g1Ub_,     g1InBf16_,   RoundMode::CAST_NONE, skElems);
        Cast(g2Ub_,     g2InBf16_,   RoundMode::CAST_NONE, seqLen * kV);
        Cast(betaFp32_, betaInBf16_, RoundMode::CAST_NONE, betaElems);

        if (convValid) {
            Cast(convWF_,   convWBf16_, RoundMode::CAST_NONE, 3U * kWidth * kK);
            Cast(convWinF_, convStX_,   RoundMode::CAST_NONE, 3U * kWinLen * kK);
            PipeBarrier<PIPE_V>();

            // Exact left-to-right 4-tap depthwise conv matching fla_npu:
            //   (((t0*w0 + t1*w1) + t2*w2) + t3*w3)
            for (uint32_t comp = 0U; comp < 3U; ++comp) {
                const uint32_t wBase = comp * kWidth * kK;
                for (uint32_t t = 0U; t < seqLen; ++t) {
                    const uint32_t outOff = (comp * seqLen + t) * kK;
                    const uint32_t inBase = (comp * kWinLen + t) * kK;
                    Mul(convAccF_[outOff], convWinF_[inBase + 0U * kK], convWF_[wBase + 0U * kK], kK);
                    Mul(convT1F_[outOff],  convWinF_[inBase + 1U * kK], convWF_[wBase + 1U * kK], kK);
                    Mul(convT2F_[outOff],  convWinF_[inBase + 2U * kK], convWF_[wBase + 2U * kK], kK);
                    Mul(convT3F_[outOff],  convWinF_[inBase + 3U * kK], convWF_[wBase + 3U * kK], kK);
                }
            }
            PipeBarrier<PIPE_V>();
            Add(convAccF_, convAccF_, convT1F_, totConv);
            PipeBarrier<PIPE_V>();
            Add(convAccF_, convAccF_, convT2F_, totConv);
            PipeBarrier<PIPE_V>();
            Add(convAccF_, convAccF_, convT3F_, totConv);
            PipeBarrier<PIPE_V>();

            // Batched SiLU across all 3 * seqLen * 128 elements: y / (1 + exp(-y))
            Muls(convT1F_, convAccF_, -1.0f, totConv);
            PipeBarrier<PIPE_V>();
            Exp(convT1F_, convT1F_, totConv);
            PipeBarrier<PIPE_V>();
            Adds(convT1F_, convT1F_, 1.0f, totConv);
            PipeBarrier<PIPE_V>();
            Div(convAccF_, convAccF_, convT1F_, totConv);
            PipeBarrier<PIPE_V>();

            if (kMatchBf16Boundaries) {
                Cast(convRoundBf16_, convAccF_, RoundMode::CAST_RINT, totConv);
                PipeBarrier<PIPE_V>();
                Cast(qkUb_, convRoundBf16_,               RoundMode::CAST_NONE, 2U * skElems);
                Cast(vUb_,  convRoundBf16_[2U * skElems], RoundMode::CAST_NONE, seqLen * kV);
            } else {
                Adds(qkUb_, convAccF_,               0.0f, 2U * skElems);
                Adds(vUb_,  convAccF_[2U * skElems], 0.0f, seqLen * kV);
            }
        } else {
            Duplicate(qkUb_, 0.0f, 2U * skElems);
            Duplicate(vUb_,  0.0f, seqLen * kV);
        }
        PipeBarrier<PIPE_V>();

        // =====================================================================
        // STAGE 2 PROLOG: Batched L2Norm(Q, K) + Sigmoid(beta) + Bounded SafeGate
        //                 (still running overlapped with 64 KiB state MTE2 + conv MTE3!)
        // =====================================================================
        Mul(tmpUb_, qkUb_, qkUb_, 2U * skElems);
        Muls(betaFp32_, betaFp32_, -1.0f, betaElems);
        PipeBarrier<PIPE_V>();
        ReduceSumK128Small(normsUb_, tmpUb_, 2U * seqLen);
        Exp(betaFp32_, betaFp32_, betaElems);
        PipeBarrier<PIPE_V>();
        // Match stock recurrent_kda Q/K L2 normalization: sqrt(sum(x^2) + 1e-6f).
        Adds(normsUb_, normsUb_, 1e-6f, 2U * seqLen);
        Adds(betaFp32_, betaFp32_, 1.0f, betaElems);
        PipeBarrier<PIPE_V>();
        Sqrt(normsUb_, normsUb_, 2U * seqLen);
        Div(betaFp32_, onesUb_, betaFp32_, betaElems);
        Add(
            g1Ub_[0], g1Ub_[0], dtBiasUb_[0], kRepLen,
            static_cast<uint8_t>(seqLen), {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        Add(
            g1Ub_[kRepLen], g1Ub_[kRepLen], dtBiasUb_[kRepLen], kRepLen,
            static_cast<uint8_t>(seqLen), {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);

        // Bounded Safe Gate: exp(lowerBound / (1 + exp(-expA * (g1 + dtBias))))
        Muls(g1Ub_, g1Ub_, expAh, skElems);
        PipeBarrier<PIPE_V>();
        Muls(tmpUb_, g1Ub_, -1.0f, skElems);
        PipeBarrier<PIPE_V>();
        Exp(tmpUb_, tmpUb_, skElems);
        PipeBarrier<PIPE_V>();
        Adds(tmpUb_, tmpUb_, 1.0f, skElems);
        PipeBarrier<PIPE_V>();
        Div(g1Ub_, onesUb_, tmpUb_, skElems);
        PipeBarrier<PIPE_V>();
        Muls(g1Ub_, g1Ub_, lowerBound_, skElems);
        PipeBarrier<PIPE_V>();
        Exp(g1Ub_, g1Ub_, skElems);

        WaitFlag<HardEvent::V_S>(evVS_);
        float betas[kMaxMtp];
        for (uint32_t s = 0U; s < seqLen; ++s) {
            betas[s] = betaFp32_.GetValue(s * betaP_ + h);
            float nq = normsUb_.GetValue(s);
            float nk = normsUb_.GetValue(seqLen + s);
            Muls(qkUb_[s * kK], qkUb_[s * kK], (nq > 0.0f) ? (scale_ / nq) : scale_, kK);
            if (nk > 0.0f) {
                Muls(qkUb_[skElems + s * kK], qkUb_[skElems + s * kK], 1.0f / nk, kK);
            }
        }
        PipeBarrier<PIPE_V>();
        Mul(kgUb_, qkUb_[skElems], g1Ub_, skElems);
        PipeBarrier<PIPE_V>();

        // Wait for 64 KiB initial state MTE2 AND conv_state MTE3 before Stage 2 writes stateBuf1_!
        WaitFlag<HardEvent::MTE2_V>(evMte2V_st_);
        if (convMte3Issued) {
            WaitFlag<HardEvent::MTE3_V>(evConvMte3V_);
            convMte3Issued = false;
        }

        // =====================================================================
        // STAGE 2 BODY: Ping-pong V-first FP32 recurrent update
        //               keeping attnFullFp32_[0..seqLen-1, 0..127] in UB!
        // =====================================================================
        bool mte3Busy[2] = {false, false};
        for (uint32_t st = 0U; st < kSubTiles; ++st) {
            const uint32_t vOff = st * kSubV;
            for (uint32_t s = 0U; s < seqLen; ++s) {
                const uint32_t dstIdx = (s + 1U) & 1U;
                const uint32_t srcIdx = s & 1U;
                LocalTensor<float>& stateSrc =
                    (st == 1U && s == 0U) ? statePref_ : ((srcIdx == 0U) ? stateBuf0_ : stateBuf1_);
                LocalTensor<float>& stateDst = (dstIdx == 0U) ? stateBuf0_ : stateBuf1_;

                LocalTensor<float> qRow  = qkUb_[s * kK];
                LocalTensor<float> kRow  = qkUb_[skElems + s * kK];
                LocalTensor<float> gRow  = g1Ub_[s * kK];
                LocalTensor<float> kgRow = kgUb_[s * kK];
                LocalTensor<float> vRow  = vUb_[s * kV + vOff];

                if (mte3Busy[dstIdx]) {
                    WaitFlag<HardEvent::MTE3_V>(evMte3V_[dstIdx]);
                    mte3Busy[dstIdx] = false;
                }

                MatVecMulK128(stateSrc, gRow, stateDst, kSubV);
                MatVecMulK128(stateSrc, kgRow, tmpUb_, kSubV);
                PipeBarrier<PIPE_V>();

                ReduceSumK128Fast(deltaUb_, tmpUb_, kSubV);
                PipeBarrier<PIPE_V>();

                Sub(deltaUb_, vRow, deltaUb_, kSubV);
                PipeBarrier<PIPE_V>();
                Muls(deltaUb_, deltaUb_, betas[s], kSubV);
                PipeBarrier<PIPE_V>();

                Brcb(deltaBrcbUb_, deltaUb_, static_cast<uint8_t>(kSubV / 8U), {1, 8});
                PipeBarrier<PIPE_V>();
                MulAddDst(
                    stateDst[0], deltaBrcbUb_, kRow[0], kRepLen,
                    static_cast<uint8_t>(kSubV), {1, 0, 1, kRowRepStride, 1, 0});
                MulAddDst(
                    stateDst[kRepLen], deltaBrcbUb_, kRow[kRepLen], kRepLen,
                    static_cast<uint8_t>(kSubV), {1, 0, 1, kRowRepStride, 1, 0});
                PipeBarrier<PIPE_V>();

                MatVecMulK128(stateDst, qRow, tmpUb_, kSubV);
                PipeBarrier<PIPE_V>();
                // Write 64-float subtile directly into attnFullFp32_[s, vOff..vOff+63] (256B aligned, ZERO GM store!)
                ReduceSumK128Fast(attnFullFp32_[s * kV + vOff], tmpUb_, kSubV);

                SetFlag<HardEvent::V_MTE3>(evVMte3_[dstIdx]);
                WaitFlag<HardEvent::V_MTE3>(evVMte3_[dstIdx]);

                uint64_t outStOff = stepSlots[s] * ssmStride0_
                    + static_cast<uint64_t>(h) * ssmStride1_
                    + static_cast<uint64_t>(vOff) * kK;
                GlobalTensor<float> gStOut;
                gStOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssmStateGmAddr_) + outStOff);
                DataCopy(gStOut, stateDst, kSubV * kK);

                SetFlag<HardEvent::MTE3_V>(evMte3V_[dstIdx]);
                mte3Busy[dstIdx] = true;
            }
            if (st == 0U) {
                for (uint32_t bIdx = 0U; bIdx < 2U; ++bIdx) {
                    if (mte3Busy[bIdx]) {
                        WaitFlag<HardEvent::MTE3_V>(evMte3V_[bIdx]);
                        mte3Busy[bIdx] = false;
                    }
                }
            }
        }

        // =====================================================================
        // STAGE 3: FusedRMSNormGated in UB (OVERLAPPED with final stateDst MTE3!)
        //   Exact match to vllm_ascend/ops/triton/kda/kda.py:layer_norm_gated_fwd_kernel
        //   (IS_RMS_NORM=True, HAS_WEIGHT=True, HAS_BIAS=False, ACTIVATION="sigmoid"):
        //     var  = sum(x^2) / 128.0
        //     rstd = 1.0 / sqrt(var + eps)
        //     y    = ((x * rstd) * o_norm_w) * sigmoid(g2)
        // =====================================================================
        PipeBarrier<PIPE_V>();
        const uint32_t outElems = seqLen * kV;
        if (kMatchBf16Boundaries) {
            Cast(attnOutBf16_, attnFullFp32_, RoundMode::CAST_RINT, outElems);
            PipeBarrier<PIPE_V>();
            Cast(attnFullFp32_, attnOutBf16_, RoundMode::CAST_NONE, outElems);
            PipeBarrier<PIPE_V>();
        }

        Mul(tmpUb_, attnFullFp32_, attnFullFp32_, outElems);
        Muls(g2Ub_, g2Ub_, -1.0f, outElems);
        PipeBarrier<PIPE_V>();
        ReduceSumK128Small(normsUb_, tmpUb_, seqLen);
        Exp(g2Ub_, g2Ub_, outElems);
        PipeBarrier<PIPE_V>();
        Muls(normsUb_, normsUb_, 1.0f / 128.0f, seqLen);
        Adds(g2Ub_, g2Ub_, 1.0f, outElems);
        PipeBarrier<PIPE_V>();
        Adds(normsUb_, normsUb_, normEps_, seqLen);
        Div(g2Ub_, onesUb_, g2Ub_, outElems);
        PipeBarrier<PIPE_V>();
        Sqrt(normsUb_, normsUb_, seqLen);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);

        for (uint32_t s = 0U; s < seqLen; ++s) {
            float rstd = 1.0f / normsUb_.GetValue(s);
            Muls(attnFullFp32_[s * kV], attnFullFp32_[s * kV], rstd, kV);
        }
        PipeBarrier<PIPE_V>();
        Mul(
            attnFullFp32_[0], attnFullFp32_[0], oNormWFp32_[0], kRepLen,
            static_cast<uint8_t>(seqLen), {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        Mul(
            attnFullFp32_[kRepLen], attnFullFp32_[kRepLen], oNormWFp32_[kRepLen], kRepLen,
            static_cast<uint8_t>(seqLen), {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        PipeBarrier<PIPE_V>();
        Mul(attnFullFp32_, attnFullFp32_, g2Ub_, outElems);
        PipeBarrier<PIPE_V>();
        Cast(attnOutBf16_, attnFullFp32_, RoundMode::CAST_RINT, outElems);

        SetFlag<HardEvent::V_MTE3>(evOutVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evOutVMte3_);

        DataCopyParams cpOut{static_cast<uint16_t>(seqLen), static_cast<uint16_t>(kCompBlockLen),
                             0U, static_cast<uint16_t>(outTokStrideBlk_)};
        uint64_t outGmOff = static_cast<uint64_t>(seq0) * static_cast<uint64_t>(proj_) +
                            static_cast<uint64_t>(h) * kV;
        GlobalTensor<bfloat16_t> gOut;
        gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGmAddr_) + outGmOff);
        DataCopy(gOut, attnOutBf16_, cpOut);
        SetFlag<HardEvent::MTE3_V>(evOutMte3V_);

        // Drain final stateDst MTE3 + outGm_ MTE3 cleanly before next task or ZeroPaddingRows
        for (uint32_t bIdx = 0U; bIdx < 2U; ++bIdx) {
            if (mte3Busy[bIdx]) {
                WaitFlag<HardEvent::MTE3_V>(evMte3V_[bIdx]);
                mte3Busy[bIdx] = false;
            }
        }
        WaitFlag<HardEvent::MTE3_V>(evOutMte3V_);
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
    }

    __aicore__ inline void Process() {
        ProcessBody();
        ReleaseEvents();
    }

    __aicore__ inline void ProcessBody() {
        if (H_ == 0U || H_ > kMaxH || B_ == 0U || B_ > kMaxB || convStateLen_ < kHistLen) {
            return;
        }
        const uint32_t aLogAligned = (H_ + 7U) & ~7U;
        const uint8_t aLogRightPad = static_cast<uint8_t>(aLogAligned - H_);

        // 1. Bulk-load ALL metadata + aLog[H] + oNormW[128] ONCE via MTE2
        {
            const DataCopyPadExtParams<int64_t> noPadI64{false, 0U, 0U, 0};
            const DataCopyPadExtParams<int32_t> noPadI32{false, 0U, 0U, 0};
            uint32_t cuBytes = (B_ + 1U) * (cuIsI64_ ? 8U : 4U);
            DataCopyExtParams pCu{1U, cuBytes, 0U, 0U, 0U};
            if (cuIsI64_) {
                GlobalTensor<int64_t> gCu;
                gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuGmAddr_));
                DataCopyPad(cuI64Ub_, gCu, pCu, noPadI64);
            } else {
                GlobalTensor<int32_t> gCu;
                gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuGmAddr_));
                DataCopyPad(cuI32Ub_, gCu, pCu, noPadI32);
            }
            uint32_t loadConvCnt = (convIdxSpan_ > kMaxMetaIdx) ? kMaxMetaIdx : convIdxSpan_;
            uint32_t convIdxBytes = loadConvCnt * (convIdxIsI64_ ? 8U : 4U);
            if (convIdxBytes > 0U) {
                DataCopyExtParams pConvIdx{1U, convIdxBytes, 0U, 0U, 0U};
                if (convIdxIsI64_) {
                    GlobalTensor<int64_t> gConvIdx;
                    gConvIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(convIdxGmAddr_));
                    DataCopyPad(convIdxI64Ub_, gConvIdx, pConvIdx, noPadI64);
                } else {
                    GlobalTensor<int32_t> gConvIdx;
                    gConvIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(convIdxGmAddr_));
                    DataCopyPad(convIdxI32Ub_, gConvIdx, pConvIdx, noPadI32);
                }
            }
            uint32_t loadSsmCnt = (ssmIdxCount_ > kMaxMetaIdx) ? kMaxMetaIdx : ssmIdxCount_;
            uint32_t ssmIdxBytes = loadSsmCnt * (ssmIdxIsI64_ ? 8U : 4U);
            if (ssmIdxBytes > 0U) {
                DataCopyExtParams pSsmIdx{1U, ssmIdxBytes, 0U, 0U, 0U};
                if (ssmIdxIsI64_) {
                    GlobalTensor<int64_t> gSsmIdx;
                    gSsmIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ssmIdxGmAddr_));
                    DataCopyPad(ssmIdxI64Ub_, gSsmIdx, pSsmIdx, noPadI64);
                } else {
                    GlobalTensor<int32_t> gSsmIdx;
                    gSsmIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ssmIdxGmAddr_));
                    DataCopyPad(ssmIdxI32Ub_, gSsmIdx, pSsmIdx, noPadI32);
                }
            }
            if (hasAccepted_) {
                uint32_t accBytes = B_ * (accIsI64_ ? 8U : 4U);
                DataCopyExtParams pAcc{1U, accBytes, 0U, 0U, 0U};
                if (accIsI64_) {
                    GlobalTensor<int64_t> gAcc;
                    gAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(accGmAddr_));
                    DataCopyPad(accI64Ub_, gAcc, pAcc, noPadI64);
                } else {
                    GlobalTensor<int32_t> gAcc;
                    gAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(accGmAddr_));
                    DataCopyPad(accI32Ub_, gAcc, pAcc, noPadI32);
                }
            }
            GlobalTensor<float> gALog;
            gALog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLogGmAddr_));
            DataCopyExtParams aLogP{1U, static_cast<uint32_t>(H_ * 4U), 0U, 0U, 0U};
            DataCopyPadExtParams<float> aLogPad{aLogRightPad > 0U, 0U, aLogRightPad, 0.0f};
            DataCopyPad(aLogUb_, gALog, aLogP, aLogPad);

            if (oNormWIsBf16_) {
                GlobalTensor<bfloat16_t> gONormB;
                gONormB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(oNormWGmAddr_));
                DataCopyExtParams pW{1U, kV * 2U, 0U, 0U, 0U};
                DataCopyPadExtParams<bfloat16_t> noPadB{false, 0U, 0U, static_cast<bfloat16_t>(0.0f)};
                DataCopyPad(oNormWBf16_, gONormB, pW, noPadB);
            } else {
                GlobalTensor<float> gONormF;
                gONormF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(oNormWGmAddr_));
                DataCopyExtParams pW{1U, kV * 4U, 0U, 0U, 0U};
                DataCopyPadExtParams<float> noPadF{false, 0U, 0U, 0.0f};
                DataCopyPad(oNormWFp32_, gONormF, pW, noPadF);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
        }

        Duplicate(onesUb_, 1.0f, kMaxMtp * kK);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Exp(aLogUb_, aLogUb_, aLogAligned);
        if (oNormWIsBf16_) {
            Cast(oNormWFp32_, oNormWBf16_, RoundMode::CAST_NONE, kV);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::V_S>(evVS_);

        // 2. Validate cuSeqlens (exact fla_npu + 3-in-1 MTP<=3 contract)
        int64_t prev = GetCu(0U);
        bool cuValid = (prev == 0);
        for (uint32_t b = 0U; b < B_ && cuValid; ++b) {
            int64_t nxt = GetCu(b + 1U);
            if (nxt < prev || nxt > static_cast<int64_t>(T_)) {
                cuValid = false;
                break;
            }
            int64_t len = nxt - prev;
            if (len > static_cast<int64_t>(kMaxMtp) ||
                (hasAccepted_ && len > 0 && (2 + len) > static_cast<int64_t>(convStateLen_)) ||
                (ssmIdxStride_ > 0U && len > static_cast<int64_t>(ssmIdxStride_))) {
                cuValid = false;
                break;
            }
            prev = nxt;
        }
        if (!cuValid) {
            // Deterministically zero ALL output rows [0, outTokens_) and leave states untouched
            // so malformed device-side cu_seqlens can never return unwritten output memory.
            ZeroPaddingRows(0ULL);
            return;
        }

        // 3. Validate SSM state slots with fla_npu stop-on-first-invalid-batch semantics
        uint32_t validBatchLimit = B_;
        for (uint32_t b = 0U; b < B_; ++b) {
            int64_t seq0 = GetCu(b);
            int64_t seq1 = GetCu(b + 1U);
            int64_t seqLen = seq1 - seq0;
            if (seqLen == 0) continue;
            if (hasAccepted_) {
                int64_t acc = GetAcc(b);
                if (acc <= 0 || acc > seqLen) {
                    validBatchLimit = b;
                    break;
                }
            }
            bool ok = true;
            for (int64_t s = 0; s < seqLen; ++s) {
                uint64_t metaOff = ResolveSsmMetaOff(b, seq0, static_cast<uint32_t>(s));
                if (metaOff >= static_cast<uint64_t>(ssmIdxCount_)) {
                    ok = false;
                    break;
                }
                int64_t sl = GetSsmIdx(static_cast<uint32_t>(metaOff));
                if (sl < 0 || static_cast<uint64_t>(sl) >= ssmStateCap_) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                validBatchLimit = b;
                break;
            }
        }

        // 4. Detect cross-request conv_slot or ssm_slot aliasing in O(B^2) on UB scalars.
        //    For repeated live conv_state slots, mark only the last active request as conv writer
        //    so every request reads the original pre-step conv history (matching stock gather).
        bool hasSlotAlias = false;
        bool convIsLastWriter[kMaxB];
        for (uint32_t b = 0U; b < B_; ++b) {
            convIsLastWriter[b] = true;
        }
        for (uint32_t b1 = 0U; b1 < B_; ++b1) {
            int64_t s1_0 = GetCu(b1);
            int64_t l1 = GetCu(b1 + 1U) - s1_0;
            if (l1 <= 0) continue;
            int64_t cs1 = GetConvIdx(b1 * convIdxStride0_);
            bool cv1 = (cs1 > 0) && (static_cast<uint64_t>(cs1) < convStateCap_);
            for (uint32_t b2 = b1 + 1U; b2 < B_; ++b2) {
                int64_t s2_0 = GetCu(b2);
                int64_t l2 = GetCu(b2 + 1U) - s2_0;
                if (l2 <= 0) continue;
                int64_t cs2 = GetConvIdx(b2 * convIdxStride0_);
                bool cv2 = (cs2 > 0) && (static_cast<uint64_t>(cs2) < convStateCap_);
                if (cv1 && cv2 && cs1 == cs2) {
                    hasSlotAlias = true;
                    convIsLastWriter[b1] = false;
                }
                if (!hasSlotAlias && b1 < validBatchLimit && b2 < validBatchLimit) {
                    for (int64_t i1 = 0; i1 < l1 && !hasSlotAlias; ++i1) {
                        uint32_t m1 = static_cast<uint32_t>(ResolveSsmMetaOff(b1, s1_0, static_cast<uint32_t>(i1)));
                        int64_t ss1 = GetSsmIdx(m1);
                        for (int64_t i2 = 0; i2 < l2; ++i2) {
                            uint32_t m2 = static_cast<uint32_t>(
                                ResolveSsmMetaOff(b2, s2_0, static_cast<uint32_t>(i2)));
                            if (ss1 == GetSsmIdx(m2)) {
                                hasSlotAlias = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 5. Execute tasks: full (b, h) parallelism when disjoint; head-parallel sequential-b when aliased
        if (!hasSlotAlias) {
            const uint32_t totalTasks = validBatchLimit * H_;
            for (uint32_t task = blockIdx_; task < totalTasks; task += blockNum_) {
                uint32_t b = task / H_;
                uint32_t h = task % H_;
                RunOneTask(b, h, aLogUb_.GetValue(h), true);
            }
            if (validBatchLimit < B_) {
                const uint32_t tailTasks = (B_ - validBatchLimit) * H_;
                for (uint32_t tt = blockIdx_; tt < tailTasks; tt += blockNum_) {
                    uint32_t b = validBatchLimit + (tt / H_);
                    uint32_t h = tt % H_;
                    RunConvOnlyTail(b, h, true);
                }
            }
        } else {
            for (uint32_t h = blockIdx_; h < H_; h += blockNum_) {
                float expAh = aLogUb_.GetValue(h);
                for (uint32_t b = 0U; b < validBatchLimit; ++b) {
                    RunOneTask(b, h, expAh, convIsLastWriter[b]);
                    PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t b = validBatchLimit; b < B_; ++b) {
                    RunConvOnlyTail(b, h, convIsLastWriter[b]);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }

        // 6. Zero any inactive/padding output rows [zeroStart, outTokens)
        const uint64_t zeroStart = static_cast<uint64_t>(GetCu(validBatchLimit));
        ZeroPaddingRows(zeroStart);
    }

private:
    GM_ADDR qkvGmAddr_;
    GM_ADDR convWGmAddr_;
    GM_ADDR convStateGmAddr_;
    GM_ADDR g1GmAddr_;
    GM_ADDR betaGmAddr_;
    GM_ADDR g2GmAddr_;
    GM_ADDR ssmStateGmAddr_;
    GM_ADDR cuGmAddr_;
    GM_ADDR convIdxGmAddr_;
    GM_ADDR ssmIdxGmAddr_;
    GM_ADDR accGmAddr_;
    GM_ADDR aLogGmAddr_;
    GM_ADDR dtBiasGmAddr_;
    GM_ADDR oNormWGmAddr_;
    GM_ADDR outGmAddr_;

    TBuf<TPosition::VECCALC> ubBuf_;
    LocalTensor<float> stateBuf0_, stateBuf1_, statePref_, tmpUb_;
    LocalTensor<bfloat16_t> convStX_, convWBf16_, convRoundBf16_;
    LocalTensor<float> convWinF_, convWF_, convAccF_, convT1F_, convT2F_, convT3F_;
    LocalTensor<float> qkUb_, vUb_, g1Ub_, kgUb_, g2Ub_, betaFp32_, aLogUb_, dtBiasUb_, oNormWFp32_;
    LocalTensor<float> redMidUb_, deltaUb_, deltaBrcbUb_, attnFullFp32_, normsUb_, onesUb_;
    LocalTensor<bfloat16_t> g1InBf16_, g2InBf16_, betaInBf16_, oNormWBf16_, attnOutBf16_;
    LocalTensor<int32_t> cuI32Ub_, convIdxI32Ub_, ssmIdxI32Ub_, accI32Ub_;
    LocalTensor<int64_t> cuI64Ub_, convIdxI64Ub_, ssmIdxI64Ub_, accI64Ub_;

    TPipe* pipe_;
    TEventID evMte2V_, evMte2V_st_, evConvMte2Mte3_, evMte2S_, evVMte2_, evVS_;
    TEventID evVMte3_[2], evOutVMte3_, evMte3V_[2], evConvMte3V_, evOutMte3V_;
    uint32_t H_, betaP_, proj_, dim_, convDimStrideBlk_, outTokStrideBlk_;
    uint32_t B_, T_, convStateLen_, convIdxStride0_, convIdxSpan_, ssmIdxCount_, blockIdx_, blockNum_;
    uint64_t outTokens_, convStateCap_, convStateSlotStride_, ssmStateCap_, ssmIdxStride_;
    uint64_t qkvRowStride_, g1TokStride_, betaTokStride_, g2TokStride_, ssmStride0_, ssmStride1_;
    float scale_, lowerBound_, normEps_;
    bool hasAccepted_, cuIsI64_, convIdxIsI64_, ssmIdxIsI64_, accIsI64_, oNormWIsBf16_;
};

}  // namespace

extern "C" __global__ __aicore__ void glm5next_direct_kda_3in1_kernel(
    GM_ADDR qkvRaw, GM_ADDR convWeight, GM_ADDR convState,
    GM_ADDR rawGate1, GM_ADDR rawBeta, GM_ADDR gate2,
    GM_ADDR ssmState, GM_ADDR cuSeqlens, GM_ADDR convIndices, GM_ADDR ssmIndices,
    GM_ADDR numAccepted, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR oNormW, GM_ADDR out,
    int64_t H, int64_t B, int64_t T, int64_t outTokens,
    int64_t convStateCap, int64_t convStateLen, int64_t convStateSlotStride,
    int64_t ssmStateCap, int64_t convIdxStride0, int64_t convIdxSpan,
    int64_t ssmIdxStride, int64_t ssmIdxCount,
    int64_t qkvRowStride, int64_t g1TokStride, int64_t betaTokStride, int64_t g2TokStride,
    int64_t ssmStride0, int64_t ssmStride1,
    float scale, float lowerBound, float normEps,
    int32_t hasAccepted, int32_t cuIsI64, int32_t convIdxIsI64,
    int32_t ssmIdxIsI64, int32_t accIsI64, int32_t oNormWIsBf16)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DirectKda3in1A3 op;
    op.Init(qkvRaw, convWeight, convState,
            rawGate1, rawBeta, gate2,
            ssmState, cuSeqlens, convIndices, ssmIndices,
            numAccepted, aLog, dtBias, oNormW, out,
            H, B, T, outTokens,
            convStateCap, convStateLen, convStateSlotStride,
            ssmStateCap, convIdxStride0, convIdxSpan,
            ssmIdxStride, ssmIdxCount,
            qkvRowStride, g1TokStride, betaTokStride, g2TokStride,
            ssmStride0, ssmStride1,
            scale, lowerBound, normEps,
            hasAccepted, cuIsI64, convIdxIsI64,
            ssmIdxIsI64, accIsI64, oNormWIsBf16, &pipe);
    op.Process();
}
