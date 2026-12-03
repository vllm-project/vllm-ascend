#ifndef W2_MEGA_PRE_DSA_KERNELS_H
#define W2_MEGA_PRE_DSA_KERNELS_H

#include "kernel_operator.h"
#include <cstdint>

#define W2_FLOAT_OVERFLOW_MODE_CTRL 60

namespace W2Mega {
using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

// =============================================================================
// Shared constants & MicroAPI traits for dav-3510
// =============================================================================
constexpr uint16_t MX_NAN_CUSTOM = 0x7f81;
constexpr uint16_t MX_MAX_EXP_BF16 = 0x7f80;
constexpr uint16_t MX_MAX_EXP_FP8 = 0x00ff;
constexpr uint16_t MX_SPEC_EXP_THR = 0x0040;
constexpr int16_t  MX_SHR_BF16 = 7;
constexpr uint16_t MX_FP8_E4M3_MAX_EXP = 0x0400;
constexpr uint16_t MX_BF16_EXP_BIAS = 0x7f00;

// Exact bfloat16(1.0 / sqrt(128)) = 0.08837890625f (matches scipy.linalg.hadamard(128).to(bf16) / sqrt(128))
constexpr float HADAMARD_128_SCALE_BF16 = 0.08837890625f;
constexpr float FP8_E4M3_MAX_VAL = 448.0f;

static constexpr AscendC::MicroAPI::CastTrait MX_CAST_ZERO = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr AscendC::MicroAPI::CastTrait MX_CAST_ONE = {
    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr AscendC::MicroAPI::CastTrait MX_CAST_32_TO_80 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::MicroAPI::CastTrait MX_CAST_32_TO_81 = {
    AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::MicroAPI::CastTrait MX_CAST_32_TO_82 = {
    AscendC::MicroAPI::RegLayout::TWO, AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::MicroAPI::CastTrait MX_CAST_32_TO_83 = {
    AscendC::MicroAPI::RegLayout::THREE, AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// =============================================================================
// Helper 1: Initialize 128-entry Pease FWHT byte-offset shuffle table in UB
// shufIdx[2k] = 4*k, shufIdx[2k+1] = 4*(64+k) for k = 0..63
// =============================================================================
__aicore__ inline void InitPease128ShuffleTable(LocalTensor<uint32_t>& shufIdx)
{
    for (uint32_t k = 0U; k < 64U; ++k) {
        shufIdx.SetValue(2U * k, 4U * k);
        shufIdx.SetValue(2U * k + 1U, 4U * (64U + k));
    }
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
// Helper 2: Exact 7-stage Sylvester FWHT of length 128 in FP32 UB,
// followed by scaling by bf16(1/sqrt(128)) and BF16 boundary rounding.
// Input/Output: cur[0..127] (FP32, modified in place; tmp[0..127] scratch FP32)
// =============================================================================
__aicore__ inline void ComputeFwht128AndRoundBf16(
    LocalTensor<float>& cur,
    LocalTensor<float>& tmp,
    LocalTensor<bfloat16_t>& bfTmp,
    const LocalTensor<uint32_t>& shufIdx)
{
    #pragma unroll
    for (int s = 0; s < 7; ++s) {
        Add(tmp[0], cur[0], cur[64], 64);
        Sub(tmp[64], cur[0], cur[64], 64);
        PipeBarrier<PIPE_V>();
        Gather(cur, tmp, shufIdx, 0U, 128);
        PipeBarrier<PIPE_V>();
    }
    Muls(cur, cur, HADAMARD_128_SCALE_BF16, 128);
    PipeBarrier<PIPE_V>();
    // Match exact BF16 boundary after (x @ H) before FP8 dynamic quant
    Cast(bfTmp, cur, RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_V>();
    Cast(cur, bfTmp, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
}

// =============================================================================
// Helper 3: Exact FP8 E4M3FN per-128-elem dynamic quant (matches npu_dynamic_quant
// and cann_ops_transformer.ops.indexer_quant_cache bit-for-bit!)
// Inputs: xF32[128] (destroyed), absTmp[128], workTmp[128]
// Outputs: qFp8[128] (fp8_e4m3fn_t), returns float scale
// =============================================================================
__aicore__ inline float DynamicQuant128Fp8(
    LocalTensor<float>& xF32,
    LocalTensor<float>& absTmp,
    LocalTensor<float>& redTmp,
    LocalTensor<fp8_e4m3fn_t>& qFp8)
{
    Abs(absTmp, xF32, 128);
    PipeBarrier<PIPE_V>();
    ReduceMax<float>(redTmp, absTmp, absTmp, 128, false);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float maxVal = redTmp.GetValue(0);
    float scale = maxVal / FP8_E4M3_MAX_VAL;
    float invScale = (maxVal > 0.0f) ? (FP8_E4M3_MAX_VAL / maxVal) : 0.0f;
    if (maxVal == 0.0f) {
        scale = 1.0f;
    }
    Muls(xF32, xF32, invScale, 128);
    PipeBarrier<PIPE_V>();
    Cast(qFp8, xF32, RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_V>();
    return scale;
}

// =============================================================================
// Helper 4: Exact MicroAPI MXFP8 Quant (group_size=32, matches npu_dynamic_mx_quant!)
// =============================================================================
__aicore__ inline void ComputeMxFp8Quant(
    __ubuf__ bfloat16_t* srcBf16,
    __ubuf__ uint16_t* maxExpAddr,
    __ubuf__ uint16_t* mxScaleAddr,
    __ubuf__ uint16_t* halfScaleAddr,
    __ubuf__ int8_t* outFp8Addr,
    uint32_t totalElems)
{
    uint16_t loop256 = static_cast<uint16_t>((totalElems + 255U) >> 8);
    uint32_t totalScales = totalElems >> 5;
    uint16_t loopScale = static_cast<uint16_t>((totalScales + 127U) >> 7);

    // Pass 1: per-32-elem max BF16 exponent
    {
        __ubuf__ bfloat16_t* src = srcBf16;
        __ubuf__ uint16_t* dst = maxExpAddr;
        uint32_t rem = totalElems;
        uint16_t maxExpBf16 = MX_MAX_EXP_BF16;
        int64_t onceNum = 256;
        int64_t scaleNum = 8;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0, vdExp1;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0, vdExpExtract1;
            AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16, vdMaxExp;
            AscendC::MicroAPI::Duplicate(expMaskBF16, maxExpBf16);
            AscendC::MicroAPI::MaskReg scaleMask1;
            AscendC::MicroAPI::UnalignReg u1;
            for (uint16_t i = 0; i < loop256; ++i) {
                scaleMask1 = AscendC::MicroAPI::UpdateMask<bfloat16_t>(rem);
                AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                            AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, src, onceNum);
                AscendC::MicroAPI::And(vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
                AscendC::MicroAPI::And(vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
                AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
                AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);
                AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    dst, vdMaxExp, u1, scaleNum);
            }
            AscendC::MicroAPI::DataCopyUnAlignPost(dst, u1, 0);
        }
    }

    // Pass 2: e8m0 scale & inverse BF16 half-scale
    {
        __ubuf__ uint16_t* src = maxExpAddr;
        __ubuf__ uint16_t* dstScale = mxScaleAddr;
        __ubuf__ uint16_t* dstHalf = halfScaleAddr;
        uint32_t remScale = totalScales;
        uint16_t maxExpBf16 = MX_MAX_EXP_BF16;
        uint16_t fEmax = MX_FP8_E4M3_MAX_EXP;
        uint16_t bf16ExpBias = MX_BF16_EXP_BIAS;
        uint16_t maxExpFp8 = MX_MAX_EXP_FP8;
        uint16_t nanCust = MX_NAN_CUSTOM;
        uint16_t specThr = MX_SPEC_EXP_THR;
        int64_t onceScale = 128;
        int64_t onceMxOut = 64;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> expMask, vdMaxExp, maxExpValue, sharedExp, scaleValue, scaleBias, halfScale;
            AscendC::MicroAPI::RegTensor<uint16_t> fp8NanReg, zeroReg, nanReg, specReg;
            AscendC::MicroAPI::MaskReg cmpRes, zeroMask, invalidMask, specialMask, preMask;
            AscendC::MicroAPI::Duplicate(expMask, maxExpBf16);
            AscendC::MicroAPI::Duplicate(maxExpValue, fEmax);
            AscendC::MicroAPI::Duplicate(scaleBias, bf16ExpBias);
            AscendC::MicroAPI::Duplicate(fp8NanReg, maxExpFp8);
            AscendC::MicroAPI::Duplicate(zeroReg, static_cast<uint16_t>(0));
            AscendC::MicroAPI::Duplicate(nanReg, nanCust);
            AscendC::MicroAPI::Duplicate(specReg, specThr);

            for (uint16_t i = 0; i < loopScale; ++i) {
                preMask = AscendC::MicroAPI::UpdateMask<uint16_t>(remScale);
                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    vdMaxExp, src, onceScale);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(cmpRes, vdMaxExp, expMask, preMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroReg, preMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidMask, vdMaxExp, maxExpValue, preMask);
                AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidMask);
                AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMask);
                AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, MX_SHR_BF16, preMask);
                AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanReg, cmpRes);
                AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroReg, zeroMask);
                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                            AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                    dstScale, scaleValue, onceMxOut, preMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialMask, sharedExp, scaleBias, preMask);
                AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMask);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanReg, cmpRes);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroReg, zeroMask);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, specReg, halfScale, specialMask);
                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    dstHalf, halfScale, onceScale, preMask);
            }
        }
    }

    // Pass 3: scale & pack FP8 E4M3FN
    {
        __ubuf__ bfloat16_t* src = srcBf16;
        __ubuf__ uint16_t* hScale = halfScaleAddr;
        __ubuf__ int8_t* dst = outFp8Addr;
        int64_t onceX = 256;
        int64_t elemAfterRed = 8;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0, vdExp1;
            AscendC::MicroAPI::RegTensor<float> f0z, f0o, f1z, f1o;
            AscendC::MicroAPI::RegTensor<fp8_e4m3fn_t> q0z, q0o, q1z, q1o;
            AscendC::MicroAPI::MaskReg maskAll = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::MaskReg maskAllB8 = AscendC::MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
            for (uint16_t i = 0; i < loop256; ++i) {
                AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                            AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, src, onceX);
                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                            AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(halfScaleForMul, hScale, elemAfterRed);
                AscendC::MicroAPI::Mul(vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                AscendC::MicroAPI::Mul(vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, MX_CAST_ZERO>(f0z, vdExp0, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, MX_CAST_ONE>(f0o, vdExp0, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, MX_CAST_ZERO>(f1z, vdExp1, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, MX_CAST_ONE>(f1o, vdExp1, maskAll);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, MX_CAST_32_TO_80>(q0z, f0z, maskAll);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, MX_CAST_32_TO_82>(q0o, f0o, maskAll);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, MX_CAST_32_TO_81>(q1z, f1z, maskAll);
                AscendC::MicroAPI::Cast<fp8_e4m3fn_t, float, MX_CAST_32_TO_83>(q1o, f1o, maskAll);
                AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)q0z,
                                       (AscendC::MicroAPI::RegTensor<uint8_t>&)q0z,
                                       (AscendC::MicroAPI::RegTensor<uint8_t>&)q0o, maskAllB8);
                AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)q0z,
                                       (AscendC::MicroAPI::RegTensor<uint8_t>&)q0z,
                                       (AscendC::MicroAPI::RegTensor<uint8_t>&)q1z, maskAllB8);
                AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<uint8_t>&)q0z,
                                       (AscendC::MicroAPI::RegTensor<uint8_t>&)q0z,
                                       (AscendC::MicroAPI::RegTensor<uint8_t>&)q1o, maskAllB8);
                AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                            AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                    dst, (AscendC::MicroAPI::RegTensor<int8_t>&)q0z, onceX, maskAllB8);
            }
        }
    }
}

// =============================================================================
// KERNEL 1: mega_pre_qli_k_w (Pure AIV, blockDim = min(T, 64))
// Fuses ALL 8 Pre-QLI K+Weights ops into ONE ~3.5 us kernel (100% hidden under QKV_a!):
//   1. Slice(kw[t, 0:128])
//   2. Cast(bf16 -> f32)
//   3. LayerNorm(gamma[128], beta[128], eps)
//   4. Cast(f32 -> bf16)
//   5. K_Hadamard (7-stage Pease Sylvester FWHT * bf16(1/sqrt(128))) + bf16 round
//   6. IndexerQuantCache (FP8 E4M3FN dynamic quant + scatter to kCache[slot] & ksCache[slot])
//   7. Slice(kw[t, 128:160])
//   8. Cast(w bf16 -> f32) -> weightsOut[t, 0:32]
// =============================================================================
__aicore__ inline void RunMegaPreQliKW(
    GM_ADDR kwIn, GM_ADDR lnGamma, GM_ADDR lnBeta, GM_ADDR slotsIn,
    GM_ADDR kCacheOut, GM_ADDR ksCacheOut, GM_ADDR weightsOut,
    uint32_t numTokens, float eps,
    uint64_t kBlockStride, uint64_t ksBlockStride, uint32_t blockSize)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = GetBlockNum();
    if (coreIdx >= numTokens) return;

    uint64_t oriOverflow = AscendC::GetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>();
    AscendC::SetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>(0ULL);

    GlobalTensor<bfloat16_t> kwGm;
    GlobalTensor<float> gammaGm, betaGm, ksCacheGm, wOutGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<fp8_e4m3fn_t> kCacheGm;

    kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kwIn), static_cast<uint64_t>(numTokens) * 160ULL);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lnGamma), 128ULL);
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lnBeta), 128ULL);
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotsIn), numTokens);
    kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t*>(kCacheOut));
    ksCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ksCacheOut));
    wOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weightsOut), static_cast<uint64_t>(numTokens) * 32ULL);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    // Layout in UB (total ~8 KB):
    //   0     : kwLoc     [160 bf16 = 320B]
    //   512   : gammaLoc  [128 f32  = 512B]
    //   1024  : betaLoc   [128 f32  = 512B]
    //   1536  : curF32    [128 f32  = 512B]
    //   2048  : tmpF32    [128 f32  = 512B]
    //   2560  : redF32    [128 f32  = 512B]
    //   3072  : shufIdx   [128 u32  = 512B]
    //   3584  : bfTmp     [128 bf16 = 256B]
    //   3840  : qFp8Loc   [128 fp8  = 128B]
    //   3968  : ksLoc     [8 f32    = 32B]
    //   4096  : wF32Loc   [32 f32   = 128B]
    pipe.InitBuffer(ubBuf, 8192U);
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();

    LocalTensor<bfloat16_t> kwLoc   = ub[0].ReinterpretCast<bfloat16_t>();
    LocalTensor<float> gammaLoc     = ub[512].ReinterpretCast<float>();
    LocalTensor<float> betaLoc      = ub[1024].ReinterpretCast<float>();
    LocalTensor<float> curF32       = ub[1536].ReinterpretCast<float>();
    LocalTensor<float> tmpF32       = ub[2048].ReinterpretCast<float>();
    LocalTensor<float> redF32       = ub[2560].ReinterpretCast<float>();
    LocalTensor<uint32_t> shufIdx   = ub[3072].ReinterpretCast<uint32_t>();
    LocalTensor<bfloat16_t> bfTmp   = ub[3584].ReinterpretCast<bfloat16_t>();
    LocalTensor<fp8_e4m3fn_t> qFp8  = ub[3840].ReinterpretCast<fp8_e4m3fn_t>();
    LocalTensor<float> ksLoc        = ub[3968].ReinterpretCast<float>();
    LocalTensor<float> wF32Loc      = ub[4096].ReinterpretCast<float>();

    InitPease128ShuffleTable(shufIdx);

    // Load gamma & beta once
    DataCopy(gammaLoc, gammaGm[0], 128);
    DataCopy(betaLoc, betaGm[0], 128);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

    // Defensive D-cache invalidation so dynamic ACLGraph replays see fresh slot_mapping
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(slotsGm);
    for (uint32_t t = coreIdx; t < numTokens; t += numCores) {
        // Load kw[t, 0:160] (320 bytes = 10x32B aligned!)
        DataCopy(kwLoc, kwGm[static_cast<uint64_t>(t) * 160ULL], 160);
        int32_t slot = slotsGm.GetValue(t);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // 1. Weights path: kw[128:160] bf16 -> f32
        Cast(wF32Loc, kwLoc[128], RoundMode::CAST_NONE, 32);

        // 2. K path: kw[0:128] bf16 -> f32 -> LayerNorm(eps) -> bf16
        Cast(curF32, kwLoc[0], RoundMode::CAST_NONE, 128);
        PipeBarrier<PIPE_V>();

        // mean = sum(x) / 128
        ReduceSum<float>(redF32, curF32, tmpF32, 128);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float mean = redF32.GetValue(0) * (1.0f / 128.0f);

        Adds(curF32, curF32, -mean, 128);
        PipeBarrier<PIPE_V>();
        Mul(tmpF32, curF32, curF32, 128);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(redF32, tmpF32, tmpF32, 128);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float var = redF32.GetValue(0) * (1.0f / 128.0f);
        float rstd = 1.0f / sqrt(var + eps);

        Muls(curF32, curF32, rstd, 128);
        PipeBarrier<PIPE_V>();
        Mul(curF32, curF32, gammaLoc, 128);
        PipeBarrier<PIPE_V>();
        Add(curF32, curF32, betaLoc, 128);
        PipeBarrier<PIPE_V>();

        // Exact BF16 boundary after k_norm before Hadamard
        Cast(bfTmp, curF32, RoundMode::CAST_RINT, 128);
        PipeBarrier<PIPE_V>();
        Cast(curF32, bfTmp, RoundMode::CAST_NONE, 128);
        PipeBarrier<PIPE_V>();

        // 3. 7-stage Pease FWHT * c_bf16 + BF16 boundary
        ComputeFwht128AndRoundBf16(curF32, tmpF32, bfTmp, shufIdx);

        // 4. FP8 E4M3FN dynamic quant
        float scale = DynamicQuant128Fp8(curF32, tmpF32, redF32, qFp8);
        ksLoc.SetValue(0, scale);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        // 5. Store weights [t, 0:32] (128B aligned)
        DataCopy(wOutGm[static_cast<uint64_t>(t) * 32ULL], wF32Loc, 32);

        // 6. Scatter K & scale to cache (skip if slot < 0 for ACLGraph safety!)
        if (slot >= 0) {
            uint64_t s64 = static_cast<uint64_t>(slot);
            uint64_t blk = s64 / static_cast<uint64_t>(blockSize);
            uint64_t tok = s64 % static_cast<uint64_t>(blockSize);
            DataCopy(kCacheGm[blk * kBlockStride + tok * 128ULL], qFp8, 128);
            DataCopyExtParams scParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(ksCacheGm[blk * ksBlockStride + tok], ksLoc, scParams);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    AscendC::SetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>(oriOverflow);
}

// =============================================================================
// KERNEL 2: mega_pre_dsa_norm_cache (Pure AIV, blockDim = min(2*T, 64))
// Parallel split across AIV cores in ONE single ~4.5 us kernel:
//   - Cores [0..qCores-1]  : q_a = qkvA[t, 0:1536] (FP32 or BF16) -> RMSNorm(gammaCq, eps) -> BF16 -> MXFP8 Quant (qCFp8, qCSc)
//   - Cores [qCores..end]  : kv_a = qkvA[t, 1536:2112] (FP32 or BF16) -> k_nope[512] RMSNorm(gammaCkv, eps) -> BF16 ->
//                            4x128 FP8 tile quant (batched 1 V_S sync!) + pack exact 656B
//                            [k_nope_fp8(512) | k_rope_bf16(128) | 4*f32(16)] -> scatter into kvCache[slotSfa] (skips slot < 0!)
// =============================================================================
__aicore__ inline void RunMegaPreDsaNormCache(
    GM_ADDR qkvAIn, GM_ADDR gammaCqIn, GM_ADDR gammaCkvIn, GM_ADDR slotsSfaIn,
    GM_ADDR qCFp8Out, GM_ADDR qCScOut, GM_ADDR kvCacheOut,
    uint32_t numTokens, float epsCq, float epsCkv, uint32_t isFp32Input,
    uint64_t kvBlockStride, uint32_t kvBlockSize)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = GetBlockNum();
    if (coreIdx >= 2U * numTokens) return;

    uint64_t oriOverflow = AscendC::GetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>();
    AscendC::SetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>(0ULL);

    GlobalTensor<bfloat16_t> qkvABfGm, gammaCqGm, gammaCkvGm;
    GlobalTensor<float> qkvAF32Gm;
    GlobalTensor<int64_t> slotsGm;
    GlobalTensor<int8_t> qCFp8Gm;
    GlobalTensor<uint8_t> qCScGm, kvCacheGm;

    qkvABfGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvAIn), static_cast<uint64_t>(numTokens) * 2112ULL);
    qkvAF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qkvAIn), static_cast<uint64_t>(numTokens) * 2112ULL);
    gammaCqGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gammaCqIn), 1536ULL);
    gammaCkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gammaCkvIn), 512ULL);
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slotsSfaIn), numTokens);
    qCFp8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qCFp8Out), static_cast<uint64_t>(numTokens) * 1536ULL);
    qCScGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qCScOut), static_cast<uint64_t>(numTokens) * 48ULL);
    kvCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCacheOut));

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32768U);
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    uintptr_t ubBase = reinterpret_cast<uintptr_t>(ub.GetPhyAddr());

    // Work assignment: even split — first half of cores do Q_a, second half do KV_a
    const uint32_t qCores = (numTokens < 32U) ? numTokens : 32U;
    if (coreIdx < qCores) {
        LocalTensor<bfloat16_t> qBf16 = ub[0].ReinterpretCast<bfloat16_t>();
        LocalTensor<bfloat16_t> gBf16 = ub[3072].ReinterpretCast<bfloat16_t>();
        LocalTensor<float> qF32       = ub[6144].ReinterpretCast<float>();
        LocalTensor<float> gF32       = ub[12288].ReinterpretCast<float>();
        LocalTensor<float> tmpF32     = ub[18432].ReinterpretCast<float>();
        LocalTensor<float> redF32     = ub[24576].ReinterpretCast<float>();
        LocalTensor<int8_t> qFp8Loc   = ub[27136].ReinterpretCast<int8_t>();
        LocalTensor<uint8_t> scLoc    = ub[26112];

        DataCopy(gBf16, gammaCqGm[0], 1536);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(gF32, gBf16, RoundMode::CAST_NONE, 1536);
        PipeBarrier<PIPE_V>();

        for (uint32_t t = coreIdx; t < numTokens; t += qCores) {
            if (isFp32Input != 0U) {
                DataCopy(qF32, qkvAF32Gm[static_cast<uint64_t>(t) * 2112ULL], 1536);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                DataCopy(qBf16, qkvABfGm[static_cast<uint64_t>(t) * 2112ULL], 1536);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(qF32, qBf16, RoundMode::CAST_NONE, 1536);
                PipeBarrier<PIPE_V>();
            }
            Mul(tmpF32, qF32, qF32, 1536);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(redF32, tmpF32, tmpF32, 1536);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float meanSq = redF32.GetValue(0) * (1.0f / 1536.0f);
            float rstd = 1.0f / sqrt(meanSq + epsCq);

            Muls(qF32, qF32, rstd, 1536);
            PipeBarrier<PIPE_V>();
            Mul(qF32, qF32, gF32, 1536);
            PipeBarrier<PIPE_V>();
            Cast(qBf16, qF32, RoundMode::CAST_RINT, 1536);
            PipeBarrier<PIPE_V>();

            // Exact MicroAPI MXFP8 quant on 1536 elements (48 scales = 48 bytes)
            ComputeMxFp8Quant(
                reinterpret_cast<__ubuf__ bfloat16_t*>(ubBase + 0U),
                reinterpret_cast<__ubuf__ uint16_t*>(ubBase + 25600U),
                reinterpret_cast<__ubuf__ uint16_t*>(ubBase + 26112U),
                reinterpret_cast<__ubuf__ uint16_t*>(ubBase + 26624U),
                reinterpret_cast<__ubuf__ int8_t*>(ubBase + 27136U),
                1536U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(qCFp8Gm[static_cast<uint64_t>(t) * 1536ULL], qFp8Loc, 1536);
            DataCopyExtParams scParams{1, 48U, 0, 0, 0};
            DataCopyPad(qCScGm[static_cast<uint64_t>(t) * 48ULL], scLoc, scParams);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    } else {
        const uint32_t kvIdx = coreIdx - qCores;
        const uint32_t kvCores = numCores - qCores;

        // UB layout (KV_a):
        //   0     : kvBf16   [576 bf16 = 1152B]
        //   1280  : gBf16    [512 bf16 = 1024B]
        //   2304  : kvF32    [576 f32  = 2304B] (0..511 k_nope, 512..575 k_rope)
        //   4608  : gF32     [512 f32  = 2048B]
        //   6656  : tmpF32   [512 f32  = 2048B]
        //   8704  : redF32   [128 f32  = 512B]
        //   9216  : pack656  [672B: 0..511 fp8, 512..639 k_rope bf16, 640..655 4*f32 scales]
        LocalTensor<bfloat16_t> kvBf16 = ub[0].ReinterpretCast<bfloat16_t>();
        LocalTensor<bfloat16_t> gBf16  = ub[1280].ReinterpretCast<bfloat16_t>();
        LocalTensor<float> kvF32       = ub[2304].ReinterpretCast<float>();
        LocalTensor<float> gF32        = ub[4608].ReinterpretCast<float>();
        LocalTensor<float> tmpF32      = ub[6656].ReinterpretCast<float>();
        LocalTensor<float> redF32      = ub[8704].ReinterpretCast<float>();
        LocalTensor<uint8_t> packU8    = ub[9216];
        LocalTensor<fp8_e4m3fn_t> packFp8 = ub[9216].ReinterpretCast<fp8_e4m3fn_t>();
        LocalTensor<bfloat16_t> packRope  = ub[9216 + 512].ReinterpretCast<bfloat16_t>();
        LocalTensor<float> packScales     = ub[9216 + 640].ReinterpretCast<float>();

        DataCopy(gBf16, gammaCkvGm[0], 512);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(gF32, gBf16, RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();

        // Defensive D-cache invalidation so dynamic ACLGraph replays see fresh slot_mapping
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(slotsGm);
        for (uint32_t t = kvIdx; t < numTokens; t += kvCores) {
            int64_t slot = slotsGm.GetValue(t);
            if (slot < 0) continue;

            if (isFp32Input != 0U) {
                DataCopy(kvF32, qkvAF32Gm[static_cast<uint64_t>(t) * 2112ULL + 1536ULL], 576);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(packRope, kvF32[512], RoundMode::CAST_RINT, 64);
            } else {
                DataCopy(kvBf16, qkvABfGm[static_cast<uint64_t>(t) * 2112ULL + 1536ULL], 576);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(packRope, kvBf16[512], 64);
                Cast(kvF32, kvBf16[0], RoundMode::CAST_NONE, 512);
                PipeBarrier<PIPE_V>();
            }

            // RMSNorm on k_nope[0:512]
            Mul(tmpF32, kvF32, kvF32, 512);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(redF32, tmpF32, tmpF32, 512);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float meanSq = redF32.GetValue(0) * (1.0f / 512.0f);
            float rstd = 1.0f / sqrt(meanSq + epsCkv);

            Muls(kvF32, kvF32, rstd, 512);
            PipeBarrier<PIPE_V>();
            Mul(kvF32, kvF32, gF32, 512);
            PipeBarrier<PIPE_V>();
            Cast(kvBf16, kvF32, RoundMode::CAST_RINT, 512);
            PipeBarrier<PIPE_V>();
            Cast(kvF32, kvBf16, RoundMode::CAST_NONE, 512);
            PipeBarrier<PIPE_V>();

            // Batched 4x128 FP8 tile quant (1 Abs(512), 4 back-to-back ReduceMax -> 1 V_S sync -> 4 Muls -> 1 Cast(512)!)
            Abs(tmpF32, kvF32, 512);
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (uint32_t tile = 0U; tile < 4U; ++tile) {
                ReduceMax<float>(redF32[tile * 8U], tmpF32[tile * 128U], tmpF32[tile * 128U], 128, false);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            #pragma unroll
            for (uint32_t tile = 0U; tile < 4U; ++tile) {
                float maxVal = redF32.GetValue(tile * 8U);
                float sc = (maxVal > 0.0f) ? (maxVal / FP8_E4M3_MAX_VAL) : 1.0f;
                float invSc = (maxVal > 0.0f) ? (FP8_E4M3_MAX_VAL / maxVal) : 0.0f;
                packScales.SetValue(tile, sc);
                Muls(kvF32[tile * 128U], kvF32[tile * 128U], invSc, 128);
            }
            PipeBarrier<PIPE_V>();
            Cast(packFp8, kvF32, RoundMode::CAST_RINT, 512);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            uint64_t s64 = static_cast<uint64_t>(slot);
            uint64_t blk = s64 / static_cast<uint64_t>(kvBlockSize);
            uint64_t tok = s64 % static_cast<uint64_t>(kvBlockSize);
            DataCopyExtParams kvParams{1, 656U, 0, 0, 0};
            DataCopyPad(kvCacheGm[blk * kvBlockStride + tok * 656ULL], packU8, kvParams);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    AscendC::SetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>(oriOverflow);
}

// =============================================================================
// KERNEL 3: mega_pre_dsa_split_q (Pure AIV, blockDim = 64)
// Reads fused qb_wqb [T, rowStride] (rowStride=22528 or 18432), head section [T, 96, 192] bf16:
//   - Writes q_nope [T, 96, 128] contiguous (for TransposeBatchMatMul)
//   - Writes q_pe   [T, 96, 64]  DIRECTLY into q_sfa [T, 96, 512:576]!
// Zero scalar work; pure 2D DMA DataCopy bursts!
// =============================================================================
__aicore__ inline void RunMegaPreDsaSplitQ(
    GM_ADDR qbIn, GM_ADDR qNopeOut, GM_ADDR qSfaOut,
    uint32_t numTokens, uint32_t inRowStride)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = GetBlockNum();
    // 96 heads * T tokens = 3072 heads (T=8) or 1536 heads (T=4).
    // Process in groups of 16 heads per task -> 192 tasks (T=8) or 96 tasks (T=4), 3 or 1.5 tasks/AIV!
    const uint32_t headsPerGroup = 16U;
    const uint32_t groupsPerTok = 96U / headsPerGroup; // 6
    const uint32_t totalTasks = numTokens * groupsPerTok;
    if (coreIdx >= totalTasks) return;

    GlobalTensor<bfloat16_t> qbGm, qnGm, qsfaGm;
    qbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qbIn), static_cast<uint64_t>(numTokens) * inRowStride);
    qnGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qNopeOut), static_cast<uint64_t>(numTokens) * 96ULL * 128ULL);
    qsfaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qSfaOut), static_cast<uint64_t>(numTokens) * 96ULL * 576ULL);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    // Ping-pong 2 slots x (16 heads * 192 bf16 = 6144B) = 12288B
    constexpr uint32_t SLOT_ELEMS = 16U * 192U;
    constexpr uint32_t SLOT_BYTES = SLOT_ELEMS * sizeof(bfloat16_t);
    pipe.InitBuffer(ubBuf, 2U * SLOT_BYTES);
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<bfloat16_t> buf[2] = {
        ub[0].ReinterpretCast<bfloat16_t>(),
        ub[SLOT_BYTES].ReinterpretCast<bfloat16_t>()
    };

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    // DataCopyParams for strided 2D UB->GM extraction of 16 heads!
    // In UB: 16 rows of 192 bf16 (12 blocks of 32B):
    //   - q_nope: 16 blocks of 8*32B (128 bf16), srcStride = 4 blocks (64 bf16), dstStride = 0
    //   - q_pe  : 16 blocks of 4*32B (64 bf16),  srcStride = 8 blocks (128 bf16), dstStride = 32 blocks (512 bf16)
    DataCopyParams qnParams;
    qnParams.blockCount = 16;
    qnParams.blockLen   = 8;  // 128 bf16 = 256B = 8 blocks of 32B
    qnParams.srcStride  = 4;  // skip 64 bf16 = 128B = 4 blocks
    qnParams.dstStride  = 0;

    DataCopyParams qpParams;
    qpParams.blockCount = 16;
    qpParams.blockLen   = 4;  // 64 bf16 = 128B = 4 blocks of 32B
    qpParams.srcStride  = 8;  // skip 128 bf16 = 256B = 8 blocks
    qpParams.dstStride  = 32; // skip 512 bf16 = 1024B = 32 blocks in q_sfa[..., 576]

    uint32_t sl = 0U;
    for (uint32_t task = coreIdx; task < totalTasks; task += numCores) {
        uint32_t t = task / groupsPerTok;
        uint32_t g = task - t * groupsPerTok;
        uint32_t h0 = g * headsPerGroup;
        event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;

        uint64_t inOff   = static_cast<uint64_t>(t) * inRowStride + static_cast<uint64_t>(h0) * 192ULL;
        uint64_t qnOff   = (static_cast<uint64_t>(t) * 96ULL + h0) * 128ULL;
        uint64_t qsfaOff = (static_cast<uint64_t>(t) * 96ULL + h0) * 576ULL + 512ULL;

        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopy(buf[sl], qbGm[inOff], SLOT_ELEMS);
        SetFlag<HardEvent::MTE2_MTE3>(ev);

        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopy(qnGm[qnOff], buf[sl][0], qnParams);
        DataCopy(qsfaGm[qsfaOff], buf[sl][128], qpParams);
        SetFlag<HardEvent::MTE3_MTE2>(ev);

        sl ^= 1U;
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// =============================================================================
// KERNEL 4: mega_pre_qli_q_fwht_quant (Pure AIV, blockDim = 64)
// Vectorized 4-row batched (512-float!) Pease Sylvester FWHT + DynamicQuantV2:
//   - All 4 heads in a task run simultaneously across full 256/512-float vectors!
//   - Cuts PipeBarriers 4.5x & V_S syncs 4x vs serial-row loop -> ~4.5-5.5 us!
//   - Reads directly from qb_wqb or qpe_wqb at colOffset with ZERO Slice!
//   - Runs 100% OVERLAPPED under Pure-AIC TransposeBatchMatMul or W_qnope!
// =============================================================================
__aicore__ inline void RunMegaPreQliQFwhtQuant(
    GM_ADDR qIn, GM_ADDR qFp8Out, GM_ADDR qScaleOut,
    uint32_t numTokens, uint32_t inRowStride, uint32_t inColOffset)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = GetBlockNum();
    constexpr uint32_t H_GRP = 4U;
    constexpr uint32_t GRPS_PER_TOK = 32U / H_GRP; // 8
    const uint32_t totalTasks = numTokens * GRPS_PER_TOK;
    if (coreIdx >= totalTasks) return;

    uint64_t oriOverflow = AscendC::GetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>();
    AscendC::SetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>(0ULL);

    GlobalTensor<bfloat16_t> qInGm;
    GlobalTensor<fp8_e4m3fn_t> qFp8Gm;
    GlobalTensor<float> qScGm;
    qInGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qIn), static_cast<uint64_t>(numTokens) * inRowStride);
    qFp8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t*>(qFp8Out), static_cast<uint64_t>(numTokens) * 32ULL * 128ULL);
    qScGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qScaleOut), static_cast<uint64_t>(numTokens) * 32ULL);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 16384U);
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();

    LocalTensor<bfloat16_t> inBf[2] = {
        ub[0].ReinterpretCast<bfloat16_t>(),
        ub[1024].ReinterpretCast<bfloat16_t>()
    };
    LocalTensor<fp8_e4m3fn_t> outFp8[2] = {
        ub[2048].ReinterpretCast<fp8_e4m3fn_t>(),
        ub[2560].ReinterpretCast<fp8_e4m3fn_t>()
    };
    LocalTensor<float> outSc[2] = {
        ub[3072].ReinterpretCast<float>(),
        ub[3104].ReinterpretCast<float>()
    };
    LocalTensor<float> curF32      = ub[3200].ReinterpretCast<float>();
    LocalTensor<float> tmpF32      = ub[5248].ReinterpretCast<float>();
    LocalTensor<bfloat16_t> bfTmp  = ub[7296].ReinterpretCast<bfloat16_t>();
    LocalTensor<float> redF32      = ub[8320].ReinterpretCast<float>();
    LocalTensor<uint32_t> packIdx  = ub[8704].ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> stageIdx = ub[10752].ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> finalIdx = ub[12800].ReinterpretCast<uint32_t>();

    // Build 4-row batched Pease FWHT gather tables (only 64 scalar loop iters!)
    for (uint32_t k = 0U; k < 64U; ++k) {
        #pragma unroll
        for (uint32_t r = 0U; r < 4U; ++r) {
            packIdx.SetValue(r * 64U + k, 4U * (r * 128U + k));
            packIdx.SetValue(256U + r * 64U + k, 4U * (r * 128U + 64U + k));
            finalIdx.SetValue(r * 128U + 2U * k, 4U * (r * 64U + k));
            finalIdx.SetValue(r * 128U + 2U * k + 1U, 4U * (256U + r * 64U + k));
        }
    }
    for (uint32_t k = 0U; k < 32U; ++k) {
        #pragma unroll
        for (uint32_t r = 0U; r < 4U; ++r) {
            stageIdx.SetValue(r * 64U + 2U * k, 4U * (r * 64U + k));
            stageIdx.SetValue(r * 64U + 2U * k + 1U, 4U * (256U + r * 64U + k));
            stageIdx.SetValue(256U + r * 64U + 2U * k, 4U * (r * 64U + 32U + k));
            stageIdx.SetValue(256U + r * 64U + 2U * k + 1U, 4U * (256U + r * 64U + 32U + k));
        }
    }
    PipeBarrier<PIPE_ALL>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);

    uint32_t numMyTasks = (totalTasks - 1U - coreIdx) / numCores + 1U;
    auto issueLoad = [&](uint32_t idx, uint32_t sl) __aicore__ {
        uint32_t task = coreIdx + idx * numCores;
        uint32_t t = task >> 3;
        uint32_t g = task & 7U;
        event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
        uint64_t inOff = static_cast<uint64_t>(t) * inRowStride + inColOffset + static_cast<uint64_t>(g) * (H_GRP * 128ULL);
        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(inBf[sl], qInGm[inOff], H_GRP * 128U);
        SetFlag<HardEvent::MTE2_V>(ev);
    };

    issueLoad(0U, 0U);

    for (uint32_t idx = 0U; idx < numMyTasks; ++idx) {
        uint32_t sl = idx & 1U;
        event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
        uint32_t task = coreIdx + idx * numCores;
        uint32_t t = task >> 3;
        uint32_t g = task & 7U;

        if (idx + 1U < numMyTasks) {
            issueLoad(idx + 1U, sl ^ 1U);
        }

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
        WaitFlag<HardEvent::MTE3_S>(ev);

        // Cast 512 bf16 -> f32 and pack into [evenHalf(4x64), oddHalf(4x64)]
        Cast(tmpF32, inBf[sl], RoundMode::CAST_NONE, 512);
        SetFlag<HardEvent::V_MTE2>(ev); // inBf[sl] is free immediately!
        PipeBarrier<PIPE_V>();
        Gather(curF32, tmpF32, packIdx, 0U, 512);
        PipeBarrier<PIPE_V>();

        // 7-stage batched Pease Sylvester FWHT on all 4 rows simultaneously!
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            Add(tmpF32[0],   curF32[0], curF32[256], 256);
            Sub(tmpF32[256], curF32[0], curF32[256], 256);
            PipeBarrier<PIPE_V>();
            Gather(curF32, tmpF32, stageIdx, 0U, 512);
            PipeBarrier<PIPE_V>();
        }
        // Final stage s=6 gathers directly back into contiguous [row0(128)..row3(128)]!
        Add(tmpF32[0],   curF32[0], curF32[256], 256);
        Sub(tmpF32[256], curF32[0], curF32[256], 256);
        PipeBarrier<PIPE_V>();
        Gather(curF32, tmpF32, finalIdx, 0U, 512);
        PipeBarrier<PIPE_V>();

        // Scale by bf16(1/sqrt(128)) + exact BF16 boundary
        Muls(curF32, curF32, HADAMARD_128_SCALE_BF16, 512);
        PipeBarrier<PIPE_V>();
        Cast(bfTmp, curF32, RoundMode::CAST_RINT, 512);
        PipeBarrier<PIPE_V>();
        Cast(curF32, bfTmp, RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();

        // Batched 4-row FP8 E4M3FN dynamic quant (ONLY 1 V_S sync for all 4 rows!)
        Abs(tmpF32, curF32, 512);
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t h = 0U; h < H_GRP; ++h) {
            ReduceMax<float>(redF32[h * 8U], tmpF32[h * 128U], tmpF32[h * 128U], 128, false);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        #pragma unroll
        for (uint32_t h = 0U; h < H_GRP; ++h) {
            float maxVal = redF32.GetValue(h * 8U);
            float sc = (maxVal > 0.0f) ? (maxVal / FP8_E4M3_MAX_VAL) : 1.0f;
            float invSc = (maxVal > 0.0f) ? (FP8_E4M3_MAX_VAL / maxVal) : 0.0f;
            outSc[sl].SetValue(h, sc);
            Muls(curF32[h * 128U], curF32[h * 128U], invSc, 128);
        }
        PipeBarrier<PIPE_V>();
        Cast(outFp8[sl], curF32, RoundMode::CAST_RINT, 512);
        SetFlag<HardEvent::S_MTE3>(ev);
        SetFlag<HardEvent::V_MTE3>(ev);

        WaitFlag<HardEvent::S_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        uint64_t row0 = static_cast<uint64_t>(t) * 32ULL + static_cast<uint64_t>(g) * H_GRP;
        DataCopy(qFp8Gm[row0 * 128ULL], outFp8[sl], H_GRP * 128U);
        DataCopyExtParams scParams{1, static_cast<uint32_t>(H_GRP * sizeof(float)), 0, 0, 0};
        DataCopyPad(qScGm[row0], outSc[sl], scParams);
        SetFlag<HardEvent::MTE3_V>(ev);
        SetFlag<HardEvent::MTE3_S>(ev);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
    AscendC::SetCtrlSpr<W2_FLOAT_OVERFLOW_MODE_CTRL, W2_FLOAT_OVERFLOW_MODE_CTRL>(oriOverflow);
}

// =============================================================================
// KERNEL 4b: mega_pre_dsa_copy_qpe (Pure AIV, blockDim = 64)
// For Split-Q_b schedule: copies q_pe [T, 96, 64] from qpe_wqb [T, inRowStride]
// directly into q_sfa [T, 96, 512:576], 100% overlapped under W_qnope / TransBMM!
// =============================================================================
__aicore__ inline void RunMegaPreDsaCopyQpe(
    GM_ADDR qpeIn, GM_ADDR qSfaOut, uint32_t numTokens, uint32_t inRowStride)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = GetBlockNum();
    constexpr uint32_t H_GRP = 16U;
    constexpr uint32_t GRPS_PER_TOK = 96U / H_GRP; // 6
    const uint32_t totalTasks = numTokens * GRPS_PER_TOK;
    if (coreIdx >= totalTasks) return;

    GlobalTensor<bfloat16_t> qpeGm, qsfaGm;
    qpeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qpeIn), static_cast<uint64_t>(numTokens) * inRowStride);
    qsfaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qSfaOut), static_cast<uint64_t>(numTokens) * 96ULL * 576ULL);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    constexpr uint32_t SLOT_ELEMS = H_GRP * 64U; // 1024 bf16 = 2 KB
    constexpr uint32_t SLOT_BYTES = SLOT_ELEMS * sizeof(bfloat16_t);
    pipe.InitBuffer(ubBuf, 2U * SLOT_BYTES);
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<bfloat16_t> buf[2] = {
        ub[0].ReinterpretCast<bfloat16_t>(),
        ub[SLOT_BYTES].ReinterpretCast<bfloat16_t>()
    };

    DataCopyParams dstParams;
    dstParams.blockCount = H_GRP;
    dstParams.blockLen   = 4;  // 64 bf16 = 128B = 4 blocks of 32B
    dstParams.srcStride  = 0;
    dstParams.dstStride  = 32; // skip 512 bf16 = 1024B = 32 blocks

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint32_t sl = 0U;
    for (uint32_t task = coreIdx; task < totalTasks; task += numCores) {
        uint32_t t = task / GRPS_PER_TOK;
        uint32_t g = task - t * GRPS_PER_TOK;
        uint32_t h0 = g * H_GRP;
        event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;

        uint64_t inOff   = static_cast<uint64_t>(t) * inRowStride + static_cast<uint64_t>(h0) * 64ULL;
        uint64_t qsfaOff = (static_cast<uint64_t>(t) * 96ULL + h0) * 576ULL + 512ULL;

        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopy(buf[sl], qpeGm[inOff], SLOT_ELEMS);
        SetFlag<HardEvent::MTE2_MTE3>(ev);

        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopy(qsfaGm[qsfaOff], buf[sl], dstParams);
        SetFlag<HardEvent::MTE3_MTE2>(ev);

        sl ^= 1U;
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// =============================================================================
// KERNEL 5: mega_pre_dsa_pack_ql (Pure AIV, blockDim = 64)
// Copies ql_nope [T, 96, 512] into q_sfa [T, 96, 0:512] (where q_pe is ALREADY
// placed in [T, 96, 512:576] by Kernel 3!) — pure 2D DMA burst, faster than ConcatD!
// =============================================================================
__aicore__ inline void RunMegaPreDsaPackQl(
    GM_ADDR qlNopeIn, GM_ADDR qSfaOut, uint32_t numTokens)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = GetBlockNum();
    // 16 heads per task -> 192 tasks (T=8) or 96 tasks (T=4)
    constexpr uint32_t H_GRP = 16U;
    constexpr uint32_t GRPS_PER_TOK = 96U / H_GRP; // 6
    const uint32_t totalTasks = numTokens * GRPS_PER_TOK;
    if (coreIdx >= totalTasks) return;

    GlobalTensor<bfloat16_t> qlGm, qsfaGm;
    qlGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qlNopeIn), static_cast<uint64_t>(numTokens) * 96ULL * 512ULL);
    qsfaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qSfaOut), static_cast<uint64_t>(numTokens) * 96ULL * 576ULL);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    constexpr uint32_t SLOT_ELEMS = H_GRP * 512U; // 8192 bf16 = 16 KB
    constexpr uint32_t SLOT_BYTES = SLOT_ELEMS * sizeof(bfloat16_t);
    pipe.InitBuffer(ubBuf, 2U * SLOT_BYTES);
    LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
    LocalTensor<bfloat16_t> buf[2] = {
        ub[0].ReinterpretCast<bfloat16_t>(),
        ub[SLOT_BYTES].ReinterpretCast<bfloat16_t>()
    };

    DataCopyParams dstParams;
    dstParams.blockCount = H_GRP;
    dstParams.blockLen   = 32; // 512 bf16 = 1024B = 32 blocks of 32B
    dstParams.srcStride  = 0;
    dstParams.dstStride  = 4;  // skip 64 bf16 = 128B = 4 blocks (q_pe already there!)

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint32_t sl = 0U;
    for (uint32_t task = coreIdx; task < totalTasks; task += numCores) {
        uint32_t t = task / GRPS_PER_TOK;
        uint32_t g = task - t * GRPS_PER_TOK;
        uint32_t h0 = g * H_GRP;
        event_t ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;

        uint64_t qlOff   = (static_cast<uint64_t>(t) * 96ULL + h0) * 512ULL;
        uint64_t qsfaOff = (static_cast<uint64_t>(t) * 96ULL + h0) * 576ULL;

        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopy(buf[sl], qlGm[qlOff], SLOT_ELEMS);
        SetFlag<HardEvent::MTE2_MTE3>(ev);

        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopy(qsfaGm[qsfaOff], buf[sl], dstParams);
        SetFlag<HardEvent::MTE3_MTE2>(ev);

        sl ^= 1U;
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

#endif // __NPU_ARCH__ == 3510
} // namespace W2Mega

#endif // W2_MEGA_PRE_DSA_KERNELS_H
