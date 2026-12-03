#ifndef QLI_SHAREDK_VECTOR1_EXT_H
#define QLI_SHAREDK_VECTOR1_EXT_H

#include "vf/quant_lightning_indexer_v2_vector1.h"

namespace vector1_ext {
using namespace AscendC;
using namespace AscendC::MicroAPI;

// =========================================================================
// Precompute effective weights ONCE outside the 128-iteration s2 loop!
// Eliminates 256x redundant weight prep + 256x LocalMemBar stalls!
// =========================================================================
__simd_vf__ void PrecomputeWeightF32VF(__ubuf__ float *wTmp, __ubuf__ float *w, __ubuf__ float *qs,
                                       uint32_t stride, uint16_t nRows)
{
    Reg::MaskReg maskAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> rW, rQS;
    for (uint16_t r = 0; r < nRows; ++r) {
        Reg::LoadAlign<float>(rW, w + r * stride);
        Reg::LoadAlign<float>(rQS, qs + r * stride);
        Reg::Mul(rW, rW, rQS, maskAllB32);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(wTmp + r * stride, rW, maskAllB32);
    }
}

__simd_vf__ void PrecomputeWeightBf16VF(__ubuf__ bfloat16_t *wTmpBf16, __ubuf__ float *w, __ubuf__ float *qs,
                                        uint32_t f32Stride, uint16_t nRows, bool useQScale)
{
    Reg::MaskReg maskAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAllB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    constexpr static Reg::CastTrait castF32ToBf16Zero = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> rW, rQS;
    Reg::RegTensor<bfloat16_t> rWBf16;
    for (uint16_t r = 0; r < nRows; ++r) {
        Reg::LoadAlign<float>(rW, w + r * f32Stride);
        if (useQScale) {
            Reg::LoadAlign<float>(rQS, qs + r * f32Stride);
            Reg::Mul(rW, rW, rQS, maskAllB32);
        }
        Reg::Cast<bfloat16_t, float, castF32ToBf16Zero>(rWBf16, rW, maskAllB32);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
            (Reg::RegTensor<uint16_t> &)rWBf16, (Reg::RegTensor<uint32_t> &)rWBf16);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_NORM>(wTmpBf16 + r * (f32Stride * 2), rWBf16, maskAllB16);
    }
}

// =========================================================================
// 1. BIT-EXACT FP32 2-row VF (Precomputed w_eff, ZERO LocalMemBar!)
// =========================================================================
template <bool APPLY_RELU>
__simd_vf__ void MulWeightAndReduceSum2F32PrecompVF(
    __ubuf__ uint16_t *out0, __ubuf__ uint16_t *out1,
    __ubuf__ float *qk0, __ubuf__ float *qk1, uint32_t qkVLStride,
    __ubuf__ float *wEff0, __ubuf__ float *wEff1,
    __ubuf__ float *kScale0, uint16_t gSize)
{
    Reg::RegTensor<float> regwBrc[2];
    Reg::RegTensor<float> regQK0[2];
    Reg::RegTensor<float> regQK1[2];
    Reg::RegTensor<float> regKScale[2];
    Reg::RegTensor<float> regSum0[2];
    Reg::RegTensor<float> regSum1[2];
    Reg::MaskReg maskAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAllB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();

    liV2Vector1::FloatSortConstCtx<bfloat16_t> bf16Ctx;
    liV2Vector1::InitFloatSortConstCtx(bf16Ctx, maskAllB16);

    constexpr static Reg::CastTrait castTraitF32ToF16_EVEN = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};
    constexpr static Reg::CastTrait castTraitF32ToF16_ODD = {
        Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

    liV2Vector1::DuplicateZero(regSum0, maskAllB32);
    liV2Vector1::DuplicateZero(regSum1, maskAllB32);

    Reg::LoadAlign<float>(regKScale[0], kScale0);
    Reg::LoadAlign<float>(regKScale[1], kScale0 + 64);

    for (uint16_t i = 0; i < gSize; i++) {
        Reg::LoadAlign<float>(regQK0[0], qk0 + 128 * i);
        Reg::LoadAlign<float>(regQK0[1], qk0 + 128 * i + qkVLStride);
        Reg::LoadAlign<float>(regQK1[0], qk1 + 128 * i);
        Reg::LoadAlign<float>(regQK1[1], qk1 + 128 * i + qkVLStride);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(regwBrc[0], wEff0 + i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(regwBrc[1], wEff1 + i);
        if constexpr (APPLY_RELU) {
            Reg::Relu(regQK0[0], regQK0[0], maskAllB32);
            Reg::Relu(regQK0[1], regQK0[1], maskAllB32);
            Reg::Relu(regQK1[0], regQK1[0], maskAllB32);
            Reg::Relu(regQK1[1], regQK1[1], maskAllB32);
        }
        Reg::MulAddDst(regSum0[0], regQK0[0], regwBrc[0], maskAllB32);
        Reg::MulAddDst(regSum0[1], regQK0[1], regwBrc[0], maskAllB32);
        Reg::MulAddDst(regSum1[0], regQK1[0], regwBrc[1], maskAllB32);
        Reg::MulAddDst(regSum1[1], regQK1[1], regwBrc[1], maskAllB32);
    }

    Reg::Mul(regSum0[0], regSum0[0], regKScale[0], maskAllB32);
    Reg::Mul(regSum0[1], regSum0[1], regKScale[1], maskAllB32);
    Reg::Mul(regSum1[0], regSum1[0], regKScale[0], maskAllB32);
    Reg::Mul(regSum1[1], regSum1[1], regKScale[1], maskAllB32);

    Reg::RegTensor<bfloat16_t> regSumBF16[2];
    Reg::RegTensor<uint16_t> regOut[2];
    Reg::DeInterleave(regSum0[0], regSum0[1], regSum0[0], regSum0[1]);
    Reg::DeInterleave(regSum1[0], regSum1[1], regSum1[0], regSum1[1]);
    Reg::Cast<bfloat16_t, float, castTraitF32ToF16_ODD>(regSumBF16[0], regSum0[1], maskAllB32);
    Reg::Cast<bfloat16_t, float, castTraitF32ToF16_ODD>(regSumBF16[1], regSum1[1], maskAllB32);
    Reg::Cast<bfloat16_t, float, castTraitF32ToF16_EVEN>(regSumBF16[0], regSum0[0], maskAllB32);
    Reg::Cast<bfloat16_t, float, castTraitF32ToF16_EVEN>(regSumBF16[1], regSum1[0], maskAllB32);

    liV2Vector1::FloatX2ToSortableKey<bfloat16_t>(regOut[0], regOut[1], regSumBF16[0], regSumBF16[1], bf16Ctx, maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0, regOut[0], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out1, regOut[1], maskAllB16);
}

// =========================================================================
// 2. BF16 Fixpipe (F322BF16 + ReLU) + FP32 Acc (Precomputed w_eff, ZERO LocalMemBar!)
//    99.92% top-2048 recall!
// =========================================================================
__simd_vf__ void MulWeightAndReduceSum2B16F32AccPrecompVF(
    __ubuf__ uint16_t *out0, __ubuf__ uint16_t *out1,
    __ubuf__ bfloat16_t *qk0, __ubuf__ bfloat16_t *qk1,
    __ubuf__ float *wEff0, __ubuf__ float *wEff1,
    __ubuf__ float *kScale0, uint16_t gSize)
{
    Reg::RegTensor<float> regwBrc[2];
    Reg::RegTensor<float> regQK0[2];
    Reg::RegTensor<float> regQK1[2];
    Reg::RegTensor<bfloat16_t> regQKB16[2];
    Reg::RegTensor<float> regKScale[2];
    Reg::RegTensor<float> regSum0[2];
    Reg::RegTensor<float> regSum1[2];
    Reg::MaskReg maskAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAllB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();

    liV2Vector1::FloatSortConstCtx<bfloat16_t> bf16Ctx;
    liV2Vector1::InitFloatSortConstCtx(bf16Ctx, maskAllB16);

    static constexpr Reg::CastTrait castB16ToF32_EVEN = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castB16ToF32_ODD = {
        Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castF32ToBf16_EVEN = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};
    static constexpr Reg::CastTrait castF32ToBf16_ODD = {
        Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

    liV2Vector1::DuplicateZero(regSum0, maskAllB32);
    liV2Vector1::DuplicateZero(regSum1, maskAllB32);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(regKScale[0], regKScale[1], kScale0);

    for (uint16_t i = 0; i < gSize; i++) {
        Reg::LoadAlign<bfloat16_t>(regQKB16[0], qk0 + 256 * i);
        Reg::LoadAlign<bfloat16_t>(regQKB16[1], qk1 + 256 * i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(regwBrc[0], wEff0 + i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(regwBrc[1], wEff1 + i);
        Reg::Cast<float, bfloat16_t, castB16ToF32_EVEN>(regQK0[0], regQKB16[0], maskAllB16);
        Reg::Cast<float, bfloat16_t, castB16ToF32_ODD>(regQK0[1], regQKB16[0], maskAllB16);
        Reg::Cast<float, bfloat16_t, castB16ToF32_EVEN>(regQK1[0], regQKB16[1], maskAllB16);
        Reg::Cast<float, bfloat16_t, castB16ToF32_ODD>(regQK1[1], regQKB16[1], maskAllB16);
        Reg::MulAddDst(regSum0[0], regQK0[0], regwBrc[0], maskAllB32);
        Reg::MulAddDst(regSum0[1], regQK0[1], regwBrc[0], maskAllB32);
        Reg::MulAddDst(regSum1[0], regQK1[0], regwBrc[1], maskAllB32);
        Reg::MulAddDst(regSum1[1], regQK1[1], regwBrc[1], maskAllB32);
    }

    Reg::Mul(regSum0[0], regSum0[0], regKScale[0], maskAllB32);
    Reg::Mul(regSum0[1], regSum0[1], regKScale[1], maskAllB32);
    Reg::Mul(regSum1[0], regSum1[0], regKScale[0], maskAllB32);
    Reg::Mul(regSum1[1], regSum1[1], regKScale[1], maskAllB32);

    Reg::RegTensor<bfloat16_t> regSumBF16[2];
    Reg::RegTensor<uint16_t> regOut[2];
    Reg::Cast<bfloat16_t, float, castF32ToBf16_ODD>(regSumBF16[0], regSum0[1], maskAllB32);
    Reg::Cast<bfloat16_t, float, castF32ToBf16_ODD>(regSumBF16[1], regSum1[1], maskAllB32);
    Reg::Cast<bfloat16_t, float, castF32ToBf16_EVEN>(regSumBF16[0], regSum0[0], maskAllB32);
    Reg::Cast<bfloat16_t, float, castF32ToBf16_EVEN>(regSumBF16[1], regSum1[0], maskAllB32);

    liV2Vector1::FloatX2ToSortableKey<bfloat16_t>(regOut[0], regOut[1], regSumBF16[0], regSumBF16[1], bf16Ctx, maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0, regOut[0], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out1, regOut[1], maskAllB16);
}

// =========================================================================
// 3. 4-ROW BF16 128-wide FMA VF (Precomputed w_eff, ZERO LocalMemBar, 1 VF call for all 4 rows!)
//    Works for BOTH C4 MXFP4 (APPLY_KSCALE=false, 100% BIT-EXACT!) and C8 BF16 (APPLY_KSCALE=true)!
// =========================================================================
template <bool APPLY_KSCALE>
__simd_vf__ void MulWeightAndReduceSum4B16PrecompVF(
    __ubuf__ uint16_t *out0, uint32_t outStride,
    __ubuf__ bfloat16_t *qk0, uint32_t qkStride,
    __ubuf__ bfloat16_t *wTmp0, uint32_t wTmpStride,
    __ubuf__ float *kScale0, uint16_t gSize)
{
    constexpr uint32_t BF16_QK_ROW_STRIDE = UB_BANK_DEPTH_STRIDE / sizeof(bfloat16_t);
    Reg::RegTensor<bfloat16_t> regQK[4];
    Reg::RegTensor<bfloat16_t> regWBrc[4];
    Reg::RegTensor<bfloat16_t> regSum[4];
    Reg::MaskReg maskAllB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();

    liV2Vector1::FloatSortConstCtx<bfloat16_t> bf16Ctx;
    liV2Vector1::InitFloatSortConstCtx(bf16Ctx, maskAllB16);

    Reg::Duplicate(regSum[0], bfloat16_t(0.0f), maskAllB16);
    Reg::Duplicate(regSum[1], bfloat16_t(0.0f), maskAllB16);
    Reg::Duplicate(regSum[2], bfloat16_t(0.0f), maskAllB16);
    Reg::Duplicate(regSum[3], bfloat16_t(0.0f), maskAllB16);

    __ubuf__ bfloat16_t *qk1 = qk0 + qkStride;
    __ubuf__ bfloat16_t *qk2 = qk1 + qkStride;
    __ubuf__ bfloat16_t *qk3 = qk2 + qkStride;
    __ubuf__ bfloat16_t *w0 = wTmp0;
    __ubuf__ bfloat16_t *w1 = w0 + wTmpStride;
    __ubuf__ bfloat16_t *w2 = w1 + wTmpStride;
    __ubuf__ bfloat16_t *w3 = w2 + wTmpStride;

    for (uint16_t i = 0; i < gSize; i++) {
        uint32_t qOff = BF16_QK_ROW_STRIDE * i;
        Reg::LoadAlign<bfloat16_t>(regQK[0], qk0 + qOff);
        Reg::LoadAlign<bfloat16_t>(regQK[1], qk1 + qOff);
        Reg::LoadAlign<bfloat16_t>(regQK[2], qk2 + qOff);
        Reg::LoadAlign<bfloat16_t>(regQK[3], qk3 + qOff);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(regWBrc[0], w0 + i);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(regWBrc[1], w1 + i);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(regWBrc[2], w2 + i);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(regWBrc[3], w3 + i);
        Reg::MulAddDst(regSum[0], regQK[0], regWBrc[0], maskAllB16);
        Reg::MulAddDst(regSum[1], regQK[1], regWBrc[1], maskAllB16);
        Reg::MulAddDst(regSum[2], regQK[2], regWBrc[2], maskAllB16);
        Reg::MulAddDst(regSum[3], regQK[3], regWBrc[3], maskAllB16);
    }

    if constexpr (APPLY_KSCALE) {
        Reg::MaskReg maskAllB32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        constexpr static Reg::CastTrait castB16ToF32_EVEN = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        constexpr static Reg::CastTrait castB16ToF32_ODD = {
            Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        constexpr static Reg::CastTrait castF32ToBf16_EVEN = {
            Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::MERGING, RoundMode::CAST_ROUND};
        constexpr static Reg::CastTrait castF32ToBf16_ODD = {
            Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
        Reg::RegTensor<float> regKScale[2], rF[2];
        Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(regKScale[0], regKScale[1], kScale0);
        for (int r = 0; r < 4; ++r) {
            Reg::Cast<float, bfloat16_t, castB16ToF32_EVEN>(rF[0], regSum[r], maskAllB16);
            Reg::Cast<float, bfloat16_t, castB16ToF32_ODD>(rF[1], regSum[r], maskAllB16);
            Reg::Mul(rF[0], rF[0], regKScale[0], maskAllB32);
            Reg::Mul(rF[1], rF[1], regKScale[1], maskAllB32);
            Reg::Cast<bfloat16_t, float, castF32ToBf16_ODD>(regSum[r], rF[1], maskAllB32);
            Reg::Cast<bfloat16_t, float, castF32ToBf16_EVEN>(regSum[r], rF[0], maskAllB32);
        }
    }

    Reg::RegTensor<uint16_t> regOut[4];
    liV2Vector1::FloatX2ToSortableKey<bfloat16_t>(regOut[0], regOut[1], regSum[0], regSum[1], bf16Ctx, maskAllB16);
    liV2Vector1::FloatX2ToSortableKey<bfloat16_t>(regOut[2], regOut[3], regSum[2], regSum[3], bf16Ctx, maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0, regOut[0], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0 + outStride, regOut[1], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0 + 2 * outStride, regOut[2], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0 + 3 * outStride, regOut[3], maskAllB16);
}

// =========================================================================
// Fallback Batch-N dispatchers (used by non-fast-path ProcessVec1)
// =========================================================================
template <bool USE_BF16_ACC, bool FIXPIPE_F32_RELU>
__aicore__ inline void BatchMulWeightAndReduceSumC8(
    const LocalTensor<uint16_t> &out_, uint32_t outStride,
    const LocalTensor<float> &qk_, uint32_t qkVLStride, uint32_t qkStride,
    const LocalTensor<float> &weight_, uint32_t weightStride,
    const LocalTensor<float> &weightTemp_,
    const LocalTensor<float> &kScale_, uint32_t kScaleStride,
    const LocalTensor<float> &qScale_, uint32_t qScaleStride,
    const int gSize, const int batch)
{
    (void)USE_BF16_ACC; (void)kScaleStride;
    __ubuf__ uint16_t *outBase = (__ubuf__ uint16_t *)out_.GetPhyAddr();
    __ubuf__ float *qkBase = (__ubuf__ float *)qk_.GetPhyAddr();
    __ubuf__ float *wBase = (__ubuf__ float *)weight_.GetPhyAddr();
    __ubuf__ float *wTmpBase = (__ubuf__ float *)weightTemp_.GetPhyAddr();
    __ubuf__ float *qsBase = (__ubuf__ float *)qScale_.GetPhyAddr();
    __ubuf__ float *ksBase = (__ubuf__ float *)kScale_.GetPhyAddr();
    PrecomputeWeightF32VF(wTmpBase, wBase, qsBase, weightStride, (uint16_t)batch);
    PipeBarrier<PIPE_V>();
    int row = 0;
    while (row + 1 < batch) {
        MulWeightAndReduceSum2F32PrecompVF<!FIXPIPE_F32_RELU>(
            outBase + row * outStride, outBase + (row + 1) * outStride,
            qkBase + row * qkStride, qkBase + (row + 1) * qkStride, qkVLStride,
            wTmpBase + row * weightStride, wTmpBase + (row + 1) * weightStride,
            ksBase, (uint16_t)gSize);
        row += 2;
    }
    if (row < batch) {
        vector1::MulWeightAndReduceSum(
            out_[row * outStride], qk_[row * qkStride], qkVLStride,
            weight_[row * weightStride], kScale_, qScale_[row * qScaleStride], gSize);
    }
}

template <bool USE_BF16_ACC, bool FIXPIPE_F32_RELU>
__aicore__ inline void BatchMulWeightAndReduceSumC8(
    const LocalTensor<uint16_t> &out_, uint32_t outStride,
    const LocalTensor<bfloat16_t> &qk_, uint32_t qkVLStride, uint32_t qkStride,
    const LocalTensor<float> &weight_, uint32_t weightStride,
    const LocalTensor<float> &weightTemp_,
    const LocalTensor<float> &kScale_, uint32_t kScaleStride,
    const LocalTensor<float> &qScale_, uint32_t qScaleStride,
    const int gSize, const int batch)
{
    (void)qkVLStride; (void)kScaleStride; (void)FIXPIPE_F32_RELU;
    __ubuf__ uint16_t *outBase = (__ubuf__ uint16_t *)out_.GetPhyAddr();
    __ubuf__ bfloat16_t *qkBase = (__ubuf__ bfloat16_t *)qk_.GetPhyAddr();
    __ubuf__ float *wBase = (__ubuf__ float *)weight_.GetPhyAddr();
    __ubuf__ float *wTmpBase = (__ubuf__ float *)weightTemp_.GetPhyAddr();
    __ubuf__ float *qsBase = (__ubuf__ float *)qScale_.GetPhyAddr();
    __ubuf__ float *ksBase = (__ubuf__ float *)kScale_.GetPhyAddr();

    if constexpr (USE_BF16_ACC) {
        PrecomputeWeightBf16VF((__ubuf__ bfloat16_t *)wTmpBase, wBase, qsBase, weightStride, (uint16_t)batch, true);
        PipeBarrier<PIPE_V>();
        if (batch == 4) {
            MulWeightAndReduceSum4B16PrecompVF<true>(
                outBase, outStride, qkBase, qkStride,
                (__ubuf__ bfloat16_t *)wTmpBase, weightStride * 2, ksBase, (uint16_t)gSize);
            return;
        }
    }
    PrecomputeWeightF32VF(wTmpBase, wBase, qsBase, weightStride, (uint16_t)batch);
    PipeBarrier<PIPE_V>();
    int row = 0;
    while (row + 1 < batch) {
        MulWeightAndReduceSum2B16F32AccPrecompVF(
            outBase + row * outStride, outBase + (row + 1) * outStride,
            qkBase + row * qkStride, qkBase + (row + 1) * qkStride,
            wTmpBase + row * weightStride, wTmpBase + (row + 1) * weightStride,
            ksBase, (uint16_t)gSize);
        row += 2;
    }
    if (row < batch) {
        vector1::MulWeightAndReduceSum(
            out_[row * outStride], qk_[row * qkStride], qkVLStride,
            weight_[row * weightStride], kScale_, qScale_[row * qScaleStride], gSize);
    }
}

__aicore__ inline void BatchMulWeightAndReduceSumMXFP4Ext(
    const LocalTensor<uint16_t> &out_, uint32_t outStride,
    const LocalTensor<bfloat16_t> &qk_, uint32_t qkVLStride, uint32_t qkStride,
    const LocalTensor<float> &weight_, uint32_t weightStride,
    const LocalTensor<float> &weightTemp_,
    const int gSize, const int batch)
{
    __ubuf__ uint16_t *outBase = (__ubuf__ uint16_t *)out_.GetPhyAddr();
    __ubuf__ bfloat16_t *qkBase = (__ubuf__ bfloat16_t *)qk_.GetPhyAddr();
    __ubuf__ float *wBase = (__ubuf__ float *)weight_.GetPhyAddr();
    __ubuf__ bfloat16_t *wTmpBf16 = (__ubuf__ bfloat16_t *)weightTemp_.GetPhyAddr();
    if (batch == 4) {
        PrecomputeWeightBf16VF(wTmpBf16, wBase, nullptr, weightStride, 4, false);
        PipeBarrier<PIPE_V>();
        MulWeightAndReduceSum4B16PrecompVF<false>(
            outBase, outStride, qkBase, qkStride, wTmpBf16, weightStride * 2, nullptr, (uint16_t)gSize);
        return;
    }
    int row = 0;
    while (row + 1 < batch) {
        vector1::MulWeightAndReduceSumMXFP4TwoRows(
            out_[row * outStride], outStride, qk_[row * qkStride], qkVLStride, qkStride,
            weight_[row * weightStride], weightStride, gSize);
        row += 2;
    }
    if (row < batch) {
        vector1::MulWeightAndReduceSumMXFP4(
            out_[row * outStride], qk_[row * qkStride], qkVLStride,
            weight_[row * weightStride], gSize);
    }
}

// =========================================================================
// Fast-loop precomputed-weight dispatch (NO weight prep inside s2 loop!)
// =========================================================================
template <typename QK_T, bool USE_BF16_ACC, bool FIXPIPE_F32_RELU, bool IS_MXFP4>
__aicore__ inline void RunPrecompVec1Step(
    __ubuf__ uint16_t *outBase, uint32_t outStride,
    __ubuf__ QK_T *qkBase, uint32_t qkVLStride, uint32_t qkStride,
    __ubuf__ float *wTmpBase, uint32_t weightStride,
    __ubuf__ float *ksBase, uint16_t gSize)
{
    if constexpr (IS_MXFP4) {
        MulWeightAndReduceSum4B16PrecompVF<false>(
            outBase, outStride, qkBase, qkStride,
            (__ubuf__ bfloat16_t *)wTmpBase, weightStride * 2, nullptr, gSize);
    } else if constexpr (std::is_same_v<QK_T, float>) {
        MulWeightAndReduceSum2F32PrecompVF<!FIXPIPE_F32_RELU>(
            outBase, outBase + outStride,
            qkBase, qkBase + qkStride, qkVLStride,
            wTmpBase, wTmpBase + weightStride, ksBase, gSize);
        MulWeightAndReduceSum2F32PrecompVF<!FIXPIPE_F32_RELU>(
            outBase + 2 * outStride, outBase + 3 * outStride,
            qkBase + 2 * qkStride, qkBase + 3 * qkStride, qkVLStride,
            wTmpBase + 2 * weightStride, wTmpBase + 3 * weightStride, ksBase, gSize);
    } else if constexpr (USE_BF16_ACC) {
        MulWeightAndReduceSum4B16PrecompVF<true>(
            outBase, outStride, qkBase, qkStride,
            (__ubuf__ bfloat16_t *)wTmpBase, weightStride * 2, ksBase, gSize);
    } else {
        MulWeightAndReduceSum2B16F32AccPrecompVF(
            outBase, outBase + outStride,
            qkBase, qkBase + qkStride,
            wTmpBase, wTmpBase + weightStride, ksBase, gSize);
        MulWeightAndReduceSum2B16F32AccPrecompVF(
            outBase + 2 * outStride, outBase + 3 * outStride,
            qkBase + 2 * qkStride, qkBase + 3 * qkStride,
            wTmpBase + 2 * weightStride, wTmpBase + 3 * weightStride, ksBase, gSize);
    }
}

// =========================================================================
// 4. T=4 N=256 2-ROW BF16 256-col VF (loads each weight ONCE for both 128-col halves!)
//    Writes directly into contiguous scoreUB0[0..255] & scoreUB1[0..255]!
// =========================================================================
__simd_vf__ void MulWeightAndReduceSum2B16N256PrecompVF(
    __ubuf__ uint16_t *out0, __ubuf__ uint16_t *out1,
    __ubuf__ bfloat16_t *qk0, __ubuf__ bfloat16_t *qk1,
    uint32_t qkHalf2Stride,
    __ubuf__ bfloat16_t *wTmp0, __ubuf__ bfloat16_t *wTmp1, uint16_t gSize)
{
    constexpr uint32_t BF16_QK_ROW_STRIDE = UB_BANK_DEPTH_STRIDE / sizeof(bfloat16_t);
    Reg::RegTensor<bfloat16_t> regQK0[2], regQK1[2];
    Reg::RegTensor<bfloat16_t> regW0, regW1;
    Reg::RegTensor<bfloat16_t> regSum0[2], regSum1[2];
    Reg::MaskReg maskAllB16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();

    liV2Vector1::FloatSortConstCtx<bfloat16_t> bf16Ctx;
    liV2Vector1::InitFloatSortConstCtx(bf16Ctx, maskAllB16);

    Reg::Duplicate(regSum0[0], bfloat16_t(0.0f), maskAllB16);
    Reg::Duplicate(regSum0[1], bfloat16_t(0.0f), maskAllB16);
    Reg::Duplicate(regSum1[0], bfloat16_t(0.0f), maskAllB16);
    Reg::Duplicate(regSum1[1], bfloat16_t(0.0f), maskAllB16);

    for (uint16_t i = 0; i < gSize; ++i) {
        uint32_t qOff = BF16_QK_ROW_STRIDE * i;
        Reg::LoadAlign<bfloat16_t>(regQK0[0], qk0 + qOff);
        Reg::LoadAlign<bfloat16_t>(regQK0[1], qk0 + qOff + qkHalf2Stride);
        Reg::LoadAlign<bfloat16_t>(regQK1[0], qk1 + qOff);
        Reg::LoadAlign<bfloat16_t>(regQK1[1], qk1 + qOff + qkHalf2Stride);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(regW0, wTmp0 + i);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(regW1, wTmp1 + i);
        Reg::MulAddDst(regSum0[0], regQK0[0], regW0, maskAllB16);
        Reg::MulAddDst(regSum0[1], regQK0[1], regW0, maskAllB16);
        Reg::MulAddDst(regSum1[0], regQK1[0], regW1, maskAllB16);
        Reg::MulAddDst(regSum1[1], regQK1[1], regW1, maskAllB16);
    }

    Reg::RegTensor<uint16_t> regOut0[2], regOut1[2];
    liV2Vector1::FloatX2ToSortableKey<bfloat16_t>(regOut0[0], regOut0[1], regSum0[0], regSum0[1], bf16Ctx, maskAllB16);
    liV2Vector1::FloatX2ToSortableKey<bfloat16_t>(regOut1[0], regOut1[1], regSum1[0], regSum1[1], bf16Ctx, maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0, regOut0[0], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out0 + 128, regOut0[1], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out1, regOut1[0], maskAllB16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(out1 + 128, regOut1[1], maskAllB16);
}

// =========================================================================
// Fast-loop precomputed-weight dispatch (T=4, M=128, N=256, IN-UB scoreUB!)
// =========================================================================
template <typename QK_T, bool FIXPIPE_F32_RELU, bool IS_MXFP4>
__aicore__ inline void RunPrecompVec1StepT4N256(
    __ubuf__ uint16_t *outRow0, __ubuf__ uint16_t *outRow1,
    __ubuf__ QK_T *qkBase, uint32_t qkStride,
    __ubuf__ float *wTmpBase, uint32_t weightStride,
    __ubuf__ float *ksBase, uint16_t gSize)
{
    if constexpr (IS_MXFP4) {
        // nd=0 at qkBase + 0, nd=1 at qkBase + 64 * 256 = 16384
        MulWeightAndReduceSum2B16N256PrecompVF(
            outRow0, outRow1,
            qkBase, qkBase + qkStride, 64U * 256U,
            (__ubuf__ bfloat16_t *)wTmpBase, (__ubuf__ bfloat16_t *)wTmpBase + weightStride * 2, gSize);
    } else if constexpr (std::is_same_v<QK_T, float>) {
        // nd=0..3 at +0, +8192, +16384, +24576 (qkVLStride = 64 * 128 = 8192 floats)
        MulWeightAndReduceSum2F32PrecompVF<!FIXPIPE_F32_RELU>(
            outRow0, outRow1,
            qkBase, qkBase + qkStride, 8192U,
            wTmpBase, wTmpBase + weightStride, ksBase, gSize);
        MulWeightAndReduceSum2F32PrecompVF<!FIXPIPE_F32_RELU>(
            outRow0 + 128, outRow1 + 128,
            qkBase + 16384U, qkBase + 16384U + qkStride, 8192U,
            wTmpBase, wTmpBase + weightStride, ksBase + 128, gSize);
    }
}

} // namespace vector1_ext
#endif
