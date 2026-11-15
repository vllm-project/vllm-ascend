/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_SWIGLU_QUANT_COMMON_H
#define MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_SWIGLU_QUANT_COMMON_H

#include "kernel_operator.h"

// 仅管理一块AIV私有Post UB；搬运、跨核事件和缓冲生命周期由融合调度器管理。
namespace MixedW2W4Post {
constexpr uint32_t kMaxColumns = 192;
constexpr uint32_t kMaxRows = 128;
constexpr uint32_t kGroupSize = 32;
constexpr uint32_t kMaxGroupsPerRow = kMaxColumns / kGroupSize;
constexpr uint32_t kMaxGroupCount = kMaxRows * kMaxGroupsPerRow;
constexpr uint32_t kB16ElementsPerRepeat = 128;
constexpr uint32_t kQuantElementsPerRepeat = 256;
constexpr uint32_t kGroupsPerQuantRepeat =
    kQuantElementsPerRepeat / kGroupSize;
// Post UB支持紧密Gate/Up或Gate32/Up32交错输入。交错输入从Post起点
// 连续存放，SwiGLU按正向顺序将H压紧到同一起点，不增加UB重排buffer。
// 第二槽在SwiGLU全部读完后复用为FP8输出，后续字节复用为workspace。
// 调用方保证workspace紧跟FP8输出且位于第二槽内。
// Scale和inverse都按连续GS32 group紧密保存。继续保留原4KiB槽位，
// 不改变workspace总大小及既有Host/tiling ABI。
constexpr uint32_t kScaleOffset = 0;
constexpr uint32_t kScaleStorageBytes = 4096;
constexpr uint32_t kMaxOffset = kScaleOffset + kScaleStorageBytes;
constexpr uint32_t kInverseOffset = kMaxOffset;
constexpr uint32_t kMaxStorageBytes = 4096;
constexpr uint32_t kRegisterLoadPadding = 256;
constexpr uint32_t kWorkspaceBytes =
    kMaxOffset + kMaxStorageBytes + kRegisterLoadPadding;
static_assert(kMaxGroupCount <= kScaleStorageBytes,
              "compact scale storage is too small");
static_assert(kMaxGroupCount * sizeof(uint16_t) <= kMaxStorageBytes,
              "compact inverse storage is too small");
static_assert(kWorkspaceBytes == 8448, "unexpected quant workspace size");

#ifdef __DAV_C310_VEC__
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr CastTrait kBf16ToFloat0 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kBf16ToFloat1 = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kFloatToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kFloatToBf16One = {
    RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kFloatToFp8_0 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kFloatToFp8_1 = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kFloatToFp8_2 = {
    RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kFloatToFp8_3 = {
    RegLayout::THREE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Stable FP32 tanh. The exp path uses only nonpositive exponents; the small-x
// polynomial avoids cancellation in 1-exp(-2*abs(x)) and preserves tiny values.
// The production caller initializes these read-only constants once per VF and
// shares them between Gate/Up and all repeats.
__simd_callee__ inline void TanhFp32(
    RegTensor<float>& result, RegTensor<float>& source, MaskReg& active,
    RegTensor<float>& one, RegTensor<float>& threshold,
    RegTensor<float>& coefficient4, RegTensor<float>& coefficient2,
    RegTensor<uint32_t>& signMask)
{
    RegTensor<float> absolute, exponential, numerator, denominator, magnitude;
    RegTensor<float> squared, polynomial;
    RegTensor<uint32_t> sign;
    MaskReg isSmall;
    Abs(absolute, source, active);
    Muls(exponential, absolute, -2.0F, active);
    Exp(exponential, exponential, active);
    Sub(numerator, one, exponential, active);
    Adds(denominator, exponential, 1.0F, active);
    Div(magnitude, numerator, denominator, active);

    // tanh(x)=x*(1-x^2/3+2*x^4/15-17*x^6/315+62*x^8/2835).
    // Mask the polynomial before squaring: unused large lanes stay zero and
    // cannot overflow. This also removes the former Min/clamp instruction.
    Compare<float, CMPMODE::LE>(isSmall, absolute, threshold, active);
    Mul(squared, absolute, absolute, isSmall);
    Muls(polynomial, squared, 62.0F / 2835.0F, isSmall);
    Adds(polynomial, polynomial, -17.0F / 315.0F, isSmall);
    MulDstAdd(polynomial, squared, coefficient4, isSmall);
    MulDstAdd(polynomial, squared, coefficient2, isSmall);
    MulDstAdd(polynomial, squared, one, isSmall);
    Mul(polynomial, polynomial, absolute, isSmall);
    Select(magnitude, polynomial, magnitude, isSmall);
    And(sign, (RegTensor<uint32_t>&)source, signMask, active);
    Or((RegTensor<uint32_t>&)result, (RegTensor<uint32_t>&)magnitude, sign, active);
}

// Convenience overload for isolated tanh callers. The fused SiTU path below
// uses the overload above so these constants are outside the repeat loop.
__simd_callee__ inline void TanhFp32(RegTensor<float>& result, RegTensor<float>& source, MaskReg& active)
{
    RegTensor<float> one, threshold, coefficient4, coefficient2;
    RegTensor<uint32_t> signMask;
    Duplicate(one, 1.0F);
    Duplicate(threshold, 0.125F);
    Duplicate(coefficient4, 2.0F / 15.0F);
    Duplicate(coefficient2, -1.0F / 3.0F);
    Duplicate(signMask, static_cast<uint32_t>(0x80000000));
    TanhFp32(result, source, active, one, threshold, coefficient4, coefficient2, signMask);
}

template <uint64_t kVariant>
__simd_callee__ inline void ApplySwiglu(
    RegTensor<float>& result32, RegTensor<float>& gate32, RegTensor<float>& up32,
    MaskReg& active, RegTensor<float>& zero, RegTensor<float>& tanhOne,
    RegTensor<float>& tanhThreshold, RegTensor<float>& tanhCoefficient4,
    RegTensor<float>& tanhCoefficient2, RegTensor<uint32_t>& tanhSignMask,
    RegTensor<float>& situBeta, RegTensor<uint32_t>& absoluteMask,
    RegTensor<uint32_t>& finiteMax, RegTensor<uint32_t>& invalidBits)
{
    RegTensor<float> temporary, denominator;
    // Clipping/SiTU must not conceal invalid Gate/Up values. Quantization
    // reduces absolute BF16 bit patterns as UINT16, so +Inf produces E8M0 255.
    RegTensor<uint32_t> gateBits, upBits;
    MaskReg nonfinite;
    And(gateBits, (RegTensor<uint32_t>&)gate32, absoluteMask, active);
    And(upBits, (RegTensor<uint32_t>&)up32, absoluteMask, active);
    Max(gateBits, gateBits, upBits, active);
    Compare<uint32_t, CMPMODE::GT>(nonfinite, gateBits, finiteMax, active);
    if constexpr (kVariant == 1) {
        RegTensor<float> upper, lower;
        Duplicate(upper, 10.0F);
        Duplicate(lower, -10.0F);
        Min(gate32, gate32, upper, active);
        Max(up32, up32, lower, active);
        Min(up32, up32, upper, active);
    }
    ExpSub(temporary, zero, gate32, active);
    Adds(denominator, temporary, 1.0F, active);
    if constexpr (kVariant == 2) {
        RegTensor<float> gateTanh, upTanh;
        Muls(temporary, gate32, 0.25F, active);
        TanhFp32(gateTanh, temporary, active, tanhOne, tanhThreshold,
                 tanhCoefficient4, tanhCoefficient2, tanhSignMask);
        // beta/linear_beta are fixed by variant 2. Materialize the
        // FP32 reciprocal at compile time instead of dividing per lane.
        Muls(temporary, up32, 1.0F / 25.0F, active);
        TanhFp32(upTanh, temporary, active, tanhOne, tanhThreshold,
                 tanhCoefficient4, tanhCoefficient2, tanhSignMask);
        // Fold the exact power-of-two Gate scale into the sigmoid
        // numerator, removing a separate vector multiplication.
        Div(result32, situBeta, denominator, active);
        Mul(result32, gateTanh, result32, active);
        Muls(upTanh, upTanh, 25.0F, active);
        Mul(result32, result32, upTanh, active);
    } else {
        // Keep the already validated FP32 operation order for variant 0.
        Div(result32, gate32, denominator, active);
        Mul(result32, result32, up32, active);
    }
    Select(result32, (RegTensor<float>&)invalidBits, result32, nonfinite);
}

template <uint64_t kVariant>
__aicore__ inline void ComputeSwigluTile(__ubuf__ bfloat16_t* gate, __ubuf__ bfloat16_t* up,
                                       uint32_t elementCount)
{
    static_assert(kVariant <= 2, "unsupported SwiGLU variant");
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> gate16, up16, result16;
        RegTensor<float> gate32, up32, result32, zero;
        RegTensor<uint32_t> absoluteMask, finiteMax, invalidBits;
        Duplicate(absoluteMask, static_cast<uint32_t>(0x7FFFFFFF));
        Duplicate(finiteMax, static_cast<uint32_t>(0x7F7FFFFF));
        Duplicate(invalidBits, static_cast<uint32_t>(0x7F800000));
        Duplicate(zero, 0.0F);
        RegTensor<float> tanhOne, tanhThreshold, tanhCoefficient4, tanhCoefficient2, situBeta;
        RegTensor<uint32_t> tanhSignMask;
        if constexpr (kVariant == 2) {
            Duplicate(tanhOne, 1.0F);
            Duplicate(tanhThreshold, 0.125F);
            Duplicate(tanhCoefficient4, 2.0F / 15.0F);
            Duplicate(tanhCoefficient2, -1.0F / 3.0F);
            Duplicate(tanhSignMask, static_cast<uint32_t>(0x80000000));
            Duplicate(situBeta, 4.0F);
        }
        const uint16_t repeat = static_cast<uint16_t>((elementCount + 63) / 64);
        for (uint16_t index = 0; index < repeat; ++index) {
            const uint32_t offset = static_cast<uint32_t>(index) * 64;
            const uint32_t remaining = elementCount - offset;
            uint32_t activeCount = remaining < 64 ? remaining : 64;
            MaskReg active = UpdateMask<float>(activeCount);
            MicroAPI::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gate16, gate + offset);
            MicroAPI::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(up16, up + offset);
            Cast<float, bfloat16_t, kBf16ToFloat0>(gate32, gate16, active);
            Cast<float, bfloat16_t, kBf16ToFloat0>(up32, up16, active);
            ApplySwiglu<kVariant>(result32, gate32, up32, active, zero, tanhOne, tanhThreshold,
                tanhCoefficient4, tanhCoefficient2, tanhSignMask, situBeta, absoluteMask, finiteMax, invalidBits);
            Cast<bfloat16_t, float, kFloatToBf16>(result16, result32, active);
            MicroAPI::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(gate + offset, result16, active);
        }
    }
}

// Load Gate/Up directly by 32B DataBlock stride, without register Gather.
// Each Gate32/Up32 pair has four blocks: G[0:16],G[16:32],U[0:16],U[16:32].
// Two half passes select blocks (0,4,8,...) / (1,5,9,...) for Gate and
// (2,6,10,...) / (3,7,11,...) for Up. Strided stores combine both halves
// into consecutive H32 groups, so the GS32 quantization below is unchanged.
template <uint64_t kVariant>
__aicore__ inline void ComputeSwigluTileInterleaved(
    __ubuf__ bfloat16_t* gateUp, uint32_t elementCount)
{
    static_assert(kVariant <= 2, "unsupported SwiGLU variant");
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> gate16, up16, resultEven, resultOdd;
        RegTensor<float> gate32, up32, result32, zero;
        RegTensor<uint32_t> absoluteMask, finiteMax, invalidBits;
        Duplicate(absoluteMask, static_cast<uint32_t>(0x7FFFFFFF));
        Duplicate(finiteMax, static_cast<uint32_t>(0x7F7FFFFF));
        Duplicate(invalidBits, static_cast<uint32_t>(0x7F800000));
        Duplicate(zero, 0.0F);
        RegTensor<float> tanhOne, tanhThreshold, tanhCoefficient4, tanhCoefficient2, situBeta;
        RegTensor<uint32_t> tanhSignMask;
        if constexpr (kVariant == 2) {
            Duplicate(tanhOne, 1.0F);
            Duplicate(tanhThreshold, 0.125F);
            Duplicate(tanhCoefficient4, 2.0F / 15.0F);
            Duplicate(tanhCoefficient2, -1.0F / 3.0F);
            Duplicate(tanhSignMask, static_cast<uint32_t>(0x80000000));
            Duplicate(situBeta, 4.0F);
        }
        const uint16_t repeat = static_cast<uint16_t>((elementCount + 255) / 256);
        for (uint16_t index = 0; index < repeat; ++index) {
            const uint32_t offset = static_cast<uint32_t>(index) * 256;
            const uint32_t remaining = elementCount - offset;
            const uint32_t count = remaining < 256 ? remaining : 256;
            // columns is a multiple of 32: each valid load/store block is full.
            uint32_t halfCount = count / 2;
            uint32_t floatCount = count / 4;
            MaskReg dataMask = UpdateMask<uint16_t>(halfCount);
            MaskReg active = UpdateMask<float>(floatCount);
            for (uint16_t half = 0; half < 2; ++half) {
                __ubuf__ bfloat16_t* source = gateUp + 2 * offset + half * 16;
                MicroAPI::LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    gate16, source, 4, dataMask);
                MicroAPI::LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    up16, source + 32, 4, dataMask);
                // Cast masks are interpreted using the SOURCE element width.
                // B16 dataMask selects both even/odd BF16 lanes; B32 active
                // has no bits for odd BF16 lanes and must only predicate FP32
                // arithmetic and FP32->BF16 narrowing.
                Cast<float, bfloat16_t, kBf16ToFloat0>(gate32, gate16, dataMask);
                Cast<float, bfloat16_t, kBf16ToFloat0>(up32, up16, dataMask);
                ApplySwiglu<kVariant>(result32, gate32, up32, active, zero, tanhOne,
                    tanhThreshold, tanhCoefficient4, tanhCoefficient2, tanhSignMask, situBeta,
                    absoluteMask, finiteMax, invalidBits);
                Cast<bfloat16_t, float, kFloatToBf16>(resultEven, result32, active);
                Cast<float, bfloat16_t, kBf16ToFloat1>(gate32, gate16, dataMask);
                Cast<float, bfloat16_t, kBf16ToFloat1>(up32, up16, dataMask);
                ApplySwiglu<kVariant>(result32, gate32, up32, active, zero, tanhOne,
                    tanhThreshold, tanhCoefficient4, tanhCoefficient2, tanhSignMask, situBeta,
                    absoluteMask, finiteMax, invalidBits);
                Cast<bfloat16_t, float, kFloatToBf16One>(resultOdd, result32, active);
                Or((RegTensor<uint16_t>&)resultEven, (RegTensor<uint16_t>&)resultEven,
                   (RegTensor<uint16_t>&)resultOdd, dataMask);
                // half 0 only writes even H blocks; unread half-1 input uses
                // odd blocks. Next repeat reads from 2*(offset+256), beyond
                // this repeat's compact H. No unread input is overwritten.
                MicroAPI::LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
                MicroAPI::StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    gateUp + offset + half * 16, resultEven, 2, dataMask);
            }
        }
        // Complete compact H before the following quantization VF reads it.
        MicroAPI::LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

template <bool kInterleavedGateUp = false>
__aicore__ inline void RunSwigluQuant(__ubuf__ bfloat16_t *gate, __ubuf__ bfloat16_t *up,
                           __ubuf__ uint8_t *workspace, uint32_t rows,
                           uint32_t columns, uint64_t swiglu_variant)
{
    if (rows == 0 || columns == 0) {
        return;
    }
    // 调用方保证 rows<=128、columns<=192 且 columns 是32的整数倍。
    // kInterleavedGateUp=true: gate指向[rows,2*columns]的Gate32/Up32
    // 交错输入；up仅作为后续FP8输出区，不是独立Up输入。间隔搬运按
    // DataBlock mask限制读取范围；H压紧到gate起点。第二槽和workspace
    // 可与交错输入重叠：
    // 首个VEC_SCOPE读完全部输入后，后续V指令才写workspace及FP8。
    // false保留原紧密Gate/Up入口。两条路径的H/FP8均为紧密ND。
    __ubuf__ bfloat16_t *h = gate;
    __ubuf__ uint8_t *output = (__ubuf__ uint8_t *)up;
    __ubuf__ uint8_t *scale = workspace + kScaleOffset;
    __ubuf__ uint16_t *maxima = (__ubuf__ uint16_t *)(workspace + kMaxOffset);
    __ubuf__ bfloat16_t *inverse =
        (__ubuf__ bfloat16_t *)(workspace + kInverseOffset);
    const uint32_t element_count = rows * columns;
    const uint32_t total_groups = element_count / kGroupSize;

    // Select the activation once per tile, outside the VF repeat loop.
    // The original GS32 quantization below is shared and stays unchanged.
    if (swiglu_variant == 0) {
        if constexpr (kInterleavedGateUp) {
            ComputeSwigluTileInterleaved<0>(gate, element_count);
        } else {
            ComputeSwigluTile<0>(gate, up, element_count);
        }
    } else if (swiglu_variant == 1) {
        if constexpr (kInterleavedGateUp) {
            ComputeSwigluTileInterleaved<1>(gate, element_count);
        } else {
            ComputeSwigluTile<1>(gate, up, element_count);
        }
    } else if (swiglu_variant == 2) {
        if constexpr (kInterleavedGateUp) {
            ComputeSwigluTileInterleaved<2>(gate, element_count);
        } else {
            ComputeSwigluTile<2>(gate, up, element_count);
        }
    } else {
        return; // Host rejects invalid variants before launching the kernel.
    }

    __VEC_SCOPE__ {
        RegTensor<uint16_t> even;
        RegTensor<uint16_t> odd;
        RegTensor<uint16_t> pair_max;
        RegTensor<uint16_t> group_max;
        RegTensor<uint16_t> absolute_mask;
        UnalignReg unaligned_store;
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        Duplicate(absolute_mask, static_cast<uint16_t>(0x7FFF));
        __ubuf__ uint16_t *source = (__ubuf__ uint16_t *)h;
        __ubuf__ uint16_t *compact_maxima = maxima;
        const uint16_t repeat =
            static_cast<uint16_t>((element_count + kQuantElementsPerRepeat - 1) /
                                  kQuantElementsPerRepeat);
        for (uint16_t index = 0; index < repeat; ++index) {
            // DINTLV一次读取256个BF16并生成8个GS32最大值。amax紧密写入，
            // 不再按行丢弃第二行或后续行已经算出的group结果。
            MicroAPI::DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE,
                LoadDist::DIST_DINTLV_B16>(even, odd, source, 256);
            And(even, even, absolute_mask, all16);
            And(odd, odd, absolute_mask, all16);
            Max(pair_max, even, odd, all16);
            ReduceMaxWithDataBlock(group_max, pair_max, all16);
            const uint32_t processed_groups =
                static_cast<uint32_t>(index) * kGroupsPerQuantRepeat;
            const uint32_t remaining_groups =
                total_groups - processed_groups;
            const uint32_t store_groups =
                remaining_groups < kGroupsPerQuantRepeat ?
                    remaining_groups : kGroupsPerQuantRepeat;
            MicroAPI::DataCopyUnAlign<uint16_t,
                PostLiteral::POST_MODE_UPDATE>(
                compact_maxima, group_max, unaligned_store, store_groups);
        }
        MicroAPI::DataCopyUnAlignPost(compact_maxima, unaligned_store, 0);
    }

    __VEC_SCOPE__ {
        RegTensor<uint16_t> maximum;
        RegTensor<uint16_t> exponent;
        RegTensor<uint16_t> mantissa;
        RegTensor<uint16_t> code;
        RegTensor<uint16_t> incremented;
        RegTensor<uint16_t> inv_bits;
        RegTensor<uint16_t> zero;
        RegTensor<uint16_t> one;
        RegTensor<uint16_t> eight;
        RegTensor<uint16_t> nine;
        RegTensor<uint16_t> mantissa_mask;
        RegTensor<uint16_t> threshold;
        RegTensor<uint16_t> zero_code;
        RegTensor<uint16_t> reciprocal_bias;
        RegTensor<uint16_t> finite_max;
        RegTensor<uint16_t> nan_code;
        RegTensor<uint16_t> nan_bf16;
        RegTensor<uint8_t> packed_codes;
        MaskReg above_threshold;
        MaskReg low_exponent;
        MaskReg is_zero;
        MaskReg nonfinite;
        Duplicate(zero, static_cast<uint16_t>(0));
        Duplicate(one, static_cast<uint16_t>(1));
        Duplicate(eight, static_cast<uint16_t>(8));
        Duplicate(nine, static_cast<uint16_t>(9));
        Duplicate(mantissa_mask, static_cast<uint16_t>(0x7F));
        Duplicate(threshold, static_cast<uint16_t>(0x60));
        Duplicate(zero_code, static_cast<uint16_t>(127));
        Duplicate(reciprocal_bias, static_cast<uint16_t>(254));
        Duplicate(finite_max, static_cast<uint16_t>(0x7F7F));
        Duplicate(nan_code, static_cast<uint16_t>(255));
        Duplicate(nan_bf16, static_cast<uint16_t>(0x7FC0));
        const uint16_t repeat = static_cast<uint16_t>(
            (total_groups + kB16ElementsPerRepeat - 1) /
            kB16ElementsPerRepeat);
        for (uint16_t index = 0; index < repeat; ++index) {
            const uint32_t offset =
                static_cast<uint32_t>(index) * kB16ElementsPerRepeat;
            const uint32_t remaining = total_groups - offset;
            uint32_t active_count = remaining < kB16ElementsPerRepeat ?
                remaining : kB16ElementsPerRepeat;
            uint32_t code_count = active_count;
            MaskReg group_mask = UpdateMask<uint16_t>(active_count);
            MaskReg code_mask = UpdateMask<uint8_t>(code_count);
            MicroAPI::DataCopy(maximum, maxima + offset);
            ShiftRights(exponent, maximum, static_cast<int16_t>(7), group_mask);
            And(mantissa, maximum, mantissa_mask, group_mask);
            // 448=1.75*2^8。由 BF16 amax 的指数/尾数精确求
            // ceil_pow2(amax/448)。
            Sub(code, exponent, eight, group_mask);
            Add(incremented, code, one, group_mask);
            Compare<uint16_t, CMPMODE::GT>(
                above_threshold, mantissa, threshold, group_mask);
            Select(code, incremented, code, above_threshold);
            Compare<uint16_t, CMPMODE::LT>(
                low_exponent, exponent, nine, group_mask);
            Select(code, one, code, low_exponent);
            Compare<uint16_t, CMPMODE::EQ>(
                is_zero, maximum, zero, group_mask);
            Select(code, zero_code, code, is_zero);
            Compare<uint16_t, CMPMODE::GT>(
                nonfinite, maximum, finite_max, group_mask);
            Select(code, nan_code, code, nonfinite);
            Sub(inv_bits, reciprocal_bias, code, group_mask);
            ShiftLefts(inv_bits, inv_bits, static_cast<int16_t>(7), group_mask);
            Select(inv_bits, nan_bf16, inv_bits, nonfinite);
            // inverse原位覆盖compact amax；scale code同样连续紧密写入。
            MicroAPI::DataCopy(maxima + offset, inv_bits, group_mask);
            Pack(packed_codes, code);
            MicroAPI::DataCopy(scale + offset, packed_codes, code_mask);
        }
    }

    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> even;
        RegTensor<bfloat16_t> odd;
        RegTensor<bfloat16_t> inv;
        RegTensor<float> even0;
        RegTensor<float> even1;
        RegTensor<float> odd0;
        RegTensor<float> odd1;
        RegTensor<float8_e4m3_t> q0;
        RegTensor<float8_e4m3_t> q1;
        RegTensor<float8_e4m3_t> q2;
        RegTensor<float8_e4m3_t> q3;
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all8 = CreateMask<uint8_t, MaskPattern::ALL>();
        const uint16_t repeat =
            static_cast<uint16_t>((element_count + kQuantElementsPerRepeat - 1) /
                                  kQuantElementsPerRepeat);
        for (uint16_t index = 0; index < repeat; ++index) {
            const uint32_t input_offset =
                static_cast<uint32_t>(index) * kQuantElementsPerRepeat;
            const uint32_t remaining = element_count - input_offset;
            uint32_t output_count = remaining < kQuantElementsPerRepeat ?
                remaining : kQuantElementsPerRepeat;
            MaskReg output_mask = UpdateMask<uint8_t>(output_count);
            MicroAPI::DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(
                even, odd, h + input_offset);
            MicroAPI::DataCopy<bfloat16_t, LoadDist::DIST_E2B_B16>(
                inv, inverse + static_cast<uint32_t>(index) *
                    kGroupsPerQuantRepeat);
            // 每轮连续处理256个BF16和对应8个inverse。每个inverse广播到
            // 一个GS32 data block，尾轮无效元素仅参与寄存器计算但不会写回。
            Mul(even, even, inv, all16);
            Mul(odd, odd, inv, all16);
            Cast<float, bfloat16_t, kBf16ToFloat0>(even0, even, all16);
            Cast<float, bfloat16_t, kBf16ToFloat1>(even1, even, all16);
            Cast<float, bfloat16_t, kBf16ToFloat0>(odd0, odd, all16);
            Cast<float, bfloat16_t, kBf16ToFloat1>(odd1, odd, all16);
            Cast<float8_e4m3_t, float, kFloatToFp8_0>(q0, even0, all32);
            Cast<float8_e4m3_t, float, kFloatToFp8_2>(q2, even1, all32);
            Cast<float8_e4m3_t, float, kFloatToFp8_1>(q1, odd0, all32);
            Cast<float8_e4m3_t, float, kFloatToFp8_3>(q3, odd1, all32);
            Or((RegTensor<uint8_t> &)q0, (RegTensor<uint8_t> &)q0,
               (RegTensor<uint8_t> &)q2, all8);
            Or((RegTensor<uint8_t> &)q1, (RegTensor<uint8_t> &)q1,
               (RegTensor<uint8_t> &)q3, all8);
            Or((RegTensor<uint8_t> &)q0, (RegTensor<uint8_t> &)q0,
               (RegTensor<uint8_t> &)q1, all8);
            MicroAPI::DataCopy<uint8_t, StoreDist::DIST_NORM_B8>(
                output + input_offset, (RegTensor<uint8_t> &)q0, output_mask);
        }
    }
}
#endif // __DAV_C310_VEC__
} // namespace MixedW2W4Post
#endif // MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_SWIGLU_QUANT_COMMON_H
