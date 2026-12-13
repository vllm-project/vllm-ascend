// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "../mxfp4_fwht_qkv_cube_cache_common_arch35.h"

namespace vllm_ascend::mxfp4::vf {
using namespace AscendC::Reg;

constexpr uint32_t kFloatLanes = 64;
constexpr CastTrait kE2M1 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void PackE2M1(__ubuf__ int8_t* output, RegTensor<bfloat16_t>& value,
                                     RegTensor<bfloat16_t>& reciprocal, MaskReg mask) {
  RegTensor<fp4x2_e2m1_t> packed;
  Mul(value, value, reciprocal, mask);
  AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kE2M1>(packed, value, mask);
  StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(output, reinterpret_cast<RegTensor<int8_t>&>(packed), mask);
}

template <bool PadScalePairs = false>
__simd_callee__ inline void QuantizeQK(__ubuf__ int8_t* output, __ubuf__ uint16_t* scales, RegTensor<bfloat16_t>& lo,
                                       RegTensor<bfloat16_t>& hi, MaskReg mask) {
  constexpr int16_t kMantissaBits = 7;
  constexpr uint16_t kExponentBias = 127;
  constexpr uint16_t kMagnitudeBits = 0x7fff;
  constexpr uint16_t kInfinityBits = 0x7f80;
  // BF16 bits of 7.25 * 2^-126. Below this, CANN skips the carry for FP32 exponent zero.
  constexpr uint16_t kMinNormalAmaxBits = 0x01e8;
  constexpr uint16_t kNonFiniteScale = 0xff;
  // The Cube Q/K epilogue requires block_size=32, scale_alg=2 and dst_type_max=7.25.
  // 7.25 = 2^2 * (1 + 104 / 128). For a positive normal BF16 maximum,
  // ceil(log2(amax / 7.25)) increments the exponent iff the mantissa > 104.
  constexpr uint16_t kCarryBias = 128 - 105;
  constexpr uint16_t kDivisorExponent = 2;
  constexpr uint16_t kGroupsPerVector = 128 / kGroupSize;
  constexpr int16_t kGroupIndexShift = 5;

  RegTensor<uint16_t> even, odd, amax, magnitude;
  DeInterleave(even, odd, reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi));
  Duplicate(magnitude, kMagnitudeBits);
  And(even, even, magnitude, mask);
  And(odd, odd, magnitude, mask);
  Max(even, even, odd, mask);
  // After deinterleaving, one 32-byte block holds the paired maxima of
  // exactly 32 original values. The 8 resulting maxima occupy lanes 0..7.
  ReduceDataBlock<ReduceType::MAX>(amax, even, mask);

  MaskReg scaleMask = CreateMask<uint16_t, MaskPattern::VL8>();
  RegTensor<uint16_t> exponents, exponentFloor, reciprocal;
  Duplicate(exponentFloor, kDivisorExponent);
  Adds(exponents, amax, kCarryBias, scaleMask);
  ShiftRights(exponents, exponents, kMantissaBits, scaleMask);
  Max(exponents, exponents, exponentFloor, scaleMask);
  Sub(exponents, exponents, exponentFloor, scaleMask);
  // CANN produces E8M0 0xff and an all-zero FP4 group for any Inf or NaN.
  MaskReg nonFinite;
  CompareScalar<uint16_t, CMPMODE::GE>(nonFinite, amax, kInfinityBits, scaleMask);
  RegTensor<uint16_t> nonFiniteScale, zero;
  Duplicate(nonFiniteScale, kNonFiniteScale);
  Duplicate(zero, static_cast<uint16_t>(0));
  MaskReg underflow;
  CompareScalar<uint16_t, CMPMODE::LT>(underflow, amax, kMinNormalAmaxBits, scaleMask);
  Select(exponents, zero, exponents, underflow);
  Select(exponents, nonFiniteScale, exponents, nonFinite);
  if constexpr (PadScalePairs) {
    // One aligned UB block per pair for the strided PA_NZ copy.
    auto pairMask = CreateMask<uint16_t, MaskPattern::VL2>();
    for (uint16_t pair = 0; pair < kScalePairs; ++pair) {
      RegTensor<uint16_t> index, packedPair;
      Arange(reinterpret_cast<RegTensor<int16_t>&>(index), static_cast<int16_t>(pair * kScalePairBytes));
      Gather(packedPair, exponents, index);
      StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(scales + pair * (kPaddedScaleBytes / sizeof(uint16_t)), packedPair,
                                                     pairMask);
    }
  } else {
    StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(scales, exponents, scaleMask);
  }
  Duplicate(reciprocal, static_cast<uint16_t>(2 * kExponentBias));
  Sub(reciprocal, reciprocal, exponents, scaleMask);
  ShiftLefts(reciprocal, reciprocal, kMantissaBits, scaleMask);
  Select(reciprocal, zero, reciprocal, nonFinite);

  RegTensor<uint16_t> index, scaleLo, scaleHi;
  Arange(reinterpret_cast<RegTensor<int16_t>&>(index), int16_t{0});
  ShiftRights(index, index, kGroupIndexShift, mask);
  Gather(scaleLo, reciprocal, index);
  Adds(index, index, kGroupsPerVector, mask);
  Gather(scaleHi, reciprocal, index);
  // Finite BF16 maxima give scales <= 253, so only invalid groups have a
  // zero reciprocal. Clear their values too, since Inf * 0 would be NaN.
  MaskReg zeroLo, zeroHi;
  CompareScalar<uint16_t, CMPMODE::EQ>(zeroLo, scaleLo, static_cast<uint16_t>(0), mask);
  CompareScalar<uint16_t, CMPMODE::EQ>(zeroHi, scaleHi, static_cast<uint16_t>(0), mask);
  auto& bitsLo = reinterpret_cast<RegTensor<uint16_t>&>(lo);
  auto& bitsHi = reinterpret_cast<RegTensor<uint16_t>&>(hi);
  Select(bitsLo, zero, bitsLo, zeroLo);
  Select(bitsHi, zero, bitsHi, zeroHi);
  PackE2M1(output, lo, reinterpret_cast<RegTensor<bfloat16_t>&>(scaleLo), mask);
  PackE2M1(output + kFloatLanes, hi, reinterpret_cast<RegTensor<bfloat16_t>&>(scaleHi), mask);
}

__simd_vf__ inline void DuplicateVScalesVf(__ubuf__ uint8_t* destination, __ubuf__ uint8_t* input, uint32_t heads) {
  auto mask = CreateMask<uint8_t>();
  for (uint32_t head = 0; head < heads; ++head) {
    RegTensor<uint8_t> values, lo, hi;
    LoadAlign(values, input + head * kWidth);
    Interleave(lo, hi, values, values);
    StoreAlign(destination + head * kWidth * kScalePairBytes, lo, mask);
    StoreAlign(destination + head * kWidth * kScalePairBytes + kWidth, hi, mask);
  }
}

template <bool StaticV, bool PadScalePairs>
__simd_vf__ inline void QuantizeRowsVf(__ubuf__ bfloat16_t* input, __ubuf__ int8_t* output, __ubuf__ uint8_t* scales,
                                       __ubuf__ bfloat16_t* reciprocal, uint16_t rows, uint32_t firstHead,
                                       uint32_t kvHeads) {
  MaskReg mask = CreateMask<bfloat16_t>();
  uint32_t head = firstHead;
  for (uint16_t row = 0; row < rows; ++row) {
    RegTensor<bfloat16_t> lo, hi;
    LoadAlign(lo, input + row * kWidth);
    LoadAlign(hi, input + row * kWidth + kWidth / 2);
    auto* dst = output + row * kPackedWidth;
    if constexpr (StaticV) {
      RegTensor<bfloat16_t> reciprocalLo, reciprocalHi;
      auto* scale = reciprocal + head * kWidth;
      ++head;
      head = head == kvHeads ? 0 : head;
      LoadAlign(reciprocalLo, scale);
      LoadAlign(reciprocalHi, scale + kWidth / 2);
      PackE2M1(dst, lo, reciprocalLo, mask);
      PackE2M1(dst + kFloatLanes, hi, reciprocalHi, mask);
    } else {
      constexpr uint32_t scaleStride = PadScalePairs ? kScaleBankBytes : kPaddedScaleBytes;
      auto* scale = reinterpret_cast<__ubuf__ uint16_t*>(scales + row * scaleStride);
      QuantizeQK<PadScalePairs>(dst, scale, lo, hi, mask);
    }
  }
}

}  // namespace vllm_ascend::mxfp4::vf
