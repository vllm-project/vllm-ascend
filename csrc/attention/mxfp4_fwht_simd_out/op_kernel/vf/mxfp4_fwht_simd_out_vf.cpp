// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "../mxfp4_fwht_simd_out_tiling_data.h"

#include "kernel_operator.h"

namespace vllm_ascend::mxfp4_simd::vf {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint32_t kWidth = HEAD_SIZE;
constexpr uint32_t kFloatLanes = 64;

constexpr float kNormalization = 1.0f / 16.0f;
constexpr CastTrait kWiden = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kRound = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void LoadBf16(RegTensor<float>& dst, __ubuf__ bfloat16_t* src, MaskReg mask) {
  RegTensor<bfloat16_t> raw;
  LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, src);
  AscendC::Reg::Cast<float, bfloat16_t, kWiden>(dst, raw, mask);
}

__simd_callee__ inline void Butterfly(RegTensor<float>& x0, RegTensor<float>& x1, RegTensor<float>& x2,
                                      RegTensor<float>& x3, MaskReg mask) {
  // As in fast_hadamard_a5, split the current row into evens and odds,
  // then concatenate the sums and differences. A D256 FP32 row fits in
  // four vector registers, so the stage-to-stage permutation stays there.
  RegTensor<float> even0, odd0, even1, odd1;
  DeInterleave(even0, odd0, x0, x1);
  DeInterleave(even1, odd1, x2, x3);
  Add(x0, even0, odd0, mask);
  Add(x1, even1, odd1, mask);
  Sub(x2, even0, odd0, mask);
  Sub(x3, even1, odd1, mask);
}

template <bool Inverse>
__simd_vf__ inline void RotateTileVf(__ubuf__ bfloat16_t* input, __ubuf__ float* signs, __ubuf__ bfloat16_t* output,
                                     uint16_t rows) {
  MaskReg fp32Mask = CreateMask<float>();
  RegTensor<float> s0, s1, s2, s3;
  LoadAlign(s0, signs);
  LoadAlign(s1, signs + kFloatLanes);
  LoadAlign(s2, signs + 2 * kFloatLanes);
  LoadAlign(s3, signs + 3 * kFloatLanes);
  for (uint16_t row = 0; row < rows; ++row) {
    auto* src = input + row * kWidth;
    RegTensor<float> x0, x1, x2, x3;
    LoadBf16(x0, src, fp32Mask);
    LoadBf16(x1, src + kFloatLanes, fp32Mask);
    LoadBf16(x2, src + 2 * kFloatLanes, fp32Mask);
    LoadBf16(x3, src + 3 * kFloatLanes, fp32Mask);
    if constexpr (!Inverse) {
      Mul(x0, x0, s0, fp32Mask);
      Mul(x1, x1, s1, fp32Mask);
      Mul(x2, x2, s2, fp32Mask);
      Mul(x3, x3, s3, fp32Mask);
    }
#pragma unroll
    for (uint16_t stage = 0; stage < 8; ++stage) {
      Butterfly(x0, x1, x2, x3, fp32Mask);
    }
    Muls(x0, x0, kNormalization, fp32Mask);
    Muls(x1, x1, kNormalization, fp32Mask);
    Muls(x2, x2, kNormalization, fp32Mask);
    Muls(x3, x3, kNormalization, fp32Mask);
    if constexpr (Inverse) {
      Mul(x0, x0, s0, fp32Mask);
      Mul(x1, x1, s1, fp32Mask);
      Mul(x2, x2, s2, fp32Mask);
      Mul(x3, x3, s3, fp32Mask);
    }

    RegTensor<bfloat16_t> b0, b1, b2, b3;
    AscendC::Reg::Cast<bfloat16_t, float, kRound>(b0, x0, fp32Mask);
    AscendC::Reg::Cast<bfloat16_t, float, kRound>(b1, x1, fp32Mask);
    AscendC::Reg::Cast<bfloat16_t, float, kRound>(b2, x2, fp32Mask);
    AscendC::Reg::Cast<bfloat16_t, float, kRound>(b3, x3, fp32Mask);
    auto* dst = output + row * kWidth;
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, b0, fp32Mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + kFloatLanes, b1, fp32Mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + 2 * kFloatLanes, b2, fp32Mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + 3 * kFloatLanes, b3, fp32Mask);
  }
}

}  // namespace vllm_ascend::mxfp4_simd::vf
