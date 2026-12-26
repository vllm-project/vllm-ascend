// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "kernel_operator.h"

namespace AscendC {

// Arch 22 uses UB vector instructions instead of the A5 register API. Scratch
// is reused per head; no transpose or intermediate BF16 activation is stored.
template <bool kIsSilu, bool kWeightFp32>
__aicore__ inline void ComputeGatedRmsNorm128A3(const LocalTensor<bfloat16_t>& x, const LocalTensor<bfloat16_t>& gate,
                                                const LocalTensor<bfloat16_t>& weight,
                                                const LocalTensor<bfloat16_t>& output,
                                                const LocalTensor<float>& scratch, int32_t rows, float eps) {
  constexpr uint32_t dim = 128;
  auto xFp32 = scratch;
  auto gateFp32 = scratch[dim];
  auto weightFp32 = weight.ReinterpretCast<float>();
  auto temp = scratch[3 * dim];
  auto sum = scratch[4 * dim];
  auto one = scratch[5 * dim];
  if constexpr (!kWeightFp32) {
    weightFp32 = scratch[2 * dim];
    Cast(weightFp32, weight, RoundMode::CAST_NONE, dim);
  }
  Duplicate(sum, 0.0f, 8);
  Duplicate(one, 1.0f, dim);
  PipeBarrier<PIPE_V>();

  for (int32_t row = 0; row < rows; ++row) {
    const int32_t offset = row * dim;
    Cast(xFp32, x[offset], RoundMode::CAST_NONE, dim);
    Cast(gateFp32, gate[offset], RoundMode::CAST_NONE, dim);
    PipeBarrier<PIPE_V>();
    Mul(temp, xFp32, xFp32, dim);
    PipeBarrier<PIPE_V>();
    Add(temp, temp, temp[64], 64);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, temp, 64, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    // Brcb broadcasts sum[0] into the first FP32 block (8 elements).
    // The repeat form below reuses that block across both 64-lane repeats.
    Brcb(temp, sum, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Muls(temp, temp, 1.0f / dim, 8);
    PipeBarrier<PIPE_V>();
    Adds(temp, temp, eps, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(temp, temp, 8);
    PipeBarrier<PIPE_V>();
    Div(temp, one, temp, 8);
    PipeBarrier<PIPE_V>();
    Mul(xFp32, xFp32, temp, 64, 2, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Mul(xFp32, xFp32, weightFp32, dim);

    Muls(sum, gateFp32, -1.0f, dim);
    PipeBarrier<PIPE_V>();
    Exp(sum, sum, dim);
    PipeBarrier<PIPE_V>();
    Adds(sum, sum, 1.0f, dim);
    PipeBarrier<PIPE_V>();
    if constexpr (kIsSilu) {
      Div(gateFp32, gateFp32, sum, dim);
    } else {
      Div(gateFp32, one, sum, dim);
    }
    PipeBarrier<PIPE_V>();
    Mul(xFp32, xFp32, gateFp32, dim);
    PipeBarrier<PIPE_V>();
    Cast(output[offset], xFp32, RoundMode::CAST_RINT, dim);
    PipeBarrier<PIPE_V>();
  }
}

}  // namespace AscendC
