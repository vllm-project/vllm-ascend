// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "op_kernel/mxfp4_fwht_simd_out_tiling_data.h"

#include "../../aclnn_torch_adapter/op_api_common.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include <limits>

namespace vllm_ascend::mxfp4_simd {

inline void mxfp4_fwht_simd_out(const at::Tensor& value, const at::Tensor& signs, bool inverse, const at::Tensor& out) {
  TORCH_CHECK(
      value.scalar_type() == at::kBFloat16 && value.dim() >= 1 && value.size(-1) > 0 && value.size(-1) % HEAD_SIZE == 0,
      "SIMD Hadamard expects BF16 heads of width 256");
  TORCH_CHECK(signs.scalar_type() == at::kFloat && signs.dim() == 1 && signs.numel() == HEAD_SIZE &&
                  signs.is_contiguous() && signs.device() == value.device(),
              "SIMD Hadamard expects contiguous FP32 signs on the input NPU");
  TORCH_CHECK(out.device() == value.device() && out.scalar_type() == value.scalar_type() &&
                  out.sizes() == value.sizes() && out.is_contiguous(),
              "SIMD Hadamard output must be contiguous and match the input "
              "shape, dtype and device");
  const int64_t rowCount = value.numel() / HEAD_SIZE;
  TORCH_CHECK(rowCount <= std::numeric_limits<uint32_t>::max(), "SIMD Hadamard row count exceeds kernel range");
  if (rowCount == 0) {
    return;
  }

  const c10_npu::NPUGuard guard(value.device());
  auto input = value.contiguous();
  // A contiguous slice can start in the middle of a DMA block.
  constexpr uintptr_t dma_alignment = 32;
  if (reinterpret_cast<uintptr_t>(input.data_ptr()) % dma_alignment != 0) {
    input = input.clone();
  }
  // Exact aliasing is safe: the device kernel loads each tile and only
  // overwrites those same rows. Reject shifted or overlapping output views.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % dma_alignment == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % dma_alignment == 0 &&
                  reinterpret_cast<uintptr_t>(signs.data_ptr()) % dma_alignment == 0,
              "SIMD Hadamard requires 32-byte aligned input, signs and output");
  at::assert_no_partial_overlap(out, input);
  at::assert_no_overlap(out, signs);
  const auto input_rows = input.view({rowCount, HEAD_SIZE});
  const auto output_rows = out.view({rowCount, HEAD_SIZE});
  EXEC_NPU_CMD(aclnnMxfp4FwhtSimdOut, input_rows, signs, inverse, output_rows);
}
}  // namespace vllm_ascend::mxfp4_simd
