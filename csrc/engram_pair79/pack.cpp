// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>

#include "pack.h"

namespace engram_pair79 {
void Pack(const at::Tensor& codes, const at::Tensor& scales, at::Tensor output) {
  TORCH_CHECK(codes.device().is_cpu() && scales.device().is_cpu() && output.device().is_cpu() &&
                  codes.is_contiguous() && scales.is_contiguous() && output.is_contiguous(),
              "pair79 packing requires contiguous CPU tensors");
  TORCH_CHECK(codes.dim() == 2 && codes.size(1) == kWidth && codes.scalar_type() == at::kChar,
              "pair79 requires 256 INT8 codes per row");
  const auto rows = codes.size(0);
  TORCH_CHECK(scales.sizes() == at::IntArrayRef({rows, kGroups}) && scales.scalar_type() == at::kByte,
              "pair79 requires eight raw E8M0 bytes per row");
  TORCH_CHECK(output.sizes() == at::IntArrayRef({rows, kRowBytes}) && output.scalar_type() == at::kByte,
              "pair79 output must have 224 bytes per row");
  at::assert_no_overlap(codes, output);
  at::assert_no_overlap(scales, output);
  const int invalid = PackRows(codes.data_ptr<int8_t>(), scales.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(), rows);
  TORCH_CHECK(!(invalid & kInvalidCode), "Engram code outside the pair79 alphabet");
  TORCH_CHECK(!(invalid & kInvalidScale), "pair79 requires E8M0 exponents in [113, 136]");
}
}  // namespace engram_pair79

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("engram_pair79_pack(Tensor codes, Tensor scales, Tensor(a!) output) -> ()");
  ops.impl("engram_pair79_pack", c10::DispatchKey::CPU, &engram_pair79::Pack);
}
