// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "pack.h"

namespace engram_pair79 {
void Launch(void* stream, uint8_t* chunks, uint8_t* lut, uint8_t* ids, uint8_t* output, int count, int64_t start,
            int64_t end, int stride, int first, int heads, int idBytes, int cores);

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

void Lookup(const at::Tensor& chunks, const at::Tensor& lut, const at::Tensor& ids, at::Tensor output, int64_t start,
            int64_t end, int64_t first, int64_t heads, int64_t chunkRows, int64_t cores) {
  TORCH_CHECK(ids.device().type() == c10::DeviceType::PrivateUse1 && chunks.device() == ids.device() &&
                  lut.device() == ids.device() && output.device() == ids.device(),
              "pair79 tensors must share an NPU");
  TORCH_CHECK(start >= 0 && start < end && chunkRows == (1LL << 22) && chunks.dim() == 1 &&
                  chunks.numel() == 1 + (end - start - 1) / chunkRows && chunks.is_contiguous() &&
                  chunks.scalar_type() == at::kLong,
              "Invalid pair79 registered host chunks");
  TORCH_CHECK(lut.is_contiguous() && lut.scalar_type() == at::kHalf && lut.numel() == 6248 * 2,
              "Expected the padded pair79 FP16 dictionary");
  TORCH_CHECK(ids.dim() == 2 && (ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt) &&
                  ids.stride(1) == 1 && ids.stride(0) >= ids.size(1) && first >= 0 && heads > 0 &&
                  first <= ids.size(1) - heads,
              "Invalid pair79 IDs or head slice");
  const auto tokens = ids.size(0);
  TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.is_contiguous() &&
                  output.sizes() == at::IntArrayRef({tokens, heads, kWidth}),
              "Invalid pair79 BF16 output");
  if (tokens == 0) return;
  TORCH_CHECK(cores > 0 && cores <= INT_MAX / 8 && tokens <= INT_MAX / ids.stride(0),
              "pair79 index or core count exceeds the kernel range");
  const c10_npu::NPUGuard guard(ids.device());
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto* p = static_cast<uint8_t*>(chunks.data_ptr());
  auto* dictionary = static_cast<uint8_t*>(lut.data_ptr());
  auto* indices = static_cast<uint8_t*>(ids.data_ptr());
  auto* out = static_cast<uint8_t*>(output.data_ptr());
  const int count = tokens * heads;
  const int stride = ids.stride(0);
  const int idBytes = ids.element_size();
  at_npu::native::OpCommand cmd;
  cmd.Name("engram_pair79_lookup");
  cmd.SetCustomHandler([=]() -> int {
    Launch(stream, p, dictionary, indices, out, count, start, end, stride, first, heads, idBytes, cores);
    return 0;
  });
  cmd.Run();
}
}  // namespace engram_pair79

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("engram_pair79_pack(Tensor codes, Tensor scales, Tensor(a!) output) -> ()");
  ops.impl("engram_pair79_pack", c10::DispatchKey::CPU, &engram_pair79::Pack);
  ops.def(
      "engram_pair79_lookup(Tensor chunks, Tensor lut, Tensor ids, Tensor(a!) output, "
      "int start, int end, int first, int heads, int chunk_rows, int cores) -> ()");
  ops.impl("engram_pair79_lookup", c10::DispatchKey::PrivateUse1, &engram_pair79::Lookup);
}
