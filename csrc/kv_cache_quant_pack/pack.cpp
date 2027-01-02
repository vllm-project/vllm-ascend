// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
// Only the private A2 launchers consume device addresses. All offsets are bytes.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>

extern "C" int launch_mxfp4_quant_g16(void*, uint8_t* const*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" int launch_mxfp8_quant_g32(void*, uint8_t* const*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" int launch_mxfp4_quant_g16_table(void*, uint64_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" int launch_mxfp4_requant_g32(void*, uint64_t*, uint8_t*, uint32_t, uint32_t);

namespace {
using Offsets = at::IntArrayRef;
constexpr char kFp4G16[] = "mxfp4_g16_bf16";
constexpr char kFp8G32[] = "mxfp8_g32_bf16";
constexpr char kFp4G32[] = "mxfp4_g32_e8m0";
constexpr int kDirect = 8;
constexpr int kTableMin = 32;
constexpr int64_t kMaxBytes = std::numeric_limits<uint32_t>::max();

bool full_page(bool is_g16, int64_t rows) { return rows == 128 || (is_g16 && rows == 64); }

int64_t packed_bytes(const at::Tensor& src, const std::string& layout, Offsets data, Offsets rows, Offsets scales) {
  TORCH_CHECK(src.dtype() == at::kByte && src.dim() == 1 && src.is_contiguous(),
              "expected a flat contiguous byte tensor");
  const bool requantize = layout == kFp4G32;
  TORCH_CHECK(requantize || layout == kFp8G32 || layout == kFp4G16, "unsupported KV cache layout: ", layout);
  TORCH_CHECK(!rows.empty() && rows.size() == data.size() && scales.size() == (requantize ? rows.size() : 0),
              "invalid descriptor lengths");
  const int64_t width = requantize ? 68 : layout == kFp8G32 ? 544 : 320;
  const int64_t alignment = requantize ? 2 : 32;
  // Meta can receive a symbolic storage extent. Preserve bounds checks as guards.
  const auto length = src.sym_numel();
  const auto start = src.sym_storage_offset();
  const bool is_g16 = layout == kFp4G16;
  int64_t total = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    const int64_t n = rows[i];
    TORCH_CHECK(0 < n && n <= 128, "invalid rows at page ", i);
    TORCH_CHECK(data[i] >= 0 && data[i] <= length - n * (requantize ? 128 : 1024), "data extent at page ", i);
    // A cropped BF16 span may start between DMA blocks. It is copied below.
    if (requantize || full_page(is_g16, n)) {
      TORCH_CHECK((start % alignment + data[i] % alignment) % alignment == 0, "data alignment at page ", i);
    }
    if (requantize) {
      TORCH_CHECK(scales[i] >= 0 && scales[i] <= length - n * 2, "scale extent at page ", i);
      TORCH_CHECK((start % 2 + scales[i] % 2) % 2 == 0, "scale alignment at page ", i);
    }
    TORCH_CHECK(total <= kMaxBytes - n * width, "packed tensor exceeds launch capacity");
    total += n * width;
  }
  return total;
}

at::Tensor meta(const at::Tensor& src, const std::string& layout, Offsets data, Offsets rows, Offsets scales) {
  return at::empty({packed_bytes(src, layout, data, rows, scales)}, src.options());
}

at::Tensor table_buffer(int64_t words) {
  return at::empty({words}, at::TensorOptions().device(at::kCPU).dtype(at::kLong).pinned_memory(true));
}

at::Tensor pack(const at::Tensor& src, const std::string& layout, Offsets data, Offsets rows, Offsets scales) {
  const int64_t total = packed_bytes(src, layout, data, rows, scales);
  const c10_npu::OptionalNPUGuard guard(src.device());
  auto* base = src.data_ptr<uint8_t>();
  TORCH_CHECK(reinterpret_cast<uintptr_t>(base) % (layout == kFp4G32 ? 2 : 32) ==
                  src.storage_offset() % (layout == kFp4G32 ? 2 : 32),
              "unaligned source allocation");
  auto output = at::empty({total}, src.options());
  auto* dst = output.data_ptr<uint8_t>();
  // Device temporaries are allocated and consumed on the same stream. The
  // pinned allocator tracks the H2D copy of each descriptor table.
  const auto stream = c10_npu::getCurrentNPUStream(src.device().index());
  if (layout == kFp4G32) {
    auto host = table_buffer(4 * rows.size());
    auto* desc = host.data_ptr<int64_t>();
    int64_t offset = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      desc[i * 4] = reinterpret_cast<intptr_t>(base + data[i]);
      desc[i * 4 + 1] = reinterpret_cast<intptr_t>(base + scales[i]);
      desc[i * 4 + 2] = offset;
      desc[i * 4 + 3] = rows[i];
      offset += rows[i] * 68;
    }
    auto table = host.to(src.device(), at::kLong, true);
    // Resolve the native handle after scheduling each descriptor upload.
    const int rc = launch_mxfp4_requant_g32(stream.stream(), reinterpret_cast<uint64_t*>(table.data_ptr()), dst,
                                            rows.size(), *std::max_element(rows.begin(), rows.end()));
    TORCH_CHECK(rc == 0, "MXFP4 G32 launch rejected");
    return output;
  }
  const bool is_g16 = layout == kFp4G16;
  const int64_t width = is_g16 ? 320 : 544;
  const auto direct = is_g16 ? launch_mxfp4_quant_g16 : launch_mxfp8_quant_g32;
  for (size_t first = 0; first < rows.size();) {
    const auto n = rows[first];
    size_t last = first + 1;
    if (full_page(is_g16, n)) {
      while (last < rows.size() && rows[last] == n) ++last;
    }
    if (is_g16 && last - first >= kTableMin) {
      auto host = table_buffer(last - first);
      auto* desc = host.data_ptr<int64_t>();
      for (size_t j = first; j < last; ++j) desc[j - first] = reinterpret_cast<intptr_t>(base + data[j]);
      auto table = host.to(src.device(), at::kLong, true);
      const int rc = launch_mxfp4_quant_g16_table(stream.stream(), reinterpret_cast<uint64_t*>(table.data_ptr()), dst,
                                                  last - first, n, (last - first) * n * width);
      TORCH_CHECK(rc == 0, "MXFP4 G16 table launch rejected");
      dst += (last - first) * n * width;
    } else {
      for (size_t j = first; j < last; j += kDirect) {
        const auto count = std::min<size_t>(kDirect, last - j);
        std::array<uint8_t*, kDirect> ptrs{};
        for (size_t k = 0; k < count; ++k) ptrs[k] = base + data[j + k];
        at::Tensor aligned;
        if (reinterpret_cast<uintptr_t>(ptrs[0]) % 32 != 0) {
          // A short page is always launched alone. Copy just its valid rows.
          TORCH_INTERNAL_ASSERT(count == 1 && !full_page(is_g16, n));
          aligned = src.narrow(0, data[j], n * 1024).clone();
          ptrs[0] = aligned.data_ptr<uint8_t>();
        }
        const int rc = direct(stream.stream(), ptrs.data(), dst, count, n, count * n * width);
        TORCH_CHECK(rc == 0, "direct launch rejected");
        dst += count * n * width;
      }
    }
    first = last;
  }
  return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "quantize_and_pack_kv_cache(Tensor src, *, str layout, int[] offsets, int[] rows, "
      "int[] scale_offsets=[]) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) { m.impl("quantize_and_pack_kv_cache", TORCH_FN(pack)); }
TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) { m.impl("quantize_and_pack_kv_cache", TORCH_FN(meta)); }
