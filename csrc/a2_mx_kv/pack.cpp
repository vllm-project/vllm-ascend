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

extern "C" int a2_kv_pack_long(void*, uint8_t* const*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" int a2_kv_pack_swa(void*, uint8_t* const*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" int a2_kv_pack_long_table(void*, uint64_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" int a2_kv_pack_index(void*, uint64_t*, uint8_t*, uint32_t, uint32_t);

namespace {
using Offsets = at::IntArrayRef;
constexpr int kDirect = 8;
constexpr int kTableMin = 32;
constexpr int64_t kMaxBytes = std::numeric_limits<uint32_t>::max();

bool full_page(bool is_long, int64_t rows) { return rows == 128 || (is_long && rows == 64); }

int64_t packed_bytes(const at::Tensor& src, const std::string& kind, Offsets data, Offsets rows, Offsets scales) {
  TORCH_CHECK(src.dtype() == at::kByte && src.dim() == 1 && src.is_contiguous(),
              "expected a flat contiguous byte tensor");
  const bool index = kind == "index";
  TORCH_CHECK(index || kind == "swa" || kind == "long", "unknown A2 pack role");
  TORCH_CHECK(!rows.empty() && rows.size() == data.size() && scales.size() == (index ? rows.size() : 0),
              "invalid descriptor lengths");
  const int64_t width = index ? 68 : kind == "swa" ? 544 : 320;
  const int64_t alignment = index ? 2 : 32;
  // Meta can receive a symbolic storage extent. Preserve bounds checks as guards.
  const auto length = src.sym_numel();
  const auto start = src.sym_storage_offset();
  int64_t total = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    const int64_t n = rows[i];
    TORCH_CHECK(0 < n && n <= 128, "invalid rows at page ", i);
    TORCH_CHECK(data[i] >= 0 && data[i] <= length - n * (index ? 128 : 1024), "data extent at page ", i);
    // A cropped BF16 span may start between DMA blocks. It is copied below.
    if (index || full_page(kind == "long", n)) {
      TORCH_CHECK((start % alignment + data[i] % alignment) % alignment == 0, "data alignment at page ", i);
    }
    if (index) {
      TORCH_CHECK(scales[i] >= 0 && scales[i] <= length - n * 2, "scale extent at page ", i);
      TORCH_CHECK((start % 2 + scales[i] % 2) % 2 == 0, "scale alignment at page ", i);
    }
    TORCH_CHECK(total <= kMaxBytes - n * width, "packed tensor exceeds launch capacity");
    total += n * width;
  }
  return total;
}

at::Tensor meta(const at::Tensor& src, const std::string& kind, Offsets data, Offsets rows, Offsets scales) {
  return at::empty({packed_bytes(src, kind, data, rows, scales)}, src.options());
}

at::Tensor table_buffer(int64_t words) {
  return at::empty({words}, at::TensorOptions().device(at::kCPU).dtype(at::kLong).pinned_memory(true));
}

at::Tensor pack(const at::Tensor& src, const std::string& kind, Offsets data, Offsets rows, Offsets scales) {
  const int64_t total = packed_bytes(src, kind, data, rows, scales);
  const c10_npu::OptionalNPUGuard guard(src.device());
  auto* base = src.data_ptr<uint8_t>();
  TORCH_CHECK(reinterpret_cast<uintptr_t>(base) % (kind == "index" ? 2 : 32) ==
                  src.storage_offset() % (kind == "index" ? 2 : 32),
              "unaligned source allocation");
  auto output = at::empty({total}, src.options());
  auto* dst = output.data_ptr<uint8_t>();
  // Device temporaries are allocated and consumed on the same stream. The
  // pinned allocator tracks the H2D copy of each descriptor table.
  const auto stream = c10_npu::getCurrentNPUStream(src.device().index());
  if (kind == "index") {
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
    const int rc = a2_kv_pack_index(stream.stream(), reinterpret_cast<uint64_t*>(table.data_ptr()), dst, rows.size(),
                                    *std::max_element(rows.begin(), rows.end()));
    TORCH_CHECK(rc == 0, "index launch rejected");
    return output;
  }
  const bool is_long = kind == "long";
  const int64_t width = is_long ? 320 : 544;
  const auto direct = is_long ? a2_kv_pack_long : a2_kv_pack_swa;
  for (size_t first = 0; first < rows.size();) {
    const auto n = rows[first];
    size_t last = first + 1;
    if (full_page(is_long, n)) {
      while (last < rows.size() && rows[last] == n) ++last;
    }
    if (is_long && last - first >= kTableMin) {
      auto host = table_buffer(last - first);
      auto* desc = host.data_ptr<int64_t>();
      for (size_t j = first; j < last; ++j) desc[j - first] = reinterpret_cast<intptr_t>(base + data[j]);
      auto table = host.to(src.device(), at::kLong, true);
      const int rc = a2_kv_pack_long_table(stream.stream(), reinterpret_cast<uint64_t*>(table.data_ptr()), dst,
                                           last - first, n, (last - first) * n * width);
      TORCH_CHECK(rc == 0, "Long table launch rejected");
      dst += (last - first) * n * width;
    } else {
      for (size_t j = first; j < last; j += kDirect) {
        const auto count = std::min<size_t>(kDirect, last - j);
        std::array<uint8_t*, kDirect> ptrs{};
        for (size_t k = 0; k < count; ++k) ptrs[k] = base + data[j + k];
        at::Tensor aligned;
        if (reinterpret_cast<uintptr_t>(ptrs[0]) % 32 != 0) {
          // A short page is always launched alone. Copy just its valid rows.
          TORCH_INTERNAL_ASSERT(count == 1 && !full_page(is_long, n));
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
  m.def("a2_mx_kv_pack(Tensor src, str kind, int[] offsets, int[] rows, int[] scale_offsets) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) { m.impl("a2_mx_kv_pack", TORCH_FN(pack)); }
TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) { m.impl("a2_mx_kv_pack", TORCH_FN(meta)); }
