// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "op_kernel/mxfp4_fwht_qkv_cube_cache_tiling_data.h"

#include "../../aclnn_torch_adapter/op_api_common.h"

#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include <array>
#include <limits>
#include <tuple>

namespace vllm_ascend::mxfp4 {

inline CacheLayout parse_cache_layout(c10::string_view layout) {
  if (layout == "PA_NZ") {
    return CacheLayout::PA_NZ;
  }
  if (layout == "PA_BBND") {
    return CacheLayout::PA_BBND;
  }
  TORCH_CHECK(layout == "PA_BNBD", "Unsupported MXFP4 cache layout: ", layout);
  return CacheLayout::PA_BNBD;
}

inline std::tuple<at::Tensor, at::Tensor> make_qkv_cache_outputs(const at::Tensor& query, const at::Tensor& key,
                                                                 bool n2tgd) {
  const auto options = query.options().dtype(at::kByte);
  const auto tokens = query.sym_size(0);
  const auto q_heads = query.sym_size(1);
  const auto kv_heads = key.sym_size(1);
  const c10::SymInt packed_width(HEAD_SIZE / 2);
  const c10::SymInt scale_pairs(HEAD_SIZE / (2 * SCALE_GROUP_SIZE));
  const c10::SymInt pair_width(2);
  const c10::SymDimVector scales =
      n2tgd ? c10::SymDimVector{kv_heads, tokens, q_heads / kv_heads, scale_pairs, pair_width}
            : c10::SymDimVector{tokens, q_heads, scale_pairs, pair_width};
  return {
      at::empty_symint(c10::SymDimVector{tokens * q_heads * packed_width}, options)
          .view_symint(c10::SymDimVector{tokens, q_heads, packed_width}),
      at::empty_symint(c10::SymDimVector{tokens * q_heads * scale_pairs * pair_width}, options).view_symint(scales)};
}

inline constexpr int64_t cache_k_scale_fragment = 16;
inline constexpr int64_t cache_v_scale_fragment = 16;
inline constexpr int64_t cache_v_scale_group = 64;

inline void check_cache_view(const at::Tensor& view, at::IntArrayRef shape, int64_t pitch, at::Device device) {
  TORCH_CHECK(view.device() == device && view.scalar_type() == at::kByte && view.sizes() == shape,
              "MXFP4 direct cache write requires byte paged views on the input device");
  int64_t contiguous_stride = 1;
  for (int64_t dimension = view.dim() - 1; dimension > 0; --dimension) {
    TORCH_CHECK(view.stride(dimension) == contiguous_stride, "MXFP4 direct cache write requires page-contiguous views");
    contiguous_stride *= shape[dimension];
  }
  TORCH_CHECK(view.stride(0) == pitch && pitch >= contiguous_stride && pitch % CACHE_DMA_BYTES == 0 &&
                  reinterpret_cast<uintptr_t>(view.data_ptr()) % CACHE_DMA_BYTES == 0,
              "MXFP4 direct cache write requires a common, aligned page pitch");
}

template <size_t N>
inline void check_cache_overlap(const std::array<const at::Tensor*, N>& caches, int64_t pages, int64_t pitch) {
  struct PagePayload {
    uintptr_t base;
    uint64_t bytes;
  };
  std::array<PagePayload, N> payloads;
  for (size_t i = 0; i < caches.size(); ++i) {
    payloads[i] = {reinterpret_cast<uintptr_t>(caches[i]->data_ptr()),
                   static_cast<uint64_t>(caches[i]->numel() / pages)};
  }
  for (size_t i = 0; i < payloads.size(); ++i) {
    for (size_t j = i + 1; j < payloads.size(); ++j) {
      const bool i_first = payloads[i].base <= payloads[j].base;
      const auto& first = payloads[i_first ? i : j];
      const auto& second = payloads[i_first ? j : i];
      TORCH_CHECK(!cache_pages_overlap(second.base - first.base, pages, pitch, first.bytes, second.bytes),
                  "MXFP4 K, V, K-scale and V-scale cache page payloads must not overlap");
    }
  }
}

// A span keeps the original storage offset and passes a contiguous ND descriptor
// to ACLNN. The kernel writes only the owned section of each page.
inline at::Tensor cache_byte_span(const at::Tensor& cache) {
  const int64_t page_bytes = cache.numel() / cache.size(0);
  const int64_t span = (cache.size(0) - 1) * cache.stride(0) + page_bytes;
  return cache.as_strided({span}, {1});
}

inline void validate_qkv(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                         const at::Tensor& rotationT, const at::Tensor& reciprocal) {
  const auto device = query.device();
  for (const auto* tensor : {&query, &key, &value, &rotationT, &reciprocal}) {
    TORCH_CHECK(tensor->device() == device && tensor->scalar_type() == at::kBFloat16,
                "MXFP4 Cube rotation expects BF16 inputs on the same NPU");
  }
  TORCH_CHECK(query.dim() == 3 && query.size(2) == HEAD_SIZE && key.dim() == 3 && key.size(0) == query.size(0) &&
                  key.size(2) == HEAD_SIZE && value.sizes() == key.sizes(),
              "MXFP4 Cube rotation requires TND Q/K/V with equal token counts "
              "and head width 256");
  const auto q_heads = query.size(1);
  const auto kv_heads = key.size(1);
  TORCH_CHECK(kv_heads > 0 && q_heads > 0 && q_heads % kv_heads == 0 && kv_heads <= MAX_CUBE_KV_HEADS,
              "MXFP4 Cube rotation requires positive Q heads divisible by KV "
              "heads and at most ",
              MAX_CUBE_KV_HEADS, " KV heads per rank");
  TORCH_CHECK(rotationT.dim() == 2 && rotationT.size(0) == HEAD_SIZE && rotationT.size(1) == HEAD_SIZE &&
                  rotationT.is_contiguous() && reciprocal.numel() == kv_heads * HEAD_SIZE && reciprocal.is_contiguous(),
              "MXFP4 Cube rotation requires a contiguous transposed matrix and "
              "static V scales");
  constexpr auto max_rows = std::numeric_limits<uint32_t>::max();
  TORCH_CHECK(q_heads <= max_rows && query.size(0) <= max_rows / q_heads,
              "MXFP4 Cube rotation row count exceeds kernel range");
}

inline void check_v_scale_args(const c10::optional<at::Tensor>& vScales, const c10::optional<at::Tensor>& vScaleCache,
                               bool write_v_scale) {
  TORCH_CHECK(!write_v_scale || (vScales.has_value() && vScaleCache.has_value()),
              "write_v_scale=True requires v_scales and v_scale_cache");
}

inline std::tuple<at::Tensor, at::Tensor> mxfp4_fwht_qkv_cube_cache(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, const at::Tensor& rotationT,
    const at::Tensor& reciprocal, const c10::optional<at::Tensor>& vScales, const at::Tensor& slots,
    const at::Tensor& kCache, const at::Tensor& vCache, const at::Tensor& kScaleCache,
    const c10::optional<at::Tensor>& vScaleCache, bool n2tgd, c10::string_view kv_layout,
    const c10::optional<at::Tensor>& vRotationT, bool write_v_scale) {
  check_v_scale_args(vScales, vScaleCache, write_v_scale);
  validate_qkv(query, key, value, rotationT, reciprocal);
  const auto device = query.device();
  if (vRotationT.has_value()) {
    TORCH_CHECK(vRotationT->device() == device && vRotationT->scalar_type() == at::kBFloat16 &&
                    vRotationT->sizes() == rotationT.sizes() && vRotationT->is_contiguous(),
                "MXFP4 V rotation requires a contiguous BF16 [256, 256] matrix on the input device");
  }
  const auto tokens = query.size(0);
  const auto q_heads = query.size(1);
  const auto kv_heads = key.size(1);
  if (write_v_scale) {
    TORCH_CHECK(vScales->device() == device && vScales->scalar_type() == at::kByte && vScales->is_contiguous() &&
                    vScales->numel() == kv_heads * HEAD_SIZE &&
                    reinterpret_cast<uintptr_t>(vScales->data_ptr()) % CACHE_DMA_BYTES == 0,
                "MXFP4 direct cache write requires contiguous aligned static V scales");
  }
  TORCH_CHECK(slots.device() == device && (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt) &&
                  slots.dim() == 1 && slots.is_contiguous() && slots.numel() == tokens,
              "MXFP4 direct cache write requires contiguous int32 or int64 slots");
  const auto kind = parse_cache_layout(kv_layout);
  const auto page_axis = kind == CacheLayout::PA_NZ ? 3 : kind == CacheLayout::PA_BBND ? 1 : 2;
  TORCH_CHECK(kCache.dim() == (kind == CacheLayout::PA_NZ ? 5 : 4) && kCache.size(0) > 0,
              "MXFP4 direct cache write requires nonempty pages in ", kv_layout);
  const auto pages = kCache.size(0);
  const auto pitch = kCache.stride(0);
  const auto page_tokens = kCache.size(page_axis);
  const auto cache_layout = static_cast<int64_t>(kind);
  TORCH_CHECK(valid_cache_geometry(cache_layout, page_tokens, pages, pitch, kv_heads),
              "MXFP4 requires aligned paged cache geometry and page size 128, 256, 512, or 1024");
  constexpr int64_t scale_pairs = HEAD_SIZE / (2 * SCALE_GROUP_SIZE);
  constexpr int64_t pair_width = 2;
  if (kind == CacheLayout::PA_NZ) {
    const std::array<int64_t, 5> packed_shape{pages, kv_heads, HEAD_SIZE / (2 * CACHE_DMA_BYTES), page_tokens,
                                              CACHE_DMA_BYTES};
    check_cache_view(kCache, packed_shape, pitch, device);
    check_cache_view(vCache, packed_shape, pitch, device);
    check_cache_view(
        kScaleCache,
        {pages, kv_heads, page_tokens / cache_k_scale_fragment, scale_pairs, cache_k_scale_fragment, pair_width}, pitch,
        device);
    if (write_v_scale) {
      check_cache_view(*vScaleCache,
                       {pages, kv_heads, HEAD_SIZE / cache_v_scale_fragment, page_tokens / cache_v_scale_group,
                        cache_v_scale_fragment, pair_width},
                       pitch, device);
    }
  } else {
    const bool head_major = kind == CacheLayout::PA_BNBD;
    const auto first = head_major ? kv_heads : page_tokens;
    const auto second = head_major ? page_tokens : kv_heads;
    const std::array<int64_t, 4> packed_shape{pages, first, second, HEAD_SIZE / 2};
    check_cache_view(kCache, packed_shape, pitch, device);
    check_cache_view(vCache, packed_shape, pitch, device);
    check_cache_view(kScaleCache, {pages, first, second, scale_pairs, pair_width}, pitch, device);
    if (write_v_scale) {
      const auto groups = page_tokens / cache_v_scale_group;
      check_cache_view(*vScaleCache,
                       {pages, head_major ? kv_heads : groups, head_major ? groups : kv_heads, HEAD_SIZE, pair_width},
                       pitch, device);
    }
  }

  if (tokens != 0) {
    if (write_v_scale) {
      check_cache_overlap<4>({&kCache, &vCache, &kScaleCache, &*vScaleCache}, pages, pitch);
    } else {
      check_cache_overlap<3>({&kCache, &vCache, &kScaleCache}, pages, pitch);
    }
  }
  const c10_npu::NPUGuard guard(device);
  auto [q_packed, q_scales] = make_qkv_cache_outputs(query, key, n2tgd);
  if (tokens != 0) {
    const auto q = query.contiguous();
    const auto k = key.contiguous();
    const auto v = value.contiguous();
    const auto k_cache_bytes = cache_byte_span(kCache);
    const auto v_cache_bytes = cache_byte_span(vCache);
    const auto k_scale_bytes = cache_byte_span(kScaleCache);
    c10::optional<at::Tensor> v_scale_input, v_scale_bytes;
    if (write_v_scale) {
      v_scale_input = vScales;
      v_scale_bytes = cache_byte_span(*vScaleCache);
    }
    EXEC_NPU_CMD(aclnnMxfp4FwhtQkvCubeCache, q, k, v, rotationT, reciprocal, v_scale_input, slots, vRotationT,
                 n2tgd, cache_layout, page_tokens, pages, pitch, write_v_scale, q_packed, q_scales, k_cache_bytes,
                 v_cache_bytes, k_scale_bytes, v_scale_bytes);
  }
  return {q_packed, q_scales};
}
}  // namespace vllm_ascend::mxfp4
