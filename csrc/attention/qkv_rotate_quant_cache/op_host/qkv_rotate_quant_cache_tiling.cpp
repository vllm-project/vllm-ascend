// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "qkv_rotate_quant_cache_tiling.h"
#include "qkv_rotate_quant_cache_schedule.h"
#include "../op_kernel/qkv_rotate_quant_cache_template_tiling_key.h"

#include <array>
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/error_log.h"

namespace optiling {
namespace {
using namespace vllm_ascend::mxfp4;

CubeCoreSplit sparse_core_split(int64_t tokens, int64_t q_heads, int64_t kv_heads, CubeSchedule schedule) {
  const auto kv_rows = static_cast<uint32_t>(tokens * kv_heads);
  const uint32_t query_group_size = q_heads / kv_heads;
  const bool high_query_ratio = query_group_size >= kHighQueryGroupSize;
  const uint32_t min_kv_rows = high_query_ratio ? kMediumPrefillKvRows : kLongPrefillKvRows;
  if (kv_heads != 1 && kv_rows < min_kv_rows) {
    return {};
  }
  // Fragmented slots require many small DMA writes on the K/V lanes.
  // Smaller query groups cost more Q-scale DMA instructions per output row.
  // Retain Q blocks for those groups and charge fewer writes after V deduplication.
  constexpr std::array<uint32_t, 3> wide_group_cost{3, 13, 13};
  constexpr std::array<uint32_t, 3> narrow_group_cost{4, 9, 3};
  const auto sparse_row_cost = kv_heads == 1 || high_query_ratio ? wide_group_cost : narrow_group_cost;
  const auto [tile_rows, q_blocks, k_blocks, v_blocks] = schedule;
  const auto sparse = cube_schedule_for_tile({static_cast<uint32_t>(tokens * q_heads), kv_rows, kv_rows},
                                             q_blocks + k_blocks + v_blocks, tile_rows, sparse_row_cost)
                          .schedule;
  if (kv_heads == 1 && sparse.q_blocks == q_blocks && sparse.k_blocks == k_blocks) {
    return {};
  }
  return {sparse.q_blocks, sparse.k_blocks, sparse.v_blocks};
}

uint32_t pack_core_split(uint32_t q, uint32_t k, uint32_t v) {
  return q | (k << CORE_COUNT_BITS) | (v << (2 * CORE_COUNT_BITS));
}

ge::graphStatus Tiling(gert::TilingContext* context) {
  const auto* attrs = context->GetAttrs();
  auto* platform_info = context->GetPlatformInfo();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  OP_CHECK_NULL_WITH_CONTEXT(context, platform_info);
  const auto* n2tgd = attrs->GetAttrPointer<bool>(0);
  const auto* layout = attrs->GetAttrPointer<int64_t>(1);
  const auto* page_tokens = attrs->GetAttrPointer<int64_t>(2);
  const auto* pages = attrs->GetAttrPointer<int64_t>(3);
  const auto* pitch = attrs->GetAttrPointer<int64_t>(4);
  const auto* write_v_scale = attrs->GetAttrPointer<bool>(5);
  OP_CHECK_NULL_WITH_CONTEXT(context, write_v_scale);
  OP_CHECK_NULL_WITH_CONTEXT(context, n2tgd);
  OP_CHECK_NULL_WITH_CONTEXT(context, layout);
  OP_CHECK_NULL_WITH_CONTEXT(context, page_tokens);
  OP_CHECK_NULL_WITH_CONTEXT(context, pages);
  OP_CHECK_NULL_WITH_CONTEXT(context, pitch);

  const auto* q_input = context->GetInputShape(0);
  const auto* k_input = context->GetInputShape(1);
  const auto* v_input = context->GetInputShape(2);
  const auto* rotation = context->GetInputShape(3);
  const auto* reciprocal = context->GetInputShape(4);
  const auto* v_scales = context->GetOptionalInputShape(5);
  const auto* slots = context->GetInputShape(6);
  const auto* v_rotation = context->GetOptionalInputShape(7);
  const auto* slot_desc = context->GetInputDesc(6);
  OP_CHECK_NULL_WITH_CONTEXT(context, q_input);
  OP_CHECK_NULL_WITH_CONTEXT(context, k_input);
  OP_CHECK_NULL_WITH_CONTEXT(context, v_input);
  OP_CHECK_NULL_WITH_CONTEXT(context, rotation);
  OP_CHECK_NULL_WITH_CONTEXT(context, reciprocal);
  if (*write_v_scale) {
    OP_CHECK_NULL_WITH_CONTEXT(context, v_scales);
  }
  OP_CHECK_NULL_WITH_CONTEXT(context, slots);
  OP_CHECK_NULL_WITH_CONTEXT(context, slot_desc);
  const auto& q = q_input->GetStorageShape();
  const auto& k = k_input->GetStorageShape();
  const auto& v = v_input->GetStorageShape();
  const auto& matrix = rotation->GetStorageShape();
  const auto& slot_shape = slots->GetStorageShape();
  if (v_rotation != nullptr) {
    const auto& v_matrix = v_rotation->GetStorageShape();
    OP_CHECK_IF(v_matrix.GetDimNum() != 2 || v_matrix.GetDim(0) != HEAD_SIZE || v_matrix.GetDim(1) != HEAD_SIZE,
                OP_LOGE(context, "Invalid MXFP4 V rotation dimensions"), return ge::GRAPH_FAILED);
  }
  OP_CHECK_IF(q.GetDimNum() != 3 || k.GetDimNum() != 3 || v.GetDimNum() != 3 || matrix.GetDimNum() != 2 ||
                  slot_shape.GetDimNum() != 1,
              OP_LOGE(context, "Invalid MXFP4 QKV, matrix or slot rank"), return ge::GRAPH_FAILED);
  const int64_t tokens = q.GetDim(0);
  const int64_t q_heads = q.GetDim(1);
  const int64_t kv_heads = k.GetDim(1);
  constexpr auto max_rows = std::numeric_limits<uint32_t>::max();
  OP_CHECK_IF(
      tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 || tokens > max_rows / q_heads ||
          q.GetDim(2) != HEAD_SIZE || k.GetDim(2) != HEAD_SIZE || v.GetDim(2) != HEAD_SIZE || k.GetDim(0) != tokens ||
          v.GetDim(0) != tokens || v.GetDim(1) != kv_heads || matrix.GetDim(0) != HEAD_SIZE ||
          matrix.GetDim(1) != HEAD_SIZE || reciprocal->GetStorageShape().GetShapeSize() != kv_heads * HEAD_SIZE ||
          (*write_v_scale && v_scales->GetStorageShape().GetShapeSize() != kv_heads * HEAD_SIZE) ||
          slot_shape.GetDim(0) != tokens ||
          !valid_cache_geometry(*layout, *page_tokens, *pages, *pitch, kv_heads),
      OP_LOGE(context, "Invalid MXFP4 dimensions or paged cache geometry"), return ge::GRAPH_FAILED);
  const int64_t data_span = cache_span(*pages, *pitch, *page_tokens, kv_heads, HEAD_SIZE / 2);
  const int64_t scale_span = cache_span(*pages, *pitch, *page_tokens, kv_heads, HEAD_SIZE / SCALE_GROUP_SIZE);
  for (size_t output = 2; output < (*write_v_scale ? 6U : 5U); ++output) {
    const auto* desc = context->GetOutputShape(output);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const auto& shape = desc->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || shape.GetDim(0) != (output < 4 ? data_span : scale_span),
                OP_LOGE(context, "Invalid MXFP4 cache output span"), return ge::GRAPH_FAILED);
  }

  const auto slot_type = slot_desc->GetDataType();
  OP_CHECK_IF(slot_type != ge::DT_INT32 && slot_type != ge::DT_INT64,
              OP_LOGE(context, "MXFP4 slot mapping must be int32 or int64"), return ge::GRAPH_FAILED);
  auto platform = platform_ascendc::PlatformAscendC(platform_info);
  const uint32_t aic = platform.GetCoreNumAic();
  const uint32_t aiv = platform.GetCoreNumAiv();
  const auto mixed_cores = std::min(aic, aiv / 2);
  OP_CHECK_IF(mixed_cores < 3 || mixed_cores > CORE_COUNT_MASK,
              OP_LOGE(context, "Invalid mixed core count for MXFP4 QKV preparation"),
              return ge::GRAPH_FAILED);
  const auto schedule = cube_schedule(tokens * q_heads, tokens * kv_heads, mixed_cores);
  const auto [tile_rows, q_blocks, k_blocks, v_blocks] = schedule;
  const auto [sparse_q_blocks, sparse_k_blocks, sparse_v_blocks] =
      sparse_core_split(tokens, q_heads, kv_heads, schedule);

  QkvRotateQuantCacheTilingData data;
  data.set_page_stride_bytes(*pitch);
  data.set_slot_capacity(static_cast<uint64_t>(*pages) * *page_tokens);
  data.set_tokens(tokens);
  data.set_q_heads(q_heads);
  data.set_kv_heads(kv_heads);
  data.set_core_split(pack_core_split(q_blocks, k_blocks, v_blocks));
  data.set_sparse_core_split(pack_core_split(sparse_q_blocks, sparse_k_blocks, sparse_v_blocks));
  const uint32_t page_shift = 31 - __builtin_clz(static_cast<uint32_t>(*page_tokens));
  data.set_flags(page_shift | (slot_type == ge::DT_INT32 ? SLOTS_INT32_FLAG : 0) | (*n2tgd ? N2TGD_FLAG : 0) |
                 (v_rotation != nullptr ? V_ROTATION_FLAG : 0));
  auto* raw = context->GetRawTilingData();
  OP_CHECK_NULL_WITH_CONTEXT(context, raw);
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(platform.CalcTschBlockDim(2 * (q_blocks + k_blocks + v_blocks), aic, aiv));
  const uint64_t tile_size = tile_rows == TINY_TILE_ROWS    ? MXFP4_TILE_32
                             : tile_rows == SMALL_TILE_ROWS ? MXFP4_TILE_64
                                                            : MXFP4_TILE_128;
  context->SetTilingKey(GET_TPL_TILING_KEY(tile_size, *layout, *write_v_scale));
  context->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(QkvRotateQuantCache).Tiling(Tiling);
}  // namespace optiling
