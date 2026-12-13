// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "mxfp4_fwht_simd_out_tiling.h"
#include "../op_kernel/mxfp4_fwht_simd_out_tiling_data.h"
#include "../op_kernel/mxfp4_fwht_simd_out_template_tiling_key.h"

#include <algorithm>
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/error_log.h"

namespace optiling {
namespace {
ge::graphStatus Tiling(gert::TilingContext* context) {
  const auto* value = context->GetInputShape(0);
  const auto* signs = context->GetInputShape(1);
  const auto* attrs = context->GetAttrs();
  auto* platform_info = context->GetPlatformInfo();
  OP_CHECK_NULL_WITH_CONTEXT(context, value);
  OP_CHECK_NULL_WITH_CONTEXT(context, signs);
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  OP_CHECK_NULL_WITH_CONTEXT(context, platform_info);
  const auto* inverse = attrs->GetAttrPointer<bool>(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, inverse);
  const auto& value_shape = value->GetStorageShape();
  const auto& sign_shape = signs->GetStorageShape();
  constexpr auto HEAD_SIZE = vllm_ascend::mxfp4_simd::HEAD_SIZE;
  OP_CHECK_IF(value_shape.GetDimNum() != 2 || value_shape.GetDim(1) != HEAD_SIZE || sign_shape.GetDimNum() != 1 ||
                  sign_shape.GetDim(0) != HEAD_SIZE || value_shape.GetDim(0) <= 0 ||
                  value_shape.GetDim(0) > std::numeric_limits<uint32_t>::max(),
              OP_LOGE(context, "SIMD Hadamard requires nonempty D256 rows and signs"), return ge::GRAPH_FAILED);
  const auto rows = static_cast<uint32_t>(value_shape.GetDim(0));
  const auto aiv = platform_ascendc::PlatformAscendC(platform_info).GetCoreNumAiv();
  OP_CHECK_IF(aiv == 0, OP_LOGE(context, "SIMD Hadamard requires Vector cores"), return ge::GRAPH_FAILED);
  constexpr uint32_t small_rows = 64;
  constexpr uint32_t medium_rows = 256;
  constexpr uint32_t small_cores = 16;
  constexpr uint32_t medium_cores = 32;
  const auto target = rows <= small_rows ? small_cores : rows <= medium_rows ? medium_cores : aiv;
  const uint32_t blocks = std::min({rows, target, aiv});
  Mxfp4FwhtSimdOutTilingData data;
  const uint32_t extra_blocks = rows % blocks;
  const uint32_t rows_per_block = rows / blocks;
  data.set_partition((static_cast<uint64_t>(extra_blocks) << 32) | rows_per_block);
  auto* raw = context->GetRawTilingData();
  OP_CHECK_NULL_WITH_CONTEXT(context, raw);
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(blocks);
  context->SetTilingKey(
      GET_TPL_TILING_KEY(*inverse, rows_per_block + (extra_blocks != 0) <= vllm_ascend::mxfp4_simd::TILE_ROWS));
  context->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(Mxfp4FwhtSimdOut).Tiling(Tiling);
}  // namespace optiling
