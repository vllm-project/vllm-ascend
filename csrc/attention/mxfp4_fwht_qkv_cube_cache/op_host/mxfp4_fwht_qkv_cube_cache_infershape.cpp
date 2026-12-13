// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "../op_kernel/mxfp4_fwht_qkv_cube_cache_tiling_data.h"
#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

namespace ops {
namespace {
using namespace vllm_ascend::mxfp4;

ge::graphStatus InferShape(gert::InferShapeContext* context) {
  const auto* q = context->GetInputShape(0);
  const auto* k = context->GetInputShape(1);
  const auto* attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, q);
  OP_CHECK_NULL_WITH_CONTEXT(context, k);
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  OP_CHECK_IF(q->GetDimNum() != 3 || k->GetDimNum() != 3, OP_LOGE(context, "QKV must have TND shapes"),
              return ge::GRAPH_FAILED);
  const auto* n2tgd = attrs->GetAttrPointer<bool>(0);
  const auto* layout = attrs->GetAttrPointer<int64_t>(1);
  const auto* page_tokens = attrs->GetAttrPointer<int64_t>(2);
  const auto* pages = attrs->GetAttrPointer<int64_t>(3);
  const auto* pitch = attrs->GetAttrPointer<int64_t>(4);
  OP_CHECK_NULL_WITH_CONTEXT(context, n2tgd);
  OP_CHECK_NULL_WITH_CONTEXT(context, layout);
  OP_CHECK_NULL_WITH_CONTEXT(context, page_tokens);
  OP_CHECK_NULL_WITH_CONTEXT(context, pages);
  OP_CHECK_NULL_WITH_CONTEXT(context, pitch);
  const int64_t tokens = q->GetDim(0);
  const int64_t q_heads = q->GetDim(1);
  const int64_t kv_heads = k->GetDim(1);
  OP_CHECK_IF(q_heads == 0 || kv_heads == 0 || (q_heads > 0 && kv_heads > 0 && q_heads % kv_heads != 0) ||
                  !valid_cache_geometry(*layout, *page_tokens, *pages, *pitch, kv_heads),
              OP_LOGE(context, "Invalid MXFP4 head counts or cache geometry"), return ge::GRAPH_FAILED);

  constexpr int64_t scale_pairs = HEAD_SIZE / (2 * SCALE_GROUP_SIZE);
  const int64_t group = q_heads > 0 && kv_heads > 0 ? q_heads / kv_heads : -1;
  auto* packed = context->GetOutputShape(0);
  auto* scales = context->GetOutputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, packed);
  OP_CHECK_NULL_WITH_CONTEXT(context, scales);
  *packed = gert::Shape({tokens, q_heads, HEAD_SIZE / 2});
  *scales =
      *n2tgd ? gert::Shape({kv_heads, tokens, group, scale_pairs, 2}) : gert::Shape({tokens, q_heads, scale_pairs, 2});
  const int64_t data_span = cache_span(*pages, *pitch, *page_tokens, kv_heads, HEAD_SIZE / 2);
  const int64_t scale_span = cache_span(*pages, *pitch, *page_tokens, kv_heads, HEAD_SIZE / SCALE_GROUP_SIZE);
  for (size_t i = 2; i < 5; ++i) {
    auto* cache = context->GetOutputShape(i);
    OP_CHECK_NULL_WITH_CONTEXT(context, cache);
    *cache = gert::Shape({i < 4 ? data_span : scale_span});
  }
  if (auto* v_scale_cache = context->GetOutputShape(5)) {
    *v_scale_cache = gert::Shape({scale_span});
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  for (size_t i = 0; i < 6; ++i) {
    context->SetOutputDataType(i, ge::DT_UINT8);
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(Mxfp4FwhtQkvCubeCache).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
