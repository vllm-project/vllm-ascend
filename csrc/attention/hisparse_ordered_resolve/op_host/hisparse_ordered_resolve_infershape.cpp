// SPDX-License-Identifier: Apache-2.0
#include "graph/types.h"
#include "register/op_impl_registry.h"

namespace ops {
// Persistent state belongs to the caller and may cover more requests than the
// active batch. Only query-indexed outputs inherit the shape of logical TopK.
static ge::graphStatus InferShape4HisparseOrderedResolve(gert::InferShapeContext* context) {
  if (context == nullptr || context->GetInputShape(0) == nullptr) return ge::GRAPH_FAILED;
  const auto& logical = *context->GetInputShape(0);
  for (size_t i = 3; i <= 6; ++i) {
    auto* shape = context->GetOutputShape(i);
    if (shape != nullptr) *shape = logical;
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4HisparseOrderedResolve(gert::InferDataTypeContext* context) {
  if (context == nullptr) return ge::GRAPH_FAILED;
  for (size_t i = 0; i < 10; ++i) {
    context->SetOutputDataType(i, i == 2 ? ge::DT_INT16 : i == 8 ? ge::DT_INT64 : ge::DT_INT32);
  }
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HisparseOrderedResolve)
    .InferShape(InferShape4HisparseOrderedResolve)
    .InferDataType(InferDataType4HisparseOrderedResolve);
}  // namespace ops
