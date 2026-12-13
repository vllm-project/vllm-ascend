// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"

namespace ops {
namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context) {
  const auto* input = context->GetInputShape(0);
  auto* output = context->GetOutputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, input);
  OP_CHECK_NULL_WITH_CONTEXT(context, output);
  *output = *input;
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(Mxfp4FwhtSimdOut).InferShape(InferShape);
}  // namespace ops
