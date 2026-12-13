// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_impl_registry.h"

namespace ops {
namespace {
ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP(Mxfp4FwhtSimdOut).InferDataType(InferDataType);
}  // namespace ops
