// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeDeviceAllToAllV(gert::InferShapeContext* context) {
  auto input = context->GetInputShape(0);
  auto output = context->GetOutputShape(0);
  auto capacity = context->GetAttrs()->GetAttrPointer<int64_t>(2);
  if (input == nullptr || output == nullptr || capacity == nullptr || input->GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  *output = *input;
  output->SetDim(0, *capacity);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDeviceAllToAllV(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DeviceAllToAllV).InferShape(InferShapeDeviceAllToAllV).InferDataType(InferDataTypeDeviceAllToAllV);
}  // namespace ops
