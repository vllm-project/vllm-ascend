// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "aclnn_gmm_swiglu_oai_mx_quant.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/fill.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"

#include <initializer_list>

using namespace op;

namespace {
aclTensor* AllocZeroedScale(const op::Shape& shape, aclOpExecutor* executor) {
  const auto dims = op::ToShapeVector(shape);
  const auto* shapeArray = executor->AllocIntArray(dims.data(), dims.size());
  const auto* zero = executor->AllocScalar(0);
  if (shapeArray == nullptr || zero == nullptr) {
    return nullptr;
  }
  const auto* dimsTensor = executor->ConvertToTensor(shapeArray, DataType::DT_INT64);
  const auto* zeroByte = executor->ConvertToTensor(zero, DataType::DT_UINT8);
  if (dimsTensor == nullptr || zeroByte == nullptr) {
    return nullptr;
  }
  // E8M0's zero sentinel is a raw byte, so fill the backing buffer as UINT8.
  const auto* filled = l0op::Fill(dimsTensor, zeroByte, shapeArray, executor);
  if (filled == nullptr) {
    return nullptr;
  }
  auto* scale = executor->CreateView(filled, filled->GetViewShape(), filled->GetViewOffset());
  if (scale != nullptr) {
    scale->SetDataType(DataType::DT_FLOAT8_E8M0);
    scale->SetOriginalShape(shape);
  }
  return scale;
}
}  // namespace

namespace l0op {
OP_TYPE_REGISTER(GmmSwigluOaiMxQuant);

aclnnStatus LaunchGmmSwigluOaiMxQuant(const aclTensor* x, const aclTensor* xScale, const aclTensor* groupList,
                                         const aclTensorList* weight, const aclTensorList* weightScale,
                                         int64_t groupListType, float clampLimit, float gluAlpha, float gluBias,
                                         float dstTypeMax, aclTensor* y, aclTensor* yScale, aclOpExecutor* executor) {
  return ADD_TO_LAUNCHER_LIST_AICORE(GmmSwigluOaiMxQuant, OP_INPUT(x, xScale, groupList, weight, weightScale),
                                     OP_OUTPUT(y, yScale),
                                     OP_ATTR(groupListType, clampLimit, gluAlpha, gluBias, dstTypeMax));
}
}  // namespace l0op

extern "C" {

aclnnStatus aclnnGmmSwigluOaiMxQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* xScale,
                                                        const aclTensor* groupList, const aclTensorList* weight,
                                                        const aclTensorList* weightScale, int64_t groupListType,
                                                        double clampLimit, double gluAlpha, double gluBias,
                                                        double dstTypeMax, aclTensor* y, aclTensor* yScale,
                                                        uint64_t* workspaceSize, aclOpExecutor** executor) {
  if (!x || !xScale || !groupList || !weight || !weightScale || !y || !yScale || !workspaceSize || !executor) {
    return ACLNN_ERR_PARAM_NULLPTR;
  }
  if (weight->Size() != 1 || weightScale->Size() != 1 || !(*weight)[0] || !(*weightScale)[0]) {
    return ACLNN_ERR_PARAM_INVALID;
  }
  // The launcher uses origin dimensions and NZ storage dimensions separately.
  const std::initializer_list<const aclTensor*> tensors{x, xScale, groupList, (*weight)[0], (*weightScale)[0],
                                                        y, yScale};
  for (const auto* tensor : tensors) {
    tensor->SetOriginalShape(tensor->GetViewShape());
  }
  L2_DFX_PHASE_1(aclnnGmmSwigluOaiMxQuant,
                 DFX_IN(x, xScale, groupList, weight, weightScale, groupListType, clampLimit, gluAlpha, gluBias,
                        dstTypeMax),
                 DFX_OUT(y, yScale));
  auto handle = CREATE_EXECUTOR();
  if (!handle.get()) {
    return ACLNN_ERR_INNER_CREATE_EXECUTOR;
  }
  auto* scale = AllocZeroedScale(yScale->GetViewShape(), handle.get());
  if (scale == nullptr) {
    return ACLNN_ERR_INNER_NULLPTR;
  }
  const auto status = l0op::LaunchGmmSwigluOaiMxQuant(x, xScale, groupList, weight, weightScale, groupListType,
                                                         static_cast<float>(clampLimit), static_cast<float>(gluAlpha),
                                                         static_cast<float>(gluBias), static_cast<float>(dstTypeMax), y,
                                                         scale, handle.get());
  if (status != ACLNN_SUCCESS) {
    return status;
  }
  if (l0op::ViewCopy(scale, yScale, handle.get()) == nullptr) {
    return ACLNN_ERR_INNER_NULLPTR;
  }
  *workspaceSize = handle->GetWorkspaceSize();
  handle.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnGmmSwigluOaiMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnGmmSwigluOaiMxQuant);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

}  // extern "C"
