// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "aclnn_gmm_swiglu_oai_mx_quant.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"

#include <initializer_list>

using namespace op;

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
  if (weight->Size() == 0 || weightScale->Size() != weight->Size() || !(*weight)[0] ||
      groupList->GetViewShape().GetDimNum() != 1) {
    return ACLNN_ERR_PARAM_INVALID;
  }
  // Rank distinguishes one independent expert from a batch containing one expert.
  const auto rank = (*weight)[0]->GetViewShape().GetDimNum();
  const bool perExpert = rank == 2 && x->GetDataType() == DataType::DT_FLOAT8_E4M3FN;
  const auto count = perExpert ? groupList->GetViewShape().GetDim(0) : 1;
  if ((!perExpert && rank != 3) || count <= 0 || weight->Size() != static_cast<size_t>(count)) {
    return ACLNN_ERR_PARAM_INVALID;
  }
  // The launcher uses origin dimensions and NZ storage dimensions separately.
  for (size_t i = 0; i < weight->Size(); ++i) {
    const auto* w = (*weight)[i];
    const auto* scale = (*weightScale)[i];
    if (!w || !scale || w->GetDataType() != x->GetDataType() || scale->GetDataType() != DataType::DT_FLOAT8_E8M0 ||
        w->GetViewShape().GetDimNum() != rank || scale->GetViewShape().GetDimNum() != rank + 1) {
      return ACLNN_ERR_PARAM_INVALID;
    }
    w->SetOriginalShape(w->GetViewShape());
    scale->SetOriginalShape(scale->GetViewShape());
  }
  const std::initializer_list<const aclTensor*> tensors{x, xScale, groupList, y, yScale};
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
  aclTensor* scale = yScale;
  const bool needViewCopy = !op::IsContiguous(yScale) || yScale->GetViewOffset() != 0;
  if (needViewCopy) {
    scale = handle->AllocTensor(yScale->GetViewShape(), yScale->GetDataType());
    if (scale == nullptr) {
      return ACLNN_ERR_INNER_NULLPTR;
    }
    scale->SetOriginalShape(yScale->GetViewShape());
  }
  const auto status = l0op::LaunchGmmSwigluOaiMxQuant(x, xScale, groupList, weight, weightScale, groupListType,
                                                         static_cast<float>(clampLimit), static_cast<float>(gluAlpha),
                                                         static_cast<float>(gluBias), static_cast<float>(dstTypeMax), y,
                                                         scale, handle.get());
  if (status != ACLNN_SUCCESS) {
    return status;
  }
  if (needViewCopy && l0op::ViewCopy(scale, yScale, handle.get()) == nullptr) {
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
