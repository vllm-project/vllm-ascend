// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "aclnn_mla_prolog_matmul_v3_serial.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "graph/utils/type_utils.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

namespace l0op {
const aclTensor* MatMulV3Nd(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                            const bool transposeX1, const bool transposeX2, const bool offsetX,
                            const int64_t opImplMode, aclOpExecutor* executor);
} // namespace l0op

using namespace op;

namespace {
const aclTensor* CreateNdReshapedView(const aclTensor* tensor, const op::Shape& shape, aclOpExecutor* executor)
{
    auto* view = executor->CreateView(tensor, shape, tensor->GetViewOffset());
    if (view == nullptr) {
        return nullptr;
    }
    view->SetStorageShape(shape);
    view->SetOriginalShape(shape);
    view->SetStorageFormat(Format::FORMAT_ND);
    view->SetOriginalFormat(Format::FORMAT_ND);
    view->SetViewFormat(Format::FORMAT_ND);
    return view;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMlaPrologMatmulV3SerialGetWorkspaceSize(
    const aclTensor* self, const aclTensor* mat2, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMlaPrologMatmulV3Serial, DFX_IN(self, mat2), DFX_OUT(out));
    OP_CHECK_NULL(self, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(mat2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    const auto& selfShape = self->GetViewShape();
    OP_CHECK(selfShape.GetDimNum() >= 2,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self rank must be >= 2"),
             return ACLNN_ERR_PARAM_INVALID);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const aclTensor* x1 = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(x1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    x1 = l0op::ReFormat(x1, Format::FORMAT_ND);

    const bool flattenLeading = selfShape.GetDimNum() > 2;
    if (flattenLeading) {
        int64_t rows = 1;
        for (size_t i = 0; i + 1 < selfShape.GetDimNum(); ++i) {
            rows *= selfShape.GetDim(i);
        }
        op::Shape shape2d;
        shape2d.AppendDim(rows);
        shape2d.AppendDim(selfShape.GetDim(selfShape.GetDimNum() - 1));
        x1 = CreateNdReshapedView(x1, shape2d, uniqueExecutor.get());
        CHECK_RET(x1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const aclTensor* x2 = mat2;
    if (ge::GetPrimaryFormat(x2->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ) {
        auto storageShape = x2->GetStorageShape();
        auto formatTensor = uniqueExecutor->CreateView(x2, storageShape, x2->GetViewOffset());
        CHECK_RET(formatTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        formatTensor->SetStorageFormat(Format::FORMAT_FRACTAL_NZ);
        formatTensor->SetOriginalFormat(Format::FORMAT_ND);
        formatTensor->SetViewShape(x2->GetViewShape());
        formatTensor->SetOriginalShape(x2->GetViewShape());
        x2 = formatTensor;
    } else {
        x2 = l0op::Contiguous(x2, uniqueExecutor.get());
        CHECK_RET(x2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
        x2 = l0op::ReFormat(x2, Format::FORMAT_ND);
    }

    const aclTensor* mmOut = l0op::MatMulV3Nd(x1, x2, nullptr, false, false, false, 1L, uniqueExecutor.get());
    CHECK_RET(mmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (flattenLeading) {
        mmOut = CreateNdReshapedView(mmOut, out->GetViewShape(), uniqueExecutor.get());
        CHECK_RET(mmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto copyRet = l0op::ViewCopy(mmOut, out, uniqueExecutor.get());
    CHECK_RET(copyRet != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMlaPrologMatmulV3Serial(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMlaPrologMatmulV3Serial);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
