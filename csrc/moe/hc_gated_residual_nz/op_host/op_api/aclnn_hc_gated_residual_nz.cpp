// SPDX-License-Identifier: Apache-2.0
#include "aclnn_hc_gated_residual_nz.h"

#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {

void BindWeightNzFormat(const aclTensor* weight)
{
    aclTensor* mutWeight = const_cast<aclTensor*>(weight);
    mutWeight->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
    const auto& viewShape = weight->GetViewShape();
    if (viewShape.GetDimNum() == 4) {
        mutWeight->SetViewFormat(op::Format::FORMAT_FRACTAL_NZ);
    } else {
        mutWeight->SetViewFormat(op::Format::FORMAT_ND);
    }
    mutWeight->SetOriginalShape(viewShape);
}

} // namespace

namespace l0op {

OP_TYPE_REGISTER(HcGatedResidualNz);

aclnnStatus HcGatedResidualNz(
    const aclTensor* x,
    const aclTensor* wDownNz,
    const aclTensor* wUpNz,
    const aclTensor* gamma,
    const aclTensor* prevOut,
    const aclTensor* prevInject,
    double eps,
    int64_t channels,
    int64_t lowrank,
    bool useCombine,
    bool fuseCombine,
    bool hasPrevInject,
    aclTensor* mixed,
    aclTensor* inject,
    aclTensor* combinedOut,
    aclOpExecutor* executor)
{
    L0_DFX(HcGatedResidualNz, x, wDownNz, wUpNz, gamma, prevOut, prevInject, eps, channels, lowrank,
           useCombine, fuseCombine, hasPrevInject, mixed, inject, combinedOut);
    return ADD_TO_LAUNCHER_LIST_AICORE(
        HcGatedResidualNz,
        OP_INPUT(x, wDownNz, wUpNz, gamma, prevOut, prevInject),
        OP_OUTPUT(mixed, inject, combinedOut),
        OP_ATTR(static_cast<float>(eps), channels, lowrank, useCombine, fuseCombine, hasPrevInject));
}

} // namespace l0op

extern "C" aclnnStatus aclnnHcGatedResidualNzGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* wDownNz,
    const aclTensor* wUpNz,
    const aclTensor* gamma,
    const aclTensor* prevOut,
    const aclTensor* prevInject,
    double eps,
    int64_t channels,
    int64_t lowrank,
    bool useCombine,
    bool fuseCombine,
    bool hasPrevInject,
    aclTensor* mixed,
    aclTensor* inject,
    aclTensor* combinedOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnHcGatedResidualNz,
                   DFX_IN(x, wDownNz, wUpNz, gamma, prevOut, prevInject, eps, channels, lowrank,
                          useCombine, fuseCombine, hasPrevInject),
                   DFX_OUT(mixed, inject, combinedOut));
    if (!x || !wDownNz || !wUpNz || !gamma || !prevOut || !prevInject ||
        !mixed || !inject || !combinedOut || !workspaceSize || !executor) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (wDownNz->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ ||
        wUpNz->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "wDownNz and wUpNz must use FRACTAL_NZ storage format");
        return ACLNN_ERR_PARAM_INVALID;
    }

    BindWeightNzFormat(wDownNz);
    BindWeightNzFormat(wUpNz);

    const aclTensor* ndTensors[] = {x, gamma, prevOut, prevInject, mixed, inject, combinedOut};
    for (const auto* t : ndTensors) {
        t->SetOriginalShape(t->GetViewShape());
    }

    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    if (mixed->IsEmpty()) {
        *workspaceSize = 0;
        exec.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    auto ret = l0op::HcGatedResidualNz(
        x, wDownNz, wUpNz, gamma, prevOut, prevInject, eps, channels, lowrank,
        useCombine, fuseCombine, hasPrevInject, mixed, inject, combinedOut, exec.get());
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnHcGatedResidualNz(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHcGatedResidualNz);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
