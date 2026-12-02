// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

extern "C" {

ACLNN_API aclnnStatus aclnnHcGatedResidualNzGetWorkspaceSize(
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
    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnHcGatedResidualNz(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

}
