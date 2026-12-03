// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"
extern "C" {
// If blockWriteIdx >= 0, blocks must not share storage with any read-only
// input. The Torch adapter rejects such aliases before launching the kernel.
ACLNN_API aclnnStatus aclnnAttnResFwdGetWorkspaceSize(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool saveMaterialized, bool mix, bool fuseAdd, bool optimizePrefill,
    aclTensor *output, aclTensor *prefixOut, aclTensor *materialized,
    uint64_t *workspaceSize, aclOpExecutor **executor);
ACLNN_API aclnnStatus aclnnAttnResFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

ACLNN_API aclnnStatus aclnnAttnResFwdWithExpertAddGetWorkspaceSize(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    const aclTensor *expertAddend,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool saveMaterialized, bool mix, bool fuseAdd, bool optimizePrefill,
    aclTensor *output, aclTensor *prefixOut, aclTensor *materialized,
    uint64_t *workspaceSize, aclOpExecutor **executor);
ACLNN_API aclnnStatus aclnnAttnResFwdWithExpertAdd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
}
