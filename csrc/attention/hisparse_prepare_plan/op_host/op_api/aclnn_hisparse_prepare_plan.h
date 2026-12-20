// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default")))
aclnnStatus aclnnHisparsePreparePlanGetWorkspaceSize(
    const aclTensor *starts, const aclTensor *requests, const aclTensor *lengths, const aclTensor *states,
    const aclTensor *source, const aclTensor *resident, const aclTensor *hot,
    const aclTensor *lastHot, const aclTensor *lastPages, const aclTensor *lastSeq,
    const aclTensor *tables, const aclTensor *valid, const aclTensor *entries, const aclTensor *ends,
    const aclTensor *seq, const aclTensor *first, const aclTensor *bulk,
    int64_t pageStride, int64_t sourceWidth, int64_t sourceStride, int64_t residentWidth, int64_t residentStride,
    int64_t hotWidth, int64_t hotStride, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnHisparsePreparePlan(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
