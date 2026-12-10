// SPDX-License-Identifier: Apache-2.0
#ifndef ACLNN_MLA_PROLOG_MATMUL_V3_SERIAL_H
#define ACLNN_MLA_PROLOG_MATMUL_V3_SERIAL_H

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMlaPrologMatmulV3SerialGetWorkspaceSize(
    const aclTensor* self, const aclTensor* mat2, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnMlaPrologMatmulV3Serial(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_MLA_PROLOG_MATMUL_V3_SERIAL_H
