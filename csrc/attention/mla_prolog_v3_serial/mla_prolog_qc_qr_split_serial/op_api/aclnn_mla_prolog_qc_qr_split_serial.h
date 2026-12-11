// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef ACLNN_MLA_PROLOG_QC_QR_SPLIT_SERIAL_H
#define ACLNN_MLA_PROLOG_QC_QR_SPLIT_SERIAL_H

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMlaPrologQcQrSplitSerialGetWorkspaceSize(
    const aclTensor *input, const aclTensor *ropeSin, const aclTensor *ropeCos,
    const aclTensor *dequantScaleW, const aclTensor *dequantScaleX,
    aclTensor *qc, aclTensor *queryRope,
    int64_t numHeads, int64_t dimHead, int64_t dimRope, int64_t tokenGroup,
    uint64_t *workspaceSize, aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnMlaPrologQcQrSplitSerial(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_MLA_PROLOG_QC_QR_SPLIT_SERIAL_H
