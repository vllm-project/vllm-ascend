#ifndef ACLNN_MLA_PROLOG_QC_QR_SPLIT_H
#define ACLNN_MLA_PROLOG_QC_QR_SPLIT_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMlaPrologQcQrSplitGetWorkspaceSize(const aclTensor *input,
    const aclTensor *ropeSin, const aclTensor *ropeCos, aclTensor *qc, aclTensor *queryRope,
    int64_t numHeads, int64_t dimHead, int64_t dimRope, int64_t tokenGroup,
    uint64_t *workspaceSize, aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnMlaPrologQcQrSplit(void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
