
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_HISPARSE_RESOLVE_RESIDENCY_H_
#define ACLNN_HISPARSE_RESOLVE_RESIDENCY_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnHisparseResolveResidencyGetWorkspaceSize
 * parameters :
 * logicalOptional : optional
 * hotTableOptional : optional
 * requestsOptional : optional
 * statesOptional : optional
 * sourceOptional : optional
 * residentOptional : optional
 * validRowsOptional : optional
 * hostRows : required
 * hotBlockSize : required
 * sourceBlockSize : required
 * residentBlockSize : required
 * residentNullBlock : required
 * attentionBlockStride : required
 * maxUnionRows : required
 * attentionCapacity : required
 * logicalStride : required
 * sourceStride : required
 * residentStride : required
 * hotTableStride : required
 * attentionStride : required
 * countsStride : required
 * byteMissMask : required
 * tagsOutOptional : optional
 * lruOutOptional : optional
 * physicalOutOptional : optional
 * resolvedOutOptional : optional
 * errorsOutOptional : optional
 * attentionOutOptional : optional
 * countsOutOptional : optional
 * swapHostOutOptional : optional
 * swapDeviceOutOptional : optional
 * swapCountsOutOptional : optional
 * missMaskOutOptional : optional
 * statsOutOptional : optional
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnHisparseResolveResidencyGetWorkspaceSize(
    const aclTensor *logicalOptional,
    const aclTensor *hotTableOptional,
    const aclTensor *requestsOptional,
    const aclTensor *statesOptional,
    const aclTensor *sourceOptional,
    const aclTensor *residentOptional,
    const aclTensor *validRowsOptional,
    int64_t hostRows,
    int64_t hotBlockSize,
    int64_t sourceBlockSize,
    int64_t residentBlockSize,
    int64_t residentNullBlock,
    int64_t attentionBlockStride,
    int64_t maxUnionRows,
    int64_t attentionCapacity,
    int64_t logicalStride,
    int64_t sourceStride,
    int64_t residentStride,
    int64_t hotTableStride,
    int64_t attentionStride,
    int64_t countsStride,
    int64_t byteMissMask,
    const aclTensor *tagsOutOptional,
    const aclTensor *lruOutOptional,
    const aclTensor *physicalOutOptional,
    const aclTensor *resolvedOutOptional,
    const aclTensor *errorsOutOptional,
    const aclTensor *attentionOutOptional,
    const aclTensor *countsOutOptional,
    const aclTensor *swapHostOutOptional,
    const aclTensor *swapDeviceOutOptional,
    const aclTensor *swapCountsOutOptional,
    const aclTensor *missMaskOutOptional,
    const aclTensor *statsOutOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnHisparseResolveResidency
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnHisparseResolveResidency(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
