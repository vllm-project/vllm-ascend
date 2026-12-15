
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_GROUPED_MATMUL_SITU_QUANT_H_
#define ACLNN_GROUPED_MATMUL_SITU_QUANT_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnGroupedMatmulSituQuantGetWorkspaceSize
 * parameters :
 * x : required
 * xScale : required
 * weight : dynamic
 * weightScale : dynamic
 * groupList : required
 * groupListType : optional
 * beta : optional
 * linearBeta : optional
 * yOut : required
 * yScaleOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnGroupedMatmulSituQuantGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *xScale,
    const aclTensorList *weight,
    const aclTensorList *weightScale,
    const aclTensor *groupList,
    int64_t groupListType,
    double beta,
    double linearBeta,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnGroupedMatmulSituQuant
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnGroupedMatmulSituQuant(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
