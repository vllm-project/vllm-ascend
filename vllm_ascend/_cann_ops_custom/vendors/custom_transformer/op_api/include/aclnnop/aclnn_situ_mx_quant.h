
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_SITU_MX_QUANT_H_
#define ACLNN_SITU_MX_QUANT_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnSituMxQuantGetWorkspaceSize
 * parameters :
 * x : required
 * beta : optional
 * linearBeta : optional
 * activateLeft : optional
 * axis : optional
 * dstType : optional
 * yOut : required
 * mxscaleOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnSituMxQuantGetWorkspaceSize(
    const aclTensor *x,
    double beta,
    double linearBeta,
    bool activateLeft,
    int64_t axis,
    int64_t dstType,
    const aclTensor *yOut,
    const aclTensor *mxscaleOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnSituMxQuant
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnSituMxQuant(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
