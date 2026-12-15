
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_SWIGLU_GROUP_QUANT_H_
#define ACLNN_SWIGLU_GROUP_QUANT_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnSwigluGroupQuantGetWorkspaceSize
 * parameters :
 * x : required
 * topkWeightOptional : optional
 * groupIndexOptional : optional
 * dstType : optional
 * quantMode : optional
 * groupSize : optional
 * roundScale : optional
 * ue8m0Scale : optional
 * outputOrigin : optional
 * groupListType : optional
 * clampValue : optional
 * yOut : required
 * scaleOut : required
 * yOriginOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnSwigluGroupQuantGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *topkWeightOptional,
    const aclTensor *groupIndexOptional,
    int64_t dstType,
    int64_t quantMode,
    int64_t groupSize,
    bool roundScale,
    bool ue8m0Scale,
    bool outputOrigin,
    int64_t groupListType,
    double clampValue,
    const aclTensor *yOut,
    const aclTensor *scaleOut,
    const aclTensor *yOriginOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnSwigluGroupQuant
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnSwigluGroupQuant(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
