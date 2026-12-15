
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_QSA_UNION_INPUTS_H_
#define ACLNN_QSA_UNION_INPUTS_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnQsaUnionInputsGetWorkspaceSize
 * parameters :
 * compactIndices : required
 * visibleLengths : required
 * groupRowMap : required
 * unionIdxOut : required
 * unionCountOut : required
 * exactMaskOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnQsaUnionInputsGetWorkspaceSize(
    const aclTensor *compactIndices,
    const aclTensor *visibleLengths,
    const aclTensor *groupRowMap,
    const aclTensor *unionIdxOut,
    const aclTensor *unionCountOut,
    const aclTensor *exactMaskOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnQsaUnionInputs
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnQsaUnionInputs(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
