
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_KV_COMPRESS_EPILOG_V2_H_
#define ACLNN_KV_COMPRESS_EPILOG_V2_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnKvCompressEpilogV2GetWorkspaceSize
 * parameters :
 * cacheRef : required
 * x : required
 * slotMapping : required
 * quantGroupSize : optional
 * quantMode : optional
 * roundScale : optional
 * xScale : optional
 * blockStride : optional
 * cacheRef : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnKvCompressEpilogV2GetWorkspaceSize(
    aclTensor *cacheRef,
    const aclTensor *x,
    const aclTensor *slotMapping,
    int64_t quantGroupSize,
    int64_t quantMode,
    bool roundScale,
    double xScale,
    int64_t blockStride,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnKvCompressEpilogV2
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnKvCompressEpilogV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
