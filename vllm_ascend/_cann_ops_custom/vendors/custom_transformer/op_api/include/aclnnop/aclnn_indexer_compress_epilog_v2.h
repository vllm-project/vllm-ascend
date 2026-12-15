
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_INDEXER_COMPRESS_EPILOG_V2_H_
#define ACLNN_INDEXER_COMPRESS_EPILOG_V2_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnIndexerCompressEpilogV2GetWorkspaceSize
 * parameters :
 * indexerCompressCacheRef : required
 * x : required
 * slotMapping : required
 * layout : optional
 * blockStride : optional
 * indexerCompressCacheRef : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnIndexerCompressEpilogV2GetWorkspaceSize(
    aclTensor *indexerCompressCacheRef,
    const aclTensor *x,
    const aclTensor *slotMapping,
    int64_t layout,
    int64_t blockStride,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnIndexerCompressEpilogV2
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnIndexerCompressEpilogV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
