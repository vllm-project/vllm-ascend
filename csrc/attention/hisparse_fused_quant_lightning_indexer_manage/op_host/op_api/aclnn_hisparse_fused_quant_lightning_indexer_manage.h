#ifndef ACLNN_NANOVLLM_HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_H_
#define ACLNN_NANOVLLM_HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_H_
#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"
#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default")))
aclnnStatus aclnnHisparseFusedQuantLightningIndexerManageGetWorkspaceSize(
    const aclTensor *indexWeights, const aclTensor *queryDequantScale, const aclTensor *query,
    const aclTensor *keyDequantScale, const aclTensor *indexKeyCache, const aclTensor *indexBlockTable,
    const aclTensor *residentBlockTable, const aclTensor *hotBlockTable, const aclTensor *actualSeqLengthsQuery,
    const aclTensor *actualSeqLengthsKey, const aclTensor *numValidRows, const aclTensor *isFirstFill,
    const aclTensor *reqPoolEntries, const aclTensor *cacheSlotsPool, int64_t kvBlockSize,
    int64_t residentHotBlockNullValue, int64_t keyStride, int64_t scaleStride, int64_t weightStride,
    const aclTensor *topkSrcIds, const aclTensor *topkDstSlots,
    const aclTensor *topkMissCounts, const aclTensor *missSrcIds, const aclTensor *missDstSlots,
    const aclTensor *missCounts, const aclTensor *cacheSlotsPoolOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default")))
aclnnStatus aclnnHisparseFusedQuantLightningIndexerManage(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    const aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif
