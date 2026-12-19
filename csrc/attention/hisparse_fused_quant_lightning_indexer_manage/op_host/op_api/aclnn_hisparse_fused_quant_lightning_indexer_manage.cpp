#include "aclnn_hisparse_fused_quant_lightning_indexer_manage.h"
#ifdef __cplusplus
extern "C" {
#endif
extern aclnnStatus aclnnInnerHisparseFusedQuantLightningIndexerManageGetWorkspaceSize(
    const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, int64_t,
    int64_t, int64_t, int64_t, int64_t, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *,
    uint64_t *, aclOpExecutor **);
extern aclnnStatus aclnnInnerHisparseFusedQuantLightningIndexerManage(
    void *, uint64_t, aclOpExecutor *, const aclrtStream);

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
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    return aclnnInnerHisparseFusedQuantLightningIndexerManageGetWorkspaceSize(
        indexWeights, queryDequantScale, query,
        keyDequantScale, indexKeyCache, indexBlockTable,
        residentBlockTable, hotBlockTable, actualSeqLengthsQuery,
        actualSeqLengthsKey, numValidRows, isFirstFill,
        reqPoolEntries, cacheSlotsPool, kvBlockSize,
        residentHotBlockNullValue, keyStride, scaleStride, weightStride, topkSrcIds, topkDstSlots,
        topkMissCounts, missSrcIds, missDstSlots,
        missCounts, cacheSlotsPoolOut,
        workspaceSize, executor);
}
aclnnStatus aclnnHisparseFusedQuantLightningIndexerManage(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    const aclrtStream stream)
{
    return aclnnInnerHisparseFusedQuantLightningIndexerManage(workspace, workspaceSize, executor, stream);
}
#ifdef __cplusplus
}
#endif
