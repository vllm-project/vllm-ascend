#ifndef ACLNN_HISPARSE_FIND_EVICT_H_
#define ACLNN_HISPARSE_FIND_EVICT_H_

#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

// cacheSlotsPool, slotSrcPool and rowState are in/out. evictSlots and
// evictCounts are also persistent, since skipped rows must remain untouched.
__attribute__((visibility("default")))
aclnnStatus aclnnHisparseFindEvictGetWorkspaceSize(
    const aclTensor *snapshot, const aclTensor *scoreKeys, const aclTensor *usedSlotBitmap,
    const aclTensor *missSrcIds, const aclTensor *missDstSlots, const aclTensor *missCounts,
    const aclTensor *cacheSlotsPool, const aclTensor *slotSrcPool, const aclTensor *rowState,
    const aclTensor *evictSlots, const aclTensor *evictCounts, int64_t stage,
    uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnHisparseFindEvict(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
