#include "aclnn_hisparse_find_evict.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HisparseFindEvict);

static aclnnStatus HisparseFindEvict(
    const aclTensor *snapshot, const aclTensor *scoreKeys, const aclTensor *usedSlotBitmap,
    const aclTensor *missSrcIds, const aclTensor *missDstSlots, const aclTensor *missCounts,
    const aclTensor *cacheSlotsPool, const aclTensor *slotSrcPool, const aclTensor *rowState,
    const aclTensor *evictSlots, const aclTensor *evictCounts, int64_t stage, aclOpExecutor *executor)
{
    L0_DFX(HisparseFindEvict, snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots,
           missCounts, cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts, stage);

    // AI CPU serializes the original shape. Torch supplies flat allocation
    // sizes for storage, including for views of a larger backing tensor.
    for (const aclTensor *tensor : {snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots,
                                    missCounts, cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts}) {
        tensor->SetOriginalShape(tensor->GetViewShape());
    }
    static internal::AicpuTaskSpace space("HisparseFindEvict");
    // The same buffers must reach the kernel in both lists. In particular, never
    // materialize a contiguous copy of the Pool or allocate temporary outputs.
    return ADD_TO_LAUNCHER_LIST_AICPU(
        HisparseFindEvict, OP_ATTR_NAMES({"stage"}),
        OP_INPUT(snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots, missCounts,
                 cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts),
        OP_OUTPUT(cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts), OP_ATTR(stage));
}
}  // namespace l0op

extern "C" aclnnStatus aclnnHisparseFindEvictGetWorkspaceSize(
    const aclTensor *snapshot, const aclTensor *scoreKeys, const aclTensor *usedSlotBitmap,
    const aclTensor *missSrcIds, const aclTensor *missDstSlots, const aclTensor *missCounts,
    const aclTensor *cacheSlotsPool, const aclTensor *slotSrcPool, const aclTensor *rowState,
    const aclTensor *evictSlots, const aclTensor *evictCounts, int64_t stage,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor || !snapshot || !scoreKeys || !usedSlotBitmap || !missSrcIds ||
        !missDstSlots || !missCounts || !cacheSlotsPool || !slotSrcPool || !rowState || !evictSlots || !evictCounts) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (stage < 0 || stage > 2) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    L2_DFX_PHASE_1(aclnnHisparseFindEvict,
                   DFX_IN(snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots, missCounts,
                          cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts, stage),
                   DFX_OUT(cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts));
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (!uniqueExecutor.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto ret = l0op::HisparseFindEvict(snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots, missCounts,
                                     cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts,
                                     stage, uniqueExecutor.get());
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnHisparseFindEvict(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHisparseFindEvict);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
