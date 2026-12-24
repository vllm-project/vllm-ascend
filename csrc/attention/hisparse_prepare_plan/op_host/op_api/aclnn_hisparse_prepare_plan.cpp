// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "aclnn_hisparse_prepare_plan.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HisparsePreparePlan);

static aclnnStatus HisparsePreparePlan(
    const aclTensor *starts, const aclTensor *requests, const aclTensor *lengths, const aclTensor *states,
    const aclTensor *source, const aclTensor *resident, const aclTensor *hot,
    const aclTensor *lastHot, const aclTensor *lastPages, const aclTensor *lastSeq,
    const aclTensor *tables, const aclTensor *valid, const aclTensor *entries, const aclTensor *ends,
    const aclTensor *seq, const aclTensor *first, const aclTensor *bulk,
    int64_t pageStride, int64_t sourceWidth, int64_t sourceStride, int64_t residentWidth, int64_t residentStride,
    int64_t hotWidth, int64_t hotStride, aclOpExecutor *executor)
{
    L0_DFX(HisparsePreparePlan, starts, requests, lengths, states, source, resident, hot, lastHot, lastPages,
           lastSeq, tables, valid, entries, ends, seq, first, bulk, pageStride, sourceWidth, sourceStride,
           residentWidth, residentStride, hotWidth, hotStride);
    static internal::AicpuTaskSpace space("HisparsePreparePlan");
    return ADD_TO_LAUNCHER_LIST_AICPU(
        HisparsePreparePlan,
        OP_ATTR_NAMES({"page_stride", "source_width", "source_stride", "resident_width", "resident_stride",
                       "hot_width", "hot_stride"}),
        OP_INPUT(starts, requests, lengths, states, source, resident, hot, lastHot, lastPages, lastSeq),
        OP_OUTPUT(lastHot, lastPages, lastSeq, tables, valid, entries, ends, seq, first, bulk),
        OP_ATTR(pageStride, sourceWidth, sourceStride, residentWidth, residentStride, hotWidth, hotStride));
}
}  // namespace l0op

extern "C" aclnnStatus aclnnHisparsePreparePlanGetWorkspaceSize(
    const aclTensor *starts, const aclTensor *requests, const aclTensor *lengths, const aclTensor *states,
    const aclTensor *source, const aclTensor *resident, const aclTensor *hot,
    const aclTensor *lastHot, const aclTensor *lastPages, const aclTensor *lastSeq,
    const aclTensor *tables, const aclTensor *valid, const aclTensor *entries, const aclTensor *ends,
    const aclTensor *seq, const aclTensor *first, const aclTensor *bulk,
    int64_t pageStride, int64_t sourceWidth, int64_t sourceStride, int64_t residentWidth, int64_t residentStride,
    int64_t hotWidth, int64_t hotStride, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    // AICPU serializes the original shape. The Torch bridge passes bounded
    // views of larger allocations, including residency slices for each group.
    for (const aclTensor *tensor : {starts, requests, lengths, states, source, resident, hot,
                                    lastHot, lastPages, lastSeq, tables, valid, entries, ends, seq, first, bulk}) {
        if (!tensor) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
        tensor->SetOriginalShape(tensor->GetViewShape());
    }
    L2_DFX_PHASE_1(aclnnHisparsePreparePlan,
                   DFX_IN(starts, requests, lengths, states, source, resident, hot, lastHot, lastPages, lastSeq,
                          pageStride, sourceWidth, sourceStride, residentWidth, residentStride, hotWidth, hotStride),
                   DFX_OUT(lastHot, lastPages, lastSeq, tables, valid, entries, ends, seq, first, bulk));
    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto ret = l0op::HisparsePreparePlan(starts, requests, lengths, states, source, resident, hot, lastHot,
        lastPages, lastSeq, tables, valid, entries, ends, seq, first, bulk, pageStride, sourceWidth,
        sourceStride, residentWidth, residentStride, hotWidth, hotStride, exec.get());
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnHisparsePreparePlan(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHisparsePreparePlan);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
