// SPDX-License-Identifier: Apache-2.0
#include "aclnn_attn_res_fwd.h"
#include "attn_res_fwd_workspace.h"

namespace l0op {
OP_TYPE_REGISTER(AttnResFwd);

aclnnStatus AttnResFwd(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool saveMaterialized, bool mix, bool fuseAdd, bool optimizePrefill,
    aclTensor *output, aclTensor *prefixOut, aclTensor *materialized, aclOpExecutor *executor)
{
    L0_DFX(AttnResFwd, prefix, blocks, proj, norm, addend, outputNorm, eps, validBlocks,
           blockTokenStride, blockWriteIdx, outputNormEps, saveMaterialized, mix,
           fuseAdd, optimizePrefill, output, prefixOut, materialized);
    return ADD_TO_LAUNCHER_LIST_AICORE(AttnResFwd,
        OP_INPUT(prefix, blocks, proj, norm, addend, outputNorm),
        OP_OUTPUT(output, prefixOut, materialized),
        OP_ATTR(static_cast<float>(eps), false, validBlocks, blockTokenStride,
                blockWriteIdx, static_cast<float>(outputNormEps), saveMaterialized,
                mix, fuseAdd, optimizePrefill));
}
} // namespace l0op

extern "C" aclnnStatus aclnnAttnResFwdGetWorkspaceSize(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool saveMaterialized, bool mix, bool fuseAdd, bool optimizePrefill,
    aclTensor *output, aclTensor *prefixOut, aclTensor *materialized,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnAttnResFwd,
        DFX_IN(prefix, blocks, proj, norm, addend, outputNorm, eps, validBlocks,
               blockTokenStride, blockWriteIdx, outputNormEps, saveMaterialized,
               mix, fuseAdd, optimizePrefill),
        DFX_OUT(output, prefixOut, materialized));
    return GetWorkspaceSize<false>(prefix, blocks, proj, norm, addend, outputNorm, nullptr, eps,
        validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, saveMaterialized, mix,
        fuseAdd, optimizePrefill, output, prefixOut, materialized, workspaceSize, executor, [] { return true; },
        [&](aclOpExecutor *exec) {
            return l0op::AttnResFwd(prefix, blocks, proj, norm, addend, outputNorm, eps,
                validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, saveMaterialized,
                mix, fuseAdd, optimizePrefill, output, prefixOut, materialized, exec);
        });
}

extern "C" aclnnStatus aclnnAttnResFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAttnResFwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
