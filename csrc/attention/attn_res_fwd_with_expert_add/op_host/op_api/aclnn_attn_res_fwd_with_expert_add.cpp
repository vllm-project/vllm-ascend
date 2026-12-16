// SPDX-License-Identifier: Apache-2.0
#include "aclnn_attn_res_fwd_with_expert_add.h"
#include "../../../attn_res_fwd/op_host/op_api/attn_res_fwd_workspace.h"

#include <cstdint>

namespace {
// Bounding byte ranges account for views with nonzero offsets and for padded bank rows.
struct ByteRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;
};

bool GetBf16ByteRange(const aclTensor *tensor, ByteRange &range)
{
    if (tensor->IsEmpty()) return true;
    const auto storage = tensor->GetStorageAddr();
    const int64_t offset = tensor->GetViewOffset();
    if (storage == nullptr || offset < 0) return false;
    const auto base = reinterpret_cast<uintptr_t>(storage);
    constexpr auto bytes = sizeof(uint16_t);
    const uint64_t limit = (std::numeric_limits<uintptr_t>::max() - base) / bytes;
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    uint64_t last = static_cast<uint64_t>(offset);
    if (last >= limit) return false;
    for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
        const int64_t size = shape.GetDim(axis);
        if (size <= 0) return false;
        if (size == 1) continue;
        if (strides[axis] < 0 || static_cast<uint64_t>(strides[axis]) > (limit - last - 1) / (size - 1)) {
            return false;
        }
        last += static_cast<uint64_t>(size - 1) * static_cast<uint64_t>(strides[axis]);
    }
    range = {base + static_cast<uintptr_t>(offset) * bytes, base + (last + 1) * bytes};
    return true;
}

bool Overlaps(const ByteRange &left, const ByteRange &right)
{
    return left.begin < left.end && right.begin < right.end && left.begin < right.end && right.begin < left.end;
}

bool CanWriteBuffers(const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm, const aclTensor *expertAddend,
    bool useOutputNorm, bool writeBank, const aclTensor *output, const aclTensor *prefixOut)
{
    ByteRange bank, hidden, raw;
    if (!GetBf16ByteRange(blocks, bank) || !GetBf16ByteRange(output, hidden) ||
        !GetBf16ByteRange(prefixOut, raw) || Overlaps(hidden, raw) ||
        Overlaps(hidden, bank) || Overlaps(raw, bank)) {
        return false;
    }
    for (const auto *input : {prefix, proj, norm, addend, expertAddend, useOutputNorm ? outputNorm : nullptr}) {
        if (input == nullptr) continue;
        ByteRange view;
        if (!GetBf16ByteRange(input, view) || Overlaps(hidden, view) || Overlaps(raw, view) ||
            (writeBank && Overlaps(bank, view))) {
            return false;
        }
    }
    return true;
}
} // namespace

namespace l0op {
OP_TYPE_REGISTER(AttnResFwdWithExpertAdd);

aclnnStatus AttnResFwdWithExpertAdd(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    const aclTensor *expertAddend,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool optimizePrefill,
    aclTensor *output, aclTensor *prefixOut, aclOpExecutor *executor)
{
    L0_DFX(AttnResFwdWithExpertAdd, prefix, blocks, proj, norm, addend, outputNorm, expertAddend, eps,
           validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, optimizePrefill, output, prefixOut);
    return ADD_TO_LAUNCHER_LIST_AICORE(AttnResFwdWithExpertAdd,
        OP_INPUT(prefix, blocks, proj, norm, addend, outputNorm, expertAddend),
        OP_OUTPUT(output, prefixOut),
        OP_ATTR(static_cast<float>(eps), false, validBlocks, blockTokenStride,
                blockWriteIdx, static_cast<float>(outputNormEps), false, true, true, optimizePrefill));
}
} // namespace l0op

extern "C" aclnnStatus aclnnAttnResFwdWithExpertAddGetWorkspaceSize(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    const aclTensor *expertAddend,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool optimizePrefill, aclTensor *output, aclTensor *prefixOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnAttnResFwdWithExpertAdd,
        DFX_IN(prefix, blocks, proj, norm, addend, outputNorm, expertAddend, eps, validBlocks,
               blockTokenStride, blockWriteIdx, outputNormEps, optimizePrefill),
        DFX_OUT(output, prefixOut));
    return GetWorkspaceSize<true>(prefix, blocks, proj, norm, addend, outputNorm, expertAddend, eps,
        validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, false, true, true, optimizePrefill,
        output, prefixOut, nullptr, workspaceSize, executor,
        [&] {
            return CanWriteBuffers(prefix, blocks, proj, norm, addend, outputNorm, expertAddend,
                outputNormEps > 0, blockWriteIdx >= 0, output, prefixOut);
        },
        [&](aclOpExecutor *exec) {
            return l0op::AttnResFwdWithExpertAdd(prefix, blocks, proj, norm, addend, outputNorm, expertAddend,
                eps, validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, optimizePrefill,
                output, prefixOut, exec);
        });
}

extern "C" aclnnStatus aclnnAttnResFwdWithExpertAdd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAttnResFwdWithExpertAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
