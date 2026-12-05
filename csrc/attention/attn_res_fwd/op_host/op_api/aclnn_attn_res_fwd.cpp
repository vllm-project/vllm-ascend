// SPDX-License-Identifier: Apache-2.0
#include "aclnn_attn_res_fwd.h"
#include <cstdint>
#include <limits>
#include "../../attn_res_fwd_validation.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
using namespace op;
namespace {
bool HasContiguousView(const aclTensor *tensor)
{
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    uint64_t expected = 1;
    for (size_t dim = shape.GetDimNum(); dim > 0; --dim) {
        const int64_t size = shape.GetDim(dim - 1);
        if (size < 0) return false;
        if (size == 0) return true;
        if (size > 1 && (strides[dim - 1] < 0 || static_cast<uint64_t>(strides[dim - 1]) != expected)) {
            return false;
        }
        if (expected > std::numeric_limits<int64_t>::max() / static_cast<uint64_t>(size)) return false;
        expected *= static_cast<uint64_t>(size);
    }
    return true;
}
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
OP_TYPE_REGISTER(AttnResFwd);
OP_TYPE_REGISTER(AttnResFwdWithExpertAdd);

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

namespace {
template <bool EXPERT_ADD>
aclnnStatus GetWorkspaceSize(
    const aclTensor *prefix, const aclTensor *blocks, const aclTensor *proj,
    const aclTensor *norm, const aclTensor *addend, const aclTensor *outputNorm,
    const aclTensor *expertAddend,
    double eps, int64_t validBlocks, int64_t blockTokenStride, int64_t blockWriteIdx,
    double outputNormEps, bool saveMaterialized, bool mix, bool fuseAdd, bool optimizePrefill,
    aclTensor *output, aclTensor *prefixOut, aclTensor *materialized,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!prefix || !blocks || !proj || !norm || !addend || !outputNorm ||
        !output || !prefixOut || (!EXPERT_ADD && !materialized) || !workspaceSize || !executor ||
        !AttnResFwd::IsValidNormEpsilon(eps) || !AttnResFwd::IsValidNormEpsilon(outputNormEps, true)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const aclTensor *tensors[] = {prefix, blocks, proj, norm, addend, outputNorm, output, prefixOut, materialized};
    constexpr size_t tensorCount = EXPERT_ADD ? 8 : 9;
    for (size_t i = 0; i < tensorCount; ++i) {
        if (tensors[i]->GetDataType() != DataType::DT_BF16) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const auto &prefixShape = prefix->GetViewShape();
    const auto &bankShape = blocks->GetViewShape();
    const auto &projShape = proj->GetViewShape();
    const auto &normShape = norm->GetViewShape();
    if (prefixShape.GetDimNum() != 2 || bankShape.GetDimNum() != 3 ||
        bankShape.GetDim(0) != prefixShape.GetDim(0) || bankShape.GetDim(2) != prefixShape.GetDim(1) ||
        projShape.GetDimNum() != 2 || projShape.GetDim(0) != 1 || projShape.GetDim(1) != prefixShape.GetDim(1) ||
        normShape.GetDimNum() != 1 || normShape.GetDim(0) != prefixShape.GetDim(1)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto samePrefixShape = [&prefixShape](const aclTensor *tensor) {
        const auto &shape = tensor->GetViewShape();
        return shape.GetDimNum() == 2 && shape.GetDim(0) == prefixShape.GetDim(0) &&
            shape.GetDim(1) == prefixShape.GetDim(1);
    };
    const auto &outputNormShape = outputNorm->GetViewShape();
    if (!samePrefixShape(output) || !samePrefixShape(prefixOut) ||
        (!EXPERT_ADD && !samePrefixShape(materialized)) ||
        (fuseAdd && !samePrefixShape(addend)) ||
        (outputNormEps > 0 && (outputNormShape.GetDimNum() != 1 ||
                              outputNormShape.GetDim(0) != prefixShape.GetDim(1)))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto &bankStrides = blocks->GetViewStrides();
    if (!AttnResFwd::IsValidBankExtent(prefixShape.GetDim(0), bankShape.GetDim(1), prefixShape.GetDim(1),
                                      validBlocks, blockTokenStride, blockWriteIdx) ||
        bankStrides[2] != 1 || bankStrides[1] != prefixShape.GetDim(1) || bankStrides[0] != blockTokenStride ||
        !HasContiguousView(prefix) || !HasContiguousView(proj) || !HasContiguousView(norm) ||
        !HasContiguousView(output) || !HasContiguousView(prefixOut) ||
        (!EXPERT_ADD && !HasContiguousView(materialized)) ||
        (fuseAdd && !HasContiguousView(addend)) || (outputNormEps > 0 && !HasContiguousView(outputNorm))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if constexpr (EXPERT_ADD) {
        if (expertAddend == nullptr || expertAddend->GetDataType() != DataType::DT_BF16 ||
            !samePrefixShape(expertAddend) || !HasContiguousView(expertAddend) ||
            (!output->IsEmpty() && !CanWriteBuffers(prefix, blocks, proj, norm, addend, outputNorm, expertAddend,
                outputNormEps > 0, blockWriteIdx >= 0, output, prefixOut))) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        expertAddend->SetOriginalShape(expertAddend->GetViewShape());
    }
    // Match the existing AttnRes ACLNN entry: external tensors carry their
    // logical dimensions in the view shape. This is host metadata only.
    for (size_t i = 0; i < tensorCount; ++i) {
        tensors[i]->SetOriginalShape(tensors[i]->GetViewShape());
    }
    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    if (output->IsEmpty()) {
        *workspaceSize = 0;
        exec.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // The torch adapter validates contiguous rows. Pass the original bank to
    // the kernel; packing its valid prefix would add a launch after every RS.
    aclnnStatus ret;
    if constexpr (EXPERT_ADD) {
        ret = l0op::AttnResFwdWithExpertAdd(prefix, blocks, proj, norm, addend, outputNorm, expertAddend, eps,
            validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, optimizePrefill, output, prefixOut, exec.get());
    } else {
        ret = l0op::AttnResFwd(prefix, blocks, proj, norm, addend, outputNorm, eps,
            validBlocks, blockTokenStride, blockWriteIdx, outputNormEps, saveMaterialized,
            mix, fuseAdd, optimizePrefill, output, prefixOut, materialized, exec.get());
    }
    if (ret != ACLNN_SUCCESS) return ret;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
} // namespace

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
        fuseAdd, optimizePrefill, output, prefixOut, materialized, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnAttnResFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAttnResFwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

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
        output, prefixOut, nullptr, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnAttnResFwdWithExpertAdd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAttnResFwdWithExpertAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
