// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "aclnn_mla_prolog_norm_serial.h"
#include "mla_prolog_norm_serial_l0.h"

#include <cmath>
#include <cstring>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
bool IsContiguousNonPrivate(const aclTensor* tensor)
{
    if (tensor == nullptr || tensor->IsEmpty()) {
        return true;
    }
    return IsContiguous(tensor) && !IsPrivateFormat(tensor->GetStorageFormat());
}

aclTensor* CreateNdView(const aclTensor* tensor, aclOpExecutor* executor)
{
    if (tensor == nullptr) {
        return nullptr;
    }
    const auto& viewShape = tensor->GetViewShape();
    aclTensor* view = executor->CreateView(tensor, viewShape, tensor->GetViewOffset());
    if (view == nullptr) {
        return nullptr;
    }
    view->SetStorageShape(viewShape);
    view->SetOriginalShape(viewShape);
    view->SetStorageFormat(Format::FORMAT_ND);
    view->SetOriginalFormat(Format::FORMAT_ND);
    view->SetViewFormat(Format::FORMAT_ND);
    return view;
}

const aclTensor* PrepareInputNd(const aclTensor* tensor, aclOpExecutor* executor, bool& ok)
{
    if (tensor == nullptr || tensor->IsEmpty()) {
        return tensor;
    }
    if (IsPrivateFormat(tensor->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "private storage format is not supported for MlaPrologNormSerial inputs");
        ok = false;
        return nullptr;
    }
    const aclTensor* contig = l0op::Contiguous(tensor, executor);
    if (contig == nullptr) {
        ok = false;
        return nullptr;
    }
    aclTensor* view = CreateNdView(contig, executor);
    if (view == nullptr) {
        ok = false;
    }
    return view;
}

aclTensor* PrepareOutputNd(aclTensor* tensor, aclOpExecutor* executor, bool& ok)
{
    if (tensor == nullptr || tensor->IsEmpty()) {
        return tensor;
    }
    aclTensor* view = CreateNdView(tensor, executor);
    if (view == nullptr) {
        ok = false;
    }
    return view;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMlaPrologNormSerialGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gammaQ, const aclTensor* gammaKv, const aclTensor* sin, const aclTensor* cos,
    const aclTensor* index, const aclTensor* clipAlpha, const aclTensor* smoothScales, aclTensor* kvCache,
    aclTensor* krCache, const aclTensor* dequantScaleW, const aclTensor* dequantScaleX,
    aclTensor* normalized, aclTensor* quantized, aclTensor* quantScale, int64_t weightQuantMode,
    int64_t kvCacheQuantMode, int64_t tileSize,
    double epsQ, double epsKv, const char* cacheMode, double qcQrScale, double kcScale,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnMlaPrologNormSerial,
        DFX_IN(x, gammaQ, gammaKv, sin, cos, index, clipAlpha, smoothScales, kvCache, krCache,
               dequantScaleW, dequantScaleX, weightQuantMode, kvCacheQuantMode, tileSize,
               epsQ, epsKv, cacheMode, qcQrScale, kcScale),
        DFX_OUT(normalized, quantized, quantScale, kvCache, krCache));
    const aclTensor* required[] = {x, gammaQ, gammaKv, kvCache, krCache, normalized, quantized, quantScale};
    for (const aclTensor* tensor : required) {
        OP_CHECK_NULL(tensor, return ACLNN_ERR_PARAM_NULLPTR);
    }
    OP_CHECK_NULL(cacheMode, return ACLNN_ERR_PARAM_NULLPTR);
    const bool paged = std::strcmp(cacheMode, "PA_BSND") == 0;
    if (paged && kvCache->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_NULL(index, return ACLNN_ERR_PARAM_NULLPTR);
    }
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(std::isfinite(epsQ) && std::isfinite(epsKv) && epsQ > 0 && epsKv > 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "invalid epsilon"), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(IsContiguousNonPrivate(kvCache) && IsContiguousNonPrivate(krCache) &&
                 IsContiguousNonPrivate(normalized) && IsContiguousNonPrivate(quantized) &&
                 IsContiguousNonPrivate(quantScale),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "outputs and in-place caches must be contiguous ND tensors"),
             return ACLNN_ERR_PARAM_INVALID);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    bool ok = true;
    const aclTensor* xNd = PrepareInputNd(x, uniqueExecutor.get(), ok);
    const aclTensor* gammaQNd = PrepareInputNd(gammaQ, uniqueExecutor.get(), ok);
    const aclTensor* gammaKvNd = PrepareInputNd(gammaKv, uniqueExecutor.get(), ok);
    const aclTensor* sinNd = PrepareInputNd(sin, uniqueExecutor.get(), ok);
    const aclTensor* cosNd = PrepareInputNd(cos, uniqueExecutor.get(), ok);
    const aclTensor* indexNd = PrepareInputNd(index, uniqueExecutor.get(), ok);
    const aclTensor* clipNd = PrepareInputNd(clipAlpha, uniqueExecutor.get(), ok);
    const aclTensor* smoothNd = PrepareInputNd(smoothScales, uniqueExecutor.get(), ok);
    const aclTensor* dqwNd = PrepareInputNd(dequantScaleW, uniqueExecutor.get(), ok);
    const aclTensor* dqxNd = PrepareInputNd(dequantScaleX, uniqueExecutor.get(), ok);
    aclTensor* kvCacheNd = PrepareOutputNd(kvCache, uniqueExecutor.get(), ok);
    aclTensor* krCacheNd = PrepareOutputNd(krCache, uniqueExecutor.get(), ok);
    aclTensor* normalizedNd = PrepareOutputNd(normalized, uniqueExecutor.get(), ok);
    aclTensor* quantizedNd = PrepareOutputNd(quantized, uniqueExecutor.get(), ok);
    aclTensor* quantScaleNd = PrepareOutputNd(quantScale, uniqueExecutor.get(), ok);
    CHECK_RET(ok, ACLNN_ERR_PARAM_INVALID);

    auto out = l0op::MlaPrologNormSerial(
        xNd, gammaQNd, gammaKvNd, sinNd, cosNd, indexNd, clipNd, smoothNd,
        kvCacheNd, krCacheNd, dqwNd, dqxNd, normalizedNd, quantizedNd, quantScaleNd,
        weightQuantMode, kvCacheQuantMode, tileSize, static_cast<float>(epsQ),
        static_cast<float>(epsKv), cacheMode, qcQrScale, kcScale, uniqueExecutor.get());
    CHECK_RET(out != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMlaPrologNormSerial(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMlaPrologNormSerial);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
