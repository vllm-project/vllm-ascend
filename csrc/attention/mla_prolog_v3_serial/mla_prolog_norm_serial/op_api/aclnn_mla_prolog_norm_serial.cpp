#include "aclnn_mla_prolog_norm_serial.h"
#include "mla_prolog_norm_serial_l0.h"

#include <cmath>
#include <cstring>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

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
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto out = l0op::MlaPrologNormSerial(
        x, gammaQ, gammaKv, sin, cos, index, clipAlpha, smoothScales, kvCache, krCache,
        dequantScaleW, dequantScaleX, normalized, quantized, quantScale,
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
