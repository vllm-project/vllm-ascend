#include "mla_prolog_norm_serial_l0.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MlaPrologNormSerial);

namespace {
void UseViewShapeForNdTensor(const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return;
    }
    auto* ndTensor = const_cast<aclTensor*>(tensor);
    const auto& shape = tensor->GetViewShape();
    ndTensor->SetStorageShape(shape);
    ndTensor->SetOriginalShape(shape);
    ndTensor->SetStorageFormat(Format::FORMAT_ND);
    ndTensor->SetOriginalFormat(Format::FORMAT_ND);
    ndTensor->SetViewFormat(Format::FORMAT_ND);
}
} // namespace

const aclTensor* MlaPrologNormSerial(const aclTensor* x, const aclTensor* gammaQ, const aclTensor* gammaKv,
                               const aclTensor* sin, const aclTensor* cos, const aclTensor* index,
                               const aclTensor* clipAlpha, const aclTensor* smoothScales, aclTensor* kvCache,
                               aclTensor* krCache, const aclTensor* dequantScaleW, const aclTensor* dequantScaleX,
                               aclTensor* normalized, aclTensor* quantized,
                               aclTensor* quantScale, int64_t weightQuantMode, int64_t kvCacheQuantMode,
                               int64_t tileSize, float epsQ, float epsKv, const char* cacheMode,
                               double qcQrScale, double kcScale, aclOpExecutor* executor)
{
    L0_DFX(MlaPrologNormSerial, x, gammaQ, gammaKv, sin, cos, index, clipAlpha, smoothScales, kvCache, krCache,
           dequantScaleW, dequantScaleX, normalized, quantized, quantScale, weightQuantMode, kvCacheQuantMode,
           tileSize, epsQ, epsKv, cacheMode, qcQrScale, kcScale);
    const aclTensor* tensors[] = {x, gammaQ, gammaKv, sin, cos, index, clipAlpha, smoothScales,
                                  kvCache, krCache, dequantScaleW, dequantScaleX,
                                  normalized, quantized, quantScale};
    for (const auto* tensor : tensors) {
        UseViewShapeForNdTensor(tensor);
    }
    auto ret = INFER_SHAPE(MlaPrologNormSerial,
                           OP_INPUT(x, gammaQ, gammaKv, sin, cos, index, clipAlpha, smoothScales,
                                    kvCache, krCache, dequantScaleW, dequantScaleX),
                           OP_OUTPUT(normalized, quantized, quantScale, kvCache, krCache),
                           OP_ATTR(weightQuantMode, kvCacheQuantMode, tileSize, epsQ, epsKv,
                                   cacheMode, static_cast<float>(qcQrScale), static_cast<float>(kcScale)));
    OP_CHECK_INFERSHAPE(ret != ACLNN_SUCCESS, return nullptr, "InferShape failed");
    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MlaPrologNormSerial,
        OP_INPUT(x, gammaQ, gammaKv, sin, cos, index, clipAlpha, smoothScales,
                 kvCache, krCache, dequantScaleW, dequantScaleX),
        OP_OUTPUT(normalized, quantized, quantScale, kvCache, krCache),
        OP_ATTR(weightQuantMode, kvCacheQuantMode, tileSize, epsQ, epsKv, cacheMode,
                static_cast<float>(qcQrScale), static_cast<float>(kcScale)));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr, "failed to add launch task");
    return normalized;
}
} // namespace l0op
