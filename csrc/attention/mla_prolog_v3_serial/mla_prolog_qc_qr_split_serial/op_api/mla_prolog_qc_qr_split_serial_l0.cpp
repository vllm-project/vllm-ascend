#include "mla_prolog_qc_qr_split_serial_l0.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MlaPrologQcQrSplitSerial);

namespace {
void UseViewShapeForNdTensor(const aclTensor *tensor)
{
    if (tensor == nullptr) {
        return;
    }
    auto *mutableTensor = const_cast<aclTensor *>(tensor);
    const auto &viewShape = tensor->GetViewShape();
    mutableTensor->SetStorageShape(viewShape);
    mutableTensor->SetOriginalShape(viewShape);
    mutableTensor->SetStorageFormat(Format::FORMAT_ND);
    mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
    mutableTensor->SetViewFormat(Format::FORMAT_ND);
}
} // namespace

const std::array<const aclTensor *, 2> MlaPrologQcQrSplitSerial(const aclTensor *input,
    const aclTensor *ropeSin, const aclTensor *ropeCos,
    const aclTensor *dequantScaleW, const aclTensor *dequantScaleX,
    int64_t numHeads, int64_t dimHead, int64_t dimRope,
    int64_t tokenGroup, aclOpExecutor *executor)
{
    L0_DFX(MlaPrologQcQrSplitSerial, input, ropeSin, ropeCos, dequantScaleW, dequantScaleX,
           numHeads, dimHead, dimRope, tokenGroup);
    UseViewShapeForNdTensor(input);
    UseViewShapeForNdTensor(ropeSin);
    UseViewShapeForNdTensor(ropeCos);
    UseViewShapeForNdTensor(dequantScaleW);
    UseViewShapeForNdTensor(dequantScaleX);
    auto qc = executor->AllocTensor(DataType::DT_BF16, Format::FORMAT_ND, Format::FORMAT_ND);
    auto qr = executor->AllocTensor(DataType::DT_BF16, Format::FORMAT_ND, Format::FORMAT_ND);
    OP_CHECK(qc != nullptr && qr != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocTensor failed"),
             return {});
    auto ret = INFER_SHAPE(MlaPrologQcQrSplitSerial,
                           OP_INPUT(input, ropeSin, ropeCos, dequantScaleW, dequantScaleX),
                           OP_OUTPUT(qc, qr),
                           OP_ATTR(numHeads, dimHead, dimRope, tokenGroup));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "InferShape failed"),
             return {});
    ret = ADD_TO_LAUNCHER_LIST_AICORE(MlaPrologQcQrSplitSerial,
                                      OP_INPUT(input, ropeSin, ropeCos, dequantScaleW, dequantScaleX),
                                      OP_OUTPUT(qc, qr),
                                      OP_ATTR(numHeads, dimHead, dimRope, tokenGroup));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "failed to add launch task"),
             return {});
    return {qc, qr};
}
}
