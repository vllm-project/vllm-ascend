#include "mla_prolog_qc_qr_split_l0.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MlaPrologQcQrSplit);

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
}

const std::array<const aclTensor *, 2> MlaPrologQcQrSplit(const aclTensor *input,
    const aclTensor *ropeSin, const aclTensor *ropeCos, int64_t numHeads, int64_t dimHead, int64_t dimRope,
    int64_t tokenGroup, aclOpExecutor *executor)
{
    L0_DFX(MlaPrologQcQrSplit, input, ropeSin, ropeCos, numHeads, dimHead, dimRope, tokenGroup);
    UseViewShapeForNdTensor(input);
    UseViewShapeForNdTensor(ropeSin);
    UseViewShapeForNdTensor(ropeCos);
    auto qc = executor->AllocTensor(input->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND);
    auto qr = executor->AllocTensor(input->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND);
    OP_CHECK(qc != nullptr && qr != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocTensor failed"),
             return {});
    auto ret = INFER_SHAPE(MlaPrologQcQrSplit, OP_INPUT(input, ropeSin, ropeCos), OP_OUTPUT(qc, qr),
                           OP_ATTR(numHeads, dimHead, dimRope, tokenGroup));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "InferShape failed"),
             return {});
    ret = ADD_TO_LAUNCHER_LIST_AICORE(MlaPrologQcQrSplit, OP_INPUT(input, ropeSin, ropeCos),
                                      OP_OUTPUT(qc, qr), OP_ATTR(numHeads, dimHead, dimRope, tokenGroup));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "failed to add launch task"),
             return {});
    return {qc, qr};
}
}
