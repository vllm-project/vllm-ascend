// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "aclnn_mla_prolog_qc_qr_split_serial.h"
#include "mla_prolog_qc_qr_split_serial_l0.h"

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
bool IsDirectNdOutput(const aclTensor *tensor)
{
    return tensor != nullptr && IsContiguous(tensor) && !IsPrivateFormat(tensor->GetStorageFormat());
}

aclTensor *CreateNdView(const aclTensor *tensor, aclOpExecutor *executor)
{
    if (tensor == nullptr) {
        return nullptr;
    }
    const auto &viewShape = tensor->GetViewShape();
    aclTensor *view = executor->CreateView(tensor, viewShape, tensor->GetViewOffset());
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

const aclTensor *PrepareInputNd(const aclTensor *tensor, aclOpExecutor *executor, bool &ok)
{
    if (tensor == nullptr || tensor->IsEmpty()) {
        return tensor;
    }
    if (IsPrivateFormat(tensor->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "private storage format is not supported for MlaPrologQcQrSplitSerial inputs");
        ok = false;
        return nullptr;
    }
    const aclTensor *contig = l0op::Contiguous(tensor, executor);
    if (contig == nullptr) {
        ok = false;
        return nullptr;
    }
    aclTensor *view = CreateNdView(contig, executor);
    if (view == nullptr) {
        ok = false;
    }
    return view;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMlaPrologQcQrSplitSerialGetWorkspaceSize(const aclTensor *input,
    const aclTensor *ropeSin, const aclTensor *ropeCos,
    const aclTensor *dequantScaleW, const aclTensor *dequantScaleX,
    aclTensor *qc, aclTensor *queryRope,
    int64_t numHeads, int64_t dimHead, int64_t dimRope, int64_t tokenGroup,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnMlaPrologQcQrSplitSerial,
                   DFX_IN(input, ropeSin, ropeCos, dequantScaleW, dequantScaleX,
                          numHeads, dimHead, dimRope, tokenGroup),
                   DFX_OUT(qc, queryRope));
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(input, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(qc, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(queryRope, return ACLNN_ERR_PARAM_NULLPTR);
    const bool validIn = (input->GetDataType() == DataType::DT_BF16) ||
                         (input->GetDataType() == DataType::DT_INT32);
    OP_CHECK(validIn && qc->GetDataType() == DataType::DT_BF16 &&
                 queryRope->GetDataType() == DataType::DT_BF16,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "input must be BF16/INT32 and outputs must be BF16"),
             return ACLNN_ERR_PARAM_INVALID);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    bool ok = true;
    const aclTensor *inputNd = PrepareInputNd(input, uniqueExecutor.get(), ok);
    const aclTensor *sinNd = PrepareInputNd(ropeSin, uniqueExecutor.get(), ok);
    const aclTensor *cosNd = PrepareInputNd(ropeCos, uniqueExecutor.get(), ok);
    const aclTensor *dqwNd = PrepareInputNd(dequantScaleW, uniqueExecutor.get(), ok);
    const aclTensor *dqxNd = PrepareInputNd(dequantScaleX, uniqueExecutor.get(), ok);
    CHECK_RET(ok, ACLNN_ERR_PARAM_INVALID);

    const bool directQc = IsDirectNdOutput(qc);
    const bool directQr = IsDirectNdOutput(queryRope);
    aclTensor *qcDirect = directQc ? CreateNdView(qc, uniqueExecutor.get()) : nullptr;
    aclTensor *qrDirect = directQr ? CreateNdView(queryRope, uniqueExecutor.get()) : nullptr;
    CHECK_RET((!directQc || qcDirect != nullptr) && (!directQr || qrDirect != nullptr), ACLNN_ERR_INNER_NULLPTR);

    auto out = l0op::MlaPrologQcQrSplitSerial(
        inputNd, sinNd, cosNd, dqwNd, dqxNd,
        qcDirect, qrDirect,
        numHeads, dimHead, dimRope, tokenGroup, uniqueExecutor.get());
    CHECK_RET(out[0] != nullptr && out[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (!directQc) {
        auto copyRet = l0op::ViewCopy(out[0], qc, uniqueExecutor.get());
        CHECK_RET(copyRet != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (!directQr) {
        auto ropeCopyRet = l0op::ViewCopy(out[1], queryRope, uniqueExecutor.get());
        CHECK_RET(ropeCopyRet != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMlaPrologQcQrSplitSerial(void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMlaPrologQcQrSplitSerial);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
