#include "aclnn_mla_prolog_qc_qr_split_serial.h"
#include "mla_prolog_qc_qr_split_serial_l0.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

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
    auto out = l0op::MlaPrologQcQrSplitSerial(input, ropeSin, ropeCos, dequantScaleW, dequantScaleX,
                                        numHeads, dimHead, dimRope, tokenGroup, uniqueExecutor.get());
    CHECK_RET(out[0] != nullptr && out[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copyRet = l0op::ViewCopy(out[0], qc, uniqueExecutor.get());
    CHECK_RET(copyRet != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto ropeCopyRet = l0op::ViewCopy(out[1], queryRope, uniqueExecutor.get());
    CHECK_RET(ropeCopyRet != nullptr, ACLNN_ERR_INNER_NULLPTR);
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
