// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef MLA_PROLOG_QC_QR_SPLIT_SERIAL_L0_H
#define MLA_PROLOG_QC_QR_SPLIT_SERIAL_L0_H

#include <array>

#include "opdev/op_executor.h"

namespace l0op {
const std::array<const aclTensor *, 2> MlaPrologQcQrSplitSerial(
    const aclTensor *input, const aclTensor *ropeSin, const aclTensor *ropeCos,
    const aclTensor *dequantScaleW, const aclTensor *dequantScaleX,
    aclTensor *qcOut, aclTensor *qrOut,
    int64_t numHeads, int64_t dimHead, int64_t dimRope, int64_t tokenGroup,
    aclOpExecutor *executor);
} // namespace l0op

#endif // MLA_PROLOG_QC_QR_SPLIT_SERIAL_L0_H
