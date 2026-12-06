#ifndef MLA_PROLOG_QC_QR_SPLIT_L0_H
#define MLA_PROLOG_QC_QR_SPLIT_L0_H

#include "opdev/op_executor.h"

#include <array>

namespace l0op {
const std::array<const aclTensor *, 2> MlaPrologQcQrSplit(const aclTensor *input,
    const aclTensor *ropeSin, const aclTensor *ropeCos, int64_t numHeads, int64_t dimHead, int64_t dimRope,
    int64_t tokenGroup, aclOpExecutor *executor);
}

#endif
