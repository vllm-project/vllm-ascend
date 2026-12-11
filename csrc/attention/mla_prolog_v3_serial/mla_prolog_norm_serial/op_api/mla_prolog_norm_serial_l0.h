// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef MLA_PROLOG_NORM_SERIAL_L0_H
#define MLA_PROLOG_NORM_SERIAL_L0_H

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* MlaPrologNormSerial(const aclTensor* x, const aclTensor* gammaQ, const aclTensor* gammaKv,
                                     const aclTensor* sin, const aclTensor* cos, const aclTensor* index,
                                     const aclTensor* clipAlpha, const aclTensor* smoothScales, aclTensor* kvCache,
                                     aclTensor* krCache, const aclTensor* dequantScaleW, const aclTensor* dequantScaleX,
                                     aclTensor* normalized, aclTensor* quantized,
                                     aclTensor* quantScale, int64_t weightQuantMode, int64_t kvCacheQuantMode,
                                     int64_t tileSize, float epsQ, float epsKv, const char* cacheMode,
                                     double qcQrScale, double kcScale, aclOpExecutor* executor);
} // namespace l0op

#endif // MLA_PROLOG_NORM_SERIAL_L0_H
