// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Exercise the exact scalar AICPU implementation with CPU tensors and no CANN runtime.
#include "hisparse_prepare_plan.h"

extern "C" bool run_plan(int32_t** p, const int64_t* dims, int32_t pageStride) {
  const hisparse_plan::Batch batch{dims[0],
                                   dims[1],
                                   dims[2],
                                   dims[3],
                                   pageStride,
                                   p[0],
                                   p[1],
                                   p[2],
                                   p[3],
                                   {p[4], dims[4], dims[5]},
                                   {p[5], dims[6], dims[7]},
                                   {p[6], dims[8], dims[9]},
                                   p[7],
                                   p[8],
                                   p[9],
                                   p[10],
                                   p[11],
                                   p[12],
                                   p[13],
                                   p[14],
                                   p[15],
                                   p[16]};
  return hisparse_plan::Prepare(batch);
}
