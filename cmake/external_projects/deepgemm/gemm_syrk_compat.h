// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <aclnnop/aclnn_gemm_syrk.h>
#include <cstdint>
#include <type_traits>

// The CANN headers expose either the original SYRK workspace query or a
// version with an extra cube math type. DeepGEMM uses the original call shape.
template <typename Query>
inline aclnnStatus vllm_deepgemm_gemm_syrk_workspace(Query query, const aclTensor* self, aclTensor* out,
                                                     const aclScalar* alpha, const aclScalar* beta, bool transpose,
                                                     const char* fill_mode, uint64_t* workspace_size,
                                                     aclOpExecutor** executor) {
  if constexpr (std::is_invocable_v<Query, const aclTensor*, aclTensor*, const aclScalar*, const aclScalar*, bool,
                                    const char*, int8_t, uint64_t*, aclOpExecutor**>) {
    constexpr int8_t keep_dtype = 0;
    return query(self, out, alpha, beta, transpose, fill_mode, keep_dtype, workspace_size, executor);
  } else {
    return query(self, out, alpha, beta, transpose, fill_mode, workspace_size, executor);
  }
}

#define aclnnGemmSyrkGetWorkspaceSize(...) \
  vllm_deepgemm_gemm_syrk_workspace(::aclnnGemmSyrkGetWorkspaceSize, __VA_ARGS__)
