// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "deterministic_utils.h"

#include <ATen/Context.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/framework/OpParamMaker.h>

namespace vllm_ascend {

void ApplyDeterminismBeforeWorkspaceQuery()
{
    at_npu::native::ApplyDeterministicLevel(
        c10_npu::GetDeterministicLevel(), at::globalContext().deterministicAlgorithms(), /*isOpapi=*/true);
}

}  // namespace vllm_ascend
