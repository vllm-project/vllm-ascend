// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <torch/library.h>

namespace vllm_ascend {
void register_kda_verify_ops(torch::Library& library);
}
