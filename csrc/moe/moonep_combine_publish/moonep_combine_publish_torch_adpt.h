// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/types.h>

namespace ascend_moonep::ops {

void CombinePublish(const at::Tensor& source, const std::optional<at::Tensor>& counts,
                    bool clear_tail, at::Tensor& destination);

}  // namespace ascend_moonep::ops
