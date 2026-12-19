// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/types.h>

namespace ascend_moonep::ops {

int64_t CombineWorkspaceBytes(int64_t tokens, int64_t hidden, int64_t topk, int64_t ranks);

void CombineWeighted(at::Tensor hidden_buf, at::Tensor weights, at::Tensor dst,
                     at::Tensor dup_groups, at::Tensor dup_loffs, at::Tensor dup_counts, at::Tensor output,
                     int64_t tokens, int64_t valid_tokens, int64_t hidden, int64_t topk, int64_t ranks,
                     int64_t rank, const std::optional<at::Tensor>& sync, const std::optional<at::Tensor>& scratch);

}  // namespace ascend_moonep::ops
