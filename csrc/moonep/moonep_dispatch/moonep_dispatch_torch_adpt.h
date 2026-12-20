// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/types.h>

namespace ascend_moonep::ops {

void MoonEPDispatch(
    torch::Tensor hidden_sh,
    c10::optional<torch::Tensor> route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    c10::optional<torch::Tensor> route_weights_buf,
    torch::Tensor sync_buffer,
    int64_t S,
    int64_t num_valid_tokens,
    int64_t H,
    int64_t K,
    int64_t R,
    int64_t rank,
    bool use_udma);

void MoonEPMxfp8Dispatch(
    const torch::Tensor& input,
    const torch::Tensor& input_scales,
    const torch::Tensor& output,
    const torch::Tensor& output_scales,
    const torch::Tensor& row_bound,
    const c10::optional<torch::Tensor>& packed_input,
    const c10::optional<torch::Tensor>& route_weights,
    const torch::Tensor& dst,
    const torch::Tensor& dup_groups,
    const torch::Tensor& dup_loffs,
    const torch::Tensor& dup_counts,
    const torch::Tensor& hidden_buf,
    const c10::optional<torch::Tensor>& route_weights_buf,
    const torch::Tensor& sync_buffer,
    int64_t S,
    int64_t num_valid_tokens,
    int64_t K,
    int64_t R,
    int64_t rank,
    bool use_source_dedup,
    bool use_udma);

}  // namespace ascend_moonep::ops
