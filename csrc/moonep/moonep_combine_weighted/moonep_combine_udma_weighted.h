#pragma once

#include <cstdint>
#include <torch/extension.h>

namespace ascend_moonep::ops {

struct UdmaCombineWorkspaceLayout {
    uint64_t hidden_bytes;
    uint64_t routing_bytes;
    uint64_t total_bytes;
};

UdmaCombineWorkspaceLayout GetUdmaCombineWorkspaceLayout(int64_t S, int64_t H, int64_t K, int64_t R);

// The local workspace holds gathered rows and normalized destinations.
void MoonEPUdmaCombineWeighted(
    torch::Tensor hidden_nvsh, torch::Tensor source_topk_weights_sk,
    torch::Tensor sync_buffer, torch::Tensor dst,
    torch::Tensor dup_groups, torch::Tensor dup_loffs, torch::Tensor dup_counts,
    torch::Tensor output_sh, int64_t S, int64_t num_valid_tokens,
    int64_t H, int64_t K, int64_t R, int64_t rank,
    torch::Tensor local_workspace, const UdmaCombineWorkspaceLayout& workspace);

}  // namespace ascend_moonep::ops
