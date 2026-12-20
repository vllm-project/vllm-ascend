// SPDX-License-Identifier: Apache-2.0
#include "moonep_combine_weighted_torch_adpt.h"

#include <array>
#include <cstdint>
#include <limits>
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "ascend_moonep/kernels/types.h"
#include "runtime/aclnn_buffer.h"
#include "runtime/ops/tensor_checks.h"
#include "runtime/runtime_state.h"
#include "moonep_combine_udma_weighted.h"

namespace {

void LaunchMoonEPCombineWeightedKernel(
    torch::Tensor hidden_buf, torch::Tensor source_topk_weights_sk,
    torch::Tensor dst, torch::Tensor dup_groups, torch::Tensor dup_loffs,
    torch::Tensor dup_counts, torch::Tensor hidden_sk_out,
    const ascend_moonep::MoonEPCombineTilingData& tiling) {
    auto buf_source_topk_weights_sk = ByteView(source_topk_weights_sk);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_hidden_sk_out = ByteView(hidden_sk_out);
    const std::array<int64_t, 7> config = {
        tiling.rank, tiling.world_size, tiling.num_tokens, tiling.hidden,
        tiling.num_topk, tiling.num_valid_tokens, 0,
    };
    at::IntArrayRef launch_config(config);
    const at::Tensor unused;
    EXEC_NPU_CMD(aclnnMoonepCombineWeighted,
        hidden_buf, buf_source_topk_weights_sk, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_hidden_sk_out, unused, unused, unused);
}

void CheckSameDevice(
    const torch::Tensor& tensor,
    const torch::Tensor& reference,
    const char* name) {
    TORCH_CHECK(tensor.device() == reference.device(),
                name, " must be on the same NPU device as hidden_buf");
}

int64_t AlignUp8(int64_t n) {
    return ((n + 7) / 8) * 8;
}

}  // namespace

namespace ascend_moonep::ops {

void MoonEPCombineWeighted(
    torch::Tensor hidden_buf, torch::Tensor source_topk_weights_sk,
    torch::Tensor dst, torch::Tensor dup_groups, torch::Tensor dup_loffs,
    torch::Tensor dup_counts, torch::Tensor hidden_sk_out,
    int64_t S, int64_t num_valid_tokens, int64_t H, int64_t K,
    int64_t R, int64_t rank) {
    TORCH_CHECK(S > 0 && H > 0 && K > 0 && K <= 16 && R > 0,
                "weighted combine requires positive S/H/K/R and K<=16");
    TORCH_CHECK(rank >= 0 && rank < R, "invalid weighted combine rank");
    TORCH_CHECK(num_valid_tokens > 0 && num_valid_tokens <= S,
                "weighted combine requires explicit real tokens in [1,S]");
    TORCH_CHECK(S <= std::numeric_limits<int32_t>::max() / K / R,
                "weighted combine encoded destinations exceed int32");
    TORCH_CHECK(H % 16 == 0 && H * 16 + 16384 + 512 <= 192 * 1024,
                "weighted combine H exceeds native aligned UB capacity");
    const int64_t N = S * K;
    const int64_t stride = AlignUp8(K);
    CheckNpuContiguous(hidden_buf, "hidden_buf");
    CheckNpuContiguous(source_topk_weights_sk, "source_topk_weights_sk");
    CheckNpuContiguous(dst, "dst");
    CheckNpuContiguous(dup_groups, "dup_groups");
    CheckNpuContiguous(dup_loffs, "dup_loffs");
    CheckNpuContiguous(dup_counts, "dup_counts");
    CheckNpuContiguous(hidden_sk_out, "hidden_sk_out");
    for (const auto& tensor : {source_topk_weights_sk, dst, dup_groups,
                              dup_loffs, dup_counts, hidden_sk_out}) {
        CheckSameDevice(tensor, hidden_buf, "weighted combine tensor");
    }
    TORCH_CHECK(hidden_buf.scalar_type() == torch::kBFloat16 &&
                hidden_buf.dim() == 2 && hidden_buf.size(0) >= N &&
                hidden_buf.size(1) == H, "hidden_buf must be bf16 [>=S*K,H]");
    TORCH_CHECK(source_topk_weights_sk.scalar_type() == torch::kFloat32 &&
                source_topk_weights_sk.dim() == 2 &&
                source_topk_weights_sk.size(0) == S &&
                source_topk_weights_sk.size(1) == stride,
                "source_topk_weights_sk must be fp32 [S,align8(K)]");
    CheckRoutingTableShapes(dst, dup_groups, dup_loffs, dup_counts, N);
    TORCH_CHECK(hidden_sk_out.scalar_type() == torch::kBFloat16 &&
                hidden_sk_out.dim() == 2 && hidden_sk_out.size(0) == S &&
                hidden_sk_out.size(1) == H, "hidden_sk_out must be bf16 [S,H]");
    MoonEPCombineTilingData tiling{};
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.world_size = static_cast<uint32_t>(R);
    tiling.num_tokens = static_cast<uint32_t>(S);
    tiling.hidden = static_cast<uint32_t>(H);
    tiling.num_topk = static_cast<uint32_t>(K);
    tiling.block_dim = 32;
    tiling.num_valid_tokens = static_cast<uint32_t>(num_valid_tokens);
    LaunchMoonEPCombineWeightedKernel(hidden_buf, source_topk_weights_sk,
        dst, dup_groups, dup_loffs, dup_counts, hidden_sk_out, tiling);
}

int64_t CombineWorkspaceBytes(int64_t tokens, int64_t hidden, int64_t topk, int64_t ranks)
{
    return GetUdmaCombineWorkspaceLayout(tokens, hidden, topk, ranks).total_bytes;
}

void CombineWeighted(at::Tensor hidden_buf, at::Tensor weights, at::Tensor dst,
                     at::Tensor dup_groups, at::Tensor dup_loffs, at::Tensor dup_counts, at::Tensor output,
                     int64_t tokens, int64_t valid_tokens, int64_t hidden, int64_t topk, int64_t ranks,
                     int64_t rank, const std::optional<at::Tensor>& sync, const std::optional<at::Tensor>& scratch)
{
    const auto runtime = ReadRuntimeState();
    TORCH_CHECK(rank == runtime.rank, "rank does not match the active CANN-SHMEM PE");
    TORCH_CHECK(sync.has_value() == scratch.has_value(), "UDMA Combine requires both sync and scratch buffers");
    if (sync) {
        TORCH_CHECK(ranks == runtime.world_size, "UDMA weighted combine world size does not match SHMEM");
        const auto layout = GetUdmaCombineWorkspaceLayout(tokens, hidden, topk, ranks);
        MoonEPUdmaCombineWeighted(hidden_buf, weights, *sync, dst, dup_groups, dup_loffs,
            dup_counts, output, tokens, valid_tokens, hidden, topk, ranks, rank, *scratch, layout);
    } else {
        MoonEPCombineWeighted(hidden_buf, weights, dst, dup_groups, dup_loffs,
            dup_counts, output, tokens, valid_tokens, hidden, topk, ranks, rank);
    }
}
}  // namespace ascend_moonep::ops
