// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <limits>
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "ascend_moonep/kernels/types.h"
#include "runtime/aclnn_buffer.h"
#include "runtime/ops/tensor_checks.h"
#include "moonep_combine_udma_weighted.h"

namespace {

void LaunchMoonEPUdmaWeightedCombineKernel(
    torch::Tensor hidden_nvsh,
    torch::Tensor sync_buffer,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor output_sh,
    const ascend_moonep::MoonEPUdmaCombineTilingData& tiling,
    void* local_workspace,
    int64_t local_workspace_bytes,
    uint64_t invocation_magic,
    torch::Tensor source_topk_weights_sk,
    void* normalized_dst,
    int64_t normalized_dst_bytes) {
    TORCH_CHECK(local_workspace != nullptr, "local_workspace must not be null");

    auto buf_hidden_nvsh = ByteView(hidden_nvsh);
    auto buf_dst = ByteView(dst);
    auto buf_dup_groups = ByteView(dup_groups);
    auto buf_dup_loffs = ByteView(dup_loffs);
    auto buf_dup_counts = ByteView(dup_counts);
    auto buf_source_topk_weights_sk = ByteView(source_topk_weights_sk);
    auto buf_output_sh = ByteView(output_sh);
    auto buf_sync_buffer = ByteView(sync_buffer);
    auto buf_local_workspace = ByteView(local_workspace, local_workspace_bytes);
    auto buf_normalized_dst = ByteView(normalized_dst, normalized_dst_bytes);
    const std::array<int64_t, 7> config = {
        tiling.rank, tiling.R, tiling.S, tiling.H, tiling.K,
        tiling.num_valid_tokens, static_cast<int64_t>(invocation_magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepCombineWeighted,
        buf_hidden_nvsh, buf_source_topk_weights_sk, buf_dst, buf_dup_groups, buf_dup_loffs,
        buf_dup_counts, launch_config, buf_output_sh, buf_sync_buffer,
        buf_local_workspace, buf_normalized_dst);
}

void CheckSameDevice(
    const torch::Tensor& tensor,
    const torch::Tensor& reference,
    const char* name) {
    TORCH_CHECK(tensor.device() == reference.device(),
                name, " must be on the same NPU device as hidden_nvsh");
}

uint64_t NextCombineSyncEpoch() {
    // Every PE executes collectives in the same order, so the process-local
    // counters stay aligned while preventing stale grant/done consumption.
    static uint64_t epoch = 4096;
    return ++epoch;
}

}  // namespace

namespace ascend_moonep::ops {

UdmaCombineWorkspaceLayout GetUdmaCombineWorkspaceLayout(
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R) {
    TORCH_CHECK(S > 0 && H > 0 && K > 0 && R > 0,
                "MoonEP UDMA combine workspace requires S/H/K/R > 0");
    const auto s = static_cast<uint64_t>(S);
    const auto h = static_cast<uint64_t>(H);
    const auto k = static_cast<uint64_t>(K);
    TORCH_CHECK(s <= std::numeric_limits<uint64_t>::max() / k,
                "MoonEP UDMA combine S*K overflows uint64_t");
    const uint64_t slots = s * k;
    TORCH_CHECK(slots <= std::numeric_limits<uint64_t>::max() / h / sizeof(c10::BFloat16),
                "MoonEP UDMA combine hidden workspace size overflows uint64_t");
    const uint64_t hidden_bytes = slots * h * sizeof(c10::BFloat16);
    TORCH_CHECK(slots <= std::numeric_limits<uint64_t>::max() / sizeof(int32_t),
                "MoonEP UDMA combine routing workspace size overflows uint64_t");
    const uint64_t routing_bytes = slots * sizeof(int32_t);
    TORCH_CHECK(
        hidden_bytes <=
            std::numeric_limits<uint64_t>::max() - routing_bytes,
        "MoonEP UDMA combine gathered hidden workspace size overflows uint64_t");
    const uint64_t bytes = hidden_bytes + routing_bytes;
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "MoonEP UDMA combine workspace size overflows int64_t");
    return {hidden_bytes, routing_bytes, bytes};
}

void MoonEPUdmaCombineWeighted(
    torch::Tensor hidden_nvsh, torch::Tensor source_topk_weights_sk,
    torch::Tensor sync_buffer, torch::Tensor dst,
    torch::Tensor dup_groups, torch::Tensor dup_loffs, torch::Tensor dup_counts,
    torch::Tensor output_sh, int64_t S, int64_t num_valid_tokens,
    int64_t H, int64_t K, int64_t R, int64_t rank,
    torch::Tensor local_workspace, const UdmaCombineWorkspaceLayout& workspace) {
    CheckNpuContiguous(hidden_nvsh, "hidden_nvsh");
    CheckNpuContiguous(sync_buffer, "sync_buffer");
    CheckNpuContiguous(dst, "dst");
    CheckNpuContiguous(dup_groups, "dup_groups");
    CheckNpuContiguous(dup_loffs, "dup_loffs");
    CheckNpuContiguous(dup_counts, "dup_counts");

    TORCH_CHECK(S > 0 && H > 0 && K > 0 && R > 0,
                "S/H/K/R must be positive");
    TORCH_CHECK(num_valid_tokens > 0 && num_valid_tokens <= S,
                "UDMA weighted combine requires explicit real tokens in [1,S]");
    TORCH_CHECK(rank >= 0 && rank < R, "rank must be in [0, R)");
    TORCH_CHECK(K <= 16, "K must be <= 16");
    constexpr int64_t kMaxGroupWidth = 16;
    TORCH_CHECK(
        R == 1 ||
            (R % 2 == 0 &&
             (R <= kMaxGroupWidth || R % kMaxGroupWidth == 0)),
        "grouped MoonEP UDMA combine requires R=1, an even R<=16, "
        "or an R divisible by 16");
    constexpr int64_t kHiddenUbBytes = 128 * 1024;
    constexpr int64_t kFullRowDbBytesPerElement = 16;
    TORCH_CHECK(
        H <= kHiddenUbBytes / kFullRowDbBytesPerElement,
        "MoonEP UDMA combine requires H<=8192 so its full-row "
        "double buffer fits in 128 KiB of UB");
    TORCH_CHECK(static_cast<uint64_t>(S) <= std::numeric_limits<uint32_t>::max() &&
                static_cast<uint64_t>(H) <= std::numeric_limits<uint32_t>::max() &&
                static_cast<uint64_t>(K) <= std::numeric_limits<uint32_t>::max() &&
                static_cast<uint64_t>(R) <= std::numeric_limits<uint32_t>::max(),
                "S/H/K/R must fit in uint32 tiling fields");
    const uint64_t num_output_slots_u64 =
        static_cast<uint64_t>(S) * static_cast<uint64_t>(K);
    TORCH_CHECK(num_output_slots_u64 <= std::numeric_limits<uint32_t>::max(),
                "S*K must fit in uint32");
    TORCH_CHECK(num_output_slots_u64 <= std::numeric_limits<uint32_t>::max() / 3,
                "S*K is too large for dup_groups indexing");
    TORCH_CHECK(static_cast<uint64_t>(R) * num_output_slots_u64 < (1ull << 31),
                "MoonEP combine requires R*NvS to fit in positive int32 encoding");
    const int64_t NvS = static_cast<int64_t>(num_output_slots_u64);

    TORCH_CHECK(hidden_nvsh.dim() == 2, "hidden_nvsh must be [NvS, H]");
    TORCH_CHECK(hidden_nvsh.scalar_type() == torch::kBFloat16,
                "hidden_nvsh must be bf16");
    TORCH_CHECK(hidden_nvsh.size(0) == NvS && hidden_nvsh.size(1) == H,
                "hidden_nvsh shape mismatch");
    CheckSameDevice(dst, hidden_nvsh, "dst");
    CheckSameDevice(sync_buffer, hidden_nvsh, "sync_buffer");
    TORCH_CHECK(sync_buffer.scalar_type() == torch::kUInt8,
                "sync_buffer must be uint8");
    constexpr uint64_t kGroupSyncBytesPerRank = 16ULL * 2ULL * 512ULL;
    TORCH_CHECK(static_cast<uint64_t>(sync_buffer.numel()) >=
                    static_cast<uint64_t>(R) * kGroupSyncBytesPerRank,
                "sync_buffer is too small for grouped combine");
    CheckSameDevice(dup_groups, hidden_nvsh, "dup_groups");
    CheckSameDevice(dup_loffs, hidden_nvsh, "dup_loffs");
    CheckSameDevice(dup_counts, hidden_nvsh, "dup_counts");
    CheckNpuContiguous(output_sh, "output_sh");
    CheckSameDevice(output_sh, hidden_nvsh, "output_sh");
    TORCH_CHECK(output_sh.scalar_type() == torch::kBFloat16 &&
                output_sh.dim() == 2 &&
                output_sh.size(0) == S && output_sh.size(1) == H,
                "output_sh must be bf16 [S, H]");

    CheckNpuContiguous(source_topk_weights_sk, "source_topk_weights_sk");
    CheckSameDevice(source_topk_weights_sk, hidden_nvsh, "source_topk_weights_sk");
    TORCH_CHECK(source_topk_weights_sk.scalar_type() == torch::kFloat32 &&
                source_topk_weights_sk.dim() == 2 && source_topk_weights_sk.size(0) == S &&
                source_topk_weights_sk.size(1) == ((K + 7) / 8) * 8,
                "source_topk_weights_sk must be FP32 [S,align8(K)]");
    CheckRoutingTableShapes(dst, dup_groups, dup_loffs, dup_counts, NvS);
    TORCH_CHECK(H % 8 == 0, "H must be multiple of 8");
    CheckNpuContiguous(local_workspace, "local_workspace");
    CheckSameDevice(local_workspace, hidden_nvsh, "local_workspace");
    TORCH_CHECK(local_workspace.scalar_type() == torch::kUInt8,
                "local_workspace must be uint8");
    TORCH_CHECK(workspace.total_bytes <= static_cast<uint64_t>(local_workspace.numel()),
                "local workspace is too small: need ", workspace.total_bytes,
                " bytes, got ", local_workspace.numel(), " bytes");

    MoonEPUdmaCombineTilingData tiling{};
    tiling.S = static_cast<uint32_t>(S);
    tiling.H = static_cast<uint32_t>(H);
    tiling.K = static_cast<uint32_t>(K);
    tiling.R = static_cast<uint32_t>(R);
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.num_valid_tokens = static_cast<uint32_t>(num_valid_tokens);

    auto* workspace_ptr = static_cast<uint8_t*>(local_workspace.data_ptr());
    void* normalized_dst = workspace_ptr + workspace.hidden_bytes;
    LaunchMoonEPUdmaWeightedCombineKernel(
        hidden_nvsh, sync_buffer, dst, dup_groups, dup_loffs, dup_counts, output_sh,
        tiling, workspace_ptr, static_cast<int64_t>(workspace.hidden_bytes),
        NextCombineSyncEpoch(), source_topk_weights_sk, normalized_dst, static_cast<int64_t>(workspace.routing_bytes));
}

}  // namespace ascend_moonep::ops
