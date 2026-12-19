// SPDX-License-Identifier: Apache-2.0
#include "moonep_dispatch_torch_adpt.h"

#include <array>
#include <cstdint>
#include <limits>
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "../moonep_planning/moonep_planning_torch_adpt.h"
#include "ascend_moonep/kernels/types.h"
#include "csrc/aclnn_buffer.h"
#include "csrc/ops/tensor_checks.h"
#include "csrc/runtime_state.h"

namespace {

void LaunchMoonEPDispatchKernel(
    const torch::Tensor& input,
    const torch::Tensor& input_scales,
    const torch::Tensor& row_bound,
    const torch::Tensor& weights,
    const torch::Tensor& dst,
    const torch::Tensor& dup_groups,
    const torch::Tensor& dup_loffs,
    const torch::Tensor& dup_counts,
    const torch::Tensor& output,
    const torch::Tensor& output_scales,
    const torch::Tensor& packed_input,
    const torch::Tensor& hidden_buf,
    const torch::Tensor& weights_buf,
    const torch::Tensor& sync_buffer,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    bool use_udma,
    uint64_t magic) {
    const auto input_scales_desc = ByteView(input_scales);
    const auto row_bound_desc = ByteView(row_bound);
    const auto weights_desc = ByteView(weights);
    const auto dst_desc = use_udma ? ByteView(dst) : dst;
    const auto dup_groups_desc = ByteView(dup_groups);
    const auto dup_loffs_desc = ByteView(dup_loffs);
    const auto dup_counts_desc = ByteView(dup_counts);
    const auto output_desc = ByteView(output);
    const auto output_scales_desc = ByteView(output_scales);
    const auto packed_input_desc = ByteView(packed_input);
    const auto hidden_buf_desc = ByteView(hidden_buf);
    const auto weights_buf_desc = ByteView(weights_buf);
    const auto sync_desc = use_udma ? ByteView(sync_buffer) : torch::Tensor{};
    const std::array<int64_t, 9> config = {
        tiling.S, tiling.H, tiling.K, tiling.R,
        tiling.rank, tiling.with_weights, tiling.num_valid_tokens, tiling.udma_dispatch_qp_count,
        static_cast<int64_t>(magic),
    };
    at::IntArrayRef launch_config(config);
    EXEC_NPU_CMD(aclnnMoonepDispatch,
        input, input_scales_desc, row_bound_desc, weights_desc, dst_desc,
        dup_groups_desc, dup_loffs_desc, dup_counts_desc, launch_config,
        output_desc, output_scales_desc, packed_input_desc, hidden_buf_desc, weights_buf_desc, sync_desc);
}

void CheckSameDevice(
    const torch::Tensor& tensor,
    const torch::Tensor& reference,
    const char* name) {
    TORCH_CHECK(tensor.device() == reference.device(),
                name, " must be on the same NPU device as hidden_sh");
}

}  // namespace

namespace ascend_moonep::ops {

namespace {

struct CheckedDispatchArgs {
    torch::Tensor route_weights;
    torch::Tensor route_weights_buf;
    MoonEPDispatchTilingData tiling;
};

CheckedDispatchArgs CheckDispatchArgs(
    torch::Tensor hidden_sh,
    c10::optional<torch::Tensor> route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    c10::optional<torch::Tensor> route_weights_buf,
    int64_t S,
    int64_t num_valid_tokens,
    int64_t H,
    int64_t K,
    int64_t R,
    int64_t rank,
    bool use_udma,
    bool mxfp8 = false) {

    const auto runtime = ReadRuntimeState();
    TORCH_CHECK(rank == runtime.rank, "rank does not match the active CANN-SHMEM PE");
    CheckNpuContiguous(hidden_sh, "hidden_sh");
    CheckNpuContiguous(dst, "dst");
    CheckNpuContiguous(dup_groups, "dup_groups");
    CheckNpuContiguous(dup_loffs, "dup_loffs");
    CheckNpuContiguous(dup_counts, "dup_counts");
    CheckNpuContiguous(hidden_buf, "hidden_buf");

    TORCH_CHECK(S > 0 && H > 0 && K > 0 && R > 0,
                "S/H/K/R must be positive");
    TORCH_CHECK(num_valid_tokens >= 0 && num_valid_tokens <= S,
                "num_valid_tokens must be in [0, S] (0 scatters all rows)");
    TORCH_CHECK(rank >= 0 && rank < R, "rank must be in [0, R)");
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
                "MoonEP dispatch requires R*NvS to fit in positive int32 encoding");
    const int64_t NvS = static_cast<int64_t>(num_output_slots_u64);

    TORCH_CHECK(hidden_sh.dim() == 2, "hidden_sh must be [S, H]");
    if (!mxfp8) {
        TORCH_CHECK(hidden_sh.scalar_type() == torch::kBFloat16,
                    "hidden_sh must be bf16");
        TORCH_CHECK(hidden_sh.size(0) == S && hidden_sh.size(1) == H,
                    "hidden_sh shape mismatch");
    }
    CheckSameDevice(dst, hidden_sh, "dst");
    CheckSameDevice(dup_groups, hidden_sh, "dup_groups");
    CheckSameDevice(dup_loffs, hidden_sh, "dup_loffs");
    CheckSameDevice(dup_counts, hidden_sh, "dup_counts");
    const bool with_weights = route_weights.has_value();
    if (with_weights) {
        CheckNpuContiguous(*route_weights, "route_weights");
        CheckSameDevice(*route_weights, hidden_sh, "route_weights");
        TORCH_CHECK(route_weights->scalar_type() == torch::kFloat32,
                    "route_weights must be fp32 when with_weights is true");
        TORCH_CHECK(route_weights->dim() == 2 &&
                    route_weights->size(0) == S && route_weights->size(1) == K,
                    "route_weights shape mismatch");
    }
    TORCH_CHECK(hidden_buf.scalar_type() == torch::kBFloat16,
                "hidden_buf must be bf16");
    // Allow oversized symmetric capacity (suite may pin max-large then reuse).
    TORCH_CHECK(hidden_buf.dim() == 2 &&
                hidden_buf.size(0) >= NvS && hidden_buf.size(1) == H,
                "hidden_buf must be bf16 [>=S*K, H]");
    CheckSameDevice(hidden_buf, hidden_sh, "hidden_buf");
    TORCH_CHECK(route_weights_buf.has_value() == with_weights,
                "route_weights_buf must be provided exactly when route_weights is provided");
    if (with_weights) {
        CheckNpuContiguous(*route_weights_buf, "route_weights_buf");
        CheckSameDevice(*route_weights_buf, hidden_sh, "route_weights_buf");
        TORCH_CHECK(route_weights_buf->scalar_type() == torch::kFloat32 &&
                    route_weights_buf->dim() == 1 &&
                    route_weights_buf->size(0) >= NvS,
                    "route_weights_buf must be fp32 [>=S*K]");
    }
    CheckRoutingTableShapes(dst, dup_groups, dup_loffs, dup_counts, NvS);
    TORCH_CHECK(H % 8 == 0, "H must be multiple of 8");
    TORCH_CHECK(static_cast<uint64_t>(H) * 2 <= 128ull * 1024ull,
                "H row bytes exceed MoonEP dispatch UB row capacity");
    const torch::Tensor& route_weights_arg =
        with_weights ? *route_weights : hidden_sh;
    const torch::Tensor& route_weights_buf_arg =
        with_weights ? *route_weights_buf : hidden_buf;

    MoonEPDispatchTilingData tiling{};
    tiling.udma_dispatch_qp_count = use_udma ? runtime.dispatch_qp_count : 0;
    tiling.S = static_cast<uint32_t>(S);
    tiling.H = static_cast<uint32_t>(H);
    tiling.K = static_cast<uint32_t>(K);
    tiling.R = static_cast<uint32_t>(R);
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.with_weights = with_weights ? 1u : 0u;
    tiling.num_valid_tokens = static_cast<uint32_t>(num_valid_tokens);

    return {route_weights_arg, route_weights_buf_arg, tiling};
}

uint64_t NextDispatchMagic() {
    // Maintain magic counter, shared by BF16 and MXFP8 so interleaved dispatches use distinct completion signals.
    static uint64_t magic = 2048;
    ++magic;
    return magic;
}

}  // namespace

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
    bool use_udma) {

    auto args = CheckDispatchArgs(
        hidden_sh, route_weights, dst, dup_groups, dup_loffs, dup_counts,
        hidden_buf, route_weights_buf, S, num_valid_tokens, H, K, R, rank, use_udma);

    LaunchMoonEPDispatchKernel(
        hidden_sh, {}, {}, args.route_weights, dst, dup_groups, dup_loffs, dup_counts,
        {}, {}, {}, hidden_buf, args.route_weights_buf, sync_buffer,
        args.tiling, use_udma, use_udma ? NextDispatchMagic() : 0);
}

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
    bool use_udma) {
    constexpr int64_t group_size = 32;
    constexpr int64_t hidden_alignment = 1024;
    constexpr int64_t max_hidden = 16384;
    const bool use_source_dedup = !PlanningSkipsSourceDup();
    TORCH_CHECK(packed_input.has_value() == use_udma,
                "Only UDMA MXFP8 dispatch requires a send workspace");
    TORCH_CHECK(input.dim() == 2 && input.scalar_type() == at::ScalarType::Float8_e4m3fn,
                "MXFP8 activations must be E4M3FN [T,H]");
    const auto H = input.size(1);
    TORCH_CHECK(H > 0 && H <= max_hidden && H % hidden_alignment == 0,
                "MXFP8 H must be in [1024,16384] and divisible by 1024");
    TORCH_CHECK(num_valid_tokens > 0 && input.size(0) == num_valid_tokens,
                "MXFP8 activations must have exactly num_valid_tokens rows");
    const auto groups = H / group_size;
    const auto carrier_width = (H + groups) / 2;
    auto args = CheckDispatchArgs(
        input, route_weights, dst, dup_groups, dup_loffs, dup_counts,
        hidden_buf, route_weights_buf, S, num_valid_tokens, carrier_width, K, R, rank, use_udma, true);

    CheckNpuContiguous(input_scales, "input_scales");
    CheckNpuContiguous(output, "output");
    CheckNpuContiguous(output_scales, "output_scales");
    CheckNpuContiguous(row_bound, "row_bound");
    CheckSameDevice(input_scales, input, "input_scales");
    CheckSameDevice(output, input, "output");
    CheckSameDevice(output_scales, input, "output_scales");
    CheckSameDevice(row_bound, input, "row_bound");
    TORCH_CHECK(input_scales.element_size() == 1 && input_scales.numel() == num_valid_tokens * groups,
                "MXFP8 input_scales must contain one byte per group32");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == S * K && output.size(1) == H &&
                output.scalar_type() == input.scalar_type(), "MXFP8 output must be E4M3FN [S*K,H]");
    TORCH_CHECK(output_scales.scalar_type() == input_scales.scalar_type() &&
                output_scales.numel() == S * K * groups, "MXFP8 output_scales shape or dtype mismatch");
    TORCH_CHECK(row_bound.scalar_type() == torch::kInt32 && row_bound.numel() == 1,
                "MXFP8 row_bound must be one int32");
    if (use_udma) {
        const auto& packed = *packed_input;
        CheckNpuContiguous(packed, "packed_input");
        CheckSameDevice(packed, input, "packed_input");
        TORCH_CHECK(packed.scalar_type() == torch::kBFloat16 && packed.dim() == 2 &&
                    packed.size(0) == S && packed.size(1) == carrier_width,
                    "MXFP8 send workspace must be BF16 [S,carrier_width]");
        CheckNpuContiguous(sync_buffer, "sync_buffer");
        CheckSameDevice(sync_buffer, input, "sync_buffer");
    }
    LaunchMoonEPDispatchKernel(
        input, input_scales, row_bound, args.route_weights, dst,
        use_source_dedup ? dup_groups : at::Tensor{},
        use_source_dedup ? dup_loffs : at::Tensor{},
        use_source_dedup ? dup_counts : at::Tensor{},
        output, output_scales, packed_input.value_or(at::Tensor{}),
        hidden_buf, args.route_weights_buf, sync_buffer, args.tiling,
        use_udma, use_udma ? NextDispatchMagic() : 0);
}

}  // namespace ascend_moonep::ops
