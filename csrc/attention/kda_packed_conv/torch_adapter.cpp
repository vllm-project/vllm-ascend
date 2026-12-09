// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <limits>
#include <tuple>

#include "packed_conv1d.h"

namespace {
using at::Tensor;
using namespace kda_packed_conv;

std::tuple<Tensor, Tensor> packedKdaConvMeta(
    const Tensor& received, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t)
{
    const auto capacity = received.sym_size(1);
    return {
        at::empty_symint({capacity, kChannels}, received.options()),
        at::empty_symint({1, capacity, kHeads}, received.options()),
    };
}

bool isIndexVector(const Tensor& tensor, const Tensor& received)
{
    return tensor.dim() == 1 && tensor.device() == received.device() &&
           (tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong);
}

std::tuple<Tensor, Tensor> packedKdaConv(
    const Tensor& received,
    const Tensor& convState,
    const Tensor& weight,
    const Tensor& queryStartLoc,
    const Tensor& convStateIndices,
    const Tensor& numAcceptedTokens,
    int64_t maxQueryLen)
{
    constexpr auto maxInt = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(received.dim() == 3, "packed KDA Conv1d expects [TP, capacity, packed width]");
    const auto tpSize = received.size(0);
#ifdef KDA_PACKED_CONV_A3
    constexpr auto maxVectorCores = 48;
    TORCH_CHECK(tpSize == 8 || tpSize == 16, "A3 packed KDA Conv1d expects local TP8 or TP16");
#else
    constexpr auto maxVectorCores = kMaxVectorCores;
    TORCH_CHECK(tpSize == 8, "A5 packed KDA Conv1d expects local TP8");
#endif
    const auto packedWidth = kHeads / tpSize * (3 * kHeadDim + 1);
    TORCH_CHECK(received.size(2) == packedWidth &&
                received.scalar_type() == at::kBFloat16 && received.is_contiguous() && received.size(1) <= maxInt,
                "packed KDA Conv1d expects contiguous BF16 [TP, capacity, packed width]");
    TORCH_CHECK((maxQueryLen == 4 || maxQueryLen == 8) && convState.device() == received.device() &&
                convState.scalar_type() == at::kBFloat16 && convState.dim() == 3 &&
                convState.size(2) == kChannels && convState.size(0) <= maxInt && convState.size(1) <= maxInt &&
                convState.size(1) >= maxQueryLen + 2 && convState.stride(2) == 1 &&
                convState.stride(0) >= (convState.size(1) - 1) * convState.stride(1) + kChannels &&
                convState.stride(0) % 16 == 0 && convState.stride(1) % 16 == 0 &&
                convState.stride(1) >= kChannels && (convState.stride(1) - kTileWidth) / 16 <= UINT16_MAX,
                "packed KDA Conv1d received an unsupported state layout or query length");
    TORCH_CHECK(weight.device() == received.device() && weight.scalar_type() == at::kBFloat16 &&
                weight.is_contiguous() && weight.dim() == 2 && weight.size(0) == 4 && weight.size(1) == kChannels &&
                !convState.is_alias_of(received) && !convState.is_alias_of(weight),
                "packed KDA Conv1d expects contiguous BF16 [4, 36864] weights and independent state storage");
    const int64_t batch = queryStartLoc.numel() - 1;
    constexpr int64_t tilesPerRequest = kChannels / kTileWidth;
    TORCH_CHECK(batch >= 0 && batch <= maxInt / tilesPerRequest &&
                isIndexVector(queryStartLoc, received) && queryStartLoc.is_contiguous() &&
                isIndexVector(convStateIndices, received) && convStateIndices.numel() >= batch &&
                isIndexVector(numAcceptedTokens, received) && numAcceptedTokens.is_contiguous() &&
                numAcceptedTokens.numel() >= batch,
                "packed KDA Conv1d received invalid query offsets, state indices or acceptance counts");

    c10_npu::NPUGuard guard(received.device());
    auto [output, beta] = packedKdaConvMeta(received, convState, weight, queryStartLoc,
                                         convStateIndices, numAcceptedTokens, maxQueryLen);
    const int32_t capacity = static_cast<int32_t>(received.size(1));
    if (batch == 0 || capacity == 0) {
        return {output, beta};
    }

    const auto blockDim = static_cast<uint32_t>(std::min<int64_t>(maxVectorCores, batch * tilesPerRequest));
    const uint32_t flags =
        (queryStartLoc.scalar_type() == at::kLong ? kQslI64 : 0u) |
        (convStateIndices.scalar_type() == at::kLong ? kIndexI64 : 0u) |
        (numAcceptedTokens.scalar_type() == at::kLong ? kAcceptedI64 : 0u);
    auto stream = c10_npu::getCurrentNPUStream();
    at_npu::native::OpCommand::RunOpApiV2("CausalConv1dUpdatePackedQkvBeta", [=]() -> int {
        return launch_causal_conv1d_update_packed_qkv_beta(
            stream.stream(false), blockDim, received.data_ptr(), convState.data_ptr(), weight.data_ptr(),
            queryStartLoc.data_ptr(), convStateIndices.data_ptr(), numAcceptedTokens.data_ptr(),
            output.data_ptr(), beta.data_ptr(), static_cast<int32_t>(batch), capacity,
            static_cast<int32_t>(convState.size(1)), static_cast<int32_t>(convState.size(0)), convStateIndices.stride(0),
            convState.stride(0), convState.stride(1), static_cast<int32_t>(maxQueryLen), static_cast<int32_t>(tpSize), flags);
    });
    return {output, beta};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "causal_conv1d_update_packed_qkv_beta(Tensor received, Tensor(a!) conv_state, Tensor weight, "
        "Tensor query_start_loc, Tensor conv_state_indices, Tensor num_accepted_tokens, "
        "int max_query_len) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("causal_conv1d_update_packed_qkv_beta", &packedKdaConv);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("causal_conv1d_update_packed_qkv_beta", &packedKdaConvMeta);
}
