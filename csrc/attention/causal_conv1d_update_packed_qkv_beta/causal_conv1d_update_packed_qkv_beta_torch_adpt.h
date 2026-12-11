// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include <limits>
#include <tuple>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "causal_conv1d_update_packed_qkv_beta_meta.h"

namespace vllm_ascend {
using at::Tensor;

inline bool isPackedConvIndexVector(const Tensor& tensor, const Tensor& received)
{
    return tensor.dim() == 1 && tensor.device() == received.device() &&
           (tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong);
}

inline std::tuple<Tensor, Tensor> causal_conv1d_update_packed_qkv_beta(
    const Tensor& received,
    const Tensor& convState,
    const Tensor& weight,
    const Tensor& queryStartLoc,
    const Tensor& convStateIndices,
    const Tensor& numAcceptedTokens,
    int64_t maxQueryLen)
{
    using namespace kda_packed_conv;

    constexpr auto maxInt = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(received.dim() == 3, "packed KDA Conv1d expects [TP, capacity, packed width]");
    const auto tpSize = received.size(0);
    TORCH_CHECK(tpSize == 8 || tpSize == 16, "packed KDA Conv1d expects local TP8 or TP16");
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
                isPackedConvIndexVector(queryStartLoc, received) && queryStartLoc.is_contiguous() &&
                isPackedConvIndexVector(convStateIndices, received) && convStateIndices.numel() >= batch &&
                isPackedConvIndexVector(numAcceptedTokens, received) && numAcceptedTokens.is_contiguous() &&
                numAcceptedTokens.numel() >= batch,
                "packed KDA Conv1d received invalid query offsets, state indices or acceptance counts");

    c10_npu::NPUGuard guard(received.device());
    auto [output, beta] = meta::causal_conv1d_update_packed_qkv_beta_meta(
        received, convState, weight, queryStartLoc, convStateIndices, numAcceptedTokens, maxQueryLen);
    if (batch == 0 || received.size(1) == 0) {
        return {output, beta};
    }

    const auto cacheIndexStride = convStateIndices.stride(0);
    const auto stateStride0 = convState.stride(0);
    const auto stateStride1 = convState.stride(1);
    EXEC_NPU_CMD(aclnnCausalConv1dUpdatePackedQkvBeta, received, convState, weight, queryStartLoc, convStateIndices,
        numAcceptedTokens, maxQueryLen, cacheIndexStride, stateStride0, stateStride1, output, beta);
    return {output, beta};
}
}  // namespace vllm_ascend
