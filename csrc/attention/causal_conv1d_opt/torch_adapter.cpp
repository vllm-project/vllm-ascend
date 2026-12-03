// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include "causal_conv1d_opt.h"

namespace {
using at::Tensor;

constexpr uint32_t kFlagHasBias = 1u << 0;
constexpr uint32_t kFlagHasSilu = 1u << 1;
constexpr uint32_t kFlagHasQsl = 1u << 2;
constexpr uint32_t kFlagHasCidx = 1u << 3;
constexpr uint32_t kFlagHasNacc = 1u << 4;
constexpr uint32_t kFlagHasNullBlock = 1u << 5;
constexpr uint32_t kFlagQslI64 = 1u << 6;
constexpr uint32_t kFlagCidxI64 = 1u << 7;
constexpr uint32_t kFlagNaccI64 = 1u << 8;
constexpr uint32_t kFlagUse2DCopy = 1u << 9;

void chooseTiling(int32_t batch, int32_t dim, int32_t& tilesPerSeq, int32_t& tileDim, int32_t& subTileDim,
                  uint32_t& blockDim)
{
    constexpr int32_t kNumAiv = 64;
    if (batch <= 0) {
        tilesPerSeq = 1;
        tileDim = dim;
        subTileDim = 128;
        blockDim = 1;
        return;
    }
    if (batch <= kNumAiv) {
        tilesPerSeq = kNumAiv / batch;
        int32_t maxTiles = std::max<int32_t>(1, (dim + 127) / 128);
        tilesPerSeq = std::min(tilesPerSeq, maxTiles);
    } else {
        tilesPerSeq = 1;
    }
    int32_t rawTile = (dim + tilesPerSeq - 1) / tilesPerSeq;
    tileDim = ((rawTile + 15) / 16) * 16;
    tilesPerSeq = (dim + tileDim - 1) / tileDim;

    if (tileDim >= 2304) {
        subTileDim = 1152;
    } else if (tileDim >= 1536 && (tileDim % 768) == 0) {
        subTileDim = 768;
    } else if (tileDim >= 1152) {
        int32_t half = ((tileDim / 2 + 127) / 128) * 128;
        subTileDim = std::max<int32_t>(128, std::min<int32_t>(half, 1152));
    } else {
        int32_t rounded = ((tileDim + 127) / 128) * 128;
        subTileDim = std::max<int32_t>(128, std::min<int32_t>(1152, rounded));
    }
    blockDim = static_cast<uint32_t>(std::min<int32_t>(kNumAiv, batch * tilesPerSeq));
}

Tensor causalConv1dUpdateOpt(
    const Tensor& x,
    Tensor& convState,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& queryStartLoc,
    const std::optional<Tensor>& convStateIndices,
    const std::optional<Tensor>& numAcceptedTokens,
    Tensor& out,
    bool hasSilu,
    int64_t maxQueryLen,
    const std::optional<int64_t>& nullBlockId,
    int64_t padSlotId,
    bool use2DCopy)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
                    convState.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "causal_conv1d_update_opt requires bfloat16 tensors");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == 4 && weight.is_contiguous(),
                "causal_conv1d_update_opt requires contiguous weight [4, dim]");
    TORCH_CHECK(convState.dim() == 3 && convState.stride(2) == 1,
                "causal_conv1d_update_opt requires 3D conv_state contiguous in last dim");
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && out.sizes() == x.sizes(),
                "causal_conv1d_update_opt requires contiguous x and matching out");

    const int32_t dim = static_cast<int32_t>(weight.size(1));
    const int32_t stateSlots = static_cast<int32_t>(convState.size(1));
    const int64_t stateStride0 = convState.stride(0);
    const int64_t stateStride1 = convState.stride(1);

    int32_t batch = 0;
    int32_t seqLen = 1;
    if (queryStartLoc.has_value()) {
        TORCH_CHECK(queryStartLoc->is_contiguous() && queryStartLoc->numel() >= 1,
                    "invalid query_start_loc");
        batch = static_cast<int32_t>(queryStartLoc->numel() - 1);
        seqLen = maxQueryLen > 0 ? static_cast<int32_t>(maxQueryLen) : 999999;
    } else if (x.dim() == 3) {
        batch = static_cast<int32_t>(x.size(0));
        seqLen = static_cast<int32_t>(x.size(1));
    } else {
        batch = static_cast<int32_t>(x.size(0));
        seqLen = 1;
    }
    if (batch <= 0 || x.numel() == 0) {
        return out;
    }

    uint32_t flags = 0;
    if (bias.has_value()) {
        TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->is_contiguous(), "invalid bias");
        flags |= kFlagHasBias;
    }
    if (hasSilu) {
        flags |= kFlagHasSilu;
    }
    if (queryStartLoc.has_value()) {
        flags |= kFlagHasQsl;
        if (queryStartLoc->scalar_type() == at::kLong) {
            flags |= kFlagQslI64;
        }
    }
    if (convStateIndices.has_value()) {
        TORCH_CHECK(convStateIndices->is_contiguous(), "conv_state_indices must be contiguous");
        flags |= kFlagHasCidx;
        if (convStateIndices->scalar_type() == at::kLong) {
            flags |= kFlagCidxI64;
        }
    }
    if (numAcceptedTokens.has_value()) {
        TORCH_CHECK(numAcceptedTokens->is_contiguous(), "num_accepted_tokens must be contiguous");
        flags |= kFlagHasNacc;
        if (numAcceptedTokens->scalar_type() == at::kLong) {
            flags |= kFlagNaccI64;
        }
    }
    int64_t rawNullBlockId = 0;
    if (nullBlockId.has_value()) {
        flags |= kFlagHasNullBlock;
        rawNullBlockId = *nullBlockId;
    }
    if (use2DCopy) {
        flags |= kFlagUse2DCopy;
    }

    int32_t tilesPerSeq = 1;
    int32_t tileDim = dim;
    int32_t subTileDim = 128;
    uint32_t blockDim = 1;
    chooseTiling(batch, dim, tilesPerSeq, tileDim, subTileDim, blockDim);

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream();

    // Capture all Tensor handles by value so storage stays alive until PTA TASK_QUEUE launches kernel
    Tensor xKeep = x;
    Tensor csKeep = convState;
    Tensor wKeep = weight;
    Tensor outKeep = out;
    std::optional<Tensor> biasKeep = bias;
    std::optional<Tensor> qslKeep = queryStartLoc;
    std::optional<Tensor> cidxKeep = convStateIndices;
    std::optional<Tensor> naccKeep = numAcceptedTokens;

    at_npu::native::OpCommand::RunOpApiV2("CausalConv1dUpdateOpt", [=]() -> int {
        return launch_causal_conv1d_update_bf16(
            stream.stream(false), blockDim,
            xKeep.data_ptr(), csKeep.data_ptr(), wKeep.data_ptr(),
            biasKeep.has_value() ? biasKeep->data_ptr() : nullptr,
            qslKeep.has_value() ? qslKeep->data_ptr() : nullptr,
            cidxKeep.has_value() ? cidxKeep->data_ptr() : nullptr,
            naccKeep.has_value() ? naccKeep->data_ptr() : nullptr,
            outKeep.data_ptr(),
            batch, dim, seqLen, stateSlots, stateStride0, stateStride1,
            tilesPerSeq, tileDim, subTileDim, flags, rawNullBlockId, padSlotId);
    });
    return out;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "causal_conv1d_update_opt(Tensor x, Tensor(a!) conv_state, Tensor weight, Tensor? bias, "
        "Tensor? query_start_loc, Tensor? conv_state_indices, Tensor? num_accepted_tokens, "
        "Tensor(b!) out, bool has_silu, int max_query_len, int? null_block_id, int pad_slot_id, "
        "bool use_2d_copy) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("causal_conv1d_update_opt", &causalConv1dUpdateOpt);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("causal_conv1d_update_opt",
           [](const Tensor&, Tensor&, const Tensor&, const std::optional<Tensor>&,
              const std::optional<Tensor>&, const std::optional<Tensor>&,
              const std::optional<Tensor>&, Tensor& out, bool, int64_t,
              const std::optional<int64_t>&, int64_t, bool) { return out; });
}
