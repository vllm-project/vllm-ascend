// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include <tuple>
#include "packed_conv1d.h"

namespace {
using at::Tensor;

constexpr uint32_t kPackedFlagHasCidx      = 1u << 0;
constexpr uint32_t kPackedFlagHasNacc      = 1u << 1;
constexpr uint32_t kPackedFlagHasNullBlock = 1u << 2;
constexpr uint32_t kPackedFlagUseSilu      = 1u << 3;
constexpr uint32_t kPackedFlagQslI64       = 1u << 4;
constexpr uint32_t kPackedFlagCidxI64      = 1u << 5;
constexpr uint32_t kPackedFlagNaccI64      = 1u << 6;

std::tuple<Tensor, Tensor> causalConv1dUpdatePackedQkvBeta(
    const Tensor& received,
    const Tensor& convState,
    const Tensor& weight,
    const Tensor& queryStartLoc,
    const c10::optional<Tensor>& convStateIndices,
    const c10::optional<Tensor>& numAcceptedTokens,
    int64_t rankHeads,
    int64_t headDim,
    bool useSilu,
    int64_t nullBlockId,
    int64_t hintLen)
{
    TORCH_CHECK(received.dim() == 3 && received.scalar_type() == at::kBFloat16,
                "causal_conv1d_update_packed_qkv_beta expects 3D bfloat16 received [tp, cap, stride]");
    TORCH_CHECK(convState.dim() == 3 && convState.scalar_type() == at::kBFloat16 && convState.stride(2) == 1,
                "causal_conv1d_update_packed_qkv_beta expects 3D dim-last bfloat16 conv_state");
    TORCH_CHECK(weight.dim() == 2 && weight.scalar_type() == at::kBFloat16 && weight.size(0) == 4,
                "causal_conv1d_update_packed_qkv_beta expects [4, dim] bfloat16 weight");
    TORCH_CHECK(queryStartLoc.dim() == 1 && queryStartLoc.numel() >= 2 &&
                    (queryStartLoc.scalar_type() == at::kInt || queryStartLoc.scalar_type() == at::kLong),
                "causal_conv1d_update_packed_qkv_beta expects 1D int32/int64 query_start_loc");

    const int64_t tpSize = received.size(0);
    const int64_t capacity = received.size(1);
    const int64_t packedStride = received.size(2);
    const int64_t rankWidth = rankHeads * headDim;
    const int64_t dim = 3 * tpSize * rankWidth;
    TORCH_CHECK(packedStride == 3 * rankWidth + rankHeads,
                "packedStride must equal 3 * rankWidth + rankHeads");
    TORCH_CHECK(convState.size(2) == dim && weight.size(1) == dim,
                "conv_state / weight dim mismatch");
    TORCH_CHECK(rankHeads >= 12 && rankHeads <= 16 && (rankHeads % 2 == 0),
                "rankHeads must be even in [12, 16]");
    TORCH_CHECK(rankWidth > 0 && (rankWidth % 16 == 0), "rankWidth must be a multiple of 16");

    int64_t subTileDim = 0;
    if (rankWidth % 768 == 0) {
        subTileDim = 768;
    } else if (rankWidth <= 768) {
        subTileDim = rankWidth;
    } else if (rankWidth % 512 == 0) {
        subTileDim = 512;
    }
    TORCH_CHECK(subTileDim > 0 && (rankWidth % subTileDim == 0) && (dim % subTileDim == 0),
                "rankWidth must be divisible by subTileDim");

    c10_npu::NPUGuard guard(received.device());
    Tensor recvC = received.contiguous();
    Tensor wC = weight.contiguous();
    Tensor qslC = queryStartLoc.contiguous();
    Tensor cidxC;
    Tensor naccC;

    uint32_t flags = kPackedFlagHasNullBlock;
    if (useSilu) {
        flags |= kPackedFlagUseSilu;
    }
    if (qslC.scalar_type() == at::kLong) {
        flags |= kPackedFlagQslI64;
    }
    if (convStateIndices.has_value() && convStateIndices->defined()) {
        cidxC = convStateIndices->contiguous();
        flags |= kPackedFlagHasCidx;
        if (cidxC.scalar_type() == at::kLong) {
            flags |= kPackedFlagCidxI64;
        }
    }
    if (numAcceptedTokens.has_value() && numAcceptedTokens->defined()) {
        naccC = numAcceptedTokens->contiguous();
        flags |= kPackedFlagHasNacc;
        if (naccC.scalar_type() == at::kLong) {
            flags |= kPackedFlagNaccI64;
        }
    }

    Tensor yOut = at::empty({capacity, dim}, recvC.options());
    Tensor betaOut = at::empty({1, capacity, tpSize * rankHeads}, recvC.options());
    const int64_t batch = qslC.numel() - 1;
    if (batch <= 0 || capacity <= 0) {
        return {yOut, betaOut};
    }

    const int64_t subTilesPerSeq = dim / subTileDim;
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(64, std::max<int64_t>(1, batch * subTilesPerSeq)));

    auto stream = c10_npu::getCurrentNPUStream();

    const int32_t batchI = static_cast<int32_t>(batch);
    const int32_t tpI = static_cast<int32_t>(tpSize);
    const int32_t capI = static_cast<int32_t>(capacity);
    const int32_t rhI = static_cast<int32_t>(rankHeads);
    const int32_t rwI = static_cast<int32_t>(rankWidth);
    const int32_t psI = static_cast<int32_t>(packedStride);
    const int32_t dimI = static_cast<int32_t>(dim);
    const int32_t slotsI = static_cast<int32_t>(convState.size(1));
    const int64_t st0 = convState.stride(0);
    const int64_t st1 = convState.stride(1);
    const int32_t stdI = static_cast<int32_t>(subTileDim);
    const int32_t stpsI = static_cast<int32_t>(subTilesPerSeq);
    const int32_t hintI = static_cast<int32_t>(hintLen);
    const int32_t nullI = static_cast<int32_t>(nullBlockId);
    Tensor csRef = convState;

    at_npu::native::OpCommand::RunOpApiV2("CausalConv1dUpdatePackedQkvBeta", [=]() -> int {
        return launch_causal_conv1d_update_packed_qkv_beta(
            stream.stream(false),
            blockDim,
            recvC.data_ptr(),
            csRef.data_ptr(),
            wC.data_ptr(),
            qslC.data_ptr(),
            cidxC.defined() ? cidxC.data_ptr() : nullptr,
            naccC.defined() ? naccC.data_ptr() : nullptr,
            yOut.data_ptr(),
            betaOut.data_ptr(),
            batchI, tpI, capI, rhI, rwI, psI, dimI,
            slotsI, st0, st1, stdI, stpsI, hintI, flags, nullI);
    });
    return {yOut, betaOut};
}

Tensor fastConcatQkvBeta(const Tensor& qkv, const Tensor& beta)
{
    TORCH_CHECK(qkv.dim() == 2 && beta.dim() == 2 && qkv.size(0) == beta.size(0),
                "fast_concat_qkv_beta expects matching 2D tensors");
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && beta.scalar_type() == at::kBFloat16,
                "fast_concat_qkv_beta expects bfloat16 tensors");
    const int64_t numRows = qkv.size(0);
    const int64_t qkvWidth = qkv.size(1);
    const int64_t betaWidth = beta.size(1);
    TORCH_CHECK(qkvWidth > 0 && (qkvWidth % 16 == 0) && betaWidth >= 12 && (betaWidth % 2 == 0) &&
                    (qkvWidth + betaWidth) <= 7680,
                "fast_concat_qkv_beta unsupported width");

    c10_npu::NPUGuard guard(qkv.device());
    Tensor qkvC = qkv.contiguous();
    Tensor betaC = beta.contiguous();
    Tensor packed = at::empty({numRows, qkvWidth + betaWidth}, qkvC.options());
    if (numRows == 0) {
        return packed;
    }

    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(64, numRows));
    const int32_t rI = static_cast<int32_t>(numRows);
    const int32_t qwI = static_cast<int32_t>(qkvWidth);
    const int32_t bwI = static_cast<int32_t>(betaWidth);

    at_npu::native::OpCommand::RunOpApiV2("FastConcatQkvBeta", [=]() -> int {
        return launch_fast_concat_qkv_beta(
            stream.stream(false), blockDim,
            qkvC.data_ptr(), betaC.data_ptr(), packed.data_ptr(),
            rI, qwI, bwI);
    });
    return packed;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "causal_conv1d_update_packed_qkv_beta("
        "Tensor received, Tensor(a!) conv_state, Tensor weight, Tensor query_start_loc, "
        "Tensor? conv_state_indices, Tensor? num_accepted_tokens, "
        "int rank_heads, int head_dim, bool use_silu, int null_block_id, int hint_len) -> (Tensor, Tensor)");
    m.def("fast_concat_qkv_beta(Tensor qkv, Tensor beta) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("causal_conv1d_update_packed_qkv_beta", &causalConv1dUpdatePackedQkvBeta);
    m.impl("fast_concat_qkv_beta", &fastConcatQkvBeta);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("causal_conv1d_update_packed_qkv_beta",
           [](const Tensor& received, const Tensor&, const Tensor&, const Tensor&,
              const c10::optional<Tensor>&, const c10::optional<Tensor>&,
              int64_t rankHeads, int64_t headDim, bool, int64_t, int64_t) {
               int64_t tpSize = received.size(0);
               int64_t cap = received.size(1);
               int64_t dim = 3 * tpSize * rankHeads * headDim;
               return std::make_tuple(
                   at::empty({cap, dim}, received.options()),
                   at::empty({1, cap, tpSize * rankHeads}, received.options()));
           });
    m.impl("fast_concat_qkv_beta",
           [](const Tensor& qkv, const Tensor& beta) {
               return at::empty({qkv.size(0), qkv.size(1) + beta.size(1)}, qkv.options());
           });
}
