// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <optional>
#include "dcp_pack_combine.h"

namespace {
using at::Tensor;

Tensor dcpPackOutRawLse(
    const Tensor& partialOutput,
    const Tensor& softmaxLse,
    int64_t dcpSize,
    const std::optional<Tensor>& softmaxSum,
    const std::optional<Tensor>& outOpt)
{
    TORCH_CHECK(partialOutput.dim() == 3, "partial_output must be 3D [T, H, D]");
    TORCH_CHECK(partialOutput.scalar_type() == at::kBFloat16, "partial_output must be bfloat16");
    TORCH_CHECK(partialOutput.stride(2) == 1, "partial_output must be contiguous in last dim");
    TORCH_CHECK(softmaxLse.scalar_type() == at::kFloat, "softmax_lse must be float32");
    TORCH_CHECK(softmaxLse.dim() == 2 || softmaxLse.dim() == 3, "softmax_lse must be 2D [T,H] or 3D [T,H,1]");

    const int32_t numTokens = static_cast<int32_t>(partialOutput.size(0));
    const int32_t numHeads = static_cast<int32_t>(partialOutput.size(1));
    const int32_t headDim = static_cast<int32_t>(partialOutput.size(2));
    TORCH_CHECK(dcpSize >= 1 && (numHeads % dcpSize) == 0, "num_heads must be divisible by dcp_size");
    TORCH_CHECK((headDim & 15) == 0 && headDim <= 1024, "head_dim must be a 16-aligned value <= 1024");
    TORCH_CHECK(softmaxLse.size(0) == numTokens && softmaxLse.size(1) == numHeads, "softmax_lse shape mismatch");

    const bool hasSum = softmaxSum.has_value();
    if (hasSum) {
        TORCH_CHECK(softmaxSum->scalar_type() == at::kFloat, "softmax_sum must be float32");
        TORCH_CHECK(softmaxSum->size(0) == numTokens && softmaxSum->size(1) == numHeads, "softmax_sum shape mismatch");
    }

    const int64_t localHeads = numHeads / dcpSize;
    Tensor send = outOpt.has_value()
        ? *outOpt
        : at::empty({dcpSize, localHeads, numTokens, headDim + 2}, partialOutput.options());
    TORCH_CHECK(send.is_contiguous() && send.scalar_type() == at::kBFloat16, "send must be contiguous bfloat16");
    TORCH_CHECK(send.numel() == static_cast<int64_t>(dcpSize) * localHeads * numTokens * (headDim + 2),
                "send shape mismatch");

    if (numTokens == 0 || numHeads == 0) {
        return send;
    }

    const int64_t outStrideT = partialOutput.stride(0);
    const int64_t outStrideH = partialOutput.stride(1);
    const int64_t lseStrideT = softmaxLse.stride(0);
    const int64_t lseStrideH = softmaxLse.stride(1);
    const int64_t sumStrideT = hasSum ? softmaxSum->stride(0) : 0;
    const int64_t sumStrideH = hasSum ? softmaxSum->stride(1) : 0;

    c10_npu::NPUGuard guard(partialOutput.device());
    auto stream = c10_npu::getCurrentNPUStream();

    Tensor outKeep = partialOutput;
    Tensor lseKeep = softmaxLse;
    Tensor sendKeep = send;
    std::optional<Tensor> sumKeep = softmaxSum;

    at_npu::native::OpCommand::RunOpApiV2("DcpPackOutRawLse", [=]() -> int {
        return launch_dcp_pack_out_raw_lse(
            stream.stream(false), 0u,
            outKeep.data_ptr(),
            lseKeep.data_ptr(),
            sumKeep.has_value() ? sumKeep->data_ptr() : nullptr,
            sendKeep.data_ptr(),
            static_cast<int32_t>(dcpSize),
            numTokens, numHeads, headDim,
            outStrideT, outStrideH,
            lseStrideT, lseStrideH,
            sumStrideT, sumStrideH,
            hasSum ? 1 : 0);
    });
    return send;
}

Tensor fusedDcpLseCombineRaw(
    const Tensor& recv,
    int64_t headDimIn,
    const std::optional<Tensor>& localOutput,
    const std::optional<Tensor>& localLse,
    const std::optional<Tensor>& gate,
    bool outHeadMajor,
    const std::optional<Tensor>& outOpt)
{
    TORCH_CHECK(recv.dim() == 4 && recv.is_contiguous() && recv.scalar_type() == at::kBFloat16,
                "recv must be contiguous 4D [dcp_size, local_heads, num_tokens, head_dim+2] bfloat16");
    const int32_t dcpSize = static_cast<int32_t>(recv.size(0));
    const int32_t localHeads = static_cast<int32_t>(recv.size(1));
    const int32_t numTokens = static_cast<int32_t>(recv.size(2));
    const int32_t packedDim = static_cast<int32_t>(recv.size(3));
    const int32_t headDim = static_cast<int32_t>(headDimIn);
    TORCH_CHECK(dcpSize >= 1 && dcpSize <= 8, "dcp_size must be in 1..8");
    TORCH_CHECK(packedDim == headDim + 2, "recv last dim must be head_dim + 2");
    TORCH_CHECK((headDim & 15) == 0 && headDim <= 1024, "head_dim must be a 16-aligned value <= 1024");

    const bool hasLocal = localOutput.has_value();
    TORCH_CHECK(hasLocal == localLse.has_value(), "local_output and local_lse must be provided together");
    if (hasLocal) {
        TORCH_CHECK(localOutput->dim() == 3 && localOutput->scalar_type() == at::kBFloat16 &&
                        localOutput->stride(2) == 1,
                    "local_output must be 3D [T, H_local, D] bfloat16 contiguous in D");
        TORCH_CHECK(localOutput->size(0) == numTokens && localOutput->size(1) == localHeads &&
                        localOutput->size(2) == headDim,
                    "local_output shape mismatch");
        TORCH_CHECK(localLse->scalar_type() == at::kFloat && (localLse->dim() == 2 || localLse->dim() == 3),
                    "local_lse must be float32 [T, H_local] or [T, H_local, 1]");
        TORCH_CHECK(localLse->size(0) == numTokens && localLse->size(1) == localHeads, "local_lse shape mismatch");
    }

    const bool hasGate = gate.has_value();
    int64_t gateStrideT = 0;
    int64_t gateStrideH = 0;
    if (hasGate) {
        TORCH_CHECK(gate->dim() == 3 && gate->scalar_type() == at::kBFloat16 && gate->stride(2) == 1,
                    "gate must be 3D bfloat16 contiguous in D");
        if (gate->size(0) == numTokens && gate->size(1) == localHeads && gate->size(2) == headDim) {
            gateStrideT = gate->stride(0);
            gateStrideH = gate->stride(1);
        } else if (gate->size(0) == localHeads && gate->size(1) == numTokens && gate->size(2) == headDim) {
            gateStrideH = gate->stride(0);
            gateStrideT = gate->stride(1);
        } else {
            TORCH_CHECK(false, "gate must match [T, H_local, D] or [H_local, T, D]");
        }
    }

    Tensor out;
    if (outOpt.has_value()) {
        out = *outOpt;
    } else if (outHeadMajor) {
        out = at::empty({localHeads, numTokens, headDim}, recv.options());
    } else {
        out = at::empty({numTokens, localHeads, headDim}, recv.options());
    }
    TORCH_CHECK(out.dim() == 3 && out.scalar_type() == at::kBFloat16 && out.stride(2) == 1,
                "output must be 3D bfloat16 contiguous in D");
    if (outHeadMajor) {
        TORCH_CHECK(out.is_contiguous() && out.size(0) == localHeads && out.size(1) == numTokens &&
                        out.size(2) == headDim,
                    "head-major output must be contiguous [H_local, T, D]");
    } else {
        TORCH_CHECK(out.size(0) == numTokens && out.size(1) == localHeads && out.size(2) == headDim,
                    "token-major output must have shape [T, H_local, D]");
    }

    if (numTokens == 0 || localHeads == 0) {
        return out;
    }

    const int64_t outStrideT = outHeadMajor ? headDim : out.stride(0);
    const int64_t outStrideH = outHeadMajor ? (static_cast<int64_t>(numTokens) * headDim) : out.stride(1);
    const int64_t locOutStrideT = hasLocal ? localOutput->stride(0) : 0;
    const int64_t locOutStrideH = hasLocal ? localOutput->stride(1) : 0;
    const int64_t locLseStrideT = hasLocal ? localLse->stride(0) : 0;
    const int64_t locLseStrideH = hasLocal ? localLse->stride(1) : 0;

    c10_npu::NPUGuard guard(recv.device());
    auto stream = c10_npu::getCurrentNPUStream();
    if (hasLocal) {
    }
    if (hasGate) {
    }

    Tensor recvKeep = recv;
    Tensor outKeep = out;
    std::optional<Tensor> locOutKeep = localOutput;
    std::optional<Tensor> locLseKeep = localLse;
    std::optional<Tensor> gateKeep = gate;

    at_npu::native::OpCommand::RunOpApiV2("FusedDcpLseCombineRaw", [=]() -> int {
        return launch_fused_dcp_lse_combine_raw(
            stream.stream(false), 0u,
            recvKeep.data_ptr(),
            outKeep.data_ptr(),
            locOutKeep.has_value() ? locOutKeep->data_ptr() : nullptr,
            locLseKeep.has_value() ? locLseKeep->data_ptr() : nullptr,
            gateKeep.has_value() ? gateKeep->data_ptr() : nullptr,
            dcpSize, localHeads, numTokens, headDim,
            outStrideT, outStrideH,
            locOutStrideT, locOutStrideH,
            locLseStrideT, locLseStrideH,
            gateStrideT, gateStrideH,
            hasLocal ? 1 : 0,
            outHeadMajor ? 1 : 0,
            hasGate ? 1 : 0);
    });
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "dcp_pack_out_raw_lse(Tensor partial_output, Tensor softmax_lse, int dcp_size, "
        "Tensor? softmax_sum=None, Tensor? out=None) -> Tensor");
    m.def(
        "dcp_fused_lse_combine_raw(Tensor recv, int head_dim, "
        "Tensor? local_output=None, Tensor? local_lse=None, Tensor? gate=None, "
        "bool out_head_major=False, Tensor? out=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("dcp_pack_out_raw_lse", &dcpPackOutRawLse);
    m.impl("dcp_fused_lse_combine_raw", &fusedDcpLseCombineRaw);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("dcp_pack_out_raw_lse",
           [](const Tensor& partialOutput, const Tensor&, int64_t dcpSize,
              const std::optional<Tensor>&, const std::optional<Tensor>& outOpt) {
               if (outOpt.has_value()) {
                   return *outOpt;
               }
               int64_t numTokens = partialOutput.size(0);
               int64_t localHeads = partialOutput.size(1) / dcpSize;
               int64_t headDim = partialOutput.size(2);
               return at::empty({dcpSize, localHeads, numTokens, headDim + 2}, partialOutput.options());
           });
    m.impl("dcp_fused_lse_combine_raw",
           [](const Tensor& recv, int64_t headDim, const std::optional<Tensor>&,
              const std::optional<Tensor>&, const std::optional<Tensor>&, bool outHeadMajor,
              const std::optional<Tensor>& outOpt) {
               if (outOpt.has_value()) {
                   return *outOpt;
               }
               int64_t localHeads = recv.size(1);
               int64_t numTokens = recv.size(2);
               if (outHeadMajor) {
                   return at::empty({localHeads, numTokens, headDim}, recv.options());
               }
               return at::empty({numTokens, localHeads, headDim}, recv.options());
           });
}
