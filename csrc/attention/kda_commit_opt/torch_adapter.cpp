// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include "commit_kda_state.h"

namespace {
using at::Tensor;

constexpr uint32_t kFlagUseLowerBound = 1u << 0;
constexpr uint32_t kFlagKgIsFp32      = 1u << 1;
constexpr uint32_t kFlagIdxIsInt64    = 1u << 2;
constexpr uint32_t kFlagHasDecay      = 1u << 3;
constexpr uint32_t kFlagHasNormKey    = 1u << 4;

constexpr uint32_t kCompactFlagAlign      = 1u << 0;
constexpr uint32_t kCompactFlagIdxIsInt64 = 1u << 1;

void commitKdaStateOpt(
    const Tensor& stateRef,
    const Tensor& stateBaseAddrs,
    const Tensor& stateBlockStrides,
    const Tensor& corrRef,
    const Tensor& corrBaseAddrs,
    const Tensor& corrBlockStrides,
    const c10::optional<Tensor>& kgRefOpt,
    const c10::optional<Tensor>& kgBaseAddrsOpt,
    const c10::optional<Tensor>& kgBlockStridesOpt,
    const c10::optional<Tensor>& aLogOpt,
    const c10::optional<Tensor>& dtBiasOpt,
    const Tensor& stateIndices,
    const Tensor& commitLens,
    const Tensor& finalStateIndices,
    const Tensor& boundaryStateIndices,
    const Tensor& boundaryRecoveryLens,
    const c10::optional<Tensor>& decayBaseAddrsOpt,
    const c10::optional<Tensor>& normKeyBaseAddrsOpt,
    int64_t specQueryLen,
    bool useLowerBound,
    double lowerBound,
    int64_t nullBlockId,
    bool alignMode)
{
    TORCH_CHECK(stateRef.dim() == 4 && stateRef.scalar_type() == at::kFloat &&
                    stateRef.size(2) == 128 && stateRef.size(3) == 128 &&
                    stateRef.stride(2) == 128 && stateRef.stride(3) == 1,
                "commit_kda_state_opt expects float32 [blocks, H, 128, 128] state_ref");
    TORCH_CHECK(corrRef.dim() == 4 && corrRef.scalar_type() == at::kFloat && corrRef.stride(3) == 1,
                "commit_kda_state_opt expects float32 corr_ref with unit last stride");
    TORCH_CHECK(specQueryLen > 0 && specQueryLen <= 8,
                "commit_kda_state_opt supports spec_query_len in [1, 8]");
    TORCH_CHECK(stateIndices.scalar_type() == at::kInt || stateIndices.scalar_type() == at::kLong,
                "commit_kda_state_opt expects int32/int64 state_indices");
    TORCH_CHECK(commitLens.scalar_type() == at::kInt && finalStateIndices.scalar_type() == at::kInt &&
                    boundaryStateIndices.scalar_type() == at::kInt && boundaryRecoveryLens.scalar_type() == at::kInt,
                "commit_kda_state_opt expects int32 commit plan tensors");

    const int64_t batch = stateIndices.size(0);
    const int64_t numLayers = stateBaseAddrs.numel();
    const int64_t numHeads = stateRef.size(1);
    if (batch <= 0 || numLayers <= 0 || numHeads <= 0) {
        return;
    }

    c10_npu::NPUGuard guard(stateRef.device());
    Tensor sAddrs = stateBaseAddrs.contiguous();
    Tensor sStrides = stateBlockStrides.contiguous();
    Tensor cAddrs = corrBaseAddrs.contiguous();
    Tensor cStrides = corrBlockStrides.contiguous();
    Tensor clC = commitLens.contiguous();
    Tensor fIdxC = finalStateIndices.contiguous();
    Tensor bIdxC = boundaryStateIndices.contiguous();
    Tensor bLenC = boundaryRecoveryLens.contiguous();
    Tensor sIdxRef = stateIndices;
    Tensor kgAddrs, kgStrides, decAddrs, nkAddrs, aLogC, dtBiasC;

    uint32_t flags = 0;
    if (useLowerBound) {
        flags |= kFlagUseLowerBound;
    }
    if (sIdxRef.scalar_type() == at::kLong) {
        flags |= kFlagIdxIsInt64;
    }
    int64_t strideKgHead = 0;
    int64_t strideKgPos = 0;
    if (kgRefOpt.has_value() && kgRefOpt->defined()) {
        TORCH_CHECK(kgRefOpt->stride(3) == 1 &&
                        (kgRefOpt->scalar_type() == at::kFloat || kgRefOpt->scalar_type() == at::kBFloat16),
                    "commit_kda_state_opt expects fp32/bf16 kg_ref with unit last stride");
        if (kgRefOpt->scalar_type() == at::kFloat) {
            flags |= kFlagKgIsFp32;
        }
        strideKgHead = kgRefOpt->stride(1);
        strideKgPos = kgRefOpt->stride(2);
    }
    if (kgBaseAddrsOpt.has_value() && kgBaseAddrsOpt->defined()) {
        kgAddrs = kgBaseAddrsOpt->contiguous();
    }
    if (kgBlockStridesOpt.has_value() && kgBlockStridesOpt->defined()) {
        kgStrides = kgBlockStridesOpt->contiguous();
    }
    if (decayBaseAddrsOpt.has_value() && decayBaseAddrsOpt->defined()) {
        decAddrs = decayBaseAddrsOpt->contiguous();
        flags |= kFlagHasDecay;
    }
    if (normKeyBaseAddrsOpt.has_value() && normKeyBaseAddrsOpt->defined()) {
        nkAddrs = normKeyBaseAddrsOpt->contiguous();
        flags |= kFlagHasNormKey;
    }
    if (aLogOpt.has_value() && aLogOpt->defined()) {
        aLogC = aLogOpt->contiguous();
    }
    if (dtBiasOpt.has_value() && dtBiasOpt->defined()) {
        dtBiasC = dtBiasOpt->contiguous();
    }

    auto stream = c10_npu::getCurrentNPUStream();

    const int32_t batchI = static_cast<int32_t>(batch);
    const int32_t layersI = static_cast<int32_t>(numLayers);
    const int32_t headsI = static_cast<int32_t>(numHeads);
    const int32_t sqlI = static_cast<int32_t>(specQueryLen);
    const int32_t nullI = static_cast<int32_t>(nullBlockId);
    const int64_t strideStateHead = stateRef.stride(1);
    const int64_t strideCorrHead = corrRef.stride(1);
    const int64_t strideCorrPos = corrRef.stride(2);
    const int64_t strideStateIndices = sIdxRef.stride(0);
    const float lbF = static_cast<float>(lowerBound);
    const int32_t alignI = alignMode ? 1 : 0;

    at_npu::native::OpCommand::RunOpApiV2("CommitKdaStateOpt", [=]() -> int {
        return launch_commit_kda_state_ascendc(
            sAddrs.data_ptr(),
            sStrides.data_ptr(),
            cAddrs.data_ptr(),
            cStrides.data_ptr(),
            kgAddrs.defined() ? kgAddrs.data_ptr() : nullptr,
            kgStrides.defined() ? kgStrides.data_ptr() : nullptr,
            decAddrs.defined() ? decAddrs.data_ptr() : nullptr,
            nkAddrs.defined() ? nkAddrs.data_ptr() : nullptr,
            aLogC.defined() ? aLogC.data_ptr() : nullptr,
            dtBiasC.defined() ? dtBiasC.data_ptr() : nullptr,
            sIdxRef.data_ptr(),
            clC.data_ptr(),
            fIdxC.data_ptr(),
            bIdxC.data_ptr(),
            bLenC.data_ptr(),
            batchI, layersI, headsI, sqlI, nullI,
            strideStateHead, strideCorrHead, strideCorrPos,
            strideKgHead, strideKgPos, strideStateIndices,
            lbF, alignI, flags, stream.stream(false));
    });
}

void compactConvStateOpt(
    const Tensor& convStateRef,
    const Tensor& convStateBaseAddrs,
    const Tensor& convStateBlockStrides,
    const Tensor& convStateDimStrides,
    const Tensor& convStateTokenStrides,
    const Tensor& stateIndices,
    const Tensor& commitLens,
    const Tensor& finalStateIndices,
    const Tensor& boundaryStateIndices,
    const Tensor& boundaryRecoveryLens,
    int64_t convHistoryLen,
    bool alignMode,
    int64_t nullBlockId)
{
    TORCH_CHECK(convStateRef.dim() == 3 && convStateRef.scalar_type() == at::kBFloat16,
                "compact_conv_state_opt expects 3D bfloat16 conv_state_ref");
    TORCH_CHECK(convHistoryLen > 0 && convHistoryLen <= 4,
                "compact_conv_state_opt supports conv_history_len in [1, 4]");
    TORCH_CHECK(stateIndices.scalar_type() == at::kInt || stateIndices.scalar_type() == at::kLong,
                "compact_conv_state_opt expects int32/int64 state_indices");
    TORCH_CHECK(commitLens.scalar_type() == at::kInt && finalStateIndices.scalar_type() == at::kInt &&
                    boundaryStateIndices.scalar_type() == at::kInt && boundaryRecoveryLens.scalar_type() == at::kInt,
                "compact_conv_state_opt expects int32 commit plan tensors");

    const int64_t batch = stateIndices.numel();
    const int64_t numLayers = convStateBaseAddrs.numel();
    const int64_t convDim = convStateRef.size(1);
    if (batch <= 0 || numLayers <= 0 || convDim <= 0) {
        return;
    }

    c10_npu::NPUGuard guard(convStateRef.device());
    Tensor bAddrs = convStateBaseAddrs.contiguous();
    Tensor blkStr = convStateBlockStrides.contiguous();
    Tensor dimStr = convStateDimStrides.contiguous();
    Tensor tokStr = convStateTokenStrides.contiguous();
    Tensor clC = commitLens.contiguous();
    Tensor fIdxC = finalStateIndices.contiguous();
    Tensor bIdxC = boundaryStateIndices.contiguous();
    Tensor bLenC = boundaryRecoveryLens.contiguous();
    Tensor sIdxRef = stateIndices;

    uint32_t flags = 0;
    if (alignMode) {
        flags |= kCompactFlagAlign;
    }
    if (sIdxRef.scalar_type() == at::kLong) {
        flags |= kCompactFlagIdxIsInt64;
    }

    auto stream = c10_npu::getCurrentNPUStream();

    const int32_t batchI = static_cast<int32_t>(batch);
    const int32_t layersI = static_cast<int32_t>(numLayers);
    const int32_t dimI = static_cast<int32_t>(convDim);
    const int32_t histI = static_cast<int32_t>(convHistoryLen);
    const int32_t nullI = static_cast<int32_t>(nullBlockId);
    const int64_t strideIdx = sIdxRef.stride(0);

    at_npu::native::OpCommand::RunOpApiV2("CompactConvStateOpt", [=]() -> int {
        return launch_compact_conv_state_ascendc(
            bAddrs.data_ptr(),
            blkStr.data_ptr(),
            dimStr.data_ptr(),
            tokStr.data_ptr(),
            sIdxRef.data_ptr(),
            clC.data_ptr(),
            fIdxC.data_ptr(),
            bIdxC.data_ptr(),
            bLenC.data_ptr(),
            batchI, layersI, dimI, histI, nullI, strideIdx, flags, stream.stream(false));
    });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "commit_kda_state_opt("
        "Tensor state_ref, Tensor state_base_addrs, Tensor state_block_strides, "
        "Tensor corr_ref, Tensor corr_base_addrs, Tensor corr_block_strides, "
        "Tensor? kg_ref, Tensor? kg_base_addrs, Tensor? kg_block_strides, "
        "Tensor? a_log, Tensor? dt_bias, "
        "Tensor state_indices, Tensor commit_lens, Tensor final_state_indices, "
        "Tensor boundary_state_indices, Tensor boundary_recovery_lens, "
        "Tensor? decay_base_addrs, Tensor? norm_key_base_addrs, "
        "int spec_query_len, bool use_lower_bound, float lower_bound, "
        "int null_block_id, bool align_mode) -> ()");
    m.def(
        "compact_conv_state_opt("
        "Tensor conv_state_ref, Tensor conv_state_base_addrs, Tensor conv_state_block_strides, "
        "Tensor conv_state_dim_strides, Tensor conv_state_token_strides, "
        "Tensor state_indices, Tensor commit_lens, Tensor final_state_indices, "
        "Tensor boundary_state_indices, Tensor boundary_recovery_lens, "
        "int conv_history_len, bool align_mode, int null_block_id) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("commit_kda_state_opt", &commitKdaStateOpt);
    m.impl("compact_conv_state_opt", &compactConvStateOpt);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("commit_kda_state_opt",
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const c10::optional<Tensor>&, const c10::optional<Tensor>&, const c10::optional<Tensor>&,
              const c10::optional<Tensor>&, const c10::optional<Tensor>&,
              const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const c10::optional<Tensor>&, const c10::optional<Tensor>&,
              int64_t, bool, double, int64_t, bool) {});
    m.impl("compact_conv_state_opt",
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              int64_t, bool, int64_t) {});
}
