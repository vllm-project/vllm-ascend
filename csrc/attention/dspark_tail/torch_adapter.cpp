// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "fused_tail.h"

namespace {
using at::Tensor;

void fusedAddArgmaxStoreEmbed(
    const Tensor& baseLogits,
    const Tensor& corrLogits,
    Tensor& outIds,
    int64_t outOffset,
    int64_t outStride,
    const c10::optional<Tensor>& embTable,
    const c10::optional<Tensor>& outEmb,
    Tensor& wsVal,
    Tensor& wsIdx)
{
    TORCH_CHECK(baseLogits.dim() == 2 && baseLogits.scalar_type() == at::kBFloat16 && baseLogits.stride(1) == 1,
                "fused_add_argmax_store_embed: base_logits must be 2D BF16 with stride(1)==1");
    TORCH_CHECK(corrLogits.dim() == 2 && corrLogits.scalar_type() == at::kBFloat16,
                "fused_add_argmax_store_embed: corr_logits must be 2D BF16");
    TORCH_CHECK(baseLogits.sizes() == corrLogits.sizes(), "fused_add_argmax_store_embed: shape mismatch");
    const int64_t B = baseLogits.size(0);
    const int64_t V = baseLogits.size(1);
    TORCH_CHECK(B > 0 && B <= 64 && V > 0 && (V % 16 == 0), "fused_add_argmax_store_embed: invalid B or V");
    TORCH_CHECK(outIds.scalar_type() == at::kLong && outIds.is_contiguous(),
                "fused_add_argmax_store_embed: out_ids must be contiguous int64");

    Tensor embKeep, outEmbKeep;
    uint32_t embDim = 0U;
    if (embTable.has_value() && embTable->defined() && outEmb.has_value() && outEmb->defined()) {
        embKeep = embTable->contiguous();
        outEmbKeep = *outEmb;
        embDim = static_cast<uint32_t>(embKeep.size(1));
        TORCH_CHECK(embKeep.scalar_type() == at::kBFloat16 &&
                        outEmbKeep.scalar_type() == at::kBFloat16 && outEmbKeep.is_contiguous() &&
                        outEmbKeep.size(0) == B && outEmbKeep.size(1) == static_cast<int64_t>(embDim) &&
                        (embDim % 16 == 0),
                    "fused_add_argmax_store_embed: invalid emb_table / out_emb");
    }

    c10_npu::NPUGuard guard(baseLogits.device());
    Tensor baseKeep = baseLogits;
    Tensor corrKeep = corrLogits.contiguous();
    Tensor outKeep = outIds;
    Tensor wsVKeep = wsVal;
    Tensor wsIKeep = wsIdx;

    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t blocks = 64U;
    const uint64_t baseRowStride = static_cast<uint64_t>(baseKeep.stride(0));
    const uint32_t bu = static_cast<uint32_t>(B);
    const uint32_t vu = static_cast<uint32_t>(V);

    at_npu::native::OpCommand::RunOpApiV2(
        "FusedAddArgmaxStoreEmbed",
        [stream, blocks, baseKeep, corrKeep, outKeep, wsVKeep, wsIKeep, embKeep, outEmbKeep,
         baseRowStride, bu, vu, outOffset, outStride, embDim]() -> int {
            launch_fused_add_argmax_store_embed(
                stream.stream(false), blocks,
                static_cast<uint8_t*>(baseKeep.data_ptr()),
                static_cast<uint8_t*>(corrKeep.data_ptr()),
                static_cast<uint8_t*>(wsVKeep.data_ptr()),
                static_cast<uint8_t*>(wsIKeep.data_ptr()),
                static_cast<uint8_t*>(outKeep.data_ptr()),
                embKeep.defined() ? static_cast<uint8_t*>(embKeep.data_ptr()) : nullptr,
                outEmbKeep.defined() ? static_cast<uint8_t*>(outEmbKeep.data_ptr()) : nullptr,
                baseRowStride, bu, vu, outOffset, outStride, embDim);
            return 0;
        });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "fused_add_argmax_store_embed("
        "Tensor base_logits, Tensor corr_logits, Tensor(a!) out_ids, int out_offset, int out_stride, "
        "Tensor? emb_table, Tensor? out_emb, Tensor(b!) ws_val, Tensor(c!) ws_idx) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("fused_add_argmax_store_embed", &fusedAddArgmaxStoreEmbed);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("fused_add_argmax_store_embed",
           [](const Tensor&, const Tensor&, Tensor&, int64_t, int64_t,
              const c10::optional<Tensor>&, const c10::optional<Tensor>&, Tensor&, Tensor&) {});
}
