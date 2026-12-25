// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "op_api_common.h"
#include "../attention/kv_fp4_352_quant_scatter_vllm/op_kernel/kv_fp4_layout.h"

namespace {
using namespace at_npu::native;
using namespace vllm_ascend::kv_fp4;

void QuantScatterFp4(at::Tensor &cache, const at::Tensor &latent,
    const c10::optional<at::Tensor> &rope, const at::Tensor &slots)
{
    const bool hasRope = rope.has_value() && rope->defined();
    const int64_t rowBytes = NOPE_ROW_BYTES + (hasRope ? ROPE_WIDTH : 0);
    TORCH_CHECK(cache.scalar_type() == at::kByte && cache.dim() == 4 &&
        cache.size(0) > 0 && cache.size(1) > 0 && cache.size(2) == 1 && cache.size(3) == rowBytes &&
        cache.stride(3) == 1 && cache.stride(1) == rowBytes &&
        cache.stride(0) >= cache.size(1) * rowBytes && cache.stride(0) % 32 == 0 &&
        cache.storage_offset() % 32 == 0,
        "FP4 KV cache must have aligned [pages, block_size, 1, ", rowBytes, "] uint8 rows");
    TORCH_CHECK(latent.device() == cache.device() && latent.scalar_type() == at::kBFloat16 &&
        latent.dim() == 2 && latent.size(1) == LATENT_WIDTH && latent.is_contiguous(),
        "FP4 KV latent input must be contiguous [tokens, 512] BF16 on the cache device");
    const auto rows = latent.size(0);
    TORCH_CHECK(slots.device() == cache.device() && (slots.scalar_type() == at::kInt ||
        slots.scalar_type() == at::kLong) && slots.dim() == 1 && slots.size(0) == rows &&
        slots.is_contiguous(), "FP4 KV slot mapping must be contiguous [tokens] int32 or int64 on the cache device");
    if (hasRope) {
        const auto &r = *rope;
        TORCH_CHECK(r.device() == cache.device() && r.scalar_type() == at::kBFloat16 && r.dim() == 2 &&
            r.size(0) == rows && r.size(1) == ROPE_WIDTH && r.is_contiguous(),
            "FP4 KV RoPE input must be contiguous [tokens, 64] BF16 on the cache device");
    }
    if (rows != 0) {
        c10_npu::NPUGuard deviceGuard(cache.device());
        auto blockStride = cache.stride(0);
        const c10::optional<at::Tensor> ropeArg = hasRope ? rope : c10::nullopt;
        EXEC_NPU_CMD(aclnnKvFp4352QuantScatterVllm, cache, latent, ropeArg, slots, blockStride);
    }
}

void QuantScatterFp4Meta(at::Tensor &, const at::Tensor &, const c10::optional<at::Tensor> &, const at::Tensor &) {}
} // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("npu_kv_fp4_352_quant_scatter_vllm(Tensor(a!) cache, Tensor k_nope, Tensor? k_pe, Tensor slot_mapping) -> ()");
    ops.impl("npu_kv_fp4_352_quant_scatter_vllm", torch::kPrivateUse1, &QuantScatterFp4);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops)
{
    ops.impl("npu_kv_fp4_352_quant_scatter_vllm", &QuantScatterFp4Meta);
}
