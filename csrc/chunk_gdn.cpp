// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <climits>
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "kernels/chunk_gdn/params.h"

#ifdef VLLM_ENABLE_ASCENDC_GDN
#include "aclrtlaunch_chunk_gdn_prepare.h"
#include "aclrtlaunch_chunk_gdn_recurrent.h"
namespace {
void FusedGDN(at::TensorList inputs, at::Tensor output, at::Tensor state,
              at::Tensor workspace, at::IntArrayRef ends, bool norm) {
    using namespace chunk_gdn;
    TORCH_CHECK(inputs.size() == 8 && ends.size() >= 2 && ends.size() <= MAX_SEQS + 1, "Invalid GDN inputs");
    Params p{};
    TORCH_CHECK(inputs[0].dim() == 4, "GDN query must be rank four");
    p.tokens = inputs[0].size(1); p.sequences = ends.size() - 1; p.norm = norm;
    TORCH_CHECK(ends[0] == 0 && ends.back() == p.tokens, "GDN sequence boundaries do not cover tokens");
    for (int s = 0; s <= p.sequences; ++s) {
        TORCH_CHECK(ends[s] <= p.tokens && (s == 0 || ends[s] >= ends[s - 1]), "Invalid GDN boundaries");
        p.ends[s] = ends[s];
        if (s) p.offsets[s] = p.offsets[s - 1] + (ends[s] - ends[s - 1] + CHUNK - 1) / CHUNK;
    }
    p.chunks = p.offsets[p.sequences];
    TORCH_CHECK(p.tokens <= 8192 && p.chunks <= 256, "GDN capacity exceeded");
    for (int i = 0; i < 5; ++i) {
        const auto& t = inputs[i];
        int heads = i < 2 ? KH : VH;
        TORCH_CHECK(t.dim() == (i < 3 ? 4 : 3) && t.size(0) == 1 && t.size(1) == p.tokens &&
                    t.size(2) == heads && (i >= 3 || (t.size(3) == DIM && t.stride(3) == 1)), "GDN shape mismatch");
        TORCH_CHECK(t.scalar_type() == (i == 3 ? at::kFloat : at::kBFloat16), "GDN dtype mismatch");
        TORCH_CHECK(t.stride(1) > 0 && t.stride(2) > 0 &&
                    p.tokens * t.stride(1) + heads * t.stride(2) < INT32_MAX, "GDN stride overflow");
        p.stride[2 * i] = t.stride(1); p.stride[2 * i + 1] = t.stride(2);
    }
    TORCH_CHECK(inputs[5].sizes() == at::IntArrayRef({p.sequences, VH, DIM, DIM}) &&
                inputs[5].scalar_type() == at::kFloat && inputs[5].is_contiguous(), "GDN needs V-first FP32 state");
    TORCH_CHECK(output.sizes() == at::IntArrayRef({p.tokens, VH, DIM}) && output.scalar_type() == at::kBFloat16 &&
                output.is_contiguous() && state.sizes() == inputs[5].sizes() &&
                state.scalar_type() == at::kFloat && state.is_contiguous(), "Invalid GDN destinations");
    TORCH_CHECK(workspace.scalar_type() == at::kByte && workspace.is_contiguous() &&
                workspace.numel() >= Workspace(p.chunks).bytes, "Insufficient GDN workspace");
    if (norm) {
        TORCH_CHECK(inputs[6].sizes() == output.sizes() && inputs[6].stride(2) == 1 &&
                    inputs[6].scalar_type() == at::kBFloat16 && inputs[7].numel() == DIM &&
                    inputs[7].is_contiguous() && inputs[7].scalar_type() == at::kBFloat16, "Invalid fused norm");
        TORCH_CHECK(inputs[6].stride(0) > 0 && inputs[6].stride(1) > 0 &&
                    p.tokens * inputs[6].stride(0) + VH * inputs[6].stride(1) < INT32_MAX, "GDN norm stride overflow");
        p.stride[10] = inputs[6].stride(0); p.stride[11] = inputs[6].stride(1);
    }
    const c10_npu::NPUGuard guard(output.device());
    auto stream = c10_npu::getCurrentNPUStream(output.device().index());
    std::array<void*, 11> ptrs;
    int n = 0;
    for (const auto& t : inputs) {
        TORCH_CHECK(t.device() == output.device(), "GDN tensors must share a device");
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
        ptrs[n++] = t.data_ptr();
    }
    for (const auto& t : {output, state, workspace}) {
        TORCH_CHECK(t.device() == output.device(), "GDN destinations must share a device");
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
        ptrs[n++] = t.data_ptr();
    }
    at_npu::native::OpCommand::RunOpApiV2("AscendCFusedChunkGDN", [ptrs, stream, p] {
        auto rc = aclrtlaunch_chunk_gdn_prepare(chunk_gdn::CORES, stream.stream(false),
            ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[10], p);
        if (rc) return static_cast<int>(rc);
        return static_cast<int>(aclrtlaunch_chunk_gdn_recurrent(chunk_gdn::CORES, stream.stream(false),
            ptrs[5], ptrs[6], ptrs[7], ptrs[8], ptrs[9], ptrs[10], p));
    });
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("fused_chunk_gdn(Tensor[] inputs, Tensor(a!) output, Tensor(b!) state, Tensor(c!) workspace, int[] ends, bool norm) -> ()");
    m.def("chunk_gdn_workspace_size(int chunks) -> int", [](int64_t chunks) {
        TORCH_CHECK(chunks >= 0 && chunks <= 256, "Invalid GDN chunk capacity");
        return chunk_gdn::Workspace(chunks).bytes;
    });
    m.impl("fused_chunk_gdn", c10::DispatchKey::PrivateUse1, &FusedGDN);
    m.impl("fused_chunk_gdn", c10::DispatchKey::Meta, [](at::TensorList, at::Tensor, at::Tensor, at::Tensor, at::IntArrayRef, bool) {});
}
#endif
