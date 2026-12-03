// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <vector>
#include "kv_write.h"

namespace {
using at::Tensor;

void kvRmsnormRopeCacheWrite(
    const Tensor& kvRaw,
    const Tensor& gamma,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& slots,
    const std::vector<Tensor>& caches,
    double eps,
    bool fp8NzMode,
    bool interleavedRope,
    double latentScale,
    double ropeScale)
{
    const int64_t numLayers = static_cast<int64_t>(caches.size());
    TORCH_CHECK(numLayers > 0 && numLayers <= 5, "kv_rmsnorm_rope_cache_write: num_layers must be 1..5");
    TORCH_CHECK(kvRaw.scalar_type() == at::kBFloat16 && kvRaw.dim() == 3 &&
                    kvRaw.size(1) == numLayers && kvRaw.size(2) == 576,
                "kv_rmsnorm_rope_cache_write: kv_raw must be [T, L, 576] bf16");
    const int64_t numTokens = kvRaw.size(0);
    TORCH_CHECK(gamma.scalar_type() == at::kBFloat16 &&
                    gamma.sizes() == at::IntArrayRef({numLayers, 512}),
                "kv_rmsnorm_rope_cache_write: gamma must be [L, 512] bf16");
    TORCH_CHECK(cos.scalar_type() == at::kBFloat16 && cos.sizes() == at::IntArrayRef({numTokens, 64}),
                "kv_rmsnorm_rope_cache_write: cos must be [T, 64] bf16");
    TORCH_CHECK(sin.scalar_type() == at::kBFloat16 && sin.sizes() == at::IntArrayRef({numTokens, 64}),
                "kv_rmsnorm_rope_cache_write: sin must be [T, 64] bf16");
    TORCH_CHECK(slots.dim() == 1 && slots.numel() == numTokens &&
                    (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
                "kv_rmsnorm_rope_cache_write: invalid slots");
    if (numTokens == 0) {
        return;
    }

    const auto device = kvRaw.device();
    const uint64_t pageStride = static_cast<uint64_t>(caches[0].stride(0));
    const uint32_t numPages = static_cast<uint32_t>(caches[0].size(0));
    for (int64_t l = 0; l < numLayers; ++l) {
        const auto& c = caches[l];
        TORCH_CHECK(c.device() == device && c.size(0) == caches[0].size(0) &&
                        static_cast<uint64_t>(c.stride(0)) == pageStride,
                    "kv_rmsnorm_rope_cache_write: incompatible cache tensor");
        if (fp8NzMode) {
            TORCH_CHECK(c.scalar_type() == at::ScalarType::Float8_e4m3fn && c.dim() == 5 &&
                            c.size(2) == 18 && c.size(3) == 128 && c.size(4) == 32,
                        "kv_rmsnorm_rope_cache_write: expected FP8 PA_NZ cache");
        } else {
            TORCH_CHECK(c.scalar_type() == at::kBFloat16 && c.dim() == 4 &&
                            c.size(1) == 128 && c.size(2) == 1 && c.size(3) == 576,
                        "kv_rmsnorm_rope_cache_write: expected BF16 MLA cache");
        }
    }

    c10_npu::NPUGuard guard(device);
    Tensor kvKeep = kvRaw.contiguous();
    Tensor gKeep = gamma.contiguous();
    Tensor cKeep = cos.contiguous();
    Tensor sKeep = sin.contiguous();
    Tensor slKeep = slots.contiguous();
    std::vector<Tensor> cachesKeep = caches;

    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(64, numLayers * numTokens));
    const uint32_t nl = static_cast<uint32_t>(numLayers);
    const uint32_t nt = static_cast<uint32_t>(numTokens);
    const uint32_t wideSlots = (slKeep.scalar_type() == at::kLong) ? 1U : 0U;
    const uint32_t fp8U = fp8NzMode ? 1U : 0U;
    const uint32_t ilvU = interleavedRope ? 1U : 0U;
    const float epsF = static_cast<float>(eps);
    const float latF = static_cast<float>(latentScale);
    const float ropF = static_cast<float>(ropeScale);

    at_npu::native::OpCommand::RunOpApiV2(
        "KvRmsNormRopeCacheWrite",
        [stream, blocks, kvKeep, gKeep, cKeep, sKeep, slKeep, cachesKeep,
         pageStride, nl, nt, numPages, wideSlots, fp8U, ilvU, epsF, latF, ropF]() -> int {
            uint8_t* ptrs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (uint32_t i = 0; i < nl; ++i) {
                ptrs[i] = static_cast<uint8_t*>(cachesKeep[i].data_ptr());
            }
            launch_kv_rmsnorm_rope_cache_write(
                stream.stream(false), blocks,
                static_cast<uint8_t*>(kvKeep.data_ptr()),
                static_cast<uint8_t*>(gKeep.data_ptr()),
                static_cast<uint8_t*>(cKeep.data_ptr()),
                static_cast<uint8_t*>(sKeep.data_ptr()),
                static_cast<uint8_t*>(slKeep.data_ptr()),
                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4],
                pageStride, nl, nt, numPages, wideSlots, fp8U, ilvU, epsF, latF, ropF);
            return 0;
        });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "kv_rmsnorm_rope_cache_write("
        "Tensor kv_raw, Tensor gamma, Tensor cos, Tensor sin, Tensor slots, Tensor[] caches, "
        "float eps, bool fp8_nz_mode, bool interleaved_rope, float latent_scale, float rope_scale) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("kv_rmsnorm_rope_cache_write", &kvRmsnormRopeCacheWrite);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("kv_rmsnorm_rope_cache_write",
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const std::vector<Tensor>&, double, bool, bool, double, double) {});
}
