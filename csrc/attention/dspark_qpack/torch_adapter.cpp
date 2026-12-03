// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <tuple>
#include "qpack_write.h"

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor> dsparkPreQuantPackWrite(
    const Tensor& qNope,
    const Tensor& qRope,
    const Tensor& nopeStg,
    const Tensor& ropeStg,
    const Tensor& slots,
    Tensor& kvCache,
    int64_t numHeads,
    double invFakDescale,
    double latentScale,
    double ropeScale)
{
    TORCH_CHECK(qNope.dim() == 3 && qNope.scalar_type() == at::kBFloat16 && qNope.size(2) == 512,
                "dspark_pre_quant_pack_write: q_nope must be [T, prolog_heads, 512] bf16");
    TORCH_CHECK(qRope.dim() == 3 && qRope.scalar_type() == at::kBFloat16 &&
                    qRope.size(0) == qNope.size(0) && qRope.size(1) == qNope.size(1) && qRope.size(2) == 64,
                "dspark_pre_quant_pack_write: q_rope must be [T, prolog_heads, 64] bf16");
    const int64_t T = qNope.size(0);
    const int64_t prologHeads = qNope.size(1);
    TORCH_CHECK(numHeads > 0 && numHeads <= prologHeads, "dspark_pre_quant_pack_write: invalid num_heads");
    TORCH_CHECK(T * numHeads <= 64 * 128, "dspark_pre_quant_pack_write: T*num_heads <= 8192 required");
    TORCH_CHECK(nopeStg.scalar_type() == at::kBFloat16 && nopeStg.numel() >= T * 512,
                "dspark_pre_quant_pack_write: invalid nope_stg");
    TORCH_CHECK(ropeStg.scalar_type() == at::kBFloat16 && ropeStg.numel() >= T * 64,
                "dspark_pre_quant_pack_write: invalid rope_stg");
    TORCH_CHECK(slots.dim() == 1 && slots.numel() == T &&
                    (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
                "dspark_pre_quant_pack_write: invalid slots");

    const bool fp8Nz = (kvCache.dim() == 5);
    if (fp8Nz) {
        TORCH_CHECK(kvCache.scalar_type() == at::ScalarType::Float8_e4m3fn &&
                        kvCache.size(2) == 18 && kvCache.size(3) == 128 && kvCache.size(4) == 32,
                    "dspark_pre_quant_pack_write: expected FP8 PA_NZ cache");
    } else {
        TORCH_CHECK(kvCache.scalar_type() == at::ScalarType::Float8_e4m3fn && kvCache.dim() == 4 &&
                        kvCache.size(1) == 128 && kvCache.size(2) == 1 && kvCache.size(3) == 576,
                    "dspark_pre_quant_pack_write: expected FP8 BBND cache");
    }

    c10_npu::NPUGuard guard(qNope.device());
    Tensor qnKeep = qNope.contiguous();
    Tensor qrKeep = qRope.contiguous();
    Tensor nsKeep = nopeStg.contiguous();
    Tensor rsKeep = ropeStg.contiguous();
    Tensor slKeep = slots.contiguous();
    Tensor kcKeep = kvCache;
    Tensor packedQ = at::empty({T, numHeads, 576}, qnKeep.options().dtype(at::ScalarType::Float8_e4m3fn));
    Tensor qDescale = at::empty({T, numHeads}, qnKeep.options().dtype(at::kFloat));
    if (T == 0) {
        return std::make_tuple(packedQ, qDescale);
    }

    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t blocks = 64U;
    const uint64_t pageStride = static_cast<uint64_t>(kcKeep.stride(0));
    const uint32_t numPages = static_cast<uint32_t>(kcKeep.size(0));
    const uint32_t wideSlots = (slKeep.scalar_type() == at::kLong) ? 1U : 0U;
    const uint32_t fp8NzU = fp8Nz ? 1U : 0U;
    const uint32_t tU = static_cast<uint32_t>(T);
    const uint32_t phU = static_cast<uint32_t>(prologHeads);
    const uint32_t nhU = static_cast<uint32_t>(numHeads);
    const float invF = static_cast<float>(invFakDescale);
    const float latF = static_cast<float>(latentScale);
    const float ropF = static_cast<float>(ropeScale);

    at_npu::native::OpCommand::RunOpApiV2(
        "DsparkPreQuantPackWrite",
        [stream, blocks, qnKeep, qrKeep, nsKeep, rsKeep, slKeep, packedQ, qDescale, kcKeep,
         pageStride, tU, phU, nhU, numPages, wideSlots, fp8NzU, invF, latF, ropF]() -> int {
            launch_dspark_pre_quant_pack_write(
                stream.stream(false), blocks,
                static_cast<uint8_t*>(qnKeep.data_ptr()),
                static_cast<uint8_t*>(qrKeep.data_ptr()),
                static_cast<uint8_t*>(nsKeep.data_ptr()),
                static_cast<uint8_t*>(rsKeep.data_ptr()),
                static_cast<uint8_t*>(slKeep.data_ptr()),
                static_cast<uint8_t*>(packedQ.data_ptr()),
                static_cast<uint8_t*>(qDescale.data_ptr()),
                static_cast<uint8_t*>(kcKeep.data_ptr()),
                pageStride, tU, phU, nhU, numPages, wideSlots, fp8NzU, invF, latF, ropF);
            return 0;
        });

    return std::make_tuple(packedQ, qDescale);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "dspark_pre_quant_pack_write("
        "Tensor q_nope, Tensor q_rope, Tensor nope_stg, Tensor rope_stg, Tensor slots, "
        "Tensor(a!) kv_cache, int num_heads, float inv_fak_descale, float latent_scale, float rope_scale) "
        "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("dspark_pre_quant_pack_write", &dsparkPreQuantPackWrite);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("dspark_pre_quant_pack_write",
           [](const Tensor& qNope, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              Tensor&, int64_t numHeads, double, double, double) {
               int64_t T = qNope.size(0);
               return std::make_tuple(
                   at::empty({T, numHeads, 576}, qNope.options().dtype(at::ScalarType::Float8_e4m3fn)),
                   at::empty({T, numHeads}, qNope.options().dtype(at::kFloat)));
           });
}
