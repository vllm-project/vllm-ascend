// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <tuple>
#include "mega_pre_dsa.h"

namespace {
using at::Tensor;

inline void recordTensorStream(const Tensor& t, const c10_npu::NPUStream& stream) {
    if (t.defined() && t.has_storage()) {
        (void)stream; // removed same-stream recordStream (leaks ACLGraph pool in torch_npu)
    }
}

Tensor megaPreQliKW(
    const Tensor& kwIn,
    const Tensor& lnGamma,
    const Tensor& lnBeta,
    const Tensor& slotsIn,
    Tensor& kCacheOut,
    Tensor& ksCacheOut,
    double eps)
{
    TORCH_CHECK(kwIn.dim() == 2 && kwIn.size(1) == 160 && kwIn.scalar_type() == at::kBFloat16,
                "mega_pre_qli_k_w requires BF16 [T, 160] kw_in");
    TORCH_CHECK(lnGamma.numel() == 128 && lnBeta.numel() == 128 &&
                    lnGamma.scalar_type() == at::kFloat && lnBeta.scalar_type() == at::kFloat,
                "mega_pre_qli_k_w requires FP32 [128] ln_gamma/ln_beta");
    TORCH_CHECK(slotsIn.scalar_type() == at::kInt && slotsIn.numel() >= kwIn.size(0),
                "mega_pre_qli_k_w requires int32 slots_in");
    TORCH_CHECK(kCacheOut.element_size() == 1 && ksCacheOut.scalar_type() == at::kFloat,
                "mega_pre_qli_k_w requires FP8 k_cache and FP32 ks_cache");
    uint32_t blockSizeU = 128U;
    uint64_t kBlockStrideU = 128ULL * 128ULL;
    uint64_t ksBlockStrideU = 128ULL;
    if (kCacheOut.dim() == 4) {
        TORCH_CHECK(kCacheOut.size(1) > 0 && kCacheOut.size(2) == 1 && kCacheOut.size(3) == 128 &&
                        kCacheOut.stride(1) == 128 && kCacheOut.stride(3) == 1 &&
                        kCacheOut.stride(0) >= kCacheOut.size(1) * 128,
                    "mega_pre_qli_k_w requires 4D k_cache [B, blk, 1, 128] with contiguous token rows");
        blockSizeU = static_cast<uint32_t>(kCacheOut.size(1));
        kBlockStrideU = static_cast<uint64_t>(kCacheOut.stride(0));
        TORCH_CHECK(ksCacheOut.dim() >= 2 && ksCacheOut.size(1) == kCacheOut.size(1) &&
                        ksCacheOut.stride(1) == 1 && ksCacheOut.stride(0) >= ksCacheOut.size(1),
                    "mega_pre_qli_k_w requires ks_cache [B, blk, ...] with contiguous token scales");
        ksBlockStrideU = static_cast<uint64_t>(ksCacheOut.stride(0));
    } else {
        TORCH_CHECK(kCacheOut.is_contiguous() && ksCacheOut.is_contiguous(),
                    "mega_pre_qli_k_w requires contiguous flat k_cache/ks_cache when not 4D");
    }

    const int64_t numTokens = kwIn.size(0);
    c10_npu::NPUGuard guard(kwIn.device());
    Tensor weightsOut = at::empty({numTokens, 32}, kwIn.options().dtype(at::kFloat));
    if (numTokens == 0) {
        return weightsOut;
    }

    Tensor kwC = kwIn.contiguous();
    Tensor gC = lnGamma.contiguous();
    Tensor bC = lnBeta.contiguous();
    Tensor sC = slotsIn.contiguous();
    Tensor kcKeep = kCacheOut;
    Tensor kscKeep = ksCacheOut;

    auto stream = c10_npu::getCurrentNPUStream();
    recordTensorStream(kwC, stream);
    recordTensorStream(gC, stream);
    recordTensorStream(bC, stream);
    recordTensorStream(sC, stream);
    recordTensorStream(kcKeep, stream);
    recordTensorStream(kscKeep, stream);
    recordTensorStream(weightsOut, stream);

    const uint32_t tU = static_cast<uint32_t>(numTokens);
    const float epsF = static_cast<float>(eps);
    at_npu::native::OpCommand::RunOpApiV2("MegaPreQliKW", [=]() -> int {
        return launch_mega_pre_qli_k_w(
            stream.stream(false),
            kwC.data_ptr(), gC.data_ptr(), bC.data_ptr(), sC.data_ptr(),
            kcKeep.data_ptr(), kscKeep.data_ptr(), weightsOut.data_ptr(),
            tU, epsF, kBlockStrideU, ksBlockStrideU, blockSizeU);
    });
    return weightsOut;
}

std::tuple<Tensor, Tensor> megaPreDsaNormCache(
    const Tensor& qkvAIn,
    const Tensor& gammaCq,
    const Tensor& gammaCkv,
    const Tensor& slotsSfa,
    Tensor& kvCacheOut,
    double epsCq,
    double epsCkv)
{
    TORCH_CHECK(qkvAIn.dim() == 2 && qkvAIn.size(1) == 2112 &&
                    (qkvAIn.scalar_type() == at::kFloat || qkvAIn.scalar_type() == at::kBFloat16),
                "mega_pre_dsa_norm_cache requires FP32/BF16 [T, 2112] qkv_a");
    TORCH_CHECK(gammaCq.numel() == 1536 && gammaCkv.numel() == 512 &&
                    gammaCq.scalar_type() == at::kBFloat16 && gammaCkv.scalar_type() == at::kBFloat16,
                "mega_pre_dsa_norm_cache requires BF16 gamma_cq[1536] and gamma_ckv[512]");
    TORCH_CHECK(slotsSfa.scalar_type() == at::kLong && slotsSfa.numel() >= qkvAIn.size(0),
                "mega_pre_dsa_norm_cache requires int64 slots_sfa");
    TORCH_CHECK(kvCacheOut.element_size() == 1, "mega_pre_dsa_norm_cache requires packed 1-byte kv_cache");
    uint32_t kvBlockSizeU = 128U;
    uint64_t kvBlockStrideU = 128ULL * 656ULL;
    if (kvCacheOut.dim() == 4) {
        TORCH_CHECK(kvCacheOut.size(1) > 0 && kvCacheOut.size(2) == 1 && kvCacheOut.size(3) == 656 &&
                        kvCacheOut.stride(1) == 656 && kvCacheOut.stride(3) == 1 &&
                        kvCacheOut.stride(0) >= kvCacheOut.size(1) * 656,
                    "mega_pre_dsa_norm_cache requires 4D kv_cache [B, blk, 1, 656] with contiguous token rows");
        kvBlockSizeU = static_cast<uint32_t>(kvCacheOut.size(1));
        kvBlockStrideU = static_cast<uint64_t>(kvCacheOut.stride(0));
    } else {
        TORCH_CHECK(kvCacheOut.is_contiguous(),
                    "mega_pre_dsa_norm_cache requires contiguous flat kv_cache when not 4D");
    }

    const int64_t numTokens = qkvAIn.size(0);
    c10_npu::NPUGuard guard(qkvAIn.device());
    Tensor qCFp8 = at::empty({numTokens, 1536}, qkvAIn.options().dtype(at::kFloat8_e4m3fn));
    Tensor qCSc = at::empty({numTokens, 24, 2}, qkvAIn.options().dtype(at::kFloat8_e8m0fnu));
    if (numTokens == 0) {
        return std::make_tuple(qCFp8, qCSc);
    }

    Tensor qkvC = qkvAIn.contiguous();
    Tensor gqC = gammaCq.contiguous();
    Tensor gkvC = gammaCkv.contiguous();
    Tensor sC = slotsSfa.contiguous();
    Tensor kvKeep = kvCacheOut;

    auto stream = c10_npu::getCurrentNPUStream();
    recordTensorStream(qkvC, stream);
    recordTensorStream(gqC, stream);
    recordTensorStream(gkvC, stream);
    recordTensorStream(sC, stream);
    recordTensorStream(kvKeep, stream);
    recordTensorStream(qCFp8, stream);
    recordTensorStream(qCSc, stream);

    const uint32_t tU = static_cast<uint32_t>(numTokens);
    const uint32_t isFp32 = (qkvAIn.scalar_type() == at::kFloat) ? 1U : 0U;
    const float epsCqF = static_cast<float>(epsCq);
    const float epsCkvF = static_cast<float>(epsCkv);
    at_npu::native::OpCommand::RunOpApiV2("MegaPreDsaNormCache", [=]() -> int {
        return launch_mega_pre_dsa_norm_cache(
            stream.stream(false),
            qkvC.data_ptr(), gqC.data_ptr(), gkvC.data_ptr(), sC.data_ptr(),
            qCFp8.data_ptr(), qCSc.data_ptr(), kvKeep.data_ptr(),
            tU, epsCqF, epsCkvF, isFp32, kvBlockStrideU, kvBlockSizeU);
    });
    return std::make_tuple(qCFp8, qCSc);
}

std::tuple<Tensor, Tensor> megaPreQliQFwhtQuant(
    const Tensor& qIn,
    int64_t inRowStride,
    int64_t inColOffset)
{
    TORCH_CHECK(qIn.dim() == 2 && qIn.scalar_type() == at::kBFloat16 && qIn.size(1) == inRowStride,
                "mega_pre_qli_q_fwht_quant requires BF16 [T, in_row_stride] q_in");
    TORCH_CHECK(inColOffset >= 0 && inColOffset + 4096 <= inRowStride,
                "mega_pre_qli_q_fwht_quant invalid col offset");

    const int64_t numTokens = qIn.size(0);
    c10_npu::NPUGuard guard(qIn.device());
    Tensor qFp8 = at::empty({numTokens, 32, 128}, qIn.options().dtype(at::kFloat8_e4m3fn));
    Tensor qSc = at::empty({numTokens, 32}, qIn.options().dtype(at::kFloat));
    if (numTokens == 0) {
        return std::make_tuple(qFp8, qSc);
    }

    Tensor qC = qIn.contiguous();
    auto stream = c10_npu::getCurrentNPUStream();
    recordTensorStream(qC, stream);
    recordTensorStream(qFp8, stream);
    recordTensorStream(qSc, stream);

    const uint32_t tU = static_cast<uint32_t>(numTokens);
    const uint32_t strideU = static_cast<uint32_t>(inRowStride);
    const uint32_t offU = static_cast<uint32_t>(inColOffset);
    at_npu::native::OpCommand::RunOpApiV2("MegaPreQliQFwhtQuant", [=]() -> int {
        return launch_mega_pre_qli_q_fwht_quant(
            stream.stream(false),
            qC.data_ptr(), qFp8.data_ptr(), qSc.data_ptr(),
            tU, strideU, offU);
    });
    return std::make_tuple(qFp8, qSc);
}

Tensor megaPreDsaCopyQpe(const Tensor& qpeIn, Tensor& qSfaOut)
{
    TORCH_CHECK(qpeIn.dim() == 2 && qpeIn.scalar_type() == at::kBFloat16 && qpeIn.size(1) >= 6144,
                "mega_pre_dsa_copy_qpe requires BF16 [T, >=6144] qpe_in");
    TORCH_CHECK(qSfaOut.dim() == 3 && qSfaOut.size(0) == qpeIn.size(0) &&
                    qSfaOut.size(1) == 96 && qSfaOut.size(2) == 576 &&
                    qSfaOut.scalar_type() == at::kBFloat16 && qSfaOut.is_contiguous(),
                "mega_pre_dsa_copy_qpe requires contiguous BF16 [T, 96, 576] q_sfa_out");

    const int64_t numTokens = qpeIn.size(0);
    if (numTokens == 0) {
        return qSfaOut;
    }

    c10_npu::NPUGuard guard(qpeIn.device());
    Tensor qpeC = qpeIn.contiguous();
    Tensor outKeep = qSfaOut;
    auto stream = c10_npu::getCurrentNPUStream();
    recordTensorStream(qpeC, stream);
    recordTensorStream(outKeep, stream);

    const uint32_t tU = static_cast<uint32_t>(numTokens);
    const uint32_t strideU = static_cast<uint32_t>(qpeIn.size(1));
    at_npu::native::OpCommand::RunOpApiV2("MegaPreDsaCopyQpe", [=]() -> int {
        return launch_mega_pre_dsa_copy_qpe(
            stream.stream(false), qpeC.data_ptr(), outKeep.data_ptr(), tU, strideU);
    });
    return qSfaOut;
}

Tensor megaPreDsaPackQl(const Tensor& qlNopeIn, Tensor& qSfaOut)
{
    TORCH_CHECK(qlNopeIn.dim() == 3 && qlNopeIn.size(1) == 96 && qlNopeIn.size(2) == 512 &&
                    qlNopeIn.scalar_type() == at::kBFloat16,
                "mega_pre_dsa_pack_ql requires BF16 [T, 96, 512] ql_nope_in");
    TORCH_CHECK(qSfaOut.dim() == 3 && qSfaOut.size(0) == qlNopeIn.size(0) &&
                    qSfaOut.size(1) == 96 && qSfaOut.size(2) == 576 &&
                    qSfaOut.scalar_type() == at::kBFloat16 && qSfaOut.is_contiguous(),
                "mega_pre_dsa_pack_ql requires contiguous BF16 [T, 96, 576] q_sfa_out");

    const int64_t numTokens = qlNopeIn.size(0);
    if (numTokens == 0) {
        return qSfaOut;
    }

    c10_npu::NPUGuard guard(qlNopeIn.device());
    Tensor qlC = qlNopeIn.contiguous();
    Tensor outKeep = qSfaOut;
    auto stream = c10_npu::getCurrentNPUStream();
    recordTensorStream(qlC, stream);
    recordTensorStream(outKeep, stream);

    const uint32_t tU = static_cast<uint32_t>(numTokens);
    at_npu::native::OpCommand::RunOpApiV2("MegaPreDsaPackQl", [=]() -> int {
        return launch_mega_pre_dsa_pack_ql(
            stream.stream(false), qlC.data_ptr(), outKeep.data_ptr(), tU);
    });
    return qSfaOut;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "mega_pre_qli_k_w(Tensor kw_in, Tensor ln_gamma, Tensor ln_beta, Tensor slots_in, "
        "Tensor(a!) k_cache_out, Tensor(b!) ks_cache_out, float eps=1e-6) -> Tensor");
    m.def(
        "mega_pre_dsa_norm_cache(Tensor qkv_a_in, Tensor gamma_cq, Tensor gamma_ckv, Tensor slots_sfa, "
        "Tensor(a!) kv_cache_out, float eps_cq=1e-6, float eps_ckv=1e-6) -> (Tensor, Tensor)");
    m.def(
        "mega_pre_qli_q_fwht_quant(Tensor q_in, int in_row_stride, int in_col_offset) -> (Tensor, Tensor)");
    m.def("mega_pre_dsa_copy_qpe(Tensor qpe_in, Tensor(a!) q_sfa_out) -> Tensor");
    m.def("mega_pre_dsa_pack_ql(Tensor ql_nope_in, Tensor(a!) q_sfa_out) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("mega_pre_qli_k_w", &megaPreQliKW);
    m.impl("mega_pre_dsa_norm_cache", &megaPreDsaNormCache);
    m.impl("mega_pre_qli_q_fwht_quant", &megaPreQliQFwhtQuant);
    m.impl("mega_pre_dsa_copy_qpe", &megaPreDsaCopyQpe);
    m.impl("mega_pre_dsa_pack_ql", &megaPreDsaPackQl);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("mega_pre_qli_k_w",
           [](const Tensor& kwIn, const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, double) {
               return at::empty_symint({kwIn.sym_size(0), 32}, kwIn.options().dtype(at::kFloat));
           });
    m.impl("mega_pre_dsa_norm_cache",
           [](const Tensor& qkvAIn, const Tensor&, const Tensor&, const Tensor&, Tensor&, double, double) {
               auto t = qkvAIn.sym_size(0);
               return std::make_tuple(
                   at::empty_symint({t, 1536}, qkvAIn.options().dtype(at::kFloat8_e4m3fn)),
                   at::empty_symint({t, 24, 2}, qkvAIn.options().dtype(at::kFloat8_e8m0fnu)));
           });
    m.impl("mega_pre_qli_q_fwht_quant",
           [](const Tensor& qIn, int64_t, int64_t) {
               auto t = qIn.sym_size(0);
               return std::make_tuple(
                   at::empty_symint({t, 32, 128}, qIn.options().dtype(at::kFloat8_e4m3fn)),
                   at::empty_symint({t, 32}, qIn.options().dtype(at::kFloat)));
           });
    m.impl("mega_pre_dsa_copy_qpe", [](const Tensor&, Tensor& qSfaOut) { return qSfaOut; });
    m.impl("mega_pre_dsa_pack_ql", [](const Tensor&, Tensor& qSfaOut) { return qSfaOut; });
}
