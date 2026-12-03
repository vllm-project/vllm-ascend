// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <climits>
#include <cstdint>
#include <tuple>
#include "qli_sharedk.h"

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor> quantLightningIndexerSharedk(
    const Tensor& query,
    const Tensor& key,
    const Tensor& weights,
    const Tensor& queryScale,
    const Tensor& keyScale,
    const Tensor& cuSeqlensQ,
    const Tensor& sequsedK,
    const Tensor& blockTable,
    int64_t topk,
    int64_t quantMode,
    int64_t s1Base,
    int64_t useS2Block256,
    int64_t returnValue)
{
    TORCH_CHECK(query.dim() == 3 && query.is_contiguous(), "query must be contiguous 3D [T_total, H, D]");
    TORCH_CHECK(key.dim() == 4 && blockTable.dim() == 2 && blockTable.is_contiguous(),
                "invalid key or block_table");
    TORCH_CHECK(quantMode == 1 || quantMode == 5, "quant_lightning_indexer_sharedk supports quant_mode 1 (C8) or 5 (C4)");
    TORCH_CHECK(s1Base == 4 || s1Base == 8, "s1_base must be 4 or 8");
    TORCH_CHECK(weights.scalar_type() == at::kFloat, "weights must be float32");
    TORCH_CHECK(cuSeqlensQ.scalar_type() == at::kInt && sequsedK.scalar_type() == at::kInt &&
                    blockTable.scalar_type() == at::kInt,
                "cu_seqlens_q, seqused_k, and block_table must be int32");
    if (quantMode == 1) {
        TORCH_CHECK(query.element_size() == 1 && key.element_size() == 1, "C8 query/key must be 1-byte FP8");
        TORCH_CHECK(queryScale.scalar_type() == at::kFloat && keyScale.scalar_type() == at::kFloat,
                    "C8 query_scale/key_scale must be float32");
    } else {
        TORCH_CHECK(query.element_size() == 1 && key.element_size() == 1 &&
                        queryScale.element_size() == 1 && keyScale.element_size() == 1,
                    "C4 query/key/scales must be 1-byte packed FP4/E8M0");
    }

    const uint32_t bSize = static_cast<uint32_t>(sequsedK.numel());
    const uint32_t totalQ = static_cast<uint32_t>(query.size(0));
    const uint32_t hSize = static_cast<uint32_t>(query.size(1));
    const uint32_t blockSize = static_cast<uint32_t>(key.size(1));
    const uint32_t maxBlocksPerReq = static_cast<uint32_t>(blockTable.size(1));
    constexpr uint32_t kAicNum = 32;

    TORCH_CHECK(bSize > 0 && bSize <= kAicNum, "shared-K QLI requires 1 <= bSize <= 32");
    TORCH_CHECK(bSize * static_cast<uint32_t>(s1Base) <= 128u && totalQ <= 128u,
                "shared-K QLI requires bSize * s1_base <= 128 and total_q <= 128");
    TORCH_CHECK(hSize == 32 && blockSize == 128 && topk == 2048,
                "shared-K QLI requires H=32, blockSize=128, topk=2048");

    // Min AIC cores assigned to any active request under balanced uneven split floor/ceil(32 / activeB).
    // +2 blocks covers even-pair (256-token) rounding for T=4 N=256 fast path.
    const uint32_t minAicPerReq = kAicNum / bSize;
    const uint32_t maxCoreBlocksBound = ((maxBlocksPerReq + minAicPerReq - 1u) / minAicPerReq) + 2u;
    const uint32_t initScoreRowStride = maxCoreBlocksBound * blockSize;

    c10_npu::NPUGuard guard(query.device());
    auto optsI32 = query.options().dtype(at::kInt);
    Tensor outIdx = at::empty({static_cast<int64_t>(totalQ), 1, topk}, optsI32);
    Tensor outVal = at::empty({static_cast<int64_t>(totalQ), 1, topk}, query.options().dtype(at::kBFloat16));

    const int64_t topkAlign16 = ((topk + 15) / 16) * 16;
    const int64_t scoreBytes = static_cast<int64_t>(kAicNum) * s1Base * initScoreRowStride * 2;
    const int64_t ldScoreBytes = static_cast<int64_t>(kAicNum) * s1Base * topkAlign16 * 4;
    const int64_t ldIndexBytes = static_cast<int64_t>(kAicNum) * s1Base * topkAlign16 * 8;
    Tensor workspace = at::empty({scoreBytes + ldScoreBytes + ldIndexBytes + 1024 * 1024},
                                 query.options().dtype(at::kByte));

    auto stream = c10_npu::getCurrentNPUStream();
    const int64_t kRowDim = (quantMode == 5) ? 64 : 128;
    TORCH_CHECK(key.size(2) == 1 && key.size(3) == kRowDim &&
                    key.stride(1) == kRowDim && key.stride(3) == 1 &&
                    key.stride(0) >= 128 * kRowDim &&
                    key.stride(0) <= static_cast<int64_t>(UINT32_MAX),
                "quant_lightning_indexer_sharedk requires page-strided or contiguous 4D key [B, 128, 1, D]");
    const uint32_t uKeyStride0 = static_cast<uint32_t>(key.stride(0));

    Tensor qKeep = query;
    Tensor kKeep = key;
    Tensor wContig = weights.contiguous();
    Tensor qsContig = queryScale.contiguous();
    Tensor ksContig;
    uint32_t uKeyScaleStride0 = 0U;
    if (quantMode == 1) {
        const bool ksInnerContig = (keyScale.dim() >= 2 && keyScale.size(1) == 128 &&
                                    keyScale.stride(1) == 1 &&
                                    keyScale.stride(0) >= 128 &&
                                    keyScale.stride(0) <= static_cast<int64_t>(UINT32_MAX));
        if (ksInnerContig) {
            ksContig = keyScale;
            uKeyScaleStride0 = static_cast<uint32_t>(keyScale.stride(0));
        } else {
            ksContig = keyScale.contiguous();
            uKeyScaleStride0 = 128U;
        }
    } else {
        const bool ksInnerContig = (keyScale.dim() == 5 && keyScale.size(1) == 128 &&
                                    keyScale.size(2) == 1 && keyScale.size(3) == 2 && keyScale.size(4) == 2 &&
                                    keyScale.stride(1) == 4 && keyScale.stride(3) == 2 && keyScale.stride(4) == 1 &&
                                    keyScale.stride(0) >= 512 &&
                                    keyScale.stride(0) <= static_cast<int64_t>(UINT32_MAX));
        if (ksInnerContig) {
            ksContig = keyScale;
            uKeyScaleStride0 = static_cast<uint32_t>(keyScale.stride(0));
        } else {
            ksContig = keyScale.contiguous();
            uKeyScaleStride0 = 512U;
        }
    }
    Tensor cuQContig = cuSeqlensQ.contiguous();
    Tensor seqKContig = sequsedK.contiguous();
    Tensor btKeep = blockTable;

    auto record = [&stream](const Tensor& t) {
        if (t.defined() && t.has_storage()) {
            (void)stream; // removed same-stream recordStream (leaks ACLGraph pool in torch_npu)
        }
    };
    record(qKeep);
    record(kKeep);
    record(wContig);
    record(qsContig);
    record(ksContig);
    record(cuQContig);
    record(seqKContig);
    record(btKeep);
    record(workspace);
    record(outIdx);
    record(outVal);

    const uint32_t uTopk = static_cast<uint32_t>(topk);
    const uint32_t uS1Base = static_cast<uint32_t>(s1Base);
    const uint32_t uUse256 = static_cast<uint32_t>(useS2Block256);
    const uint32_t uRetVal = static_cast<uint32_t>(returnValue);

    // Capture ALL Tensor handles by value so temporary buffers (workspace, *Contig) remain alive
    // until PTA TASK_QUEUE finishes launching the single self-meta fused kernel onto stream.
    at_npu::native::OpCommand::RunOpApiV2("QuantLightningIndexerSharedK", [=]() -> int {
        aclrtStream s = stream.stream(false);
        if (quantMode == 5) {
            return launch_qli_sharedk_c4_mxfp4(
                kAicNum, s, qKeep.data_ptr(), kKeep.data_ptr(), wContig.data_ptr(),
                qsContig.data_ptr(), ksContig.data_ptr(),
                cuQContig.data_ptr(), seqKContig.data_ptr(), btKeep.data_ptr(),
                outIdx.data_ptr(), outVal.data_ptr(), workspace.data_ptr(),
                bSize, totalQ, maxBlocksPerReq, uTopk, uS1Base, uUse256, uRetVal, uKeyStride0, uKeyScaleStride0);
        }
        return launch_qli_sharedk_c8_fp32(
            kAicNum, s, qKeep.data_ptr(), kKeep.data_ptr(), wContig.data_ptr(),
            qsContig.data_ptr(), ksContig.data_ptr(),
            cuQContig.data_ptr(), seqKContig.data_ptr(), btKeep.data_ptr(),
            outIdx.data_ptr(), outVal.data_ptr(), workspace.data_ptr(),
            bSize, totalQ, maxBlocksPerReq, uTopk, uS1Base, uUse256, uRetVal, uKeyStride0, uKeyScaleStride0);
    });
    return std::make_tuple(outIdx, outVal);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "quant_lightning_indexer_sharedk(Tensor query, Tensor key, Tensor weights, "
        "Tensor query_scale, Tensor key_scale, Tensor cu_seqlens_q, Tensor seqused_k, "
        "Tensor block_table, int topk=2048, int quant_mode=1, int s1_base=8, "
        "int use_s2_256=1, int return_value=0) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("quant_lightning_indexer_sharedk", &quantLightningIndexerSharedk);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("quant_lightning_indexer_sharedk",
           [](const Tensor& query, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const Tensor&, const Tensor&, const Tensor&, int64_t topk, int64_t, int64_t, int64_t, int64_t) {
               auto totalQ = query.sym_size(0);
               auto idx = at::empty_symint({totalQ, 1, topk}, query.options().dtype(at::kInt));
               auto val = at::empty_symint({totalQ, 1, topk}, query.options().dtype(at::kBFloat16));
               return std::make_tuple(idx, val);
           });
}
