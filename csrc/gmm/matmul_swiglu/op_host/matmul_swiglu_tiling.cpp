// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu_tiling.cpp
 * \brief Host tiling for fused Matmul(gate_up) + SwiGLU (Ascend 950).
 *
 * Partition: a 2-D grid of (mIter x nIter) AIC blocks, each block owning a
 * singleCoreM x singleCoreN region, laid out over the available AI cores with
 * blockDim = mIter * nIter <= GetCoreNumAic(). N (the wide, gate/up-interleaved
 * dim) is split first; leftover cores split M. K is never split (singleCoreK=K).
 * The kernel derives all loop bounds from M,K,N,singleCore* at runtime.
 * Weight format (ND vs K-outer FRACTAL_NZ) selects the B-load path.
 */

#include <algorithm>
#include <cstring>

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/matmul_swiglu_tiling.h"

namespace optiling {
namespace {
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_WEIGHT_INDEX = 1;
// Base-tile geometry — MUST stay in sync with op_kernel/matmul_swiglu.h (kBase*).
constexpr uint64_t BASE_M = 256;
constexpr uint64_t BASE_N = 256;
constexpr uint64_t BASE_K = 64;
// The kernel ping-pongs L1 across chunks of STEP_KA(=2) k-blocks, so the
// cross-pipe sync flags only balance when kLoopCount is even => K must be a
// multiple of BASE_K*STEP_KA. K=64 / K=192 (odd kLoop) deadlock the teardown wait.
constexpr uint64_t BASE_K_ALIGN = 128;  // = BASE_K * kStepKa
static_assert(BASE_K_ALIGN == BASE_K * 2, "K alignment must equal BASE_K * kStepKa");

inline uint64_t CeilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
inline uint64_t AlignUp(uint64_t a, uint64_t base) { return CeilDiv(a, base) * base; }
}  // namespace

ge::graphStatus Tiling4MatmulSwiglu(gert::TilingContext* context)
{
    const auto* xStorage = context->GetInputShape(INPUT_X_INDEX);
    const auto* wStorage = context->GetInputShape(INPUT_WEIGHT_INDEX);
    if (xStorage == nullptr || wStorage == nullptr) {
        OP_LOGE(context->GetNodeName(), "[matmul_swiglu_tiling] FAIL: null input shape");
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = xStorage->GetOriginShape();
    const auto& weightShape = wStorage->GetOriginShape();
    if (xShape.GetDimNum() != 2 || weightShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "[matmul_swiglu_tiling] FAIL: x/weight must be rank-2");
        return ge::GRAPH_FAILED;
    }

    const uint64_t m = static_cast<uint64_t>(xShape.GetDim(0));
    const uint64_t k = static_cast<uint64_t>(xShape.GetDim(1));
    const uint64_t n = static_cast<uint64_t>(weightShape.GetDim(0));
    if (k == 0 || (k % BASE_K_ALIGN) != 0 || n == 0 || (n % BASE_N) != 0) {
        OP_LOGE(context->GetNodeName(),
                "[matmul_swiglu_tiling] FAIL: K=%lu must be a multiple of %lu and N=%lu must be a multiple of %lu",
                k, BASE_K_ALIGN, n, BASE_N);
        return ge::GRAPH_FAILED;
    }

    // Weight format selects the kernel's B-load path: ND does a runtime ND2NZ;
    // K-outer FRACTAL_NZ [K/16,N/16,16,16] (pre-packed by the caller) copies
    // contiguous 8KB fractal bands directly into K-outer L1 B1, skipping both
    // the MTE2 ND2NZ conversion and any large-stride gather.
    ge::Format wFormat = ge::FORMAT_ND;
    const auto* wt = context->GetInputTensor(INPUT_WEIGHT_INDEX);
    if (wt != nullptr) {
        wFormat = wt->GetStorageFormat();
    }
    // NZ delivery: either the storage format is FRACTAL_NZ, or the caller declares
    // ND with rank-4 storageDims {K/16,N/16,16,16} (keeps the 20-byte simplifiedKey
    // hitting the ND bin while carrying K-outer NZ storage).
    const bool weightNz = (wFormat == ge::FORMAT_FRACTAL_NZ) ||
                          (wt != nullptr && wt->GetStorageShape().GetDimNum() == 4u);
    if (weightNz && ((k % 16) != 0 || (n % 16) != 0)) {
        OP_LOGE(context->GetNodeName(),
                "[matmul_swiglu_tiling] FAIL: FRACTAL_NZ weight needs K,N %% 16 == 0 (K=%lu N=%lu)", k, n);
        return ge::GRAPH_FAILED;
    }

    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint64_t coreNum = std::max<uint64_t>(1, platform.GetCoreNumAic());

    // Split N first (gate/up stays paired: singleCoreN is a multiple of BASE_N=256).
    uint64_t nIter = std::min(coreNum, n / BASE_N);
    if (nIter < 1) {
        nIter = 1;
    }
    uint64_t singleCoreN = std::max(BASE_N, AlignUp(CeilDiv(n, nIter), BASE_N));
    nIter = CeilDiv(n, singleCoreN);

    // Remaining cores go to M.
    uint64_t mSlice = std::max<uint64_t>(1, coreNum / nIter);
    uint64_t singleCoreM = AlignUp(CeilDiv(m, mSlice), BASE_M);
    uint64_t mIter = CeilDiv(m, singleCoreM);

    uint64_t blockDim = mIter * nIter;
    if (blockDim > coreNum) {  // safety: shrink M slice so the grid fits
        mSlice = coreNum / nIter;
        if (mSlice < 1) {
            mSlice = 1;
        }
        singleCoreM = AlignUp(CeilDiv(m, mSlice), BASE_M);
        mIter = CeilDiv(m, singleCoreM);
        blockDim = mIter * nIter;
    }

    MatmulSwigluTilingData tiling = {};
    tiling.M = static_cast<uint32_t>(m);
    tiling.K = static_cast<uint32_t>(k);
    tiling.N = static_cast<uint32_t>(n);
    tiling.singleCoreM = static_cast<uint32_t>(singleCoreM);
    tiling.singleCoreK = static_cast<uint32_t>(k);
    tiling.singleCoreN = static_cast<uint32_t>(singleCoreN);
    tiling.weightNz = weightNz ? 1u : 0u;
    tiling.reserved = 0u;

    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->Append(tiling) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "[matmul_swiglu_tiling] FAIL: Append tiling data");
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(context->GetNodeName(),
            "[matmul_swiglu_tiling] OK: M=%lu K=%lu N=%lu cores=%lu sM=%lu sN=%lu sK=%lu mIter=%lu nIter=%lu blockDim=%lu wNz=%u",
            m, k, n, coreNum, singleCoreM, singleCoreN, k, mIter, nIter, blockDim, tiling.weightNz);

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 0;  // L0C->UB direct, no GM scratch
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MatmulSwiglu).Tiling(Tiling4MatmulSwiglu);

}  // namespace optiling
