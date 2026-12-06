#pragma once
#include "norm_fused_tiling.h"
#include <limits>
#include <string_view>

#include "err/ops_err.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mla_prolog_norm_bf16_tiling_data.h"

using namespace MlaPrologNormBf16;

namespace {
constexpr size_t DOWN_INDEX = 0;
constexpr size_t GAMMA_CQ_INDEX = 1;
constexpr size_t SIN_INDEX = 3;
constexpr size_t COS_INDEX = 4;
constexpr size_t KV_INDEX = 8;
constexpr size_t KR_INDEX = 9;
constexpr uint32_t MAX_HCQ = 4096;
constexpr uint32_t MAX_HCKV = 1024;
constexpr uint32_t MAX_DR = 256;

int64_t ParseCacheMode(const char* value)
{
    const std::string_view mode = value != nullptr ? value : "";
    if (mode == "PA_BSND") {
        return 0;
    }
    if (mode == "BSND") {
        return 1;
    }
    return mode == "TND" ? 2 : -1;
}

bool GetPlatformInfo(const gert::TilingContext *context, uint32_t &aivNum, uint64_t &ubSize)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        aivNum = platform.GetCoreNumAiv();
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        return aivNum > 0 && ubSize > 0;
    }
    return false;
}

bool CheckCacheShape(const gert::Shape& kv, const gert::Shape& kr, int64_t kvWidth, int64_t ropeWidth, bool merged)
{
    const size_t rank = kv.GetDimNum();
    if (rank < 3 || kv.GetDim(rank - 2) != 1 || kv.GetDim(rank - 1) != kvWidth) {
        return false;
    }
    if (merged) {
        return kr.GetShapeSize() == 0;
    }
    if (kr.GetDimNum() != rank || kr.GetDim(rank - 1) != ropeWidth) {
        return false;
    }
    for (size_t axis = 0; axis + 1 < rank; ++axis) {
        if (kv.GetDim(axis) != kr.GetDim(axis)) {
            return false;
        }
    }
    return true;
}

bool CheckPagedIndex(const gert::TilingContext* context, int64_t rows)
{
    const auto* index = context->GetOptionalInputShape(5);
    const auto* desc = context->GetOptionalInputDesc(5);
    return index != nullptr && desc != nullptr && desc->GetDataType() == ge::DT_INT64 &&
           index->GetOriginShape().GetShapeSize() == rows;
}

bool CheckRopeInputs(const gert::TilingContext* context, int64_t rows, int64_t dr, uint32_t& doRope)
{
    const auto* sin = context->GetOptionalInputShape(SIN_INDEX);
    const auto* cos = context->GetOptionalInputShape(COS_INDEX);
    const bool hasSin = sin != nullptr && sin->GetOriginShape().GetShapeSize() != 0;
    const bool hasCos = cos != nullptr && cos->GetOriginShape().GetShapeSize() != 0;
    if (hasSin != hasCos) {
        return false;
    }
    if (!hasSin) {
        doRope = 0;
        return true;
    }
    const auto* sinDesc = context->GetOptionalInputDesc(SIN_INDEX);
    const auto* cosDesc = context->GetOptionalInputDesc(COS_INDEX);
    if (sinDesc == nullptr || cosDesc == nullptr ||
        sinDesc->GetDataType() != ge::DT_BF16 || cosDesc->GetDataType() != ge::DT_BF16) {
        return false;
    }
    const auto& sinShape = sin->GetOriginShape();
    const auto& cosShape = cos->GetOriginShape();
    if (dr <= 0 || (dr % 16) != 0 || (dr > 64 && (dr % 64) != 0) ||
        sinShape.GetDimNum() < 2 || cosShape.GetDimNum() < 2 ||
        sinShape.GetDim(sinShape.GetDimNum() - 1) != dr ||
        cosShape.GetDim(cosShape.GetDimNum() - 1) != dr ||
        sinShape.GetShapeSize() != rows * dr ||
        cosShape.GetShapeSize() != rows * dr) {
        return false;
    }
    doRope = 1;
    return true;
}

ge::graphStatus TileBf16(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologNorm", "null context"), return ge::GRAPH_FAILED);
    const auto downShapePtr = context->GetRequiredInputShape(DOWN_INDEX);
    const auto gammaCqShapePtr = context->GetRequiredInputShape(GAMMA_CQ_INDEX);
    const auto kvShapePtr = context->GetRequiredInputShape(KV_INDEX);
    const auto krShapePtr = context->GetRequiredInputShape(KR_INDEX);
    OP_CHECK_IF(downShapePtr == nullptr || gammaCqShapePtr == nullptr || kvShapePtr == nullptr || krShapePtr == nullptr,
                OP_LOGE("MlaPrologNorm", "null input shape"), return ge::GRAPH_FAILED);
    const auto &downShape = downShapePtr->GetOriginShape();
    const auto &gammaCqShape = gammaCqShapePtr->GetOriginShape();
    const auto &kvShape = kvShapePtr->GetOriginShape();
    const auto &krShape = krShapePtr->GetOriginShape();
    OP_CHECK_IF(downShape.GetDimNum() < 2 || gammaCqShape.GetDimNum() != 1,
                OP_LOGE("MlaPrologNorm", "down input rank must be at least two"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(kvShape.GetDimNum() < 3 || krShape.GetDimNum() != kvShape.GetDimNum(),
                OP_LOGE("MlaPrologNorm", "cache ranks are inconsistent"), return ge::GRAPH_FAILED);

    const int64_t hcq64 = gammaCqShape.GetDim(0);
    const int64_t hckv64 = kvShape.GetDim(kvShape.GetDimNum() - 1);
    const int64_t dr64 = krShape.GetDim(krShape.GetDimNum() - 1);
    OP_CHECK_IF(hcq64 <= 0 || hcq64 > MAX_HCQ || hckv64 <= 0 || hckv64 > MAX_HCKV || dr64 < 0 || dr64 > MAX_DR,
                OP_LOGE("MlaPrologNorm", "unsupported channel dimensions"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(downShape.GetDim(downShape.GetDimNum() - 1) != hcq64 + hckv64 + dr64,
                OP_LOGE("MlaPrologNorm", "mm_down last dimension must be Hcq + Hckv + Dr"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE("MlaPrologNorm", "null attrs"), return ge::GRAPH_FAILED);
    const float *epsilonCq = attrs->GetAttrPointer<float>(3);
    const float *epsilonCkv = attrs->GetAttrPointer<float>(4);
    const float *qcQrScale = attrs->GetAttrPointer<float>(6);
    const float *kcScale = attrs->GetAttrPointer<float>(7);
    const int64_t cacheMode = ParseCacheMode(attrs->GetAttrPointer<char>(5));

    OP_CHECK_IF(cacheMode < 0 || cacheMode > 2,
                OP_LOGE("MlaPrologNorm", "only PA_BSND, BSND and TND are supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((cacheMode == 0 && kvShape.GetDimNum() != 4) ||
                    (cacheMode == 1 && kvShape.GetDimNum() != 4) ||
                    (cacheMode == 2 && kvShape.GetDimNum() != 3),
                OP_LOGE("MlaPrologNorm", "cache rank does not match cache_mode"),
                return ge::GRAPH_FAILED);

    uint64_t totalTokens64 = 1;
    for (size_t i = 0; i + 1 < downShape.GetDimNum(); ++i) {
        const int64_t dim = downShape.GetDim(i);
        OP_CHECK_IF(dim < 0 || (dim != 0 && totalTokens64 > std::numeric_limits<uint32_t>::max() /
                    static_cast<uint64_t>(dim)),
                    OP_LOGE("MlaPrologNorm", "token count overflow"), return ge::GRAPH_FAILED);
        totalTokens64 *= static_cast<uint64_t>(dim);
    }
    OP_CHECK_IF(totalTokens64 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE("MlaPrologNorm", "too many tokens"), return ge::GRAPH_FAILED);

    uint32_t doRope = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, static_cast<int64_t>(totalTokens64), dr64, doRope),
                OP_LOGE("MlaPrologNorm", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(!CheckCacheShape(kvShape, krShape, hckv64, dr64, false),
                OP_LOGE("MlaPrologNorm", "KV and KR cache shapes must match"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheMode == 0 && !CheckPagedIndex(context, static_cast<int64_t>(totalTokens64)),
                OP_LOGE("MlaPrologNorm", "PA_BSND requires one int64 cache index per token"), return ge::GRAPH_FAILED);

    uint32_t aivNum = 0;
    uint64_t ubSize = 0;
    OP_CHECK_IF(!GetPlatformInfo(context, aivNum, ubSize),
                OP_LOGE("MlaPrologNorm", "failed to query platform"), return ge::GRAPH_FAILED);
    const uint64_t requiredUb = 2ULL * (static_cast<uint64_t>(hcq64) + hckv64 + 4ULL * dr64) *
                                    sizeof(uint16_t) +
                                8ULL * (static_cast<uint64_t>(hcq64) + hckv64 + dr64) * sizeof(float) + 8192;
    OP_CHECK_IF(requiredUb > ubSize,
                OP_LOGE("MlaPrologNorm", "insufficient UB"), return ge::GRAPH_FAILED);

    MlaPrologNormBf16TilingData td{};
    td.totalTokens = static_cast<uint32_t>(totalTokens64);
    td.hcq = static_cast<uint32_t>(hcq64);
    td.hckv = static_cast<uint32_t>(hckv64);
    td.dr = static_cast<uint32_t>(dr64);
    td.blockSize = cacheMode == 0 ? static_cast<uint32_t>(kvShape.GetDim(1)) : 1;
    td.cacheSlots = kvShape.GetShapeSize() / hckv64;
    td.seqSize = cacheMode == 1 ? static_cast<uint32_t>(kvShape.GetDim(1)) : 1;
    td.cacheMode = static_cast<uint32_t>(cacheMode);
    td.doRope = doRope;
    td.epsilonCq = epsilonCq == nullptr ? 1e-5f : *epsilonCq;
    td.epsilonCkv = epsilonCkv == nullptr ? 1e-5f : *epsilonCkv;
    td.qcQrScale = qcQrScale == nullptr ? 1.0f : *qcQrScale;
    td.kcScale = kcScale == nullptr ? 1.0f : *kcScale;
    td.reciprocalCq = 1.0f / static_cast<float>(td.hcq);
    td.reciprocalCkv = 1.0f / static_cast<float>(td.hckv);
    td.kvTokenStride = 1;
    td.krTokenStride = 1;
    const size_t tokenStrideBegin = cacheMode == 2 ? 1 : 2;
    for (size_t i = tokenStrideBegin; i < kvShape.GetDimNum(); ++i) {
        td.kvTokenStride *= static_cast<uint64_t>(kvShape.GetDim(i));
        td.krTokenStride *= static_cast<uint64_t>(krShape.GetDim(i));
    }
    td.kvStride0 = td.kvTokenStride * td.blockSize;
    td.krStride0 = td.krTokenStride * td.blockSize;
    if (cacheMode == 1) {
        td.kvStride0 *= td.seqSize;
        td.krStride0 *= td.seqSize;
    } else if (cacheMode == 2) {
        td.kvStride0 = td.kvTokenStride;
        td.krStride0 = td.krTokenStride;
    }
    auto kvStride = context->GetRequiredInputStride(KV_INDEX);
    auto krStride = context->GetRequiredInputStride(KR_INDEX);
    if (kvStride != nullptr && kvStride->GetDimNum() > 0) {
        td.kvStride0 = static_cast<uint64_t>(kvStride->GetStride(0));
    }
    if (krStride != nullptr && krStride->GetDimNum() > 0) {
        td.krStride0 = static_cast<uint64_t>(krStride->GetStride(0));
    }

    auto raw = context->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < sizeof(td),
                OP_LOGE("MlaPrologNorm", "invalid raw tiling buffer"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(raw->GetData(), raw->GetCapacity(), &td, sizeof(td)) != EOK,
                OP_LOGE("MlaPrologNorm", "failed to copy tiling data"), return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(td));
    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr,
                OP_LOGE("MlaPrologNorm", "invalid workspace"), return ge::GRAPH_FAILED);
    workspaces[0] = 0;
    context->SetBlockDim(td.totalTokens == 0 ? 1 : (td.totalTokens < aivNum ? td.totalTokens : aivNum));
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}
} // namespace
