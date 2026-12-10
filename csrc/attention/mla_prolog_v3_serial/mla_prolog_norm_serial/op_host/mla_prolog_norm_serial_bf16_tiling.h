#pragma once
#include "norm_fused_tiling.h"
#include <algorithm>
#include <limits>
#include <string_view>

#include "err/ops_err.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mla_prolog_norm_serial_bf16_tiling_data.h"
#include "../op_kernel/mla_prolog_norm_serial_const.h"
#include "../op_kernel/mla_prolog_norm_serial_tiling_key.h"

using namespace MlaPrologNormSerialBf16;

namespace {
using namespace mla_prolog_norm_serial_const;
constexpr uint32_t MAX_HCQ = 4096;
constexpr uint32_t MAX_HCKV = 1024;
constexpr uint32_t MAX_DR = 256;
constexpr size_t PAGED_BSND_CACHE_RANK = 4;
constexpr size_t TND_CACHE_RANK = 3;
constexpr uint64_t BF16_INPUT_QUEUE_COUNT = 4;
constexpr uint64_t BF16_F32_BUFFER_COUNT = 8;

int64_t ParseCacheMode(const char* value)
{
    const std::string_view mode = value != nullptr ? value : "";
    if (mode == "PA_BSND") {
        return CACHE_MODE_PAGED;
    }
    if (mode == "BSND") {
        return CACHE_MODE_BSND;
    }
    return mode == "TND" ? CACHE_MODE_TND : -1;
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
    const auto* index = context->GetOptionalInputShape(INPUT_INDEX);
    const auto* desc = context->GetOptionalInputDesc(INPUT_INDEX);
    return index != nullptr && desc != nullptr && desc->GetDataType() == ge::DT_INT64 &&
           index->GetOriginShape().GetShapeSize() == rows;
}

bool CheckRopeInputs(const gert::TilingContext* context, int64_t rows, int64_t dr, uint32_t& doRope)
{
    const auto* sin = context->GetOptionalInputShape(INPUT_SIN);
    const auto* cos = context->GetOptionalInputShape(INPUT_COS);
    const bool hasSin = sin != nullptr && sin->GetOriginShape().GetShapeSize() != 0;
    const bool hasCos = cos != nullptr && cos->GetOriginShape().GetShapeSize() != 0;
    if (hasSin != hasCos) {
        return false;
    }
    if (!hasSin) {
        doRope = 0;
        return true;
    }
    const auto* sinDesc = context->GetOptionalInputDesc(INPUT_SIN);
    const auto* cosDesc = context->GetOptionalInputDesc(INPUT_COS);
    if (sinDesc == nullptr || cosDesc == nullptr ||
        sinDesc->GetDataType() != ge::DT_BF16 || cosDesc->GetDataType() != ge::DT_BF16) {
        return false;
    }
    const auto& sinShape = sin->GetOriginShape();
    const auto& cosShape = cos->GetOriginShape();
    if (dr <= 0 || dr % BF16_PER_BLOCK != 0 || (dr > ROPE_WIDTH && dr % ROPE_WIDTH != 0) ||
        sinShape.GetDimNum() < 2 || cosShape.GetDimNum() < 2 ||
        sinShape.GetDim(sinShape.GetDimNum() - 1) != dr ||
        cosShape.GetDim(cosShape.GetDimNum() - 1) != dr ||
        sinShape.GetShapeSize() != rows * dr || cosShape.GetShapeSize() != rows * dr) {
        return false;
    }
    doRope = 1;
    return true;
}

ge::graphStatus TileBf16(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologNormSerial", "null context"), return ge::GRAPH_FAILED);
    const auto downShapePtr = context->GetRequiredInputShape(INPUT_X);
    const auto gammaCqShapePtr = context->GetRequiredInputShape(INPUT_GAMMA_Q);
    const auto kvShapePtr = context->GetRequiredInputShape(INPUT_KV_CACHE);
    const auto krShapePtr = context->GetRequiredInputShape(INPUT_KR_CACHE);
    OP_CHECK_IF(downShapePtr == nullptr || gammaCqShapePtr == nullptr || kvShapePtr == nullptr || krShapePtr == nullptr,
                OP_LOGE("MlaPrologNormSerial", "null input shape"), return ge::GRAPH_FAILED);
    const auto &downShape = downShapePtr->GetOriginShape();
    const auto &gammaCqShape = gammaCqShapePtr->GetOriginShape();
    const auto &kvShape = kvShapePtr->GetOriginShape();
    const auto &krShape = krShapePtr->GetOriginShape();
    OP_CHECK_IF(downShape.GetDimNum() < 2 || gammaCqShape.GetDimNum() != 1,
                OP_LOGE("MlaPrologNormSerial", "down input rank must be at least two"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(kvShape.GetDimNum() < 3 || krShape.GetDimNum() != kvShape.GetDimNum(),
                OP_LOGE("MlaPrologNormSerial", "cache ranks are inconsistent"), return ge::GRAPH_FAILED);

    const int64_t hcq64 = gammaCqShape.GetDim(0);
    const int64_t hckv64 = kvShape.GetDim(kvShape.GetDimNum() - 1);
    const int64_t dr64 = krShape.GetDim(krShape.GetDimNum() - 1);
    OP_CHECK_IF(hcq64 <= 0 || hcq64 > MAX_HCQ || hckv64 <= 0 || hckv64 > MAX_HCKV || dr64 < 0 || dr64 > MAX_DR,
                OP_LOGE("MlaPrologNormSerial", "unsupported channel dimensions"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(downShape.GetDim(downShape.GetDimNum() - 1) != hcq64 + hckv64 + dr64,
                OP_LOGE("MlaPrologNormSerial", "mm_down last dimension must be Hcq + Hckv + Dr"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE("MlaPrologNormSerial", "null attrs"), return ge::GRAPH_FAILED);
    const float *epsilonCq = attrs->GetAttrPointer<float>(ATTR_EPS_Q);
    const float *epsilonCkv = attrs->GetAttrPointer<float>(ATTR_EPS_KV);
    const float *qcQrScale = attrs->GetAttrPointer<float>(ATTR_QC_QR_SCALE);
    const float *kcScale = attrs->GetAttrPointer<float>(ATTR_KC_SCALE);
    const int64_t cacheMode = ParseCacheMode(attrs->GetAttrPointer<char>(ATTR_CACHE_MODE));

    OP_CHECK_IF(cacheMode < CACHE_MODE_PAGED || cacheMode > CACHE_MODE_TND,
                OP_LOGE("MlaPrologNormSerial", "only PA_BSND, BSND and TND are supported"),
                return ge::GRAPH_FAILED);
    const size_t expectedRank = cacheMode == CACHE_MODE_TND ? TND_CACHE_RANK : PAGED_BSND_CACHE_RANK;
    OP_CHECK_IF(kvShape.GetDimNum() != expectedRank,
                OP_LOGE("MlaPrologNormSerial", "cache rank does not match cache_mode"),
                return ge::GRAPH_FAILED);

    uint64_t totalTokens64 = 1;
    for (size_t i = 0; i + 1 < downShape.GetDimNum(); ++i) {
        const int64_t dim = downShape.GetDim(i);
        OP_CHECK_IF(dim < 0 || (dim != 0 && totalTokens64 > std::numeric_limits<uint32_t>::max() /
                    static_cast<uint64_t>(dim)),
                    OP_LOGE("MlaPrologNormSerial", "token count overflow"), return ge::GRAPH_FAILED);
        totalTokens64 *= static_cast<uint64_t>(dim);
    }
    OP_CHECK_IF(totalTokens64 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE("MlaPrologNormSerial", "too many tokens"), return ge::GRAPH_FAILED);

    uint32_t doRope = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, static_cast<int64_t>(totalTokens64), dr64, doRope),
                OP_LOGE("MlaPrologNormSerial", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(!CheckCacheShape(kvShape, krShape, hckv64, dr64, false),
                OP_LOGE("MlaPrologNormSerial", "KV and KR cache shapes must match"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheMode == CACHE_MODE_PAGED &&
                    !CheckPagedIndex(context, static_cast<int64_t>(totalTokens64)),
                OP_LOGE("MlaPrologNormSerial", "PA_BSND requires one int64 cache index per token"),
                return ge::GRAPH_FAILED);

    uint32_t aivNum = 0;
    uint64_t ubSize = 0;
    OP_CHECK_IF(!GetPlatformInfo(context, aivNum, ubSize),
                OP_LOGE("MlaPrologNormSerial", "failed to query platform"), return ge::GRAPH_FAILED);
    const uint64_t requiredUb =
        BF16_INPUT_QUEUE_COUNT * (static_cast<uint64_t>(hcq64) + hckv64 + 4ULL * dr64) * sizeof(uint16_t) +
        BF16_F32_BUFFER_COUNT * (static_cast<uint64_t>(hcq64) + hckv64 + dr64) * sizeof(float) +
        BF16_RESERVED_UB_BYTES;
    OP_CHECK_IF(requiredUb > ubSize,
                OP_LOGE("MlaPrologNormSerial", "insufficient UB"), return ge::GRAPH_FAILED);

    MlaPrologNormSerialBf16TilingData tilingData{};
    tilingData.totalTokens = static_cast<uint32_t>(totalTokens64);
    tilingData.hcq = static_cast<uint32_t>(hcq64);
    tilingData.hckv = static_cast<uint32_t>(hckv64);
    tilingData.dr = static_cast<uint32_t>(dr64);
    tilingData.blockSize = cacheMode == CACHE_MODE_PAGED ? static_cast<uint32_t>(kvShape.GetDim(1)) : 1;
    tilingData.seqSize = cacheMode == CACHE_MODE_BSND ? static_cast<uint32_t>(kvShape.GetDim(1)) : 1;
    tilingData.cacheMode = static_cast<uint32_t>(cacheMode);
    tilingData.doRope = doRope;
    tilingData.epsilonCq = epsilonCq == nullptr ? DEFAULT_EPSILON : *epsilonCq;
    tilingData.epsilonCkv = epsilonCkv == nullptr ? DEFAULT_EPSILON : *epsilonCkv;
    tilingData.qcQrScale = qcQrScale == nullptr ? 1.0f : *qcQrScale;
    tilingData.kcScale = kcScale == nullptr ? 1.0f : *kcScale;
    tilingData.reciprocalCq = 1.0f / static_cast<float>(tilingData.hcq);
    tilingData.reciprocalCkv = 1.0f / static_cast<float>(tilingData.hckv);
    tilingData.kvTokenStride = 1;
    tilingData.krTokenStride = 1;
    const size_t tokenStrideBegin = cacheMode == CACHE_MODE_TND ? 1 : 2;
    for (size_t i = tokenStrideBegin; i < kvShape.GetDimNum(); ++i) {
        tilingData.kvTokenStride *= static_cast<uint64_t>(kvShape.GetDim(i));
        tilingData.krTokenStride *= static_cast<uint64_t>(krShape.GetDim(i));
    }
    tilingData.kvStride0 = tilingData.kvTokenStride * tilingData.blockSize;
    tilingData.krStride0 = tilingData.krTokenStride * tilingData.blockSize;
    if (cacheMode == CACHE_MODE_BSND) {
        tilingData.kvStride0 *= tilingData.seqSize;
        tilingData.krStride0 *= tilingData.seqSize;
    } else if (cacheMode == CACHE_MODE_TND) {
        tilingData.kvStride0 = tilingData.kvTokenStride;
        tilingData.krStride0 = tilingData.krTokenStride;
    }
    auto kvStride = context->GetRequiredInputStride(INPUT_KV_CACHE);
    auto krStride = context->GetRequiredInputStride(INPUT_KR_CACHE);
    if (kvStride != nullptr && kvStride->GetDimNum() > 0) {
        tilingData.kvStride0 = static_cast<uint64_t>(kvStride->GetStride(0));
    }
    if (krStride != nullptr && krStride->GetDimNum() > 0) {
        tilingData.krStride0 = static_cast<uint64_t>(krStride->GetStride(0));
    }

    auto raw = context->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < sizeof(tilingData),
                OP_LOGE("MlaPrologNormSerial", "invalid raw tiling buffer"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData, sizeof(tilingData)) != EOK,
                OP_LOGE("MlaPrologNormSerial", "failed to copy tiling data"), return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData));
    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr,
                OP_LOGE("MlaPrologNormSerial", "invalid workspace"), return ge::GRAPH_FAILED);
    workspaces[0] = 0;
    context->SetBlockDim(
        tilingData.totalTokens == 0 ? 1 : std::min(tilingData.totalTokens, aivNum));
    const bool applyRope = doRope != 0 && dr64 != 0;
    uint64_t bf16Key = MLA_NORM_SERIAL_TK_BF16_SMALL_NOROPE_PAGED;
    if (cacheMode == CACHE_MODE_PAGED) {
        bf16Key = applyRope ? MLA_NORM_SERIAL_TK_BF16_SMALL_ROPE_PAGED : MLA_NORM_SERIAL_TK_BF16_SMALL_NOROPE_PAGED;
    } else if (cacheMode == CACHE_MODE_BSND) {
        bf16Key = applyRope ? MLA_NORM_SERIAL_TK_BF16_SMALL_ROPE_BSND : MLA_NORM_SERIAL_TK_BF16_SMALL_NOROPE_BSND;
    } else {
        bf16Key = applyRope ? MLA_NORM_SERIAL_TK_BF16_SMALL_ROPE_TND : MLA_NORM_SERIAL_TK_BF16_SMALL_NOROPE_TND;
    }
    context->SetTilingKey(bf16Key);
    return ge::GRAPH_SUCCESS;
}
} // namespace
