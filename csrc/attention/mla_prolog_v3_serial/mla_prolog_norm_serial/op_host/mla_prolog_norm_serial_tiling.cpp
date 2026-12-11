// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "mla_prolog_norm_serial_tiling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>

#include "err/ops_err.h"
#include "log/log.h"
#include "../op_kernel/mla_prolog_norm_serial_const.h"
#include "../op_kernel/mla_prolog_norm_serial_tiling_key.h"

namespace optiling {
namespace {
using namespace mla_prolog_norm_serial_const;

constexpr size_t PAGED_BSND_CACHE_RANK = 4;
constexpr size_t TND_CACHE_RANK = 3;
constexpr uint32_t QUANT_SCALE_ALIGN_ROWS = UB_BLOCK_BYTES / sizeof(float);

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
    if (dr <= 0 || sinShape.GetDimNum() < 2 || cosShape.GetDimNum() < 2 ||
        sinShape.GetDim(sinShape.GetDimNum() - 1) != dr ||
        cosShape.GetDim(cosShape.GetDimNum() - 1) != dr ||
        sinShape.GetShapeSize() != rows * dr || cosShape.GetShapeSize() != rows * dr) {
        return false;
    }
    doRope = 1;
    return true;
}
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologNormSerial", "null context"), return ge::GRAPH_FAILED);
    const auto* attrs = context->GetAttrs();
    const auto* downShapePtr = context->GetRequiredInputShape(INPUT_X);
    const auto* downDesc = context->GetRequiredInputDesc(INPUT_X);
    const auto* gammaQShapePtr = context->GetRequiredInputShape(INPUT_GAMMA_Q);
    const auto* gammaKvShapePtr = context->GetRequiredInputShape(INPUT_GAMMA_KV);
    const auto* kvShapePtr = context->GetRequiredInputShape(INPUT_KV_CACHE);
    const auto* krShapePtr = context->GetRequiredInputShape(INPUT_KR_CACHE);
    const auto* kvDesc = context->GetRequiredInputDesc(INPUT_KV_CACHE);
    const auto* krDesc = context->GetRequiredInputDesc(INPUT_KR_CACHE);
    OP_CHECK_IF(attrs == nullptr || downShapePtr == nullptr || downDesc == nullptr ||
                    gammaQShapePtr == nullptr || gammaKvShapePtr == nullptr ||
                    kvShapePtr == nullptr || krShapePtr == nullptr || kvDesc == nullptr || krDesc == nullptr,
                OP_LOGE("MlaPrologNormSerial", "null context inputs or attrs"), return ge::GRAPH_FAILED);

    const auto* weightQuantModePtr = attrs->GetInt(ATTR_WEIGHT_QUANT_MODE);
    const auto* kvCacheQuantModePtr = attrs->GetInt(ATTR_KV_CACHE_QUANT_MODE);
    const auto* tileSizePtr = attrs->GetInt(ATTR_TILE_SIZE);
    const auto* epsQPtr = attrs->GetFloat(ATTR_EPS_Q);
    const auto* epsKvPtr = attrs->GetFloat(ATTR_EPS_KV);
    const auto* qcQrScalePtr = attrs->GetFloat(ATTR_QC_QR_SCALE);
    const auto* kcScalePtr = attrs->GetFloat(ATTR_KC_SCALE);
    OP_CHECK_IF(weightQuantModePtr == nullptr || kvCacheQuantModePtr == nullptr || tileSizePtr == nullptr ||
                    epsQPtr == nullptr || epsKvPtr == nullptr || qcQrScalePtr == nullptr || kcScalePtr == nullptr,
                OP_LOGE("MlaPrologNormSerial", "missing required attrs"), return ge::GRAPH_FAILED);

    const int64_t weightQuantMode = *weightQuantModePtr;
    const int64_t kvCacheQuantMode = *kvCacheQuantModePtr;
    const int64_t tileSize = *tileSizePtr;
    const float epsQ = *epsQPtr;
    const float epsKv = *epsKvPtr;
    const float qcQrScale = *qcQrScalePtr;
    const float kcScale = *kcScalePtr;
    const int64_t cacheMode = ParseCacheMode(attrs->GetAttrPointer<char>(ATTR_CACHE_MODE));

    const bool quant = (weightQuantMode == WEIGHT_QUANT_INT8);
    if ((!quant && (weightQuantMode != WEIGHT_QUANT_NONE || kvCacheQuantMode != KV_CACHE_BF16)) ||
        (quant && (kvCacheQuantMode != KV_CACHE_BF16 && kvCacheQuantMode != KV_CACHE_GROUPED_INT8))) {
        OP_LOGE("MlaPrologNormSerial", "unsupported quantization mode combination");
        return ge::GRAPH_FAILED;
    }
    const bool dequant = (downDesc->GetDataType() == ge::DT_INT32);
    OP_CHECK_IF(!quant && dequant,
                OP_LOGE("MlaPrologNormSerial", "int32 dequant input is only supported on the quantized path"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!dequant && downDesc->GetDataType() != ge::DT_BF16,
                OP_LOGE("MlaPrologNormSerial", "input x must be BF16 or INT32"),
                return ge::GRAPH_FAILED);

    const auto* clip = context->GetOptionalInputShape(INPUT_CLIP);
    const auto* smooth = context->GetOptionalInputShape(INPUT_SMOOTH);
    const bool clipFlag = clip != nullptr && clip->GetOriginShape().GetShapeSize() != 0;
    const bool hasSmooth = smooth != nullptr && smooth->GetOriginShape().GetShapeSize() != 0;
    OP_CHECK_IF(hasSmooth && !quant,
                OP_LOGE("MlaPrologNormSerial", "smooth_scales is only supported on the quantized path"),
                return ge::GRAPH_FAILED);
    const bool smoothFlag = quant && hasSmooth;
    if (clipFlag) {
        const auto* clipDesc = context->GetOptionalInputDesc(INPUT_CLIP);
        OP_CHECK_IF(clipDesc == nullptr || clip->GetOriginShape().GetShapeSize() != 1 ||
                        clipDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE("MlaPrologNormSerial", "clip_alpha must be a 1-element fp32 tensor"),
                    return ge::GRAPH_FAILED);
    }
    if (smoothFlag) {
        const auto* smoothDesc = context->GetOptionalInputDesc(INPUT_SMOOTH);
        OP_CHECK_IF(smoothDesc == nullptr || smooth->GetOriginShape().GetShapeSize() != Q_WIDTH ||
                        smoothDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE("MlaPrologNormSerial", "smooth_scales must be a 1536-element fp32 tensor"),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(tileSize < 1 || KV_WIDTH % tileSize != 0 ||
                    cacheMode < CACHE_MODE_PAGED || cacheMode > CACHE_MODE_TND ||
                    !std::isfinite(epsQ) || !std::isfinite(epsKv) || epsQ <= 0.0f || epsKv <= 0.0f ||
                    !std::isfinite(qcQrScale) || !std::isfinite(kcScale),
                OP_LOGE("MlaPrologNormSerial", "invalid tile_size, cache_mode, epsilon, or scale attr"),
                return ge::GRAPH_FAILED);

    const auto& down = downShapePtr->GetOriginShape();
    const auto& gammaQ = gammaQShapePtr->GetOriginShape();
    const auto& gammaKv = gammaKvShapePtr->GetOriginShape();
    OP_CHECK_IF(down.GetDimNum() < 2 || down.GetDim(down.GetDimNum() - 1) != INPUT_WIDTH ||
                    gammaQ.GetShapeSize() != Q_WIDTH || gammaKv.GetShapeSize() != KV_WIDTH,
                OP_LOGE("MlaPrologNormSerial", "MlaPrologNormSerial requires CQ/KV/RoPE widths of 1536/512/64"),
                return ge::GRAPH_FAILED);

    const int64_t rows64 = down.GetShapeSize() / INPUT_WIDTH;
    OP_CHECK_IF(rows64 < 1 || rows64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                OP_LOGE("MlaPrologNormSerial", "invalid row count"),
                return ge::GRAPH_FAILED);
    const uint32_t rows = static_cast<uint32_t>(rows64);

    if (dequant) {
        const auto* dqw = context->GetOptionalInputShape(INPUT_DEQUANT_SCALE_W);
        const auto* dqx = context->GetOptionalInputShape(INPUT_DEQUANT_SCALE_X);
        const auto* dqwDesc = context->GetOptionalInputDesc(INPUT_DEQUANT_SCALE_W);
        const auto* dqxDesc = context->GetOptionalInputDesc(INPUT_DEQUANT_SCALE_X);
        OP_CHECK_IF(dqw == nullptr || dqx == nullptr || dqwDesc == nullptr || dqxDesc == nullptr ||
                        dqwDesc->GetDataType() != ge::DT_FLOAT || dqxDesc->GetDataType() != ge::DT_FLOAT ||
                        dqw->GetOriginShape().GetShapeSize() != INPUT_WIDTH ||
                        dqx->GetOriginShape().GetShapeSize() != rows64,
                    OP_LOGE("MlaPrologNormSerial",
                            "int32 dequant requires fp32 dequant_scale_w[2112] and dequant_scale_x[rows]"),
                    return ge::GRAPH_FAILED);
    }

    uint32_t ropeFlag = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, rows64, ROPE_WIDTH, ropeFlag),
                OP_LOGE("MlaPrologNormSerial", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(quant && ropeFlag != 0,
                OP_LOGE("MlaPrologNormSerial", "RoPE inputs are only supported on the non-quantized path"),
                return ge::GRAPH_FAILED);

    const bool merged = (kvCacheQuantMode == KV_CACHE_GROUPED_INT8);
    OP_CHECK_IF(merged && tileSize != MERGED_KV_TILE_SIZE,
                OP_LOGE("MlaPrologNormSerial", "merged KV requires tile_size=128"), return ge::GRAPH_FAILED);

    const auto& kv = kvShapePtr->GetOriginShape();
    const auto& kr = krShapePtr->GetOriginShape();
    const int64_t kvWidth = merged ? MERGED_WIDTH : KV_WIDTH;
    const int64_t slots64 = kv.GetShapeSize() / kvWidth;
    OP_CHECK_IF(slots64 < 0 || slots64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                OP_LOGE("MlaPrologNormSerial", "cache slot count overflow"), return ge::GRAPH_FAILED);

    const bool hasCache = (kv.GetShapeSize() != 0);
    const bool paged = hasCache && (cacheMode == CACHE_MODE_PAGED);
    if (hasCache) {
        if (merged) {
            OP_CHECK_IF(kvDesc->GetDataType() != ge::DT_INT8,
                        OP_LOGE("MlaPrologNormSerial", "merged KV cache must be DT_INT8"),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(kvDesc->GetDataType() != ge::DT_BF16 || krDesc->GetDataType() != ge::DT_BF16,
                        OP_LOGE("MlaPrologNormSerial", "non-quantized KV/KR cache must be DT_BF16"),
                        return ge::GRAPH_FAILED);
        }
        const size_t expectedRank = (cacheMode == CACHE_MODE_TND) ? TND_CACHE_RANK : PAGED_BSND_CACHE_RANK;
        OP_CHECK_IF(kv.GetDimNum() != expectedRank || !CheckCacheShape(kv, kr, kvWidth, ROPE_WIDTH, merged),
                    OP_LOGE("MlaPrologNormSerial", "cache shapes do not match the cache layout"),
                    return ge::GRAPH_FAILED);
        const int64_t blockSize = (kv.GetDimNum() >= 3) ? kv.GetDim(1) : 1;
        const int64_t sequence = down.GetDim(down.GetDimNum() - 2);
        OP_CHECK_IF(cacheMode == CACHE_MODE_BSND && rows64 > sequence && blockSize != sequence,
                    OP_LOGE("MlaPrologNormSerial", "MlaPrologNormSerial requires unpadded BSND cache rows"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(paged && !CheckPagedIndex(context, rows64),
                    OP_LOGE("MlaPrologNormSerial", "PA_BSND requires one int64 cache index per token"),
                    return ge::GRAPH_FAILED);
    }

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE("MlaPrologNormSerial", "null platform info"),
                return ge::GRAPH_FAILED);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    const uint64_t minUbBytes = dequant ? MIN_DEQUANT_UB_BYTES : MIN_NORM_UB_BYTES;
    OP_CHECK_IF(cores == 0 || ub < minUbBytes,
                OP_LOGE("MlaPrologNormSerial", "insufficient cores or UB size"), return ge::GRAPH_FAILED);

    // Align per-core row starts to 8 rows (32 bytes of FP32 quant_scale and 32B-aligned
    // contiguous merged-KV offsets) on the quantized path to avoid cross-core unaligned GM writes.
    const uint32_t coreRowAlign = quant ? QUANT_SCALE_ALIGN_ROWS : 1u;
    const uint32_t totalGroups = (rows + coreRowAlign - 1u) / coreRowAlign;
    const uint32_t blockDim = std::min(totalGroups, cores);

    MlaPrologNormSerialTilingData tilingData;
    tilingData.set_rows(rows);
    tilingData.set_slots(static_cast<uint32_t>(slots64));
    tilingData.set_coreRowAlign(coreRowAlign);
    tilingData.set_hasCache(hasCache ? 1u : 0u);
    tilingData.set_pagedFlag(paged ? 1u : 0u);
    tilingData.set_ropeFlag((!quant && hasCache && ropeFlag != 0) ? 1u : 0u);
    tilingData.set_clipFlag((merged && hasCache && clipFlag) ? 1u : 0u);
    tilingData.set_smoothFlag(smoothFlag ? 1u : 0u);
    tilingData.set_epsQ(epsQ);
    tilingData.set_epsKv(epsKv);
    tilingData.set_qcQrScale(qcQrScale);
    tilingData.set_kcScale(kcScale);

    auto* raw = context->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < tilingData.GetDataSize(),
                OP_LOGE("MlaPrologNormSerial", "invalid raw tiling buffer"), return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(blockDim);

    uint64_t tilingKey = MLA_NORM_SERIAL_TK_BF16;
    if (quant) {
        if (dequant) {
            tilingKey = merged ? MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8
                               : MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_BF16;
        } else {
            tilingKey = merged ? MLA_NORM_SERIAL_TK_QUANT_KV_INT8
                               : MLA_NORM_SERIAL_TK_QUANT_KV_BF16;
        }
    }
    context->SetTilingKey(tilingKey);
    auto* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE("MlaPrologNormSerial", "null workspace sizes"),
                return ge::GRAPH_FAILED);
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct MlaPrologNormSerialCompileInfo {};
static ge::graphStatus TilingParse(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlaPrologNormSerial)
    .Tiling(TilingFunc)
    .TilingParse<MlaPrologNormSerialCompileInfo>(TilingParse);
} // namespace optiling
