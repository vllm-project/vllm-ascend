// SPDX-License-Identifier: Apache-2.0
#include "norm_fused_tiling.h"
#include "mla_prolog_norm_serial_bf16_tiling.h"
#include "../op_kernel/mla_prolog_norm_serial_const.h"
#include "../op_kernel/mla_prolog_norm_serial_tiling_key.h"
#include <algorithm>
#include <cmath>

namespace optiling {
namespace {
using namespace mla_prolog_norm_serial_const;
constexpr size_t PAGED_BSND_CACHE_RANK = 4;
constexpr size_t TND_CACHE_RANK = 3;
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const int64_t weightQuantMode = *attrs->GetInt(ATTR_WEIGHT_QUANT_MODE);
    const int64_t kvCacheQuantMode = *attrs->GetInt(ATTR_KV_CACHE_QUANT_MODE);
    const bool quant = weightQuantMode == WEIGHT_QUANT_INT8;
    if ((!quant && (weightQuantMode != WEIGHT_QUANT_NONE || kvCacheQuantMode != KV_CACHE_BF16)) ||
        (quant && (kvCacheQuantMode != KV_CACHE_BF16 && kvCacheQuantMode != KV_CACHE_GROUPED_INT8))) {
        return ge::GRAPH_FAILED;
    }
    const bool dequant = context->GetRequiredInputDesc(INPUT_X)->GetDataType() == ge::DT_INT32;
    OP_CHECK_IF(!quant && dequant,
                OP_LOGE("MlaPrologNormSerial", "int32 dequant input is only supported on the quantized path"),
                return ge::GRAPH_FAILED);
    const auto* sin = context->GetOptionalInputShape(INPUT_SIN);
    const auto* cos = context->GetOptionalInputShape(INPUT_COS);
    const bool hasRopeInput = (sin != nullptr && sin->GetOriginShape().GetShapeSize() != 0) ||
                              (cos != nullptr && cos->GetOriginShape().GetShapeSize() != 0);
    OP_CHECK_IF(quant && hasRopeInput,
                OP_LOGE("MlaPrologNormSerial", "RoPE inputs are only supported on the non-quantized path"),
                return ge::GRAPH_FAILED);
    const auto& down = context->GetRequiredInputShape(INPUT_X)->GetOriginShape();
    const auto& kv = context->GetRequiredInputShape(INPUT_KV_CACHE)->GetOriginShape();
    const auto rank = down.GetDimNum();
    if (!quant && kv.GetShapeSize() > 0 && rank >= 2) {
        const auto width = down.GetDim(rank - 1);
        if (width > 0 && down.GetShapeSize() / width <= BF16_SMALL_MAX_ROWS) {
            return TileBf16(context);
        }
    }
    const int64_t tileSize = *attrs->GetInt(ATTR_TILE_SIZE);
    const float epsQ = *attrs->GetFloat(ATTR_EPS_Q);
    const float epsKv = *attrs->GetFloat(ATTR_EPS_KV);
    const int64_t cacheMode = ParseCacheMode(attrs->GetAttrPointer<char>(ATTR_CACHE_MODE));
    const auto* clip = context->GetOptionalInputShape(INPUT_CLIP);
    const auto* smooth = context->GetOptionalInputShape(INPUT_SMOOTH);
    const bool clipFlag = clip != nullptr && clip->GetStorageShape().GetShapeSize() != 0;
    const bool smoothFlag = quant && smooth != nullptr && smooth->GetStorageShape().GetShapeSize() != 0;
    if ((clipFlag && (clip->GetStorageShape().GetShapeSize() != 1 ||
                      context->GetOptionalInputDesc(INPUT_CLIP)->GetDataType() != ge::DT_FLOAT)) ||
        (smoothFlag && (smooth->GetStorageShape().GetShapeSize() != Q_WIDTH ||
                        context->GetOptionalInputDesc(INPUT_SMOOTH)->GetDataType() != ge::DT_FLOAT))) {
        return ge::GRAPH_FAILED;
    }
    if (tileSize < 1 || KV_WIDTH % tileSize != 0 || cacheMode < CACHE_MODE_PAGED || cacheMode > CACHE_MODE_TND ||
        !std::isfinite(epsQ) || !std::isfinite(epsKv) || epsQ <= 0 || epsKv <= 0) {
        return ge::GRAPH_FAILED;
    }
    const auto& gammaQ = context->GetRequiredInputShape(INPUT_GAMMA_Q)->GetOriginShape();
    const auto& gammaKv = context->GetRequiredInputShape(INPUT_GAMMA_KV)->GetOriginShape();
    OP_CHECK_IF(down.GetDimNum() < 2 || down.GetDim(down.GetDimNum() - 1) != INPUT_WIDTH ||
                    gammaQ.GetShapeSize() != Q_WIDTH || gammaKv.GetShapeSize() != KV_WIDTH,
                OP_LOGE("MlaPrologNormSerial", "MlaPrologNormSerial requires CQ/KV/RoPE widths of 1536/512/64"),
                return ge::GRAPH_FAILED);
    const int64_t rows = down.GetShapeSize() / INPUT_WIDTH;
    OP_CHECK_IF(rows < 1 || rows > MAX_ROWS,
                OP_LOGE("MlaPrologNormSerial", "MlaPrologNormSerial requires between 1 and 65536 rows"),
                return ge::GRAPH_FAILED);
    if (dequant) {
        const auto* dqw = context->GetOptionalInputShape(INPUT_DEQUANT_SCALE_W);
        const auto* dqx = context->GetOptionalInputShape(INPUT_DEQUANT_SCALE_X);
        const auto* dqwDesc = context->GetOptionalInputDesc(INPUT_DEQUANT_SCALE_W);
        const auto* dqxDesc = context->GetOptionalInputDesc(INPUT_DEQUANT_SCALE_X);
        OP_CHECK_IF(dqw == nullptr || dqx == nullptr || dqwDesc == nullptr || dqxDesc == nullptr ||
                        dqwDesc->GetDataType() != ge::DT_FLOAT || dqxDesc->GetDataType() != ge::DT_FLOAT ||
                        dqw->GetOriginShape().GetShapeSize() != INPUT_WIDTH ||
                        dqx->GetOriginShape().GetShapeSize() != rows,
                    OP_LOGE("MlaPrologNormSerial",
                            "int32 dequant requires fp32 dequant_scale_w[2112] and dequant_scale_x[rows]"),
                    return ge::GRAPH_FAILED);
    }
    uint32_t ropeFlag = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, rows, ROPE_WIDTH, ropeFlag),
                OP_LOGE("MlaPrologNormSerial", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(kvCacheQuantMode == KV_CACHE_GROUPED_INT8 && tileSize != MERGED_KV_TILE_SIZE,
                OP_LOGE("MlaPrologNormSerial", "merged KV requires tile_size=128"), return ge::GRAPH_FAILED);
    const auto& kr = context->GetRequiredInputShape(INPUT_KR_CACHE)->GetOriginShape();
    const bool merged = kvCacheQuantMode == KV_CACHE_GROUPED_INT8;
    const int64_t kvWidth = merged ? MERGED_WIDTH : KV_WIDTH;
    const int64_t slots = kv.GetShapeSize() / kvWidth;
    const int64_t blockSize = slots > 0 && kv.GetDimNum() >= 3 ? kv.GetDim(1) : 1;
    if (kv.GetShapeSize() != 0) {
        const bool paged = cacheMode == CACHE_MODE_PAGED;
        const size_t expectedRank = cacheMode == CACHE_MODE_TND ? TND_CACHE_RANK : PAGED_BSND_CACHE_RANK;
        OP_CHECK_IF(kv.GetDimNum() != expectedRank || !CheckCacheShape(kv, kr, kvWidth, ROPE_WIDTH, merged),
                    OP_LOGE("MlaPrologNormSerial", "cache shapes do not match the cache layout"), return ge::GRAPH_FAILED);
        const int64_t sequence = down.GetDim(down.GetDimNum() - 2);
        OP_CHECK_IF(cacheMode == CACHE_MODE_BSND && rows > sequence && blockSize != sequence,
                    OP_LOGE("MlaPrologNormSerial", "MlaPrologNormSerial requires unpadded BSND cache rows"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(paged && !CheckPagedIndex(context, rows),
                    OP_LOGE("MlaPrologNormSerial", "PA_BSND requires one int64 cache index per token"),
                    return ge::GRAPH_FAILED);
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    const uint64_t minUbBytes = dequant ? MIN_DEQUANT_UB_BYTES : MIN_NORM_UB_BYTES;
    if (!cores || ub < minUbBytes) {
        return ge::GRAPH_FAILED;
    }
    MlaPrologSerialNormFusedTilingData tilingData;
    tilingData.set_quantFlag(quant);
    tilingData.set_kvMode(kvCacheQuantMode);
    tilingData.set_rows(rows);
    tilingData.set_slots(slots);
    tilingData.set_blockSize(blockSize);
    tilingData.set_tileSize(tileSize);
    tilingData.set_kvDtype(context->GetRequiredInputDesc(INPUT_KV_CACHE)->GetDataType() == ge::DT_INT8 ? 1 : 0);
    tilingData.set_krDtype(context->GetRequiredInputDesc(INPUT_KR_CACHE)->GetDataType() == ge::DT_INT8 ? 1 : 0);
    tilingData.set_clipFlag(clipFlag);
    tilingData.set_smoothFlag(smoothFlag);
    tilingData.set_epsQ(epsQ);
    tilingData.set_epsKv(epsKv);
    tilingData.set_cacheMode(static_cast<uint32_t>(cacheMode == CACHE_MODE_PAGED));
    tilingData.set_qcQrScale(*attrs->GetFloat(ATTR_QC_QR_SCALE));
    tilingData.set_kcScale(*attrs->GetFloat(ATTR_KC_SCALE));
    tilingData.set_ropeFlag(ropeFlag);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(std::min(rows, static_cast<int64_t>(cores)));

    uint64_t tilingKey = MLA_NORM_SERIAL_TK_BF16_NOCACHE;
    if (slots == 0) {
        if (quant) {
            tilingKey = dequant ? MLA_NORM_SERIAL_TK_QUANT_DEQUANT_NOCACHE : MLA_NORM_SERIAL_TK_QUANT_NOCACHE;
        }
    } else if (quant) {
        const bool paged = cacheMode == CACHE_MODE_PAGED;
        if (merged) {
            if (dequant) {
                if (paged) {
                    tilingKey = clipFlag ? MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8_PAGED_CLIP
                                         : MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8_PAGED_NOCLIP;
                } else {
                    tilingKey = clipFlag ? MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8_CONTIG_CLIP
                                         : MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8_CONTIG_NOCLIP;
                }
            } else if (paged) {
                tilingKey = clipFlag ? MLA_NORM_SERIAL_TK_QUANT_KV_INT8_PAGED_CLIP
                                     : MLA_NORM_SERIAL_TK_QUANT_KV_INT8_PAGED_NOCLIP;
            } else {
                tilingKey = clipFlag ? MLA_NORM_SERIAL_TK_QUANT_KV_INT8_CONTIG_CLIP
                                     : MLA_NORM_SERIAL_TK_QUANT_KV_INT8_CONTIG_NOCLIP;
            }
        } else if (dequant) {
            tilingKey = paged ? MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_BF16_PAGED
                              : MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_BF16_CONTIG;
        } else {
            tilingKey = paged ? MLA_NORM_SERIAL_TK_QUANT_KV_BF16_PAGED : MLA_NORM_SERIAL_TK_QUANT_KV_BF16_CONTIG;
        }
    } else {
        const bool paged = cacheMode == CACHE_MODE_PAGED;
        if (ropeFlag != 0) {
            tilingKey = paged ? MLA_NORM_SERIAL_TK_BF16_ROPE_PAGED : MLA_NORM_SERIAL_TK_BF16_ROPE_CONTIG;
        } else {
            tilingKey = paged ? MLA_NORM_SERIAL_TK_BF16_NOROPE_PAGED : MLA_NORM_SERIAL_TK_BF16_NOROPE_CONTIG;
        }
    }
    context->SetTilingKey(tilingKey);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
static ge::graphStatus TilingParse(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(MlaPrologNormSerial).Tiling(TilingFunc).TilingParse<CompileInfo>(TilingParse);
} // namespace optiling
