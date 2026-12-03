// SPDX-License-Identifier: Apache-2.0
#include "norm_fused_tiling.h"
#include "mla_prolog_norm_bf16_tiling.h"
#include "../op_kernel/mla_prolog_norm_tiling_key.h"
#include <algorithm>
#include <cmath>
namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const auto* a = context->GetAttrs();
    const int64_t weightQuantMode = *a->GetInt(0);
    const int64_t kvCacheQuantMode = *a->GetInt(1);
    const bool quant = weightQuantMode == 2;
    if ((!quant && (weightQuantMode != 0 || kvCacheQuantMode != 0)) ||
        (quant && (kvCacheQuantMode != 0 && kvCacheQuantMode != 3))) {
        return ge::GRAPH_FAILED;
    }
    const auto* sin = context->GetOptionalInputShape(SIN_INDEX);
    const auto* cos = context->GetOptionalInputShape(COS_INDEX);
    const bool hasRopeInput = (sin != nullptr && sin->GetOriginShape().GetShapeSize() != 0) ||
                              (cos != nullptr && cos->GetOriginShape().GetShapeSize() != 0);
    OP_CHECK_IF(quant && hasRopeInput,
                OP_LOGE("MlaPrologNorm", "RoPE inputs are only supported on the non-quantized path"),
                return ge::GRAPH_FAILED);
    const auto& down = context->GetRequiredInputShape(DOWN_INDEX)->GetOriginShape();
    const auto& kv = context->GetRequiredInputShape(KV_INDEX)->GetOriginShape();
    const auto rank = down.GetDimNum();
    if (!quant && kv.GetShapeSize() > 0 && rank >= 2) {
        const auto width = down.GetDim(rank - 1);
        if (width > 0 && down.GetShapeSize() / width <= 64) {
            return TileBf16(context);
        }
    }
    const int64_t tileSize = *a->GetInt(2);
    const float epsQ = *a->GetFloat(3), epsKv = *a->GetFloat(4);
    const int64_t cacheMode = ParseCacheMode(a->GetAttrPointer<char>(5));
    const auto* clip = context->GetOptionalInputShape(6);
    const auto* smooth = context->GetOptionalInputShape(7);
    const bool clipFlag = clip != nullptr && clip->GetStorageShape().GetShapeSize() != 0;
    const bool smoothFlag = quant && smooth != nullptr && smooth->GetStorageShape().GetShapeSize() != 0;
    if ((clipFlag && (clip->GetStorageShape().GetShapeSize() != 1 ||
                      context->GetOptionalInputDesc(6)->GetDataType() != ge::DT_FLOAT)) ||
        (smoothFlag && (smooth->GetStorageShape().GetShapeSize() != 1536 ||
                        context->GetOptionalInputDesc(7)->GetDataType() != ge::DT_FLOAT))) {
        return ge::GRAPH_FAILED;
    }
    if (tileSize < 1 || 512 % tileSize != 0 || cacheMode < 0 || cacheMode > 2 ||
        !std::isfinite(epsQ) || !std::isfinite(epsKv) || epsQ <= 0 || epsKv <= 0)
        return ge::GRAPH_FAILED;
    const auto& gammaQ = context->GetRequiredInputShape(GAMMA_CQ_INDEX)->GetOriginShape();
    const auto& gammaKv = context->GetRequiredInputShape(2)->GetOriginShape();
    OP_CHECK_IF(down.GetDimNum() < 2 || down.GetDim(down.GetDimNum() - 1) != 2112 ||
                    gammaQ.GetShapeSize() != 1536 ||
                    gammaKv.GetShapeSize() != 512,
                OP_LOGE("MlaPrologNorm", "MlaPrologNorm requires CQ/KV/RoPE widths of 1536/512/64"), return ge::GRAPH_FAILED);
    const int64_t rows = down.GetShapeSize() / 2112;
    OP_CHECK_IF(rows < 1 || rows > 65536,
                OP_LOGE("MlaPrologNorm", "MlaPrologNorm requires between 1 and 65536 rows"), return ge::GRAPH_FAILED);
    uint32_t ropeFlag = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, rows, 64, ropeFlag),
                OP_LOGE("MlaPrologNorm", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(kvCacheQuantMode == 3 && tileSize != 128,
                OP_LOGE("MlaPrologNorm", "merged KV requires tile_size=128"), return ge::GRAPH_FAILED);
    const auto& kr = context->GetRequiredInputShape(KR_INDEX)->GetOriginShape();
    const bool merged = kvCacheQuantMode == 3;
    const int64_t kvWidth = merged ? 656 : 512;
    const int64_t slots = kv.GetShapeSize() / kvWidth;
    const int64_t blockSize = slots > 0 && kv.GetDimNum() >= 3 ? kv.GetDim(1) : 1;
    if (kv.GetShapeSize() != 0) {
        const bool paged = cacheMode == 0;
        const size_t expectedRank = cacheMode == 2 ? 3 : 4;
        OP_CHECK_IF(kv.GetDimNum() != expectedRank || !CheckCacheShape(kv, kr, kvWidth, 64, merged),
                    OP_LOGE("MlaPrologNorm", "cache shapes do not match the cache layout"), return ge::GRAPH_FAILED);
        const int64_t sequence = down.GetDim(down.GetDimNum() - 2);
        OP_CHECK_IF(cacheMode == 1 && rows > sequence && blockSize != sequence,
                    OP_LOGE("MlaPrologNorm", "MlaPrologNorm requires unpadded BSND cache rows"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(paged && !CheckPagedIndex(context, rows),
                    OP_LOGE("MlaPrologNorm", "PA_BSND requires one int64 cache index per token"), return ge::GRAPH_FAILED);
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    if (!cores || ub < 131072)
        return ge::GRAPH_FAILED;
    MlaPrologSerialNormFusedTilingData t;
    t.set_quantFlag(quant);
    t.set_kvMode(kvCacheQuantMode);
    t.set_rows(rows);
    t.set_slots(slots);
    t.set_blockSize(blockSize);
    t.set_tileSize(tileSize);
    t.set_kvDtype(context->GetRequiredInputDesc(8)->GetDataType() == ge::DT_INT8 ? 1 : 0);
    t.set_krDtype(context->GetRequiredInputDesc(9)->GetDataType() == ge::DT_INT8 ? 1 : 0);
    t.set_clipFlag(clipFlag);
    t.set_smoothFlag(smoothFlag);
    t.set_epsQ(epsQ);
    t.set_epsKv(epsKv);
    t.set_cacheMode(cacheMode == 0 ? 1 : 0);
    t.set_qcQrScale(*a->GetFloat(6));
    t.set_kcScale(*a->GetFloat(7));
    t.set_ropeFlag(ropeFlag);
    t.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(t.GetDataSize());
    context->SetBlockDim(std::min(rows, static_cast<int64_t>(cores)));

    uint64_t tilingKey = MLA_NORM_TK_BF16_NOCACHE;
    if (slots == 0) {
        tilingKey = quant ? MLA_NORM_TK_QUANT_NOCACHE : MLA_NORM_TK_BF16_NOCACHE;
    } else if (quant) {
        const bool paged = (cacheMode == 0);
        if (merged) {
            if (paged) {
                tilingKey = clipFlag ? MLA_NORM_TK_QUANT_KV_INT8_PAGED_CLIP
                                     : MLA_NORM_TK_QUANT_KV_INT8_PAGED_NOCLIP;
            } else {
                tilingKey = clipFlag ? MLA_NORM_TK_QUANT_KV_INT8_CONTIG_CLIP
                                     : MLA_NORM_TK_QUANT_KV_INT8_CONTIG_NOCLIP;
            }
        } else {
            tilingKey = paged ? MLA_NORM_TK_QUANT_KV_BF16_PAGED
                              : MLA_NORM_TK_QUANT_KV_BF16_CONTIG;
        }
    } else {
        const bool paged = (cacheMode == 0);
        if (ropeFlag != 0) {
            tilingKey = paged ? MLA_NORM_TK_BF16_ROPE_PAGED
                              : MLA_NORM_TK_BF16_ROPE_CONTIG;
        } else {
            tilingKey = paged ? MLA_NORM_TK_BF16_NOROPE_PAGED
                              : MLA_NORM_TK_BF16_NOROPE_CONTIG;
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
IMPL_OP_OPTILING(MlaPrologNorm).Tiling(TilingFunc).TilingParse<CompileInfo>(TilingParse);
} // namespace optiling
