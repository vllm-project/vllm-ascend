/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifdef VLLM_HISPARSE_LIM_ARCH35

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "../op_kernel/arch35/hisparse_fused_quant_lightning_indexer_manage_tiling.h"
#include "../op_kernel/arch35/hisparse_fused_quant_lightning_indexer_manage_workspace.h"
#include "../op_kernel/arch35/lim_simt_config.h"
#include "../op_kernel/arch35/lim_payload_layout.h"
#include "../op_kernel/arch35/lim_request_limits.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
enum InputIndex : size_t {
    INDEX_WEIGHTS = 0, QUERY_DEQUANT_SCALE, QUERY,
    INDEX_KEY_DEQUANT_SCALE, INDEX_KEY_CACHE, INDEX_BLOCK_TABLE,
    RESIDENT_BLOCK_TABLE, HOT_BLOCK_TABLE, ACTUAL_SEQ_LENGTHS_QUERY,
    ACTUAL_SEQ_LENGTHS_KEY, NUM_VALID_ROWS, IS_FIRST_FILL,
    REQ_POOL_ENTRIES, CACHE_SLOTS_POOL,
};
constexpr int64_t BLOCK_SIZE = lim_request_limits::BLOCK_SIZE;
constexpr int64_t HEAD_DIM = lim_request_limits::HEAD_DIM;
constexpr int64_t MAX_ROUTES = lim_request_limits::MAX_ROUTES;
constexpr int64_t MAX_SOURCE_CAPACITY = lim_payload_layout::MAX_SOURCE_CAPACITY;
constexpr size_t ATTR_KV_BLOCK_SIZE = 0;
constexpr size_t ATTR_NULL_BLOCK = 1;
constexpr size_t ATTR_KEY_STRIDE = 2;
constexpr size_t ATTR_SCALE_STRIDE = 3;
constexpr size_t ATTR_WEIGHT_STRIDE = 4;

bool Rank(const gert::Shape &shape, size_t rank) { return shape.GetDimNum() == rank; }
}

namespace optiling {
static ge::graphStatus TilingForHisparseFusedQuantLightningIndexerManage(
    gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i <= CACHE_SLOTS_POOL; ++i) {
        if (context->GetInputShape(i) == nullptr || context->GetInputDesc(i) == nullptr)
            return ge::GRAPH_FAILED;
    }
    const auto dtype = [context](size_t i) { return context->GetInputDesc(i)->GetDataType(); };
    if (dtype(INDEX_WEIGHTS) != ge::DT_BF16 ||
        dtype(QUERY_DEQUANT_SCALE) != ge::DT_FLOAT ||
        dtype(QUERY) != ge::DT_FLOAT8_E4M3FN ||
        dtype(INDEX_KEY_DEQUANT_SCALE) != ge::DT_FLOAT ||
        dtype(INDEX_KEY_CACHE) != ge::DT_FLOAT8_E4M3FN) return ge::GRAPH_FAILED;
    for (size_t i = INDEX_BLOCK_TABLE; i <= CACHE_SLOTS_POOL; ++i)
        if (dtype(i) != ge::DT_INT32) return ge::GRAPH_FAILED;

    const auto weights = context->GetInputShape(INDEX_WEIGHTS)->GetStorageShape();
    const auto queryScale = context->GetInputShape(QUERY_DEQUANT_SCALE)->GetStorageShape();
    const auto query = context->GetInputShape(QUERY)->GetStorageShape();
    const auto keyScale = context->GetInputShape(INDEX_KEY_DEQUANT_SCALE)->GetStorageShape();
    const auto key = context->GetInputShape(INDEX_KEY_CACHE)->GetStorageShape();
    const auto blockTable = context->GetInputShape(INDEX_BLOCK_TABLE)->GetStorageShape();
    const auto queryEnds = context->GetInputShape(ACTUAL_SEQ_LENGTHS_QUERY)->GetStorageShape();
    const auto pool = context->GetInputShape(CACHE_SLOTS_POOL)->GetStorageShape();
    if (!Rank(weights, 2) || !Rank(queryScale, 2) || !Rank(query, 3) ||
        !Rank(keyScale, 3) || !Rank(key, 4) || !Rank(blockTable, 2) ||
        !Rank(queryEnds, 1) || !Rank(pool, 2)) return ge::GRAPH_FAILED;
    const int64_t totalQueries = query.GetDim(0);
    const int64_t heads = query.GetDim(1);
    const int64_t batch = queryEnds.GetDim(0);
    const int64_t sourceCapacity = blockTable.GetDim(1) * BLOCK_SIZE;
    if (batch <= 0 || totalQueries <= 0 || totalQueries > batch * MAX_ROUTES ||
        (heads != lim_request_limits::QUERY_HEADS_SMALL && heads != lim_request_limits::QUERY_HEADS_LARGE) ||
        query.GetDim(2) != HEAD_DIM ||
        weights.GetDim(0) != totalQueries || weights.GetDim(1) != heads ||
        queryScale.GetDim(0) != totalQueries || queryScale.GetDim(1) != heads ||
        key.GetDim(0) <= 0 || key.GetDim(1) != BLOCK_SIZE ||
        key.GetDim(2) != 1 || key.GetDim(3) != HEAD_DIM ||
        keyScale.GetDim(0) != key.GetDim(0) || keyScale.GetDim(1) != BLOCK_SIZE ||
        keyScale.GetDim(2) != 1 || blockTable.GetDim(0) != batch ||
        sourceCapacity <= 0 || sourceCapacity > MAX_SOURCE_CAPACITY ||
        pool.GetDim(0) <= 0 || pool.GetDim(1) != sourceCapacity)
        return ge::GRAPH_FAILED;
    for (size_t i = ACTUAL_SEQ_LENGTHS_KEY; i <= REQ_POOL_ENTRIES; ++i) {
        const auto shape = context->GetInputShape(i)->GetStorageShape();
        if (!Rank(shape, 1) || shape.GetDim(0) != (i == NUM_VALID_ROWS ? 1 : batch)) return ge::GRAPH_FAILED;
    }

    const auto resident = context->GetInputShape(RESIDENT_BLOCK_TABLE)->GetStorageShape();
    const auto hot = context->GetInputShape(HOT_BLOCK_TABLE)->GetStorageShape();
    for (const auto &table : {resident, hot}) {
        if (!Rank(table, 2) || table.GetDim(0) != batch || table.GetDim(1) <= 0 ||
            table.GetDim(1) > std::numeric_limits<int32_t>::max()) return ge::GRAPH_FAILED;
    }

    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    const auto *kvBlockSize = attrs->GetAttrPointer<int64_t>(ATTR_KV_BLOCK_SIZE);
    const auto *nullBlock = attrs->GetAttrPointer<int64_t>(ATTR_NULL_BLOCK);
    if (kvBlockSize == nullptr || nullBlock == nullptr || *kvBlockSize < 1 || *kvBlockSize > 4096 ||
        (*kvBlockSize & (*kvBlockSize - 1)) != 0 ||
        *nullBlock < std::numeric_limits<int32_t>::min() ||
        *nullBlock > std::numeric_limits<int32_t>::max()) return ge::GRAPH_FAILED;
    const int64_t *keyStride = attrs->GetAttrPointer<int64_t>(ATTR_KEY_STRIDE);
    const int64_t *scaleStride = attrs->GetAttrPointer<int64_t>(ATTR_SCALE_STRIDE);
    const int64_t *weightStride = attrs->GetAttrPointer<int64_t>(ATTR_WEIGHT_STRIDE);
    if (keyStride == nullptr || scaleStride == nullptr || weightStride == nullptr ||
        *keyStride < BLOCK_SIZE * HEAD_DIM || *scaleStride < BLOCK_SIZE ||
        *weightStride < heads ||
        static_cast<uint64_t>(*keyStride) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(*scaleStride) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(*weightStride) > std::numeric_limits<uint32_t>::max())
        return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t mixGroups = std::min<uint32_t>(
        platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2U);
    if (mixGroups == 0U) return ge::GRAPH_FAILED;
    // Keep two-route tiles for small H32 batches. Use four-route tiles
    // once there are enough queries or two tiles per request exceed the core budget.
    constexpr int64_t WIDE_TILE_MIN_QUERIES = 32;
    constexpr uint32_t NARROW_QUERY_TILE_ROUTES = 2U;
    const uint32_t queryTileSize =
        heads == lim_request_limits::QUERY_HEADS_SMALL &&
            (totalQueries >= WIDE_TILE_MIN_QUERIES ||
             static_cast<uint32_t>(batch) * NARROW_QUERY_TILE_ROUTES > mixGroups)
        ? fused_quant_li_manage_workspace::ROUTES : NARROW_QUERY_TILE_ROUTES;
    // The LI phase balances the flattened S2 block pool across mix groups;
    // a group may process more than one query tile. Reserve the full launch.
    const uint32_t usedCores = mixGroups;
    // Shape alone does not reveal the largest per-request Q. Reserve enough
    // rows for either the original B x 4 layout or the compact T-row layout.
    const uint64_t routeStorageRows = std::max<uint64_t>(
        fused_quant_li_manage_workspace::ROUTES * static_cast<uint64_t>(batch),
        static_cast<uint64_t>(totalQueries));
    const uint64_t scoreStride =
        4U * static_cast<uint64_t>(sourceCapacity) * sizeof(uint16_t);
    const uint64_t candidateSegments =
        fused_quant_li_manage_workspace::CandidateSegmentCapacity(
            static_cast<uint64_t>(sourceCapacity), usedCores);
    const uint64_t qliWorkspace =
        fused_quant_li_manage_workspace::TotalBytes(
            static_cast<uint64_t>(sourceCapacity), routeStorageRows,
            candidateSegments,
            sourceCapacity > lim_payload_layout::PACKED_SOURCE_CAPACITY);
    if (routeStorageRows > std::numeric_limits<uint32_t>::max() ||
        scoreStride > std::numeric_limits<uint32_t>::max() ||
        qliWorkspace > std::numeric_limits<uint32_t>::max())
        return ge::GRAPH_FAILED;
    auto *tiling = context->GetTilingData<HisparseFusedQuantLightningIndexerManageTilingData>();
    if (tiling == nullptr || context->GetWorkspaceSizes(1) == nullptr) return ge::GRAPH_FAILED;
    tiling->usedCoreNum = usedCores;
    tiling->batchSize = static_cast<uint32_t>(batch);
    tiling->totalQueryRows = static_cast<uint32_t>(totalQueries);
    tiling->poolSize = static_cast<uint32_t>(pool.GetDim(0));
    tiling->sourceCapacity = static_cast<uint32_t>(sourceCapacity);
    tiling->indexHeads = static_cast<uint32_t>(heads);
    tiling->maxBlockNumPerBatch = static_cast<uint32_t>(blockTable.GetDim(1));
    tiling->weightStride = static_cast<uint32_t>(*weightStride);
    tiling->keyStride = static_cast<uint32_t>(*keyStride);
    tiling->scaleStride = static_cast<uint32_t>(*scaleStride);
    tiling->managementWorkspaceOffset = static_cast<uint32_t>(qliWorkspace);
    tiling->scoreWorkspaceStride = static_cast<uint32_t>(scoreStride);
    tiling->scoreRowStride = static_cast<uint32_t>(sourceCapacity);
    tiling->queryTileSize = queryTileSize;
    tiling->routeStorageRows = static_cast<uint32_t>(routeStorageRows);
    tiling->compactRouteRows = 0U;
    const uint64_t managementWorkspace =
        static_cast<uint64_t>(batch + totalQueries) *
        fused_quant_li_manage_workspace::MANAGEMENT_ROW_STRIDE_BYTES;
    constexpr uint64_t line = LIM_METADATA_CACHE_LINE_BYTES;
    const uint64_t metadataOffset = (qliWorkspace + managementWorkspace + line - 1U) / line * line;
    if (metadataOffset > std::numeric_limits<uint32_t>::max()) return ge::GRAPH_FAILED;
    tiling->kvBlockSize = static_cast<uint32_t>(*kvBlockSize);
    tiling->nullBlock = static_cast<int32_t>(*nullBlock);
    tiling->residentBlocks = static_cast<uint32_t>(resident.GetDim(1));
    tiling->hotBlocks = static_cast<uint32_t>(hot.GetDim(1));
    tiling->metadataOffset = static_cast<uint32_t>(metadataOffset);
    const uint64_t metadataBytes = fused_quant_li_manage_workspace::METADATA_FIELDS *
        ((batch * sizeof(int32_t) + line - 1U) / line * line);
    const uint64_t bitmapStride = fused_quant_li_manage_workspace::OffloadBitmapStride(
        static_cast<uint64_t>(sourceCapacity), tiling->kvBlockSize);
    tiling->bitmapStrideWords = static_cast<uint32_t>(bitmapStride / sizeof(uint32_t));
    const uint64_t workspaceEnd = metadataOffset + metadataBytes + bitmapStride * batch;
    if (workspaceEnd > std::numeric_limits<uint32_t>::max()) return ge::GRAPH_FAILED;
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize() + workspaceEnd;
    context->SetBlockDim(platform.CalcTschBlockDim(
        usedCores * 2U, usedCores, usedCores * 2U));
    context->SetScheduleMode(1);
#if LIM_SIMT_POSTPROCESS
    // Match the A5 reference: reserve 32 KiB for SIMT DCache and 8 KiB
    // for runtime/stack so TPipe UB buffers cannot overlap those regions.
    if (context->SetLocalMemorySize(LIM_SIMT_USER_UB_BYTES) !=
        ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
#endif
    return ge::GRAPH_SUCCESS;
}

struct HisparseFusedQuantLightningIndexerManageCompileInfo {};

#else

#include "hisparse_fused_quant_lightning_indexer_manage_tiling.h"
#include <algorithm>
#include "../op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_constants.h"
#include "../op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_template_tiling_key.h"
// s2 chunk 粒度与 kernel 侧单一来源(host 兼容 shim 见该头)。
#include "../op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_workspace.h"

using namespace ge;
using namespace AscendC;

namespace optiling {

ge::graphStatus HisparseFusedQuantLightningIndexerManageTiling::GetNpuInfo(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const
{
    if (context_->GetNodeName() == nullptr) {
        OPS_LOG_E("HisparseFusedQuantLightningIndexerManage", "opName got from TilingContext is nullptr.");
        return ge::GRAPH_FAILED;
    }
    tilingInfo.opName = context_->GetNodeName();
    tilingInfo.platformInfo = context_->GetPlatformInfo();
    OPS_ERR_IF(tilingInfo.platformInfo == nullptr, OPS_LOG_E(tilingInfo.opName, "GetPlatformInfo is nullptr."),
               return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tilingInfo.platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OPS_ERR_IF(aicNum == 0 || aivNum == 0, OPS_LOG_E(tilingInfo.opName, "num of core obtained is 0."),
               return ge::GRAPH_FAILED);

    tilingInfo.socVersion = ascendcPlatform.GetSocVersion();
    OPS_ERR_IF((tilingInfo.socVersion != platform_ascendc::SocVersion::ASCEND910B) &&
                   (tilingInfo.socVersion != platform_ascendc::SocVersion::ASCEND910_93),
               OPS_LOG_E(tilingInfo.opName, "SOC Version[%d] is not supported.",
                         static_cast<int32_t>(tilingInfo.socVersion)),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->GetWorkspaceSizes(1) == nullptr,
               OPS_LOG_E(tilingInfo.opName, "workspace size buffer is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->GetRawTilingData() == nullptr,
               OPS_LOG_E(tilingInfo.opName, "raw tiling data is nullptr."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HisparseFusedQuantLightningIndexerManageTiling::GetTensorInfo(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const
{
    auto &op = tilingInfo.opParamInfo;
    op.query.desc = context_->GetInputDesc(QUERY_INDEX);
    op.query.shape = context_->GetInputShape(QUERY_INDEX);
    op.key.desc = context_->GetInputDesc(KEY_INDEX);
    op.key.shape = context_->GetInputShape(KEY_INDEX);
    op.weights.desc = context_->GetInputDesc(WEIGHTS_INDEX);
    op.weights.shape = context_->GetInputShape(WEIGHTS_INDEX);
    op.reqPoolEntries.desc = context_->GetInputDesc(REQ_POOL_ENTRIES_INDEX);
    op.reqPoolEntries.shape = context_->GetInputShape(REQ_POOL_ENTRIES_INDEX);
    op.cacheSlots.desc = context_->GetInputDesc(CACHE_SLOTS_INDEX);
    op.cacheSlots.shape = context_->GetInputShape(CACHE_SLOTS_INDEX);
    op.blockTable.desc = context_->GetInputDesc(BLOCK_TABLE_INDEX);
    op.blockTable.shape = context_->GetInputShape(BLOCK_TABLE_INDEX);
    op.topkIndexOut.desc = context_->GetOutputDesc(TOPK_INDEX);
    op.topkIndexOut.shape = context_->GetOutputShape(TOPK_INDEX);
    op.topkSlotsOut.desc = context_->GetOutputDesc(TOPK_SLOTS_INDEX);
    op.topkSlotsOut.shape = context_->GetOutputShape(TOPK_SLOTS_INDEX);
    uint32_t missCountIndex = mtp_ ? 5U : MISS_COUNT_INDEX;
    uint32_t cacheSlotsOutIndex = mtp_ ? 6U : CACHE_SLOTS_OUT_INDEX;
    if (mtp_) {
        op.topkMissCountOut.desc = context_->GetOutputDesc(2U);
        op.topkMissCountOut.shape = context_->GetOutputShape(2U);
        op.missSrcOut.desc = context_->GetOutputDesc(3U);
        op.missSrcOut.shape = context_->GetOutputShape(3U);
        op.missSlotsOut.desc = context_->GetOutputDesc(4U);
        op.missSlotsOut.shape = context_->GetOutputShape(4U);
    }
    op.missCountOut.desc = context_->GetOutputDesc(missCountIndex);
    op.missCountOut.shape = context_->GetOutputShape(missCountIndex);
    op.cacheSlotsOut.desc = context_->GetOutputDesc(cacheSlotsOutIndex);
    op.cacheSlotsOut.shape = context_->GetOutputShape(cacheSlotsOutIndex);

    OPS_ERR_IF(op.query.desc == nullptr || op.query.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "query desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.key.desc == nullptr || op.key.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "key desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.weights.desc == nullptr || op.weights.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "weights desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.reqPoolEntries.desc == nullptr || op.reqPoolEntries.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "req_pool_entries desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.cacheSlots.desc == nullptr || op.cacheSlots.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "cache_slots desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.blockTable.desc == nullptr || op.blockTable.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "block_table desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.topkIndexOut.desc == nullptr || op.topkIndexOut.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "topk_index desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.topkSlotsOut.desc == nullptr || op.topkSlotsOut.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "topk_slots desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.missCountOut.desc == nullptr || op.missCountOut.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "miss_count desc/shape is nullptr."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.cacheSlotsOut.desc == nullptr || op.cacheSlotsOut.shape == nullptr,
               OPS_LOG_E(tilingInfo.opName, "cache_slots output desc/shape is nullptr."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(mtp_ && (op.topkMissCountOut.desc == nullptr ||
                        op.topkMissCountOut.shape == nullptr ||
                        op.missSrcOut.desc == nullptr || op.missSrcOut.shape == nullptr ||
                        op.missSlotsOut.desc == nullptr || op.missSlotsOut.shape == nullptr),
               OPS_LOG_E(tilingInfo.opName, "MTP union miss outputs are nullptr."),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HisparseFusedQuantLightningIndexerManageTiling::CheckDtype(const HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const
{
    const auto &op = tilingInfo.opParamInfo;
    ge::DataType qType = op.query.desc->GetDataType();
    ge::DataType kType = op.key.desc->GetDataType();
    ge::DataType wType = op.weights.desc->GetDataType();
    // C8: query/key int8, index weights stay bf16 (head-merge operand of mma2)
    OPS_ERR_IF(qType != kType || qType != ge::DT_INT8,
               OPS_LOG_E(tilingInfo.opName, "C8 query/key dtype must be int8 and match."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(wType != ge::DT_BF16,
               OPS_LOG_E(tilingInfo.opName, "C8 weights dtype must be bf16."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->GetInputDesc(QUERY_DEQUANT_SCALE_INDEX) == nullptr ||
                   context_->GetInputDesc(KEY_DEQUANT_SCALE_INDEX) == nullptr ||
                   context_->GetInputDesc(QUERY_DEQUANT_SCALE_INDEX)->GetDataType() != ge::DT_FLOAT16 ||
                   context_->GetInputDesc(KEY_DEQUANT_SCALE_INDEX)->GetDataType() != ge::DT_FLOAT16,
               OPS_LOG_E(tilingInfo.opName, "C8 dequant scales must be fp16."),
               return ge::GRAPH_FAILED);
    for (uint32_t input = BLOCK_TABLE_INDEX; input <= CACHE_SLOTS_INDEX; ++input) {
        OPS_ERR_IF(context_->GetInputDesc(input) == nullptr ||
                       context_->GetInputDesc(input)->GetDataType() != ge::DT_INT32,
                   OPS_LOG_E(tilingInfo.opName, "metadata inputs must be int32."),
                   return ge::GRAPH_FAILED);
    }
    OPS_ERR_IF(op.cacheSlots.desc->GetDataType() != ge::DT_INT32,
               OPS_LOG_E(tilingInfo.opName, "cache_slots dtype must be int32."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.reqPoolEntries.desc->GetDataType() != ge::DT_INT32,
               OPS_LOG_E(tilingInfo.opName, "req_pool_entries dtype must be int32."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.blockTable.desc->GetDataType() != ge::DT_INT32,
               OPS_LOG_E(tilingInfo.opName, "block_table dtype must be int32."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(op.topkIndexOut.desc->GetDataType() != ge::DT_INT32 ||
                   op.topkSlotsOut.desc->GetDataType() != ge::DT_INT32 ||
                   (mtp_ && op.topkMissCountOut.desc->GetDataType() != ge::DT_INT32) ||
                   op.missCountOut.desc->GetDataType() != ge::DT_INT32 ||
                    op.cacheSlotsOut.desc->GetDataType() != ge::DT_INT32 ||
                    (mtp_ && (op.missSrcOut.desc->GetDataType() != ge::DT_INT32 ||
                              op.missSlotsOut.desc->GetDataType() != ge::DT_INT32)),
               OPS_LOG_E(tilingInfo.opName,
                         "topk_index/topk_slots/miss_count/cache_slots output must be int32."),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HisparseFusedQuantLightningIndexerManageTiling::CheckShape(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const
{
    const auto &op = tilingInfo.opParamInfo;
    const auto &qShape = op.query.shape->GetStorageShape();
    const auto &kShape = op.key.shape->GetStorageShape();
    const auto &wShape = op.weights.shape->GetStorageShape();
    const auto &reqPoolShape = op.reqPoolEntries.shape->GetStorageShape();
    const auto &cacheShape = op.cacheSlots.shape->GetStorageShape();
    const auto &blockShape = op.blockTable.shape->GetStorageShape();
    const auto &indexOutShape = op.topkIndexOut.shape->GetStorageShape();
    const auto &slotsOutShape = op.topkSlotsOut.shape->GetStorageShape();
    const auto *topkMissCountOutShape =
        mtp_ ? &op.topkMissCountOut.shape->GetStorageShape() : nullptr;
    const auto &missCountOutShape = op.missCountOut.shape->GetStorageShape();
    const auto &cacheSlotsOutShape = op.cacheSlotsOut.shape->GetStorageShape();
    const auto *missSrcShape = mtp_ ? &op.missSrcOut.shape->GetStorageShape() : nullptr;
    const auto *missSlotsShape = mtp_ ? &op.missSlotsOut.shape->GetStorageShape() : nullptr;
    const gert::StorageShape *queryScaleStorage = context_->GetInputShape(QUERY_DEQUANT_SCALE_INDEX);
    const gert::StorageShape *keyScaleStorage = context_->GetInputShape(KEY_DEQUANT_SCALE_INDEX);
    OPS_ERR_IF(queryScaleStorage == nullptr || keyScaleStorage == nullptr,
               OPS_LOG_E(tilingInfo.opName, "dequant scale shapes are nullptr."),
               return ge::GRAPH_FAILED);
    const auto &queryScaleShape = queryScaleStorage->GetStorageShape();
    const auto &keyScaleShape = keyScaleStorage->GetStorageShape();

    OPS_ERR_IF(qShape.GetDimNum() != DIM_NUM_THREE,
               OPS_LOG_E(tilingInfo.opName, "query must be TND [B, N1, 128], where N1 is 32 or 64."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(kShape.GetDimNum() != DIM_NUM_FOUR,
               OPS_LOG_E(tilingInfo.opName, "key must be PA_BSND [num_blocks, block_size, 1, 128]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(wShape.GetDimNum() != DIM_NUM_TWO,
               OPS_LOG_E(tilingInfo.opName, "weights must be [B, N1], where N1 is 32 or 64."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(queryScaleShape.GetDimNum() != DIM_NUM_TWO ||
                   queryScaleShape.GetDim(0) != qShape.GetDim(0) ||
                   queryScaleShape.GetDim(1) != qShape.GetDim(1),
               OPS_LOG_E(tilingInfo.opName, "query_dequant_scale must be [T,N]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(keyScaleShape.GetDimNum() != DIM_NUM_THREE ||
                   keyScaleShape.GetDim(0) != kShape.GetDim(0) ||
                   keyScaleShape.GetDim(1) != kShape.GetDim(1) ||
                   keyScaleShape.GetDim(2) != kShape.GetDim(2),
               OPS_LOG_E(tilingInfo.opName, "index_key_dequant_scale must be [blocks,128,1]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(cacheShape.GetDimNum() != DIM_NUM_TWO,
               OPS_LOG_E(tilingInfo.opName, "cache_slots must be [pool_size, source_capacity]."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(reqPoolShape.GetDimNum() != DIM_NUM_ONE,
               OPS_LOG_E(tilingInfo.opName, "req_pool_entries must be rank 1."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(blockShape.GetDimNum() != DIM_NUM_TWO,
               OPS_LOG_E(tilingInfo.opName, "block_table must be rank 2."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(indexOutShape.GetDimNum() != DIM_NUM_THREE || slotsOutShape.GetDimNum() != DIM_NUM_THREE,
               OPS_LOG_E(tilingInfo.opName, "topk_index/topk_slots must be [T, 1, 2048]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(missCountOutShape.GetDimNum() != DIM_NUM_ONE,
               OPS_LOG_E(tilingInfo.opName, "miss_count must be [B]."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(cacheSlotsOutShape.GetDimNum() != DIM_NUM_TWO,
               OPS_LOG_E(tilingInfo.opName, "cache_slots output must be rank 2."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(mtp_ && topkMissCountOutShape->GetDimNum() != DIM_NUM_ONE,
               OPS_LOG_E(tilingInfo.opName, "topk_miss_counts must be [T]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(mtp_ && (missSrcShape->GetDimNum() != DIM_NUM_TWO ||
                        missSlotsShape->GetDimNum() != DIM_NUM_TWO),
               OPS_LOG_E(tilingInfo.opName, "MTP miss outputs must be [B, 32768]."),
               return ge::GRAPH_FAILED);

    tilingInfo.tSize = static_cast<uint32_t>(qShape.GetDim(0));
    tilingInfo.bSize = static_cast<uint32_t>(blockShape.GetDim(0));
    tilingInfo.n1Size = static_cast<uint32_t>(qShape.GetDim(1));
    tilingInfo.n2Size = static_cast<uint32_t>(kShape.GetDim(DIM_IDX_TWO));
    tilingInfo.blockSize = static_cast<uint32_t>(kShape.GetDim(DIM_IDX_ONE));
    tilingInfo.maxBlockNumPerBatch = static_cast<uint32_t>(blockShape.GetDim(DIM_IDX_ONE));
    tilingInfo.s2Size = 0;
    tilingInfo.poolSize = static_cast<uint32_t>(cacheShape.GetDim(0));
    tilingInfo.cacheSlotsSize = static_cast<uint32_t>(cacheShape.GetDim(1));

    OPS_ERR_IF(tilingInfo.bSize == 0 || tilingInfo.tSize == 0 ||
                   tilingInfo.tSize > static_cast<uint64_t>(tilingInfo.bSize) * HisparseLIMQuantConfig::MAX_ROUTES,
               OPS_LOG_E(tilingInfo.opName, "requires 0 < T <= 14B."),
               return ge::GRAPH_FAILED);
    uint32_t metadataBatch = tilingInfo.bSize;
    const auto *attrs = context_->GetAttrs();
    const auto *kvBlockSize = attrs == nullptr ? nullptr : attrs->GetInt(0);
    const auto *nullBlock = attrs == nullptr ? nullptr : attrs->GetInt(1);
    OPS_ERR_IF(kvBlockSize == nullptr || *kvBlockSize < 1 || *kvBlockSize > 4096 ||
                   (*kvBlockSize & (*kvBlockSize - 1)) != 0 ||
                   nullBlock == nullptr || *nullBlock < INT32_MIN || *nullBlock > INT32_MAX,
               OPS_LOG_E(tilingInfo.opName, "invalid LIM block size or null value."),
               return ge::GRAPH_FAILED);
    tilingInfo.kvBlockSize = static_cast<uint32_t>(*kvBlockSize);
    tilingInfo.nullBlock = static_cast<int32_t>(*nullBlock);
    const auto *keyStride = attrs->GetInt(2);
    const auto *scaleStride = attrs->GetInt(3);
    OPS_ERR_IF(keyStride == nullptr || *keyStride < static_cast<int64_t>(tilingInfo.blockSize) * DECODE_HEAD_DIM ||
                   *keyStride > UINT32_MAX || scaleStride == nullptr ||
                   *scaleStride < tilingInfo.blockSize || *scaleStride > UINT32_MAX,
               OPS_LOG_E(tilingInfo.opName, "invalid LIM key or key-scale block stride."),
               return ge::GRAPH_FAILED);
    tilingInfo.keyStride = static_cast<uint32_t>(*keyStride);
    tilingInfo.scaleStride = static_cast<uint32_t>(*scaleStride);
    for (const uint32_t input : {RESIDENT_TABLE_INDEX, HOT_TABLE_INDEX}) {
        const auto *storage = context_->GetInputShape(input);
        OPS_ERR_IF(storage == nullptr || storage->GetStorageShape().GetDimNum() != 2 ||
                       storage->GetStorageShape().GetDim(0) != metadataBatch ||
                       storage->GetStorageShape().GetDim(1) <= 0 ||
                       storage->GetStorageShape().GetDim(1) > INT32_MAX,
                   OPS_LOG_E(tilingInfo.opName, "KV tables must be nonempty [B, columns]."),
                   return ge::GRAPH_FAILED);
        uint32_t &columns = input == RESIDENT_TABLE_INDEX ? tilingInfo.residentBlocks : tilingInfo.hotBlocks;
        columns = static_cast<uint32_t>(storage->GetStorageShape().GetDim(1));
    }
    for (uint32_t input = ACTUAL_SEQ_Q_INDEX; input <= REQ_POOL_ENTRIES_INDEX; ++input) {
        const auto *storage = context_->GetInputShape(input);
        const uint32_t expected = input == VALID_ROWS_INDEX ? 1U : metadataBatch;
        OPS_ERR_IF(storage == nullptr || storage->GetStorageShape().GetDimNum() != 1 ||
                       storage->GetStorageShape().GetDim(0) != expected,
                   OPS_LOG_E(tilingInfo.opName, "request metadata must be [B], num_valid_rows must be [1]."),
                   return ge::GRAPH_FAILED);
    }
    OPS_ERR_IF(tilingInfo.poolSize == 0 || tilingInfo.cacheSlotsSize == 0,
               OPS_LOG_E(tilingInfo.opName, "cache_slots dimensions must be positive."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(kShape.GetDim(0) == 0, OPS_LOG_E(tilingInfo.opName, "key num_blocks must be > 0."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingInfo.maxBlockNumPerBatch == 0,
               OPS_LOG_E(tilingInfo.opName, "block_table must contain at least one block per request."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingInfo.maxBlockNumPerBatch > HisparseLIMQuantConfig::MAX_BLOCKS_PER_REQUEST,
               OPS_LOG_E(tilingInfo.opName, "block_table capacity must be <= 16384 blocks for the 21-bit source format."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingInfo.blockSize != HisparseLIMQuantConfig::CACHE_BLOCK_SIZE,
               OPS_LOG_E(tilingInfo.opName, "key block_size must be 128."),
               return ge::GRAPH_FAILED);
    const uint64_t sourceCapacity =
        static_cast<uint64_t>(tilingInfo.blockSize) *
        tilingInfo.maxBlockNumPerBatch;
    OPS_ERR_IF(sourceCapacity > HisparseLIMQuantConfig::MAX_SOURCE_CAPACITY,
               OPS_LOG_E(tilingInfo.opName,
                          "cache_slots capacity must be <= 2^21 tokens."),
               return ge::GRAPH_FAILED);
    tilingInfo.s2Size = static_cast<uint32_t>(sourceCapacity);
    OPS_ERR_IF(tilingInfo.s2Size != tilingInfo.cacheSlotsSize,
               OPS_LOG_E(tilingInfo.opName,
                          "cache_slots capacity must equal table capacity."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingInfo.n2Size != DECODE_N2,
               OPS_LOG_E(tilingInfo.opName, "key N2 must be 1."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingInfo.n1Size != HisparseLIMQuantConfig::QUERY_HEADS_SMALL &&
                   tilingInfo.n1Size != HisparseLIMQuantConfig::QUERY_HEADS_LARGE,
               OPS_LOG_E(tilingInfo.opName, "decode query N1 must be 32 or 64."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(qShape.GetDim(DIM_IDX_TWO) != DECODE_HEAD_DIM || kShape.GetDim(DIM_IDX_THREE) != DECODE_HEAD_DIM,
               OPS_LOG_E(tilingInfo.opName, "head_dim must be 128."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(wShape.GetDim(0) != tilingInfo.tSize || wShape.GetDim(1) != tilingInfo.n1Size,
               OPS_LOG_E(tilingInfo.opName, "weights must match query [T, N1]."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(indexOutShape.GetDim(0) != tilingInfo.tSize || indexOutShape.GetDim(1) != DECODE_N2 ||
                    indexOutShape.GetDim(2) != DECODE_OUTPUT_CAPACITY ||
                    slotsOutShape.GetDim(0) != tilingInfo.tSize || slotsOutShape.GetDim(1) != DECODE_N2 ||
                    slotsOutShape.GetDim(2) != DECODE_OUTPUT_CAPACITY,
               OPS_LOG_E(tilingInfo.opName, "topk_index/topk_slots must have shape [T, 1, 2048]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(missCountOutShape.GetDim(0) != metadataBatch,
               OPS_LOG_E(tilingInfo.opName, "miss_count must have shape [B]."),
                return ge::GRAPH_FAILED);
    OPS_ERR_IF(mtp_ && topkMissCountOutShape->GetDim(0) != tilingInfo.tSize,
               OPS_LOG_E(tilingInfo.opName,
                         "topk_miss_counts must have shape [T]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(mtp_ && (missSrcShape->GetDim(0) != metadataBatch ||
                       missSrcShape->GetDim(1) != HisparseLIMQuantConfig::MISS_CAPACITY ||
                       missSlotsShape->GetDim(0) != metadataBatch ||
                       missSlotsShape->GetDim(1) != HisparseLIMQuantConfig::MISS_CAPACITY),
               OPS_LOG_E(tilingInfo.opName, "MTP miss outputs must have shape [B, 32768]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(cacheSlotsOutShape.GetDim(0) != cacheShape.GetDim(0) ||
                   cacheSlotsOutShape.GetDim(1) != cacheShape.GetDim(1),
               OPS_LOG_E(tilingInfo.opName,
                         "cache_slots output must match the request-state pool shape."),
               return ge::GRAPH_FAILED);

    tilingInfo.inputQType = op.query.desc->GetDataType();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HisparseFusedQuantLightningIndexerManageTiling::ParseAndCheck(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo)
{
    if (GetNpuInfo(tilingInfo) != ge::GRAPH_SUCCESS || GetTensorInfo(tilingInfo) != ge::GRAPH_SUCCESS ||
        CheckDtype(tilingInfo) != ge::GRAPH_SUCCESS || CheckShape(tilingInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HisparseFusedQuantLightningIndexerManageTiling::DoTiling(HisparseFusedQuantLightningIndexerManageTilingInfo *tilingInfo)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tilingInfo->platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    constexpr uint32_t SCHEDULE_BALANCED = 1;
    constexpr uint32_t SCHEDULE_AUTO = 2;
    uint32_t selectedScheduleMode =
        (tilingInfo->bSize % aicNum) == 0U ? SCHEDULE_AUTO : SCHEDULE_BALANCED;
    tilingInfo->usedCoreNum =
        selectedScheduleMode == SCHEDULE_BALANCED ? aicNum : std::min(tilingInfo->bSize, aicNum);
    uint32_t requestedAivNum = std::min(aivNum, tilingInfo->usedCoreNum * 2U);
    uint32_t blockDim = ascendcPlatform.CalcTschBlockDim(requestedAivNum, aicNum, aivNum);
    context_->SetBlockDim(blockDim);

    constexpr uint32_t MM1_RES_ELEM_SIZE = 4;
    constexpr uint32_t DOUBLE_BUFFER = 2;
    constexpr uint32_t M_BASE_SIZE = 64;
    constexpr uint64_t S2_BASE_SIZE = MtpC8Workspace::S2_BASE_SIZE;
    uint64_t workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    if (mtp_) {
        workspaceSize += MtpC8Workspace::LiWorkspaceBytes(blockDim, tilingInfo->n1Size);
    } else {
        workspaceSize += M_BASE_SIZE * S2_BASE_SIZE * MM1_RES_ELEM_SIZE * DOUBLE_BUFFER * blockDim;
    }
    uint64_t scoreStride = ((static_cast<uint64_t>(tilingInfo->s2Size) + S2_BASE_SIZE - 1) / S2_BASE_SIZE) *
                           S2_BASE_SIZE;
    if (!mtp_) {
        workspaceSize += static_cast<uint64_t>(tilingInfo->bSize) * scoreStride * sizeof(float);
    }
    if (mtp_) {
        const uint64_t metadataBatch = tilingInfo->bSize;
        // Keep this order synchronized with MtpC8Workspace::{Pair0Offset,
        // Pair1Offset, ScoreOffset, ThresholdOffset, RouteCountOffset} in the kernel.
        workspaceSize += metadataBatch * MtpC8Workspace::PAIR_CAPACITY * sizeof(float) * 2U;
        workspaceSize += static_cast<uint64_t>(tilingInfo->tSize) * scoreStride * sizeof(float);
        workspaceSize += static_cast<uint64_t>(tilingInfo->tSize) * MtpC8Workspace::THRESHOLD_STRIDE * sizeof(float);
        workspaceSize += static_cast<uint64_t>(tilingInfo->tSize) * MtpC8Workspace::ROUTE_COUNT_STRIDE * sizeof(int32_t);
        workspaceSize += MtpC8Workspace::METADATA_FIELDS *
                         MtpC8Workspace::MetadataStride(metadataBatch) * sizeof(int32_t);
        workspaceSize += metadataBatch *
                         MtpC8Workspace::OffloadBitmapStride(tilingInfo->s2Size, tilingInfo->kvBlockSize) *
                         sizeof(uint32_t);
    }
    constexpr uint32_t PARTIAL_SLOTS_PER_CORE = 2;
    constexpr uint32_t PARTIAL_META_INTS_PER_CORE = 8;
    constexpr uint32_t TOPK_PAIR_ELEMS = DECODE_SPARSE_COUNT * 2;
    if (!mtp_) {
        workspaceSize +=
            static_cast<uint64_t>(blockDim) * PARTIAL_SLOTS_PER_CORE * TOPK_PAIR_ELEMS * sizeof(float);
        workspaceSize += static_cast<uint64_t>(blockDim) * PARTIAL_META_INTS_PER_CORE * sizeof(int32_t);
    }
    context_->GetWorkspaceSizes(1)[0] = workspaceSize;

    tilingData_.set_bSize(tilingInfo->bSize);
    tilingData_.set_tSize(tilingInfo->tSize);
    tilingData_.set_s2Size(tilingInfo->s2Size);
    tilingData_.set_blockSize(tilingInfo->blockSize);
    tilingData_.set_maxBlockNumPerBatch(tilingInfo->maxBlockNumPerBatch);
    tilingData_.set_poolSize(tilingInfo->poolSize);
    tilingData_.set_n1Size(tilingInfo->n1Size);
    tilingData_.set_cacheSlotsSize(tilingInfo->cacheSlotsSize);
    tilingData_.set_usedCoreNum(blockDim);
    tilingData_.set_scheduleMode(selectedScheduleMode);
    tilingData_.set_kvBlockSize(tilingInfo->kvBlockSize);
    tilingData_.set_nullBlock(tilingInfo->nullBlock);
    tilingData_.set_residentBlocks(tilingInfo->residentBlocks);
    tilingData_.set_hotBlocks(tilingInfo->hotBlocks);
    tilingData_.set_keyStride(tilingInfo->keyStride);
    tilingData_.set_scaleStride(tilingInfo->scaleStride);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    uint32_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint32_t>(tilingInfo->inputQType));
    context_->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}


ge::graphStatus TilingForHisparseFusedQuantLightningIndexerManage(gert::TilingContext *context)
{
    OPS_ERR_IF(context == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR("HisparseFusedQuantLightningIndexerManage", "Tiling context is null."),
               return ge::GRAPH_FAILED);
    HisparseFusedQuantLightningIndexerManageTilingInfo liInfo;
    HisparseFusedQuantLightningIndexerManageTiling liTiling(context, true);
    if (liTiling.ParseAndCheck(liInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return liTiling.DoTiling(&liInfo);
}

#endif

static ge::graphStatus TilingPrepareForHisparseFusedQuantLightningIndexerManage(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HisparseFusedQuantLightningIndexerManage)
    .Tiling(TilingForHisparseFusedQuantLightningIndexerManage)
    .TilingParse<HisparseFusedQuantLightningIndexerManageCompileInfo>(TilingPrepareForHisparseFusedQuantLightningIndexerManage);

} // namespace optiling
