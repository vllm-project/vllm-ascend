// SPDX-License-Identifier: Apache-2.0
#include "hisparse_resolve_residency_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include "../op_kernel/resolver_scratch.h"

namespace optiling {
namespace {

// Input positions follow the registered def order.
constexpr size_t kLogicalInput = 0;
constexpr size_t kHotTableInput = 1;
constexpr size_t kRequestsInput = 2;
constexpr size_t kStatesInput = 3;
constexpr size_t kSourceInput = 4;
constexpr size_t kResidentInput = 5;
constexpr size_t kValidRowsInput = 6;
constexpr size_t kQueryStartLocInput = 7;
constexpr size_t kSeqLensInput = 8;
constexpr size_t kSlotMappingInput = 9;
constexpr size_t kTagsOutput = 0;
constexpr size_t kLruOutput = 1;
constexpr size_t kPhysicalOutput = 2;
constexpr size_t kResolvedOutput = 3;
constexpr size_t kErrorsOutput = 4;
constexpr size_t kAttentionOutput = 5;
constexpr size_t kCountsOutput = 6;
constexpr size_t kSwapHostOutput = 7;
constexpr size_t kSwapDeviceOutput = 8;
constexpr size_t kSwapCountsOutput = 9;
constexpr size_t kMissMaskOutput = 10;
constexpr size_t kStatsOutput = 11;
constexpr size_t kCachedTokensOutput = 12;

constexpr size_t kHostRowsAttr = 0;
constexpr size_t kHotBlockSizeAttr = 1;
constexpr size_t kSourceBlockSizeAttr = 2;
constexpr size_t kResidentBlockSizeAttr = 3;
constexpr size_t kResidentNullBlockAttr = 4;
constexpr size_t kAttentionBlockStrideAttr = 5;
constexpr size_t kMaxUnionRowsAttr = 6;
constexpr size_t kAttentionCapacityAttr = 7;
constexpr size_t kLogicalStrideAttr = 8;
constexpr size_t kSourceStrideAttr = 9;
constexpr size_t kResidentStrideAttr = 10;
constexpr size_t kHotTableStrideAttr = 11;
constexpr size_t kAttentionStrideAttr = 12;
constexpr size_t kCountsStrideAttr = 13;
constexpr size_t kByteMissMaskAttr = 14;
constexpr size_t kNumRequestsAttr = 15;
constexpr size_t kHotRowsAttr = 16;

constexpr int64_t kPlanMaxTopK = 2048;
constexpr int64_t kPlanSmallHotLimit = 16384;
constexpr int64_t kPlanMaxHotSlots = 32768;
constexpr int64_t kPlanMaxFallbackTokensPerBlock = 32768;
constexpr uint32_t kPlanTeamUbBytes = 216 * 1024;

bool hasTensor(const gert::StorageShape* tensor) {
    return tensor != nullptr && tensor->GetOriginShape().GetDimNum() != 0;
}

bool matchMatrix(const gert::StorageShape* tensor, int64_t rows, int64_t cols) {
    if (tensor == nullptr) return false;
    const auto& shape = tensor->GetOriginShape();
    return shape.GetDimNum() == 2 && shape.GetDim(0) == rows && shape.GetDim(1) == cols;
}

bool vectorAtLeast(const gert::StorageShape* tensor, int64_t count) {
    return tensor != nullptr && tensor->GetOriginShape().GetDimNum() == 1 &&
           tensor->GetOriginShape().GetDim(0) >= count;
}

bool matchTable(const gert::StorageShape* tensor, int64_t rows, int64_t stride, int64_t minColumns = 1) {
    if (tensor == nullptr) return false;
    const auto& shape = tensor->GetOriginShape();
    return shape.GetDimNum() == 2 && shape.GetDim(0) >= rows && shape.GetDim(1) >= minColumns &&
           shape.GetDim(1) <= stride;
}

ge::graphStatus TilePlan(gert::TilingContext* context,
                         HisparseResolveResidencyTilingData& tiling,
                         platform_ascendc::PlatformAscendC& ascendcPlatform,
                         uint64_t platformUbBytes,
                         bool arch22,
                         int64_t rows,
                         int64_t topk,
                         int64_t states,
                         int64_t capacity,
                         int64_t requests,
                         int64_t hotRows,
                         int64_t hostRows,
                         int64_t blockSize,
                         int64_t sourceBlockSize,
                         int64_t residentBlockSize,
                         int64_t residentNullBlock,
                         int64_t attentionBlockStride,
                         int64_t unionRows,
                         int64_t attentionCapacity,
                         int64_t logicalStride,
                         int64_t sourceStride,
                         int64_t residentStride,
                         int64_t hotTableStride,
                         int64_t attentionStride,
                         int64_t countsStride,
                         int64_t byteMissMask) {
    using namespace vllm_ascend::hisparse;
    const auto* name = context->GetNodeName();
    OP_CHECK_IF(arch22,
                OP_LOGE(name, "HiSparse fused multi-core planning is supported only on Ascend 950."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(topk <= 0 || topk > kPlanMaxTopK || capacity < topk || capacity > kPlanMaxHotSlots,
                OP_LOGE(name, "HiSparse fused plan requires 1 <= TopK <= 2048 and TopK <= Hot <= 32768."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(unionRows < topk || unionRows > capacity,
                OP_LOGE(name, "HiSparse fused plan requires TopK <= maxUnionRows <= Hot capacity."),
                return ge::GRAPH_FAILED);
    const auto* source = context->GetOptionalInputShape(kSourceInput);
    const auto* resident = context->GetOptionalInputShape(kResidentInput);
    const bool hasResident = hasTensor(resident);
    OP_CHECK_IF(blockSize <= 0 || blockSize > INT32_MAX || sourceBlockSize != blockSize ||
                    (hasResident ? (residentBlockSize != blockSize)
                                 : (residentBlockSize != 0 && residentBlockSize != blockSize)),
                OP_LOGE(name, "HiSparse fused plan requires matching positive int32 block sizes."),
                return ge::GRAPH_FAILED);
    const int64_t rowFactor =
        std::max<int64_t>(topk + (byteMissMask == kRefillPlanMode ? kOverlapBitmapSuffix : 0), 8);
    OP_CHECK_IF(rows < requests || rows > INT32_MAX / rowFactor || states < requests || states > INT32_MAX / capacity ||
                    logicalStride < topk || logicalStride > INT32_MAX || attentionStride < topk ||
                    attentionStride > INT32_MAX || sourceStride > INT32_MAX ||
                    (hasResident && residentStride > INT32_MAX) || hotTableStride > INT32_MAX,
                OP_LOGE(name, "Invalid request count, state count, or strides for HiSparse fused plan."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(hotRows < blockSize || hotRows > INT32_MAX || (hotRows % blockSize) != 0 ||
                    attentionBlockStride < blockSize || attentionBlockStride > INT32_MAX ||
                    (hotRows / blockSize - 1) * attentionBlockStride + (blockSize - 1) > INT32_MAX ||
                    attentionCapacity < 0 || attentionCapacity > INT32_MAX ||
                    (attentionCapacity > 0 &&
                     (hotRows / blockSize - 1) * attentionBlockStride + (blockSize - 1) >= attentionCapacity),
                OP_LOGE(name, "Invalid Hot or Attention geometry for HiSparse fused plan."),
                return ge::GRAPH_FAILED);

    const auto* hotTable = context->GetOptionalInputShape(kHotTableInput);
    const auto* queryStartLoc = context->GetOptionalInputShape(kQueryStartLocInput);
    const auto* stateIds = context->GetOptionalInputShape(kStatesInput);
    const auto* reqIds = context->GetOptionalInputShape(kRequestsInput);
    const auto* validRows = context->GetOptionalInputShape(kValidRowsInput);
    const int64_t hotPages = (capacity + blockSize - 1) / blockSize;
    OP_CHECK_IF(!matchTable(source, requests, sourceStride) ||
                    (hasResident && !matchTable(resident, states, residentStride)) ||
                    !matchTable(hotTable, requests, hotTableStride, hotPages) ||
                    !vectorAtLeast(queryStartLoc, requests + 1) ||
                    !vectorAtLeast(stateIds, requests) ||
                    !vectorAtLeast(reqIds, rows) ||
                    (hasTensor(validRows) && validRows->GetOriginShape().GetShapeSize() != 1),
                OP_LOGE(name, "Invalid page tables or request metadata for HiSparse fused plan."),
                return ge::GRAPH_FAILED);

    const auto* seqLens = context->GetOptionalInputShape(kSeqLensInput);
    const auto* slotMapping = context->GetOptionalInputShape(kSlotMappingInput);
    const auto* slotMappingDesc = context->GetOptionalInputDesc(kSlotMappingInput);
    const bool hasSeqLens = hasTensor(seqLens);
    const bool hasWrites = hasTensor(slotMapping);
    OP_CHECK_IF(hasSeqLens != hasWrites ||
                    (hasWrites &&
                     (!slotMappingDesc ||
                      (slotMappingDesc->GetDataType() != ge::DT_INT32 &&
                       slotMappingDesc->GetDataType() != ge::DT_INT64) ||
                      !vectorAtLeast(seqLens, requests) || !vectorAtLeast(slotMapping, rows))),
                OP_LOGE(name, "Current KV requires matching seq_lens and int32/int64 slot_mapping."),
                return ge::GRAPH_FAILED);

    const auto* cachedTokens = context->GetOutputShape(kCachedTokensOutput);
    const auto* physical = context->GetOutputShape(kPhysicalOutput);
    const auto* attention = context->GetOutputShape(kAttentionOutput);
    const auto* counts = context->GetOutputShape(kCountsOutput);
    const auto* missMask = context->GetOutputShape(kMissMaskOutput);
    const auto* swapHost = context->GetOutputShape(kSwapHostOutput);
    const auto* swapDevice = context->GetOutputShape(kSwapDeviceOutput);
    const auto* swapCounts = context->GetOutputShape(kSwapCountsOutput);
    const auto* stats = context->GetOutputShape(kStatsOutput);
    const auto* errors = context->GetOutputShape(kErrorsOutput);
    const auto* resolved = context->GetOutputShape(kResolvedOutput);

    OP_CHECK_IF(!matchMatrix(cachedTokens, states, capacity) || !matchMatrix(physical, rows, topk),
                OP_LOGE(name, "HiSparse fused plan requires matching cached_tokens and physical outputs."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(hasTensor(missMask),
                OP_LOGE(name, "HiSparse fused plan does not support miss_mask."),
                return ge::GRAPH_FAILED);
    if (hasTensor(counts)) {
        const auto& cShape = counts->GetOriginShape();
        const bool validCountsShape =
            (cShape.GetDimNum() == 1 && cShape.GetDim(0) >= rows) ||
            (cShape.GetDimNum() == 2 && cShape.GetDim(0) >= rows && cShape.GetDim(1) == 1);
        OP_CHECK_IF(!validCountsShape || countsStride <= 0 || countsStride > INT32_MAX,
                    OP_LOGE(name, "Invalid valid_counts geometry or stride for HiSparse fused plan."),
                    return ge::GRAPH_FAILED);
    }

    const bool hasAttention = hasTensor(attention);
    OP_CHECK_IF((attentionCapacity > 0 && !hasAttention) ||
                    (hasAttention && !matchMatrix(attention, rows, topk)),
                OP_LOGE(name, "Invalid attention output geometry for HiSparse fused plan."),
                return ge::GRAPH_FAILED);

    const bool hasSwapHost = hasTensor(swapHost);
    const bool hasSwapDevice = hasTensor(swapDevice);
    const bool hasSwapCounts = hasTensor(swapCounts);
    OP_CHECK_IF(hasSwapHost != hasSwapDevice || hasSwapHost != hasSwapCounts,
                OP_LOGE(name, "All three compact HiSparse swap outputs are required together."),
                return ge::GRAPH_FAILED);
    if (hasSwapHost) {
        OP_CHECK_IF(!matchMatrix(swapHost, rows, topk) || !matchMatrix(swapDevice, rows, topk) ||
                        !vectorAtLeast(swapCounts, rows),
                    OP_LOGE(name, "Invalid compact swap output geometry for HiSparse fused plan."),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(hasTensor(stats) && !vectorAtLeast(stats, 2),
                OP_LOGE(name, "Stats buffer must have at least two int64 elements."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(hasTensor(errors) && !matchMatrix(errors, rows, 8),
                OP_LOGE(name, "Errors buffer must have shape [rows, 8]."),
                return ge::GRAPH_FAILED);

    const bool overlap = byteMissMask == kRefillPlanMode;
    if (overlap) {
        OP_CHECK_IF(!hasAttention || attentionCapacity <= 0 || hostRows > INT32_MAX - 1 ||
                        !hasTensor(resolved) || resolved->GetOriginShape().GetDimNum() != 2 ||
                        resolved->GetOriginShape().GetDim(0) != rows ||
                        !is_overlap_bitmap_width(topk, resolved->GetOriginShape().GetDim(1)),
                    OP_LOGE(name, "C8 overlap requires compact attention and a [rows, TopK + 8] refill plan."),
                    return ge::GRAPH_FAILED);
    }

    const uint32_t cores = ascendcPlatform.GetCoreNumAiv();
    const int64_t team = (requests * 4 <= static_cast<int64_t>(cores)) ? 4 : 2;
    OP_CHECK_IF(requests > INT32_MAX / team || cores < static_cast<uint32_t>(team) ||
                    platformUbBytes < kPlanTeamUbBytes + kResolverDcacheReserveBytes ||
                    context->SetLocalMemorySize(kPlanTeamUbBytes) != ge::GRAPH_SUCCESS ||
                    context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS,
                OP_LOGE(name, "Insufficient AIV cores, UB budget, or schedule mode for HiSparse fused plan."),
                return ge::GRAPH_FAILED);

    const uint32_t blocks =
        static_cast<uint32_t>(std::min<int64_t>(requests, static_cast<int64_t>(cores) / team) * team);
    const int64_t capWords = (capacity + 31) / 32;
    const int64_t summaryStride = 16 + ((2 * capWords + 7) & ~int64_t{7});
    const int64_t lruBackupWords = capacity > kPlanSmallHotLimit ? requests * (((capacity + 15) / 16) * 8) : 0;
    const int64_t exchangeWords =
        requests * team * summaryStride + lruBackupWords +
        static_cast<int64_t>(blocks) * kPlanMaxFallbackTokensPerBlock;

    const uint64_t bs = static_cast<uint64_t>(blockSize);
    const bool isPow2 = (bs & (bs - 1ULL)) == 0ULL;
    uint64_t blockShift = 0;
    uint64_t divMul = 0;
    uint64_t divShift = 0;
    uint64_t blockModeKey = 0;
    if (bs == 128ULL) {
        blockShift = 7ULL;
        blockModeKey = 0ULL;
    } else if (isPow2) {
        blockShift = static_cast<uint64_t>(__builtin_ctzll(bs));
        blockModeKey = 1ULL;
    } else {
        const uint64_t log2d = 63ULL - static_cast<uint64_t>(__builtin_clzll(bs));
        divShift = 32ULL + log2d;
        divMul = ((1ULL << divShift) / bs) + 1ULL;
        blockModeKey = 2ULL;
    }
    const uint64_t tilingKey = 3ULL + blockModeKey + (capacity > kPlanSmallHotLimit ? 3ULL : 0ULL);

    auto* rawTiling = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(rawTiling == nullptr || workspace == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize(),
                OP_LOGE(name, "failed to query tiling or workspace."),
                return ge::GRAPH_FAILED);

    tiling.set_rows(rows);
    tiling.set_topk(topk);
    tiling.set_hotSlots(capacity);
    tiling.set_hostRows(hostRows);
    tiling.set_logicalStride(logicalStride);
    tiling.set_stateIndexCount(stateIds->GetOriginShape().GetDim(0));
    tiling.set_tagRows(states);
    tiling.set_sourceRows(source->GetOriginShape().GetDim(0));
    tiling.set_sourceColumns(source->GetOriginShape().GetDim(1));
    tiling.set_sourceStride(sourceStride);
    tiling.set_sourceBlockSize(blockSize);
    tiling.set_residentRows(hasResident ? resident->GetOriginShape().GetDim(0) : 0);
    tiling.set_residentColumns(hasResident ? resident->GetOriginShape().GetDim(1) : 0);
    tiling.set_residentStride(hasResident ? residentStride : 0);
    tiling.set_residentBlockSize(hasResident ? blockSize : 0);
    tiling.set_residentNullBlock(static_cast<uint64_t>(residentNullBlock));
    tiling.set_hotBlockSize(blockSize);
    tiling.set_hotTableStride(hotTableStride);
    tiling.set_attentionStride(attentionStride);
    tiling.set_attentionBlockStride(attentionBlockStride);
    tiling.set_countsStride(hasTensor(counts) ? countsStride : 1);
    tiling.set_maxUnionRows(unionRows);
    tiling.set_hashSize(0);
    tiling.set_attentionCapacity(attentionCapacity);
    tiling.set_byteMissMask(0);
    tiling.set_emitGatherPlan(0);
    tiling.set_ubBytes(kPlanTeamUbBytes);
    tiling.set_coopEnabled(0);
    tiling.set_usedCoreNum(blocks);
    tiling.set_coopGroupStrideBytes(0);
    tiling.set_numRequests(requests);
    tiling.set_hotRows(hotRows);
    tiling.set_coresPerRequest(team);
    tiling.set_planOverlap(overlap ? 1ULL : 0ULL);
    tiling.set_slots64((hasWrites && slotMappingDesc->GetDataType() == ge::DT_INT64) ? 1ULL : 0ULL);
    tiling.set_hasWrites(hasWrites ? 1ULL : 0ULL);
    tiling.set_blockShift(blockShift);
    tiling.set_divMul(divMul);
    tiling.set_divShift(divShift);

    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blocks);
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize() +
                   static_cast<size_t>(exchangeWords) * sizeof(int32_t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileResolve(gert::TilingContext* context,
                            HisparseResolveResidencyTilingData& tiling) {
    using namespace vllm_ascend::hisparse;
    const auto* logical = context->GetInputShape(kLogicalInput);
    const auto* tags = context->GetOutputShape(kTagsOutput);
    const auto* lru = context->GetOutputShape(kLruOutput);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_IF(logical == nullptr || tags == nullptr || lru == nullptr || attrs == nullptr,
                OP_LOGE(context->GetNodeName(), "failed to query shapes or attributes."),
                return ge::GRAPH_FAILED);

    const auto& logicalShape = logical->GetOriginShape();
    const auto& tagShape = tags->GetOriginShape();
    const auto& lruShape = lru->GetOriginShape();
    OP_CHECK_IF(logicalShape.GetDimNum() != 2 || tagShape.GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(),
                        "TopK, hot tags and block table must be two-dimensional."),
                return ge::GRAPH_FAILED);
    bool lruMatchesTags = tagShape.GetDimNum() == lruShape.GetDimNum();
    for (size_t dim = 0; lruMatchesTags && dim < tagShape.GetDimNum(); ++dim) {
        lruMatchesTags = tagShape.GetDim(dim) == lruShape.GetDim(dim);
    }
    OP_CHECK_IF(!lruMatchesTags,
                OP_LOGE(context->GetNodeName(), "LRU output geometry must match hot tags."),
                return ge::GRAPH_FAILED);

    const int64_t rows = logicalShape.GetDim(0);
    const int64_t topk = logicalShape.GetDim(1);
    const int64_t hot = tagShape.GetDim(1);
    OP_CHECK_IF(rows <= 0 || rows > INT32_MAX,
                OP_LOGE(context->GetNodeName(), "HiSparse TopK row count must fit int32."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(topk <= 0 || topk > hot || hot > 32768,
                OP_LOGE(context->GetNodeName(),
                        "HiSparse TopK must be non-empty and fit the hot cache."),
                return ge::GRAPH_FAILED);

    const auto* hostRows = attrs->GetInt(kHostRowsAttr);
    const auto* hotBlockSize = attrs->GetInt(kHotBlockSizeAttr);
    const auto* attentionBlockStride = attrs->GetInt(kAttentionBlockStrideAttr);
    const auto* unionRows = attrs->GetInt(kMaxUnionRowsAttr);
    const auto* attentionCapacity = attrs->GetInt(kAttentionCapacityAttr);
    OP_CHECK_IF(hostRows == nullptr || hotBlockSize == nullptr || attentionBlockStride == nullptr ||
                    unionRows == nullptr || attentionCapacity == nullptr,
                OP_LOGE(context->GetNodeName(), "required attributes are missing."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*unionRows <= 0 || *unionRows > hot,
                OP_LOGE(context->GetNodeName(), "maxUnionRows must fit the hot cache."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*hostRows <= 0 || *hostRows > INT32_MAX,
                OP_LOGE(context->GetNodeName(), "host row capacity must fit int32."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*hotBlockSize <= 0 || *attentionBlockStride < *hotBlockSize,
                OP_LOGE(context->GetNodeName(), "invalid hot/attention block strides."),
                return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr,
                OP_LOGE(context->GetNodeName(), "PlatformInfo is null."),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t platformUbBytes = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformUbBytes);
    // The arch22 def registers the same tiling for ascend910b/ascend910_93;
    // those builds dispatch the scalar-UB resolver instead of the A5 SIMT
    // kernel, so the UB budget and hash capacity follow the arch22 formulas.
    const auto socVersion = ascendcPlatform.GetSocVersion();
    const bool arch22 = socVersion == platform_ascendc::SocVersion::ASCEND910B ||
                        socVersion == platform_ascendc::SocVersion::ASCEND910_93;
    const auto* numRequests = attrs->GetInt(kNumRequestsAttr);
    const auto* hotRowsAttr = attrs->GetInt(kHotRowsAttr);
    const auto* sourceBlockSize = attrs->GetInt(kSourceBlockSizeAttr);
    const auto* residentBlockSize = attrs->GetInt(kResidentBlockSizeAttr);
    const auto* residentNullBlock = attrs->GetInt(kResidentNullBlockAttr);
    const auto* logicalStride = attrs->GetInt(kLogicalStrideAttr);
    const auto* sourceStride = attrs->GetInt(kSourceStrideAttr);
    const auto* residentStride = attrs->GetInt(kResidentStrideAttr);
    const auto* hotTableStride = attrs->GetInt(kHotTableStrideAttr);
    const auto* attentionStride = attrs->GetInt(kAttentionStrideAttr);
    const auto* countsStride = attrs->GetInt(kCountsStrideAttr);
    const auto* byteMissMask = attrs->GetInt(kByteMissMaskAttr);
    OP_CHECK_IF(numRequests == nullptr || hotRowsAttr == nullptr || sourceBlockSize == nullptr ||
                    residentBlockSize == nullptr || residentNullBlock == nullptr || logicalStride == nullptr ||
                    sourceStride == nullptr || residentStride == nullptr || hotTableStride == nullptr ||
                    attentionStride == nullptr || countsStride == nullptr || byteMissMask == nullptr,
                OP_LOGE(context->GetNodeName(), "required attributes are missing."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*numRequests < 0 || *numRequests > INT32_MAX,
                OP_LOGE(context->GetNodeName(), "numRequests must be a non-negative int32."),
                return ge::GRAPH_FAILED);
    if (*numRequests > 0) {
        return TilePlan(context, tiling, ascendcPlatform, platformUbBytes, arch22, rows, topk,
                        tagShape.GetDim(0), hot, *numRequests, *hotRowsAttr, *hostRows, *hotBlockSize,
                        *sourceBlockSize, *residentBlockSize, *residentNullBlock, *attentionBlockStride,
                        *unionRows, *attentionCapacity, *logicalStride, *sourceStride, *residentStride,
                        *hotTableStride, *attentionStride, *countsStride, *byteMissMask);
    }
    const uint64_t ubBudget = arch22 ? resolver_arch22_ub_budget(platformUbBytes)
                                     : resolver_simt_ub_budget(platformUbBytes);
    OP_CHECK_IF(ubBudget == 0,
                OP_LOGE(context->GetNodeName(), "platform UB does not cover the resolver reserve."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(arch22 ? resolver_arch22_scratch_bytes(hot, *unionRows + 1) > ubBudget
                       : resolver_scratch_bytes(hot, *unionRows + 1) > ubBudget,
                OP_LOGE(context->GetNodeName(),
                        "HiSparse scratch requirement exceeds the platform UB budget; "
                        "lower device_buffer_size or speculative tokens."),
                return ge::GRAPH_FAILED);

    const auto* states = context->GetOptionalInputShape(kStatesInput);
    const auto* source = context->GetOptionalInputShape(kSourceInput);
    const auto* resident = context->GetOptionalInputShape(kResidentInput);
    OP_CHECK_IF(states != nullptr && states->GetOriginShape().GetDimNum() != 1,
                OP_LOGE(context->GetNodeName(), "states must be one-dimensional."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(source != nullptr && source->GetOriginShape().GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "source must be two-dimensional."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(resident != nullptr && resident->GetOriginShape().GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "resident must be two-dimensional."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(source != nullptr && *sourceBlockSize <= 0,
                OP_LOGE(context->GetNodeName(), "invalid source block size."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(resident != nullptr && *residentBlockSize <= 0,
                OP_LOGE(context->GetNodeName(), "invalid resident block size."),
                return ge::GRAPH_FAILED);

    const bool emitPlan = *byteMissMask == kRefillPlanMode;
    bool gatherPlan = false;
    if (emitPlan) {
        // The overlap compaction reuses the union scratch for two TopK rows.
        OP_CHECK_IF(arch22 || *attentionCapacity <= 0 || topk > *unionRows,
                    OP_LOGE(context->GetNodeName(), "overlap requires A5 compact attention and union capacity >= TopK."),
                    return ge::GRAPH_FAILED);
        const auto* resolved = context->GetOutputShape(kResolvedOutput);
        OP_CHECK_IF(resolved == nullptr || resolved->GetOriginShape().GetDimNum() != 2 ||
                        resolved->GetOriginShape().GetDim(0) != rows,
                    OP_LOGE(context->GetNodeName(), "overlap plan must have one output row per TopK row."),
                    return ge::GRAPH_FAILED);
        const int64_t width = resolved->GetOriginShape().GetDim(1);
        gatherPlan = is_gather_plan_width(topk, width);
        OP_CHECK_IF(!gatherPlan && !is_overlap_bitmap_width(topk, width),
                    OP_LOGE(context->GetNodeName(), "invalid overlap or gather plan width."),
                    return ge::GRAPH_FAILED);
        const auto* table = context->GetInputShape(kHotTableInput);
        const auto requestCount = states ? states->GetOriginShape().GetDim(0) : tagShape.GetDim(0);
        OP_CHECK_IF(table == nullptr || table->GetOriginShape().GetDimNum() != 2 ||
                        table->GetOriginShape().GetDim(0) < requestCount ||
                        table->GetOriginShape().GetDim(1) < (hot - 1) / *hotBlockSize + 1 ||
                        *hotTableStride < table->GetOriginShape().GetDim(1) ||
                        *attentionBlockStride > INT32_MAX || *sourceBlockSize > INT32_MAX ||
                        *residentBlockSize > INT32_MAX,
                    OP_LOGE(context->GetNodeName(), "invalid overlap block table or stride."),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(*logicalStride <= 0 || *hotTableStride <= 0 ||
                    *attentionStride < topk || *countsStride <= 0,
                OP_LOGE(context->GetNodeName(), "invalid input or output strides."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(source != nullptr && *sourceStride < source->GetOriginShape().GetDim(1),
                OP_LOGE(context->GetNodeName(), "source row stride must cover its columns."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(resident != nullptr && *residentStride < resident->GetOriginShape().GetDim(1),
                OP_LOGE(context->GetNodeName(), "resident row stride must cover its columns."),
                return ge::GRAPH_FAILED);

    const auto* attention = context->GetOutputShape(kAttentionOutput);
    const auto* swapHost = context->GetOutputShape(kSwapHostOutput);
    const auto* swapDevice = context->GetOutputShape(kSwapDeviceOutput);
    const auto* swapCounts = context->GetOutputShape(kSwapCountsOutput);
    OP_CHECK_IF(*attentionCapacity < 0 || *attentionCapacity > INT32_MAX,
                OP_LOGE(context->GetNodeName(), "compact Attention capacity must fit int32."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*attentionCapacity > 0 && (attention == nullptr || attention->GetOriginShape().GetDimNum() == 0),
                OP_LOGE(context->GetNodeName(), "compact Attention requires an output tensor."),
                return ge::GRAPH_FAILED);
    const bool hasSwapHost = swapHost != nullptr && swapHost->GetOriginShape().GetDimNum() != 0;
    const bool hasSwapDevice = swapDevice != nullptr && swapDevice->GetOriginShape().GetDimNum() != 0;
    const bool hasSwapCounts = swapCounts != nullptr && swapCounts->GetOriginShape().GetDimNum() != 0;
    OP_CHECK_IF(hasSwapHost != hasSwapDevice || hasSwapHost != hasSwapCounts,
                OP_LOGE(context->GetNodeName(), "all compact swap outputs are required together."),
                return ge::GRAPH_FAILED);

    auto* rawTiling = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(rawTiling == nullptr || workspace == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize(),
                OP_LOGE(context->GetNodeName(), "failed to query tiling or workspace."),
                return ge::GRAPH_FAILED);

    const uint64_t hashSize = arch22 ? resolver_arch22_hash_capacity(hot, *unionRows, ubBudget)
                                     : resolver_hash_capacity(hot, *unionRows, ubBudget);
    const uint32_t ubBytes = static_cast<uint32_t>(arch22 ? resolver_arch22_scratch_bytes(hot, hashSize)
                                                          : resolver_scratch_bytes(hot, hashSize));
    if (!arch22) {
        // Only the SIMT kernel declares dynamic local memory; the arch22
        // kernel allocates its scratch through TPipe instead.
        OP_CHECK_IF(context->SetLocalMemorySize(ubBytes) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(),
                            "failed to declare SIMT local memory of %u bytes.", ubBytes),
                    return ge::GRAPH_FAILED);
    }
    tiling.set_rows(rows);
    tiling.set_topk(topk);
    tiling.set_hotSlots(hot);
    tiling.set_tagRows(tagShape.GetDim(0));
    tiling.set_stateIndexCount(states ? states->GetOriginShape().GetDim(0) : 0);
    tiling.set_sourceRows(source ? source->GetOriginShape().GetDim(0) : 0);
    tiling.set_sourceColumns(source ? source->GetOriginShape().GetDim(1) : 0);
    tiling.set_residentRows(resident ? resident->GetOriginShape().GetDim(0) : 0);
    tiling.set_residentColumns(resident ? resident->GetOriginShape().GetDim(1) : 0);
    tiling.set_hashSize(hashSize);
    tiling.set_ubBytes(ubBytes);

    tiling.set_hostRows(*hostRows);
    tiling.set_hotBlockSize(*hotBlockSize);
    tiling.set_sourceBlockSize(*sourceBlockSize);
    tiling.set_residentBlockSize(*residentBlockSize);
    tiling.set_residentNullBlock(*attrs->GetInt(kResidentNullBlockAttr));
    tiling.set_attentionBlockStride(*attentionBlockStride);
    tiling.set_maxUnionRows(*unionRows);
    tiling.set_attentionCapacity(*attentionCapacity);
    tiling.set_logicalStride(*logicalStride);
    tiling.set_sourceStride(*sourceStride);
    tiling.set_residentStride(*residentStride);
    tiling.set_hotTableStride(*hotTableStride);
    tiling.set_attentionStride(*attentionStride);
    tiling.set_countsStride(*countsStride);
    tiling.set_byteMissMask(emitPlan ? 0 : *byteMissMask);
    tiling.set_emitGatherPlan(gatherPlan);
    tiling.set_numRequests(0);
    tiling.set_hotRows(0);
    tiling.set_coresPerRequest(0);
    tiling.set_planOverlap(0);
    tiling.set_slots64(0);
    tiling.set_hasWrites(0);
    tiling.set_blockShift(0);
    tiling.set_divMul(0);
    tiling.set_divShift(0);

    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    const auto* physical = context->GetOutputShape(kPhysicalOutput);
    const auto* resolved = context->GetOutputShape(kResolvedOutput);
    const auto* errors = context->GetOutputShape(kErrorsOutput);
    const auto* missMask = context->GetOutputShape(kMissMaskOutput);
    const bool hasPhysical = physical != nullptr && physical->GetOriginShape().GetDimNum() != 0;
    const bool hasResolved = resolved != nullptr && resolved->GetOriginShape().GetDimNum() != 0;
    const bool hasErrors = errors != nullptr && errors->GetOriginShape().GetDimNum() != 0;
    const bool hasAttention = attention != nullptr && attention->GetOriginShape().GetDimNum() != 0;
    const bool hasMissMask = missMask != nullptr && missMask->GetOriginShape().GetDimNum() != 0;
    OP_CHECK_IF(emitPlan && hasMissMask,
                OP_LOGE(context->GetNodeName(), "a refill plan cannot be combined with a miss mask."),
                return ge::GRAPH_FAILED);
    const int64_t srcCols = source ? source->GetOriginShape().GetDim(1) : 0;
    const int64_t resCols = resident ? resident->GetOriginShape().GetDim(1) : 0;
    const int64_t p1ColsAligned = (srcCols + 7) & ~7LL;
    const int64_t resNullBlk = *attrs->GetInt(kResidentNullBlockAttr);
    const uint64_t valsBytes = resolver_arch22_values_bytes(static_cast<uint64_t>(hot), hashSize);
    const uint64_t legacyOrdW = resolver_arch22_order_words(static_cast<uint64_t>(hot));
    constexpr uint64_t kCoopMinOrderWords = 9ULL * 1024ULL;  // 9216 int32s: covers Step 1A/1B/2/3/4
    const uint64_t coopOrdW = std::max<uint64_t>(legacyOrdW, kCoopMinOrderWords);
    const uint64_t coopUsedB = resolver_arch22_align(hashSize * sizeof(int32_t)) + valsBytes +
                               coopOrdW * sizeof(int32_t) + 2ULL * kResolverArch22Tile * sizeof(int32_t) +
                               kResolverDescriptorBytes;
    const uint64_t safeBudget = 196608ULL - kResolverArch22ReserveBytes;
    const uint64_t coopExW = coopUsedB < safeBudget ? (((safeBudget - coopUsedB) & ~255ULL) / sizeof(int32_t)) : 0ULL;
    const uint64_t minCoopExW = std::max<uint64_t>(
        4224ULL, std::min<uint64_t>(static_cast<uint64_t>(hot), hashSize) / 2ULL);
    const bool compactMode = (*attentionCapacity != 0);
    // The cooperative path walks rows in 512-wide tiles whose last tile may be partial. A partial tile is
    // moved and written back as a whole number of 32-byte blocks, so topk only has to be a multiple of 8.
    const bool coopEligible = arch22 && aivNum >= 2 &&
                              rows <= 2 * static_cast<int64_t>(kResolverArch22Tile) &&
                              resolver_coop_topk(topk) && resolver_coop_hot(hot) &&
                              *hostRows <= (1LL << 24) &&
                              hashSize >= 8192 && hashSize <= 32768 &&
                              source != nullptr && resident != nullptr &&
                              srcCols > 0 && srcCols == resCols &&
                              srcCols <= static_cast<int64_t>(INT32_MAX) / 128 &&
                              p1ColsAligned <= static_cast<int64_t>(hashSize) &&
                              p1ColsAligned <= static_cast<int64_t>(valsBytes / 4) &&
                              *sourceBlockSize == 128 && *residentBlockSize == 128 &&
                              *hotBlockSize == 128 && resNullBlk >= 0 && resNullBlk < 16777216 &&
                              hasPhysical && hasResolved && hasErrors && hasAttention && hasSwapHost && !hasMissMask &&
                              *attentionStride >= topk &&
                              *attentionBlockStride >= 128 && *attentionBlockStride <= (1LL << 24) &&
                              (!compactMode || (*attentionCapacity > 0 && *attentionCapacity <= (1LL << 30))) &&
                              coopExW >= minCoopExW;
    uint32_t coopEnabled = 0;
    uint64_t coopGroupStrideBytes = 0;
    if (coopEligible) {
        auto align64 = [](uint64_t x) -> uint64_t { return (x + 63ULL) & ~63ULL; };
        constexpr uint64_t kSysWorkspaceBytes = 16ULL * 1024ULL * 1024ULL;
        const uint64_t wsKeysBytes = align64(hashSize * sizeof(int32_t));
        const uint64_t wsValuesBytes = align64(hashSize * sizeof(int16_t));
        const uint64_t wsOrderedBytes = align64(hashSize * sizeof(int16_t));
        const uint64_t wsBitmapBytes = align64(((static_cast<uint64_t>(hot) + 255ULL) / 256ULL) * 32ULL);
        const uint64_t wsP2HitsBytes = align64(static_cast<uint64_t>(hot) * sizeof(int32_t));
        const uint64_t wsP3EvictBytes = align64(static_cast<uint64_t>(hot) * sizeof(int16_t));
        const uint64_t wsP3HitsBytes = align64(static_cast<uint64_t>(hot) * sizeof(int16_t));
        const uint64_t wsMetaBytes = align64(256ULL + std::max<uint64_t>(static_cast<uint64_t>(aivNum), 64ULL) * 64ULL);
        coopGroupStrideBytes = wsKeysBytes + wsValuesBytes + wsOrderedBytes + wsBitmapBytes +
                               wsP2HitsBytes + wsP3EvictBytes + wsP3HitsBytes + wsMetaBytes;
        const uint64_t maxCoopGroups = std::min<uint64_t>(static_cast<uint64_t>(rows),
                                                          static_cast<uint64_t>(aivNum / 2));
        coopEnabled = 1;
        tiling.set_coopEnabled(coopEnabled);
        tiling.set_usedCoreNum(aivNum);
        tiling.set_coopGroupStrideBytes(coopGroupStrideBytes);
        tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
        rawTiling->SetDataSize(tiling.GetDataSize());
        context->SetTilingKey(1);
        context->SetBlockDim(aivNum);
        OP_CHECK_IF(context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "SetScheduleMode(1) failed."),
                    return ge::GRAPH_FAILED);
        workspace[0] = static_cast<size_t>(kSysWorkspaceBytes + maxCoopGroups * coopGroupStrideBytes);
        return ge::GRAPH_SUCCESS;
    }

    tiling.set_coopEnabled(0);
    tiling.set_usedCoreNum(static_cast<uint32_t>(rows));
    tiling.set_coopGroupStrideBytes(0);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    context->SetTilingKey(emitPlan ? 2 : 0);
    context->SetBlockDim(static_cast<uint32_t>(rows));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileHisparseResolveResidency(gert::TilingContext* context) {
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("HisparseResolveResidency", "TilingContext is null."),
                return ge::GRAPH_FAILED);
    HisparseResolveResidencyTilingData tiling;
    return TileResolve(context, tiling);
}

ge::graphStatus PrepareHisparseResolveResidency(gert::TilingParseContext*) {
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(HisparseResolveResidency)
    .Tiling(TileHisparseResolveResidency)
    .TilingParse<HisparseResolveResidencyCompileInfo>(PrepareHisparseResolveResidency);
}  // namespace optiling
