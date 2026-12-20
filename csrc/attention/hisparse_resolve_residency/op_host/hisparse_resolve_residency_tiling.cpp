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
constexpr size_t kTagsOutput = 0;
constexpr size_t kLruOutput = 1;
constexpr size_t kPhysicalOutput = 2;
constexpr size_t kResolvedOutput = 3;
constexpr size_t kErrorsOutput = 4;
constexpr size_t kAttentionOutput = 5;
constexpr size_t kSwapHostOutput = 7;
constexpr size_t kSwapDeviceOutput = 8;
constexpr size_t kSwapCountsOutput = 9;
constexpr size_t kMissMaskOutput = 10;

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
    OP_CHECK_IF(topk <= 0 || topk > hot || hot > static_cast<int64_t>(kResolverMaxHotSlots),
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

    const auto* sourceBlockSize = attrs->GetInt(kSourceBlockSizeAttr);
    const auto* residentBlockSize = attrs->GetInt(kResidentBlockSizeAttr);
    const auto* sourceStride = attrs->GetInt(kSourceStrideAttr);
    const auto* residentStride = attrs->GetInt(kResidentStrideAttr);
    OP_CHECK_IF(sourceBlockSize == nullptr || residentBlockSize == nullptr ||
                    sourceStride == nullptr || residentStride == nullptr,
                OP_LOGE(context->GetNodeName(), "required attributes are missing."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(source != nullptr && *sourceBlockSize <= 0,
                OP_LOGE(context->GetNodeName(), "invalid source block size."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(resident != nullptr && *residentBlockSize <= 0,
                OP_LOGE(context->GetNodeName(), "invalid resident block size."),
                return ge::GRAPH_FAILED);

    const auto* logicalStride = attrs->GetInt(kLogicalStrideAttr);
    const auto* hotTableStride = attrs->GetInt(kHotTableStrideAttr);
    const auto* attentionStride = attrs->GetInt(kAttentionStrideAttr);
    const auto* countsStride = attrs->GetInt(kCountsStrideAttr);
    const auto* byteMissMask = attrs->GetInt(kByteMissMaskAttr);
    OP_CHECK_IF(logicalStride == nullptr || hotTableStride == nullptr || attentionStride == nullptr ||
                    countsStride == nullptr || byteMissMask == nullptr,
                OP_LOGE(context->GetNodeName(), "required attributes are missing."),
                return ge::GRAPH_FAILED);
    const bool emitPlan = *byteMissMask == kRefillPlanMode;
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
        OP_CHECK_IF(!is_overlap_bitmap_width(topk, width),
                    OP_LOGE(context->GetNodeName(), "overlap requires a K + 8 bitmap plan."),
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

    uint64_t hashSize = arch22 ? resolver_arch22_hash_capacity(hot, *unionRows, ubBudget)
                               : resolver_hash_capacity(hot, *unionRows, ubBudget);
    // On arch22, pass the dynamic platform UB budget to the kernel via ubBytes so
    // the kernel slices its unified workBuffer without hardcoding chip UB size.
    const uint32_t ubBytes = static_cast<uint32_t>(arch22 ? ubBudget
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
    const bool compactMode = (*attentionCapacity != 0);
    constexpr int64_t kCoopChunk = static_cast<int64_t>(kResolverArch22VecChunk);
    constexpr int64_t kCoopBlock = static_cast<int64_t>(kResolverArch22FastBlockSize);
    constexpr int64_t kFp32Limit = static_cast<int64_t>(kResolverFp32ExactLimit);
    const bool coopBaseEligible = arch22 && aivNum >= kResolverArch22MinCoopCores &&
                                  topk >= kCoopChunk && (topk % kCoopChunk == 0) &&
                                  hot >= kCoopChunk && (hot % kCoopChunk == 0) &&
                                  hot <= static_cast<int64_t>(kResolverArch22CoopMaxHotSlots) &&
                                  *hostRows <= kFp32Limit &&
                                  source != nullptr && resident != nullptr &&
                                  srcCols > 0 && srcCols == resCols &&
                                  srcCols <= static_cast<int64_t>(INT32_MAX) / kCoopBlock &&
                                  *sourceBlockSize == kCoopBlock && *residentBlockSize == kCoopBlock &&
                                  *hotBlockSize == kCoopBlock && resNullBlk >= 0 && resNullBlk < kFp32Limit &&
                                  hasPhysical && hasResolved && hasErrors && hasAttention && hasSwapHost && !hasMissMask &&
                                  *attentionStride >= topk &&
                                  *attentionBlockStride >= kCoopBlock && *attentionBlockStride <= kFp32Limit &&
                                  (!compactMode || (*attentionCapacity > 0 && *attentionCapacity <= (1LL << 30)));
    auto coopWinCap = [&](uint64_t candidateHash) -> uint64_t {
        const uint64_t valsCols = resolver_arch22_values_bytes(static_cast<uint64_t>(hot), candidateHash) / 4ULL;
        return std::min<uint64_t>(candidateHash, valsCols) & ~7ULL;
    };
    auto coopHashEligible = [&](uint64_t candidateHash) -> bool {
        if (candidateHash < kResolverArch22CoopMinHashSize || candidateHash > kResolverArch22MaxHashSize) {
            return false;
        }
        if (coopWinCap(candidateHash) == 0ULL ||
            resolver_arch22_scratch_bytes(static_cast<uint64_t>(hot), candidateHash) > ubBudget) {
            return false;
        }
        const uint64_t coopExW = resolver_arch22_coop_extra_words(
            static_cast<uint64_t>(hot), static_cast<uint64_t>(*unionRows), candidateHash, ubBudget);
        const uint64_t minCoopExW = resolver_arch22_coop_min_extra_words(
            static_cast<uint64_t>(hot), static_cast<uint64_t>(*unionRows));
        return coopExW >= minCoopExW;
    };
    // Use one load target for both decisions. When considering growth,
    // round the union up to a full wide hash-build tile so that a partial
    // tile cannot consume the remaining headroom. When shrinking to fit UB,
    // use the exact bound to avoid unnecessarily losing the vector path.
    constexpr uint64_t kTargetLoadPercent = 92;
    const uint64_t maxKeys = static_cast<uint64_t>(*unionRows);
    bool coopEligible = false;
    if (coopBaseEligible) {
        const uint64_t preferred = std::max(hashSize, kResolverArch22CoopMinHashSize);
        constexpr uint64_t chunk = kResolverArch22HashBuildWideChunk;
        const uint64_t roundedKeys = ((maxKeys + chunk - 1) / chunk) * chunk;
        if (roundedKeys * 100 <= preferred * kTargetLoadPercent && coopHashEligible(preferred)) {
            hashSize = preferred;
            coopEligible = true;
        } else {
            // Search the full feasible interval, including sizes above the
            // initial power of two, to use the headroom available on this SoC.
            uint64_t lo = std::max(maxKeys + 1, kResolverArch22CoopMinHashSize);
            uint64_t hi = kResolverArch22MaxHashSize;
            if (coopHashEligible(lo)) {
                while (lo < hi) {
                    const uint64_t mid = (lo + hi + 1) / 2;
                    if (coopHashEligible(mid)) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                // Only reject a smaller table for exceeding the load target.
                // Falling back at equal capacity cannot reduce probing.
                if (lo >= hashSize || maxKeys * 100 <= lo * kTargetLoadPercent) {
                    hashSize = lo;
                    coopEligible = true;
                }
            }
        }
        if (coopEligible) {
            tiling.set_hashSize(hashSize);
        }
    }
    // Prefer a single-window page table when a power-of-2 hashSize fits both UB budgets
    // (e.g. MTP0 small hot with 1M cols=8192 upgrades 8192 -> 16384 to avoid 2-window DMA).
    if (coopEligible && static_cast<uint64_t>(p1ColsAligned) > coopWinCap(hashSize)) {
        uint64_t singleWinHash = hashSize;
        while (singleWinHash < kResolverArch22MaxHashSize &&
               static_cast<uint64_t>(p1ColsAligned) > coopWinCap(singleWinHash)) {
            singleWinHash <<= 1;
        }
        if (singleWinHash > hashSize &&
            static_cast<uint64_t>(p1ColsAligned) <= coopWinCap(singleWinHash) &&
            coopHashEligible(singleWinHash)) {
            hashSize = singleWinHash;
            tiling.set_hashSize(hashSize);
        }
    }
    uint32_t coopEnabled = 0;
    uint64_t coopGroupStrideBytes = 0;
    if (coopEligible) {
        const uint64_t sysWorkspaceBytes = static_cast<uint64_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
        const ResolverArch22CoopWsLayout wsLayout = resolver_arch22_coop_ws_layout(
            static_cast<uint64_t>(hot), hashSize, static_cast<uint64_t>(aivNum));
        coopGroupStrideBytes = wsLayout.stride_bytes;
        const uint64_t maxCoopGroups = std::min<uint64_t>(
            static_cast<uint64_t>(rows),
            static_cast<uint64_t>(aivNum) / kResolverArch22MinCoopCores);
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
        workspace[0] = static_cast<size_t>(sysWorkspaceBytes + maxCoopGroups * coopGroupStrideBytes);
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
