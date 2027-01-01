// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <limits>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/hy4_kv_quant_sparse_flash_attention_tiling_data.h"
#include "../op_kernel/qsfa_a5_bsnd_kv_cache_policy.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context) {
    const auto* query = context->GetInputShape(0);
    const auto* kv = context->GetInputShape(1);
    const auto* indices = context->GetInputShape(2);
    const auto* sinks = context->GetInputShape(3);
    const auto* lengths = context->GetOptionalInputShape(4);
    const auto* draft = context->GetOptionalInputShape(5);
    const auto* table = context->GetOptionalInputShape(6);
    if (query == nullptr || kv == nullptr || indices == nullptr || sinks == nullptr || (draft && table)) {
        return ge::GRAPH_FAILED;
    }

    const auto& q = query->GetStorageShape();
    const auto& k = kv->GetStorageShape();
    const auto& ids = indices->GetStorageShape();
    const auto& sink = sinks->GetStorageShape();
    if (q.GetDimNum() != 4 || k.GetDimNum() != 4 || ids.GetDimNum() != 4 || sink.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const auto batch = q.GetDim(0);
    const auto sq = q.GetDim(1);
    const auto sk = k.GetDim(1);
    const auto heads = q.GetDim(2);
    const auto width = ids.GetDim(3);
    const bool supportedHeads = heads == 32 || (draft && (heads == 4 || heads == 8 || heads == 16)) ||
                                (!draft && heads == 64);
    if (!supportedHeads || q.GetDim(3) != 576 || k.GetDim(2) != 1 || sink.GetDim(0) != heads ||
        ids.GetDim(0) != batch || ids.GetDim(1) != sq || ids.GetDim(2) != 1) {
        return ge::GRAPH_FAILED;
    }

    if (sq <= 0 || sq > qsfa_a5_bsnd::MaxQueryRows || batch <= 0 || batch > qsfa_a5_bsnd::MaxDecodeRows / sq) {
        return ge::GRAPH_FAILED;
    }
    // DFly shares one paged history across requests. The 128 local slots per query
    // bound the number of selected IDs, not the request's query or local KV length.
    if (draft) {
        const auto& local = draft->GetStorageShape();
        if (lengths || batch > qsfa_a5_bsnd::MaxDecodeBatch ||
            k.GetDim(0) != 1 || sk < 1 || sk > INT32_MAX || k.GetDim(3) < 656 || k.GetDim(3) > INT32_MAX ||
            k.GetDim(3) % sizeof(uint32_t) || ids.GetDim(3) != 2048 + 128 ||
            local.GetDimNum() != 3 || local.GetDim(0) != batch || local.GetDim(1) != sq || local.GetDim(2) != 656) {
            return ge::GRAPH_FAILED;
        }
    }
    const bool dense = !draft && !table && k.GetDim(0) == batch && k.GetDim(3) == 656 &&
                       sk > 0 && sk <= std::numeric_limits<int32_t>::max();
    const bool original = dense && heads == 32 && width == 2048;
    const bool window = dense && heads == 64 && width == 512 && sk == 512;
    const bool validTable = table && table->GetStorageShape().GetDimNum() == 2 &&
                            table->GetStorageShape().GetDim(0) == batch;
    const bool paged = validTable && k.GetDim(3) == 656 && sk == 64 && heads == 32 &&
                       width > 2048 && width <= qsfa_a5_bsnd::MaxPagedIndexWidth &&
                       k.GetDim(0) > 0 && k.GetDim(0) <= INT32_MAX / 64 &&
                       table->GetStorageShape().GetDim(1) == 33;
    const bool rawPaged = validTable && !lengths && k.GetDim(3) == qsfa_a5_bsnd::RawCacheBytes &&
                          sk >= qsfa_a5_bsnd::PageUnit && sk <= qsfa_a5_bsnd::MaxPageSize &&
                          sk % qsfa_a5_bsnd::PageUnit == 0 && k.GetDim(0) > 0 && k.GetDim(0) <= INT32_MAX / sk &&
                          heads == 32 && width == 2048 && batch <= qsfa_a5_bsnd::MaxDecodeBatch &&
                          table->GetStorageShape().GetDim(1) > 0 &&
                          table->GetStorageShape().GetDim(1) <= qsfa_a5_bsnd::MaxTablePages;
    const auto* kvDesc = context->GetInputDesc(1);
    if (kvDesc == nullptr || kvDesc->GetDataType() != (rawPaged ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN)) {
        return ge::GRAPH_FAILED;
    }
    // Lengths distinguish compact Decode from Prefill even when both have the same S1.
    const bool prefill = original && lengths == nullptr && batch == 1;
    const bool decode = (original || window || paged) && lengths != nullptr &&
                        lengths->GetStorageShape().GetDimNum() == 1 &&
                        lengths->GetStorageShape().GetDim(0) == batch;
    if (!prefill && !decode && !draft && !rawPaged) {
        OP_LOGE(context->GetNodeName(), "Unsupported HY4 QSFA batch or sequence geometry.");
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const auto* scale = attrs == nullptr ? nullptr : attrs->GetFloat(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* data = context->GetTilingData<Hy4QsfaTilingData>();
    if (scale == nullptr || platformInfo == nullptr || workspace == nullptr || data == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t rows = static_cast<uint32_t>(batch * sq * (window ? 2 : 1));
    // Each MIX_AIC_1_2 work group needs one Cube core and two Vector cores.
    const uint32_t maximum = std::min({platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2U, rows});
    if (maximum == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t waves = (rows + maximum - 1) / maximum;
    const uint32_t cores = (rows + waves - 1) / waves;
    context->SetBlockDim(platform.CalcTschBlockDim(2 * cores, cores, 2 * cores));
    // Preserve the upstream DFly key (2); sliding windows use a separate key.
    context->SetTilingKey(draft ? 2 : rawPaged ? 4 : paged ? 3 : window ? 5 : decode ? 1 : 0);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + static_cast<uint64_t>(rows) * 64;
    if (prefill && qsfa_a5_bsnd::UseSharedDecodedKv(rows, static_cast<uint32_t>(sk))) {
        workspace[0] += (1 + static_cast<uint64_t>(sk)) * 576 * sizeof(uint16_t);
    }
    const int32_t columns = rawPaged ? static_cast<int32_t>(table->GetStorageShape().GetDim(1)) : (paged ? 33 : 0);
    const uint32_t pageSize = rawPaged ? static_cast<uint32_t>(sk) : qsfa_a5_bsnd::PageUnit;
    const uint32_t units = pageSize / qsfa_a5_bsnd::PageUnit;
    const uint32_t multiplier = units == 1 ? 0 : static_cast<uint32_t>(((1ULL << 32) + units - 1) / units);
    *data = {static_cast<int32_t>(batch), static_cast<int32_t>(sq),
             columns ? static_cast<int32_t>(columns * sk) : static_cast<int32_t>(sk), *scale,
             static_cast<int32_t>(k.GetDim(3)), static_cast<int32_t>(heads),
             columns ? static_cast<int32_t>(k.GetDim(0)) : 0, columns, pageSize, multiplier,
             static_cast<int32_t>(width)};
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Hy4KvQuantSparseFlashAttention).Tiling(Tiling);
}  // namespace optiling
