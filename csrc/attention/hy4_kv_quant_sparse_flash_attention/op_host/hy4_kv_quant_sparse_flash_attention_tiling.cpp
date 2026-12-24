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
    if (query == nullptr || kv == nullptr || indices == nullptr || sinks == nullptr) {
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
    const bool supportedHeads = heads == 32 || (draft && (heads == 4 || heads == 8 || heads == 16));
    if (!supportedHeads || q.GetDim(3) != 576 || k.GetDim(2) != 1 || sink.GetDim(0) != heads ||
        ids.GetDim(0) != batch || ids.GetDim(1) != sq || ids.GetDim(2) != 1) {
        return ge::GRAPH_FAILED;
    }

    // DFly shares one paged history across requests and prepends a tile of local causal slots.
    if (draft) {
        const auto& local = draft->GetStorageShape();
        if (lengths || batch < 1 || sq < 1 || sq > 128 || batch > 768 / sq ||
            k.GetDim(0) != 1 || sk < 1 || sk > INT32_MAX || k.GetDim(3) < 656 || k.GetDim(3) > INT32_MAX ||
            k.GetDim(3) % sizeof(uint32_t) || ids.GetDim(3) != 2048 + 128 ||
            local.GetDimNum() != 3 || local.GetDim(0) != batch || local.GetDim(1) != sq || local.GetDim(2) != 656) {
            return ge::GRAPH_FAILED;
        }
    } else if (k.GetDim(0) != batch || k.GetDim(3) != 656 || ids.GetDim(3) != 2048) {
        return ge::GRAPH_FAILED;
    }
    const bool prefill = !draft && lengths == nullptr && batch == 1 && sq >= 512 && sq <= 8192 &&
                         sk >= 2048 && sk <= std::numeric_limits<int32_t>::max();
    const bool decode = lengths != nullptr && batch > 0 && batch <= 768 && sq == 1 && sk == 2048 &&
                        lengths->GetStorageShape().GetDimNum() == 1 &&
                        lengths->GetStorageShape().GetDim(0) == batch;
    if (!prefill && !decode && !draft) {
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
    const uint32_t rows = static_cast<uint32_t>(batch * sq);
    const uint32_t maximum = std::min({platform.GetCoreNumAic(), 32U, rows});
    if (maximum == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t waves = (rows + maximum - 1) / maximum;
    const uint32_t cores = (rows + waves - 1) / waves;
    context->SetBlockDim(platform.CalcTschBlockDim(2 * cores, cores, 2 * cores));
    context->SetTilingKey(draft ? 2 : (decode ? 1 : 0));
    workspace[0] = platform.GetLibApiWorkSpaceSize() + static_cast<uint64_t>(rows) * 64;
    if (prefill && qsfa_a5_bsnd::UseSharedDecodedKv(rows, static_cast<uint32_t>(sk))) {
        workspace[0] += (1 + static_cast<uint64_t>(sk)) * 576 * sizeof(uint16_t);
    }
    *data = {static_cast<int32_t>(batch), static_cast<int32_t>(sq), static_cast<int32_t>(sk), *scale,
             static_cast<int32_t>(k.GetDim(3)), static_cast<int32_t>(heads)};
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Hy4KvQuantSparseFlashAttention).Tiling(Tiling);
}  // namespace optiling
