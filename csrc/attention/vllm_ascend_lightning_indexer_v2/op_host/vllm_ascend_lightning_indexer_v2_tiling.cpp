// SPDX-License-Identifier: Apache-2.0
#include "vllm_ascend_lightning_indexer_v2_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingLightningIndexerDcp(gert::TilingContext *ctx)
{
    auto *info = ctx->GetPlatformInfo();
    auto *raw = ctx->GetRawTilingData();
    auto *ws = ctx->GetWorkspaceSizes(1);
    const auto *attrs = ctx->GetAttrs();
    LIV2TilingData data;
    if (!info || !raw || !ws || !attrs || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    const auto *topk = attrs->GetInt(0);
    const auto *stride = attrs->GetInt(1);
    for (size_t i = 0; i < 7; ++i) {
        if (!ctx->GetInputShape(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto &q = ctx->GetInputShape(0)->GetStorageShape();
    const auto &k = ctx->GetInputShape(1)->GetStorageShape();
    const auto &w = ctx->GetInputShape(2)->GetStorageShape();
    const auto &cu = ctx->GetInputShape(3)->GetStorageShape();
    const auto &lens = ctx->GetInputShape(4)->GetStorageShape();
    const auto &table = ctx->GetInputShape(5)->GetStorageShape();
    const auto &visible = ctx->GetInputShape(6)->GetStorageShape();
    if (q.GetDimNum() != 3 || k.GetDimNum() != 4 || w.GetDimNum() != 2 || cu.GetDimNum() != 1 ||
        lens.GetDimNum() != 1 || table.GetDimNum() != 2 || visible.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t tokens = q.GetDim(0);
    const int64_t heads = q.GetDim(1);
    const int64_t block = k.GetDim(1);
    const int64_t batch = lens.GetDim(0);
    if (tokens < 1 || heads < 1 || heads > 64 || q.GetDim(2) != 128 || k.GetDim(2) != 1 || k.GetDim(3) != 128 ||
        block < 16 || block > 1024 || block % 16 || !stride || *stride < block * 128 ||
        !topk || *topk < 1 || *topk > 2048 || batch < 1 || cu.GetDim(0) != batch + 1 ||
        w.GetDim(0) != tokens || w.GetDim(1) != heads || visible.GetDim(0) != tokens ||
        table.GetDim(0) < batch || table.GetDim(1) < 1) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(info);
    const auto aic = platform.GetCoreNumAic();
    const auto aiv = platform.GetCoreNumAiv();
    const auto cores = platform.CalcTschBlockDim(aiv, aic, aiv);
    if (!cores) {
        return ge::GRAPH_FAILED;
    }
    data.set_bSize(batch);
    data.set_s1Size(tokens);
    data.set_topk(*topk);
    data.set_gSize(heads);
    data.set_blockSize(block);
    data.set_keyStride0(*stride);
    data.set_maxBlockNumPerBatch(table.GetDim(1));
    data.set_usedCoreNum(cores);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(0);
    // Match the double-buffered matmul, split-K top-k pairs and row descriptors in Init.
    constexpr size_t mmBytes = 2 * 512 * 512 * sizeof(float);
    constexpr size_t mergeBytes = 8 * 2 * (2 * 2048 * sizeof(float) + 16 * sizeof(int64_t));
    ws[0] = platform.GetLibApiWorkSpaceSize() + cores * (mmBytes + mergeBytes);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(VllmAscendLightningIndexerV2).Tiling(TilingLightningIndexerDcp);
} // namespace optiling
