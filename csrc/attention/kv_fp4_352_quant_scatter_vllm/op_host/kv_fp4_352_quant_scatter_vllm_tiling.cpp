// Licensed under CANN Open Software License Agreement Version 2.0.
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/kv_fp4_layout.h"
#include "kv_fp4_352_quant_scatter_vllm_tiling.h"

namespace optiling {
namespace {
using namespace vllm_ascend::kv_fp4;

ge::graphStatus TileFp4Writer(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetInputShape(3) == nullptr || context->GetAttrs() == nullptr ||
        context->GetPlatformInfo() == nullptr || context->GetWorkspaceSizes(1) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &cache = context->GetInputShape(0)->GetStorageShape();
    const auto &latent = context->GetInputShape(1)->GetStorageShape();
    const auto *rope = context->GetOptionalInputShape(2);
    const auto &slots = context->GetInputShape(3)->GetStorageShape();
    if (cache.GetDimNum() != 4 || cache.GetDim(2) != 1 || cache.GetDim(0) <= 0 ||
        cache.GetDim(1) <= 0 || latent.GetDimNum() != 2 || latent.GetDim(1) != LATENT_WIDTH ||
        slots.GetDimNum() != 1 || slots.GetDim(0) != latent.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = latent.GetDim(0);
    const int64_t rowBytes = cache.GetDim(3);
    const bool hasRope = rowBytes == NOPE_ROW_BYTES + ROPE_WIDTH;
    if (hasRope) {
        if (rope == nullptr || rope->GetStorageShape().GetDimNum() != 2 ||
            rope->GetStorageShape().GetDim(0) != rows || rope->GetStorageShape().GetDim(1) != ROPE_WIDTH) {
            return ge::GRAPH_FAILED;
        }
    } else if (rowBytes != NOPE_ROW_BYTES || (rope != nullptr && rope->GetStorageShape().GetShapeSize() != 0)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blockSize = cache.GetDim(1);
    const int64_t blockBytes = blockSize * rowBytes;
    const auto *stride = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t blockStride = stride == nullptr || *stride == 0 ? blockBytes : *stride;
    if (blockStride < blockBytes || blockStride % 32 != 0 || rows <= 0) {
        return ge::GRAPH_FAILED;
    }
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cores = std::min<int64_t>(rows, platform.GetCoreNumAiv());
    if (cores <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rowsPerCore = (rows + cores - 1) / cores;
    context->SetBlockDim((rows + rowsPerCore - 1) / rowsPerCore);
    context->SetTilingKey(hasRope ? 1 : 0);
    context->GetWorkspaceSizes(1)[0] = 0;

    KvFp4352QuantScatterVllmTilingData data;
    data.set_inputRows(rows);
    data.set_rowsPerCore(rowsPerCore);
    data.set_cacheRows(cache.GetDim(0) * blockSize);
    data.set_blockSize(blockSize);
    data.set_blockStride(blockStride);
    auto *raw = context->GetRawTilingData();
    if (raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

struct Fp4WriterCompileInfo {};
ge::graphStatus ParseFp4Writer(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
} // namespace

IMPL_OP_OPTILING(KvFp4352QuantScatterVllm).Tiling(TileFp4Writer)
    .TilingParse<Fp4WriterCompileInfo>(ParseFp4Writer);
} // namespace optiling
