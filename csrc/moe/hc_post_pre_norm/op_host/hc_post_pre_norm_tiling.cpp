/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "hc_post_pre_norm_tiling.h"
#include "error/ops_error.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/hc_post_pre_norm_config.h"

namespace optiling {

REGISTER_TILING_DATA_CLASS(HcPostPreNorm, HcPostPreNormTilingData)

namespace {

using HcPostPreNorm::kHcMult;
using HcPostPreNorm::kHiddenSize;

constexpr int64_t kMixCount = kHcMult * (kHcMult + 2);
constexpr int64_t kScaleCount = 3;

// RMSNormCast uses uint32_t for the flattened activation size and offsets.
constexpr int64_t kMaxTokens = std::numeric_limits<uint32_t>::max() / kHiddenSize;

enum InputIndex : std::size_t {
    kResidual = 0,
    kFfnHcFn,
    kFfnHcScale,
    kFfnHcBase,
    kAttnPre,
    kAttnOut,
    kAttnPost,
    kAttnComb,
    kFfnNormWeight,
};

bool HasShape(const gert::StorageShape *storage, std::initializer_list<int64_t> expected)
{
    if (storage == nullptr) {
        return false;
    }

    const auto &shape = storage->GetStorageShape();
    if (shape.GetDimNum() != expected.size()) {
        return false;
    }

    std::size_t axis = 0;
    for (const int64_t dim : expected) {
        if (shape.GetDim(axis++) != dim) {
            return false;
        }
    }
    return true;
}

bool CheckInputShapes(gert::TilingContext *context)
{
    const auto *residual = context->GetInputShape(kResidual);
    if (residual == nullptr || residual->GetStorageShape().GetDimNum() != 3) {
        return false;
    }

    const int64_t tokens = residual->GetStorageShape().GetDim(0);
    if (tokens <= 0 || tokens > kMaxTokens) {
        return false;
    }

    return HasShape(residual, {tokens, kHcMult, kHiddenSize}) &&
        HasShape(context->GetInputShape(kFfnHcFn), {kMixCount, kHcMult * kHiddenSize}) &&
        HasShape(context->GetInputShape(kFfnHcScale), {kScaleCount}) &&
        HasShape(context->GetInputShape(kFfnHcBase), {kMixCount}) &&
        HasShape(context->GetInputShape(kAttnPre), {tokens, kHcMult}) &&
        HasShape(context->GetInputShape(kAttnOut), {tokens, kHiddenSize}) &&
        HasShape(context->GetInputShape(kAttnPost), {tokens, kHcMult}) &&
        HasShape(context->GetInputShape(kAttnComb), {tokens, kHcMult, kHcMult}) &&
        HasShape(context->GetInputShape(kFfnNormWeight), {kHiddenSize});
}

constexpr int64_t kBlockBytes = 32;
constexpr int64_t kSquareSumSize = 16;
constexpr int64_t kVectorsPerCube = 2;
constexpr int64_t kOriginalMaxRows = 32;
constexpr int64_t kAlignedRoutes = kBlockBytes / sizeof(float);

constexpr int64_t kPrePostMaxBatch = 4;
constexpr int64_t kSinkhornMaxBatch = 64;

// Relative weights for comparing MPMD partitions, not hardware cycle counts.
constexpr int64_t kPrePostSetupCost = 32;
constexpr int64_t kPrePostRowCost = 8;
constexpr int64_t kPrePostReduceCost = 1;

constexpr int64_t kSinkhornSetupCost = 64;
constexpr int64_t kSinkhornRowCost = 12;
constexpr int64_t kSinkhornReduceCost = 2;
constexpr int64_t kSinkhornIterFixedCost = 16;
constexpr int64_t kSinkhornIterBlockCost = 4;

constexpr int64_t CeilDiv(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

constexpr int64_t RoundUp(int64_t x, int64_t align)
{
    return CeilDiv(x, align) * align;
}

void TileProjection(HcPostPreNormTilingData &data, int64_t tokens, int64_t cubes, int64_t ubBytes)
{
    constexpr int64_t kMaxRows = 256;
    constexpr int64_t kProjectionWidth = kHcMult * kHiddenSize;
    constexpr int64_t kLoopWidth = 1024;
    // Round M partitions up to a divisor so each group has the same number of K partitions.
    int64_t groups = std::min(cubes, CeilDiv(tokens, kMaxRows));
    while (cubes % groups != 0) {
        ++groups;
    }
    const int64_t rows = RoundUp(CeilDiv(tokens, groups), AscendC::BLOCK_CUBE);
    const int64_t splitK = RoundUp(CeilDiv(kProjectionWidth, cubes / groups), 256);
    const int64_t mL1 = std::min(kMaxRows, rows);
    data.set_k(kProjectionWidth);
    data.set_cubeBlockDimK(CeilDiv(kProjectionWidth, splitK));
    data.set_multCoreSplitMSize(rows);
    data.set_mL1Size(mL1);
    data.set_multCoreSplitKSize(splitK);
    data.set_kL1Size(std::min<int64_t>(128 * 256 / mL1, kLoopWidth) / 128 * 128);
    data.set_cvLoopKSize(kLoopWidth);
    data.set_cubeCoreNum(cubes);
    data.set_stage1MFactor(ubBytes / ((sizeof(uint16_t) + sizeof(float)) * 2 * kLoopWidth));
}

int64_t PrePostCores(int64_t tokens, int64_t vectors, int64_t parts, int64_t iterations, int64_t maxPrePostBatch,
    int64_t maxSinkhornBatch)
{
    const auto prePostCost = [=](int64_t rows) -> double {
        if (rows == 0) {
            return 0;
        }
        return kPrePostSetupCost + rows * (kPrePostRowCost + parts * kPrePostReduceCost);
    };

    const auto sinkhornCost = [=](int64_t rows) -> double {
        if (rows == 0) {
            return 0;
        }

        // The initial softmax and column normalization precede the remaining row/column iterations.
        const int64_t blocks = CeilDiv(rows, kAlignedRoutes);
        const double iterCost =
            static_cast<double>(iterations - 1) * (kSinkhornIterFixedCost + blocks * kSinkhornIterBlockCost);
        return kSinkhornSetupCost + rows * (kSinkhornRowCost + parts * kSinkhornReduceCost) + iterCost;
    };

    const double fullPrePostCost = prePostCost(maxPrePostBatch);
    const double fullSinkhornCost = sinkhornCost(maxSinkhornBatch);

    int64_t best = 1;
    double bestLatency = std::numeric_limits<double>::max();
    double bestImbalance = bestLatency;

    for (int64_t cores = 1; cores < vectors; ++cores) {
        const int64_t prePostRows = CeilDiv(tokens, cores);
        const int64_t sinkhornRows = CeilDiv(tokens, vectors - cores);

        const double prePost =
            (prePostRows / maxPrePostBatch) * fullPrePostCost + prePostCost(prePostRows % maxPrePostBatch);

        const double sinkhorn =
            (sinkhornRows / maxSinkhornBatch) * fullSinkhornCost + sinkhornCost(sinkhornRows % maxSinkhornBatch);

        const double latency = std::max(prePost, sinkhorn);
        const double imbalance = std::abs(prePost - sinkhorn);

        if (latency < bestLatency || (latency == bestLatency && imbalance < bestImbalance)) {
            bestLatency = latency;
            bestImbalance = imbalance;
            best = cores;
        }
    }

    return best;
}

bool TileCoefficients(HcPostPreNormTilingData &data, int64_t tokens, int64_t vectors, int64_t ubBytes)
{
    const bool original = tokens <= kOriginalMaxRows;
    const int64_t parts = data.get_cubeBlockDimK();
    const int64_t matrix = kHcMult * kHcMult;

    const auto prePostBytes = [=](int64_t n) -> int64_t {
        const int64_t vector = n * kAlignedRoutes * sizeof(float);
        const int64_t squares = n * kSquareSumSize * sizeof(float);
        const int64_t aligned = RoundUp(n, kAlignedRoutes);
        const int64_t broadcast = (aligned + n * kAlignedRoutes) * kBlockBytes;
        const int64_t masks = (n + 15) * kBlockBytes;
        const int64_t base = 2 * kBlockBytes;
        const int64_t extra = original ? ((2 * parts + 4) * kHcMult + 1) * vector : 0;

        return (4 * parts + 4) * vector + (2 * parts + 1) * squares + aligned * sizeof(float) + broadcast + masks +
            base + extra;
    };

    const auto sinkhornBytes = [=](int64_t n) -> int64_t {
        const int64_t aligned = RoundUp(n, kAlignedRoutes);
        const int64_t mixes = (2 * parts + 2) * n * matrix;
        const int64_t squares = (2 * parts + 1) * n * kSquareSumSize;
        const int64_t reductions = aligned * (1 + matrix + kHcMult);
        const int64_t broadcastAndMasks = (aligned + matrix + n + 15) * kBlockBytes;

        return (mixes + squares + reductions + matrix) * sizeof(float) + broadcastAndMasks;
    };

    // Determine UB limits before comparing full and partial batches for each AIV partition.
    int64_t maxPrePostBatch = original ? 1 : std::min(tokens, kPrePostMaxBatch);

    while (maxPrePostBatch > 0 && prePostBytes(maxPrePostBatch) > ubBytes) {
        --maxPrePostBatch;
    }

    if (maxPrePostBatch == 0) {
        return false;
    }

    int64_t maxSinkhornBatch = 0;
    if (!original) {
        maxSinkhornBatch = std::min(tokens, kSinkhornMaxBatch);

        while (maxSinkhornBatch > 0 && sinkhornBytes(maxSinkhornBatch) > ubBytes) {
            --maxSinkhornBatch;
        }

        if (maxSinkhornBatch == 0) {
            return false;
        }
    }

    const int64_t cores = original
        ? vectors
        : PrePostCores(tokens, vectors, parts, data.get_iterTimes(), maxPrePostBatch, maxSinkhornBatch);

    const int64_t rows = CeilDiv(tokens, cores);
    const int64_t used = CeilDiv(tokens, rows);
    const int64_t tail = tokens - (used - 1) * rows;
    data.set_secondUsedCoreNum(used);

    if (original) {
        data.set_rowOfFormerBlock(rows);
        data.set_rowLoopOfFormerBlock(rows);
        data.set_rowLoopOfTailBlock(tail);
        data.set_stage2RowFactor(1);
        data.set_tailRowFactorOfFormerBlock(1);
        data.set_tailRowFactorOfTailBlock(1);
        return true;
    }

    const int64_t batch = std::min(rows, maxPrePostBatch);
    data.set_prePostCoreNum(cores);
    data.set_prePostRowOfFormerBlock(rows);
    data.set_prePostRowLoopOfFormerBlock(CeilDiv(rows, batch));
    data.set_prePostRowLoopOfTailBlock(CeilDiv(tail, batch));
    data.set_prePostRowFactor(batch);
    data.set_prePostTailRowFactorOfFormerBlock((rows - 1) % batch + 1);
    data.set_prePostTailRowFactorOfTailBlock((tail - 1) % batch + 1);

    const int64_t sinkRows = CeilDiv(tokens, vectors - cores);
    const int64_t sinkUsed = CeilDiv(tokens, sinkRows);
    const int64_t sinkTail = tokens - (sinkUsed - 1) * sinkRows;
    const int64_t sinkBatch = std::min(sinkRows, maxSinkhornBatch);
    data.set_sinkhornUsedCoreNum(sinkUsed);
    data.set_sinkhornRowOfFormerBlock(sinkRows);
    data.set_sinkhornRowLoopOfFormerBlock(CeilDiv(sinkRows, sinkBatch));
    data.set_sinkhornRowLoopOfTailBlock(CeilDiv(sinkTail, sinkBatch));
    data.set_sinkhornRowFactor(sinkBatch);
    data.set_sinkhornTailRowFactorOfFormerBlock((sinkRows - 1) % sinkBatch + 1);
    data.set_sinkhornTailRowFactorOfTailBlock((sinkTail - 1) % sinkBatch + 1);
    return true;
}

ge::graphStatus TilingForHcPostPreNorm(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    OPS_ERR_IF(context->GetPlatformInfo() == nullptr,
        OPS_LOG_E(context->GetNodeName(), "HcPostPreNorm requires platform information"), return ge::GRAPH_FAILED);

    OPS_ERR_IF(!CheckInputShapes(context),
        OPS_LOG_E(context->GetNodeName(),
            "Invalid HcPostPreNorm input shapes; expected hc_mult=%ld, H=%ld, and matching token counts", kHcMult,
            kHiddenSize),
        return ge::GRAPH_FAILED);

    const auto *attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const auto *mult = attrs->GetAttrPointer<int64_t>(0);
    const auto *iters = attrs->GetAttrPointer<int64_t>(1);
    const auto *hcEps = attrs->GetAttrPointer<float>(2);
    const auto *normEps = attrs->GetAttrPointer<float>(3);
    const auto *inputEps = attrs->GetAttrPointer<float>(4);
    const auto validEps = [](const float *value) {
        return !value || (std::isfinite(*value) && *value >= 0);
    };
    OPS_ERR_IF((mult && *mult != kHcMult) || (iters && *iters < 1) || !validEps(hcEps) || !validEps(normEps) ||
            !validEps(inputEps),
        OPS_LOG_E(context->GetNodeName(), "Invalid HcPostPreNorm attributes"), return ge::GRAPH_FAILED);
    const auto *returnFp32 = attrs->GetAttrPointer<bool>(HcPostPreNorm::kReturnFp32AttrIndex);
    const bool writeFp32 = returnFp32 == nullptr || *returnFp32;
    const int64_t tokens = context->GetInputShape(kResidual)->GetStorageShape().GetDim(0);
    const auto *fp32Output = context->GetOutputShape(HcPostPreNorm::kFp32OutputIndex);
    const bool validOutput = writeFp32 ? HasShape(fp32Output, {tokens, kHiddenSize}) : HasShape(fp32Output, {0});
    OPS_ERR_IF(!validOutput, OPS_LOG_E(context->GetNodeName(), "Invalid y_fp32 shape for return_fp32"),
        return ge::GRAPH_FAILED);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cubes = platform.GetCoreNumAic();
    const int64_t vectors = kVectorsPerCube * cubes;
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    OPS_ERR_IF(cubes <= 0 || platform.GetCoreNumAiv() < vectors,
        OPS_LOG_E(context->GetNodeName(), "HcPostPreNorm requires two AIVs per AIC"), return ge::GRAPH_FAILED);

    HcPostPreNormTilingData data;
    data.set_bs(tokens);
    data.set_d(kHiddenSize);
    data.set_hcMix(kMixCount);
    data.set_hcMult(kHcMult);
    data.set_hcMultAlign(kAlignedRoutes);
    data.set_iterTimes(iters ? *iters : 20);
    data.set_hcEps(hcEps ? *hcEps : 1e-6f);
    data.set_normEps(normEps ? *normEps : 1e-6f);
    data.set_inputNormEps(inputEps ? *inputEps : 1e-6f);
    data.set_inputNormInvHidden(1.0f / kHiddenSize);
    TileProjection(data, tokens, cubes, ubBytes);
    OPS_ERR_IF(data.get_stage1MFactor() == 0 || !TileCoefficients(data, tokens, vectors, ubBytes),
        OPS_LOG_E(context->GetNodeName(), "Insufficient UB for HcPostPreNorm"), return ge::GRAPH_FAILED);

    // Both coefficient schedules can consume residuals from the row-fused path.
    const uint64_t rowUb = HcPostPreNorm::kRowUbBytes + (writeFp32 ? 2 * HcPostPreNorm::kFp32RowBytes : 0);
    const bool fuseNorm = ubBytes >= rowUb;

    // Whole rows go directly to RMSNorm in UB. Only the split-tile path needs mixedInput in GM.
    const int64_t parts = data.get_cubeBlockDimK();
    const int64_t casts = cubes * 2 * data.get_mL1Size() * data.get_cvLoopKSize() * sizeof(float);
    const int64_t products = RoundUp(parts * tokens * RoundUp(kMixCount, 128) * sizeof(float), 512);
    const int64_t squares = RoundUp(parts * RoundUp(tokens, 16) * kSquareSumSize * sizeof(float), 512);
    data.set_mixedInputOffset(casts + products + squares);
    const auto systemBytes = std::max<uint64_t>(16 * 1024 * 1024, platform.GetLibApiWorkSpaceSize());
    const int64_t mixedBytes = fuseNorm ? 0 : RoundUp(tokens * HcPostPreNorm::kBf16RowBytes, 512);
    context->GetWorkspaceSizes(1)[0] = data.get_mixedInputOffset() + mixedBytes + systemBytes;

    context->SetBlockDim(cubes);
    if (tokens > kOriginalMaxRows) {
        OPS_ERR_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
            OPS_LOG_E(context->GetNodeName(), "Failed to enable MPMD scheduling"), return ge::GRAPH_FAILED);
        if (fuseNorm) {
            context->SetTilingKey(
                writeFp32 ? HcPostPreNorm::kRowWithFp32TilingKey : HcPostPreNorm::kRowWithoutFp32TilingKey);
        } else {
            context->SetTilingKey(
                writeFp32 ? HcPostPreNorm::kMpmdWithFp32TilingKey : HcPostPreNorm::kMpmdWithoutFp32TilingKey);
        }
    } else if (fuseNorm) {
        context->SetTilingKey(
            writeFp32 ? HcPostPreNorm::kSmallRowWithFp32TilingKey : HcPostPreNorm::kSmallRowWithoutFp32TilingKey);
    } else {
        context->SetTilingKey(writeFp32 ? HcPostPreNorm::kWithFp32TilingKey : HcPostPreNorm::kWithoutFp32TilingKey);
    }
    auto *raw = context->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(HcPostPreNorm).Tiling(TilingForHcPostPreNorm);

}  // namespace optiling
