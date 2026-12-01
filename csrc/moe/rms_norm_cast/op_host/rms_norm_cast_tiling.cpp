/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "rms_norm_cast_tiling.h"
#include "log/ops_log.h"
#include <algorithm>

namespace optiling {
namespace {
constexpr uint32_t FP16_KEY = 1;
constexpr uint32_t BF16_KEY = 3;
constexpr uint32_t FP32_KEY = 2;
constexpr uint32_t FP32_TILED_KEY = 4;
constexpr uint32_t FP32_FAST_KEY = 5;
constexpr uint32_t B16_PER_BLOCK = 16;
constexpr uint64_t RESERVED_UB_BYTES = 1024;
constexpr uint64_t BYTES_PER_COLUMN = 12;  // two b16 and two fp32 buffers
constexpr uint64_t BYTES_PER_COLUMN_FP32 = 16;  // four fp32 buffers

ge::graphStatus Tiling4RmsNormCast(gert::TilingContext* context)
{
    const auto* x_shape_ptr = context->GetInputShape(0);
    const auto* gamma_shape_ptr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape_ptr);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape_ptr);
    const gert::Shape& x_shape = x_shape_ptr->GetStorageShape();
    const gert::Shape& gamma_shape = gamma_shape_ptr->GetStorageShape();
    OP_CHECK_IF(x_shape.GetDimNum() < 1 || gamma_shape.GetDimNum() != 1,
                OP_LOGE(context, "x must have rank >= 1 and gamma must have rank 1"),
                return ge::GRAPH_FAILED);

    const uint32_t num_col = gamma_shape.GetShapeSize();
    OP_CHECK_IF(num_col == 0 || x_shape.GetDim(x_shape.GetDimNum() - 1) != num_col,
                OP_LOGE(context, "gamma must match the last dimension of x"),
                return ge::GRAPH_FAILED);
    const uint64_t total = x_shape.GetShapeSize();
    OP_CHECK_IF(total == 0 || total % num_col != 0,
                OP_LOGE(context, "x must be non-empty"), return ge::GRAPH_FAILED);
    const uint32_t num_row = total / num_col;
    const auto dtype = context->GetInputDesc(0)->GetDataType();

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    const uint32_t num_col_aligned = (num_col + B16_PER_BLOCK - 1) / B16_PER_BLOCK * B16_PER_BLOCK;
    OP_CHECK_IF(dtype == ge::DT_FLOAT && num_col % 8 != 0,
                OP_LOGE(context, "float32 RMSNormCast requires hidden size divisible by 8"),
                return ge::GRAPH_FAILED);
    const uint64_t bytesPerColumn =
        dtype == ge::DT_FLOAT ? BYTES_PER_COLUMN_FP32 : BYTES_PER_COLUMN;
    const bool tiledRequired = dtype == ge::DT_FLOAT &&
        (static_cast<uint64_t>(num_col_aligned) * bytesPerColumn > ub_size - RESERVED_UB_BYTES);
    OP_CHECK_IF(!tiledRequired &&
                static_cast<uint64_t>(num_col_aligned) * bytesPerColumn > ub_size - RESERVED_UB_BYTES,
                OP_LOGE(context, "last dimension is too large for the fused RMSNorm kernel"),
                return ge::GRAPH_FAILED);

    const uint32_t core_num = platform.GetCoreNumAiv();
    const uint32_t used_core_num = std::min(num_row, core_num);
    const uint32_t rows_per_core = (num_row + used_core_num - 1) / used_core_num;
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilon = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon);
    OP_CHECK_IF(*epsilon < 0.0f, OP_LOGE(context, "epsilon must be non-negative"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT,
                OP_LOGE(context, "x only supports float16, bfloat16 and float32"),
                return ge::GRAPH_FAILED);
    const int64_t* rsqrtMode = attrs->GetInt(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rsqrtMode);
    OP_CHECK_IF(*rsqrtMode != 0 && *rsqrtMode != 1,
                OP_LOGE(context, "rsqrt_mode must be 0 or 1"), return ge::GRAPH_FAILED);
    const int64_t* tiledMode = attrs->GetInt(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiledMode);
    OP_CHECK_IF(*tiledMode != 0 && *tiledMode != 1,
                OP_LOGE(context, "tiled must be 0 or 1"), return ge::GRAPH_FAILED);
    const int64_t* writeFp32 = attrs->GetInt(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, writeFp32);
    OP_CHECK_IF(*writeFp32 != 0 && *writeFp32 != 1,
                OP_LOGE(context, "write_y_fp32 must be 0 or 1"), return ge::GRAPH_FAILED);
    // FP32 whole-row fast path is valid when ReduceSumCustom has no tail block
    // and the row fits in UB. (An earlier evaluation routed every FP32 call
    // to the two-pass tiled kernel; the whole-row path was later restored for
    // the tail-block-free shapes above.) Other FP32 shapes keep the verified
    // two-pass path.
    const bool useFast = dtype == ge::DT_FLOAT && num_col % 64 == 0 &&
        num_col <= 8192 &&
        static_cast<uint64_t>(num_col_aligned) * BYTES_PER_COLUMN_FP32 <=
            ub_size - RESERVED_UB_BYTES;
    const bool useTiled = dtype == ge::DT_FLOAT && !useFast;
    context->SetTilingKey(useFast ? FP32_FAST_KEY
                              : (useTiled ? FP32_TILED_KEY
                              : (dtype == ge::DT_FLOAT16 ? FP16_KEY : BF16_KEY)));
    context->SetBlockDim(used_core_num);

    RmsNormCastTilingData tiling;
    tiling.set_num_row(num_row);
    tiling.set_num_col(num_col);
    tiling.set_num_col_aligned(num_col_aligned);
    tiling.set_rows_per_core(rows_per_core);
    tiling.set_inv_num_col(1.0f / static_cast<float>(num_col));
    tiling.set_epsilon(*epsilon);
    tiling.set_rsqrt_mode(static_cast<int32_t>(*rsqrtMode));
    constexpr uint64_t bytesPerTiledColumn = 28;  // 3xT + 4xFP32 for FP32
    uint64_t maxTile = (ub_size - RESERVED_UB_BYTES - 256) / bytesPerTiledColumn;
    maxTile = maxTile / B16_PER_BLOCK * B16_PER_BLOCK;
    const uint32_t tileLength = useTiled
        ? static_cast<uint32_t>(std::min<uint64_t>(
              std::min<uint64_t>(num_col_aligned, maxTile), 4096))
        : num_col_aligned;
    tiling.set_tile_length(tileLength);
    // use_tiled mirrors the tiling-key decision for host-side introspection;
    // the kernel dispatches on the tiling key and never reads this field.
    tiling.set_use_tiled(useTiled ? 1 : 0);
    tiling.set_write_fp32(static_cast<int32_t>(*writeFp32));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(RmsNormCast).Tiling(Tiling4RmsNormCast);
}  // namespace optiling
