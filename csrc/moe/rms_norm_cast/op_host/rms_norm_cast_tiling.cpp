/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "rms_norm_cast_tiling.h"
#include "log/ops_log.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace optiling {
namespace {
constexpr uint32_t FP16_COMPACT_KEY = 1;
constexpr uint32_t FP16_DOUBLE_BUF_KEY = 2;
constexpr uint32_t BF16_COMPACT_KEY = 3;
constexpr uint32_t BF16_DOUBLE_BUF_KEY = 4;
constexpr uint32_t BF16_DOUBLE_BUF_CHUNKED_KEY = 5;

constexpr uint32_t B16_PER_BLOCK = 16;
constexpr uint64_t RESERVED_UB_BYTES = 1024;
constexpr uint64_t COMPACT_BYTES_PER_COLUMN = 12;  // two b16 and two fp32 buffers
constexpr uint64_t COMPACT_FAST_REDUCE_BYTES = 8192;  // 2048 floats for 1-pass BlockReduceSum

constexpr uint32_t DOUBLE_BUF_MAX_COL_FULL = 8192;
constexpr uint32_t DOUBLE_BUF_MAX_COL_CHUNKED = 8704;
constexpr uint32_t DOUBLE_BUF_CHUNK_WORK_ELEMS = 4096;
constexpr uint64_t DOUBLE_BUF_MAX_ROWS_PER_TILE = 8;
constexpr uint64_t DOUBLE_BUF_REDUCE_AND_MARGIN_BYTES = 6144;  // 4352 B reduce_buf + 1792 B margin
constexpr uint64_t DOUBLE_BUF_BYTES_PER_ROW_SLOT = 8;  // x(2) + y(2) + y_fp32(4)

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
    const uint64_t num_row_u64 = total / num_col;
    OP_CHECK_IF(num_row_u64 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "number of rows exceeds uint32_t limit"), return ge::GRAPH_FAILED);
    const uint32_t num_row = static_cast<uint32_t>(num_row_u64);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    const uint32_t num_col_aligned = (num_col + B16_PER_BLOCK - 1) / B16_PER_BLOCK * B16_PER_BLOCK;
    OP_CHECK_IF(ub_size <= RESERVED_UB_BYTES ||
                    static_cast<uint64_t>(num_col_aligned) * COMPACT_BYTES_PER_COLUMN >
                        ub_size - RESERVED_UB_BYTES,
                OP_LOGE(context, "last dimension is too large for the fused RMSNorm kernel"),
                return ge::GRAPH_FAILED);

    const uint32_t core_num = platform.GetCoreNumAiv();
    OP_CHECK_IF(core_num == 0, OP_LOGE(context, "no AIV cores available"), return ge::GRAPH_FAILED);
    const uint32_t used_core_num = std::min(num_row, core_num);
    const uint32_t base_rows_per_core = num_row / used_core_num;
    const uint32_t tail_rows = num_row % used_core_num;
    const uint32_t max_rows_on_core = base_rows_per_core + (tail_rows > 0 ? 1u : 0u);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilon_ptr = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon_ptr);
    const float epsilon = *epsilon_ptr;
    OP_CHECK_IF(!std::isfinite(epsilon) || epsilon < 0.0f,
                OP_LOGE(context, "epsilon must be finite and non-negative"), return ge::GRAPH_FAILED);

    const auto* input_desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_desc);
    const auto dtype = input_desc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
                OP_LOGE(context, "x only supports float16 and bfloat16"), return ge::GRAPH_FAILED);
    const bool is_bf16 = (dtype == ge::DT_BF16);

    uint32_t tiling_key = is_bf16 ? BF16_COMPACT_KEY : FP16_COMPACT_KEY;
    uint32_t rows_per_tile = 1u;

    // Route multi-row-per-core workloads to the double-buffered pipeline whenever UB allows;
    // keep single-row decode and very wide hidden sizes on the lightweight zero-TQue compact path.
    if (max_rows_on_core >= 2u) {
        const uint64_t gamma_bytes = static_cast<uint64_t>(num_col_aligned) * (is_bf16 ? 4ULL : 2ULL);
        const uint64_t per_row_slot = static_cast<uint64_t>(num_col_aligned) * DOUBLE_BUF_BYTES_PER_ROW_SLOT;
        const uint64_t full_fixed =
            gamma_bytes + static_cast<uint64_t>(num_col_aligned) * 4ULL + DOUBLE_BUF_REDUCE_AND_MARGIN_BYTES;
        const uint64_t chunk_fixed =
            gamma_bytes + static_cast<uint64_t>(DOUBLE_BUF_CHUNK_WORK_ELEMS) * 4ULL +
            DOUBLE_BUF_REDUCE_AND_MARGIN_BYTES;

        uint64_t chosen_fixed = 0;
        if (num_col_aligned <= DOUBLE_BUF_MAX_COL_FULL && ub_size > full_fixed &&
            (ub_size - full_fixed) >= 2ULL * per_row_slot) {
            tiling_key = is_bf16 ? BF16_DOUBLE_BUF_KEY : FP16_DOUBLE_BUF_KEY;
            chosen_fixed = full_fixed;
        } else if (is_bf16 && num_col_aligned > DOUBLE_BUF_CHUNK_WORK_ELEMS &&
                   num_col_aligned <= DOUBLE_BUF_MAX_COL_CHUNKED && ub_size > chunk_fixed &&
                   (ub_size - chunk_fixed) >= 2ULL * per_row_slot) {
            tiling_key = BF16_DOUBLE_BUF_CHUNKED_KEY;
            chosen_fixed = chunk_fixed;
        }

        if (chosen_fixed > 0) {
            uint64_t max_r = (ub_size - chosen_fixed) / (2ULL * per_row_slot);
            max_r = std::min(max_r, DOUBLE_BUF_MAX_ROWS_PER_TILE);
            max_r = std::min(max_r, static_cast<uint64_t>(max_rows_on_core));
            max_r = std::max<uint64_t>(max_r, 1ULL);
            // Keep at least two tiles per core so MTE2/V/MTE3 stages overlap.
            if (max_r == max_rows_on_core) {
                max_r = (max_rows_on_core + 1u) / 2u;
            }
            rows_per_tile = static_cast<uint32_t>(max_r);
        }
    }

    if (tiling_key == FP16_COMPACT_KEY || tiling_key == BF16_COMPACT_KEY) {
        // For Compact kernel: rows_per_tile=1 enables 8 KiB 1-pass BlockReduceSum scratch;
        // rows_per_tile=0 selects 1 KiB folded scratch to preserve full UB capacity up to max H.
        const uint64_t compact_base = static_cast<uint64_t>(num_col_aligned) * COMPACT_BYTES_PER_COLUMN;
        rows_per_tile = (ub_size >= compact_base + COMPACT_FAST_REDUCE_BYTES + RESERVED_UB_BYTES) ? 1u : 0u;
    }

    context->SetTilingKey(tiling_key);
    context->SetBlockDim(used_core_num);

    RmsNormCastTilingData tiling;
    tiling.set_num_row(num_row);
    tiling.set_num_col(num_col);
    tiling.set_num_col_aligned(num_col_aligned);
    tiling.set_base_rows_per_core(base_rows_per_core);
    tiling.set_tail_rows(tail_rows);
    tiling.set_rows_per_tile(rows_per_tile);
    tiling.set_inv_num_col(1.0f / static_cast<float>(num_col));
    tiling.set_epsilon(epsilon);
    auto* raw_tiling_data = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw_tiling_data);
    tiling.SaveToBuffer(raw_tiling_data->GetData(), raw_tiling_data->GetCapacity());
    raw_tiling_data->SetDataSize(tiling.GetDataSize());
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(RmsNormCast).Tiling(Tiling4RmsNormCast);
}  // namespace optiling
