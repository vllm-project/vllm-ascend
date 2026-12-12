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
// compute_fp32 on a half-precision input: input fp16, compute fp32, output fp16.
// A row that fits UB keeps the one-pass whole-row kernel (keys 1/3), which reads
// the compute_fp32 flag and scales by a widened gamma in FP32. Longer rows fall
// back to the tiled kernel, whose arithmetic is FP32-widened already; keys 6/7
// exist only to give it the input dtype it must reload and round to.
constexpr uint32_t FP16_COMPUTE_FP32_TILED_KEY = 6;
constexpr uint32_t BF16_COMPUTE_FP32_TILED_KEY = 7;
constexpr uint32_t B16_PER_BLOCK = 16;
constexpr uint64_t RESERVED_UB_BYTES = 1024;
constexpr uint64_t BYTES_PER_COLUMN = 12;  // two T buffers and two fp32 buffers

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

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilon = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon);
    OP_CHECK_IF(*epsilon < 0.0f, OP_LOGE(context, "epsilon must be non-negative"), return ge::GRAPH_FAILED);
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
    const int64_t* computeFp32 = attrs->GetInt(4);
    OP_CHECK_NULL_WITH_CONTEXT(context, computeFp32);
    OP_CHECK_IF(*computeFp32 != 0 && *computeFp32 != 1,
                OP_LOGE(context, "compute_fp32 must be 0 or 1"), return ge::GRAPH_FAILED);
    // compute_fp32 runs FP32 arithmetic for a half-precision input and rounds
    // only the final y back, so it takes the FP32 route. It is rejected for an
    // FP32 input, where it would be a no-op that hides a caller bug.
    OP_CHECK_IF(*computeFp32 != 0 && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
                OP_LOGE(context, "compute_fp32=1 requires float16 or bfloat16 input"),
                return ge::GRAPH_FAILED);
    const bool accFp32 = *computeFp32 != 0;
    const bool fp32Arith = dtype == ge::DT_FLOAT || accFp32;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    const uint32_t num_col_aligned = (num_col + B16_PER_BLOCK - 1) / B16_PER_BLOCK * B16_PER_BLOCK;
    OP_CHECK_IF(dtype == ge::DT_FLOAT && num_col % 8 != 0,
                OP_LOGE(context, "float32 RMSNormCast requires hidden size divisible by 8"),
                return ge::GRAPH_FAILED);
    // Whole-row UB budget. compute_fp32 widens only the arithmetic of a
    // low-precision call: the x and gamma staging buffers stay sizeof(T) and the
    // kernel reuses the two FP32 scratch buffers it already allocates, so the
    // budget is the low-precision one. A float32 input needs no separate FP32
    // staging buffer either (the kernel views its x buffer as float in place), so
    // both dtypes cost the same 12 bytes per column and share the same ceiling.
    const bool rowFitsUb =
        static_cast<uint64_t>(num_col_aligned) * BYTES_PER_COLUMN <= ub_size - RESERVED_UB_BYTES;
    // A row that does not fit UB is only reachable through the tiled kernel,
    // which is FP32-arithmetic-only. Low-precision historical calls keep the
    // upstream rejection so their behaviour is unchanged.
    OP_CHECK_IF(!rowFitsUb && !fp32Arith,
                OP_LOGE(context, "last dimension is too large for the fused RMSNorm kernel"),
                return ge::GRAPH_FAILED);

    const uint32_t core_num = platform.GetCoreNumAiv();
    const uint32_t used_core_num = std::min(num_row, core_num);
    const uint32_t rows_per_core = (num_row + used_core_num - 1) / used_core_num;
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT,
                OP_LOGE(context, "x only supports float16, bfloat16 and float32"),
                return ge::GRAPH_FAILED);

    // Route selection. The arithmetic decides the kernel family, the shape decides
    // one pass or two:
    //   * float32 input       -> one-pass fast kernel when the row is tail-free and
    //                            small, otherwise the two-pass tiled kernel;
    //   * half + compute_fp32 -> the identical FP32 arithmetic, so it shares the
    //                            rule: a row that fits UB runs on the whole-row
    //                            kernel (keys 1/3) in one pass and only a row that
    //                            does not fit falls back to the tiled kernel
    //                            (keys 6/7);
    //   * half, historical    -> whole-row kernel keys 1/3 for any row that fits UB,
    //                            exactly as before the patch (Sqrt/Div rsqrt, no
    //                            FP32 widening).
    // `tiled=1` forces the two-pass kernel for A/B work; it is rejected without FP32
    // arithmetic because the tiled kernel widens every tile unconditionally.
    const bool tailFree = num_col % 64 == 0;
    const bool forceTiled = *tiledMode == 1;
    OP_CHECK_IF(forceTiled && !fp32Arith,
                OP_LOGE(context, "tiled=1 requires FP32 arithmetic (float32 input or compute_fp32=1)"),
                return ge::GRAPH_FAILED);
    bool useFast = false;
    bool useTiled = false;
    if (!fp32Arith) {
        useTiled = false;
    } else if (forceTiled) {
        useTiled = true;
    } else if (dtype == ge::DT_FLOAT) {
        useFast = rowFitsUb && tailFree && num_col <= 8192;
        useTiled = !useFast;
    } else {
        // FP32 arithmetic on a half-precision input: the tail-free whole-row kernel
        // when it fits UB, the tiled kernel otherwise. A row with a ReduceSumCustom
        // tail block is not used for FP32 arithmetic on either dtype -- the tiled
        // kernel's compensated reduction is the verified path there.
        useTiled = !(rowFitsUb && tailFree);
    }
    uint32_t tilingKey;
    if (useFast) {
        tilingKey = FP32_FAST_KEY;
    } else if (useTiled) {
        tilingKey = dtype == ge::DT_FLOAT ? FP32_TILED_KEY
                   : (dtype == ge::DT_FLOAT16 ? FP16_COMPUTE_FP32_TILED_KEY : BF16_COMPUTE_FP32_TILED_KEY);
    } else {
        tilingKey = dtype == ge::DT_FLOAT ? FP32_KEY
                   : (dtype == ge::DT_FLOAT16 ? FP16_KEY : BF16_KEY);
    }
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(used_core_num);

    RmsNormCastTilingData tiling;
    tiling.set_num_row(num_row);
    tiling.set_num_col(num_col);
    tiling.set_num_col_aligned(num_col_aligned);
    tiling.set_rows_per_core(rows_per_core);
    tiling.set_inv_num_col(1.0f / static_cast<float>(num_col));
    tiling.set_epsilon(*epsilon);
    tiling.set_rsqrt_mode(static_cast<int32_t>(*rsqrtMode));
    // Tiled-kernel tile size. Buffers per column: x_que (T), gamma_que (T),
    // y_que (T), and five tile-length FP32 scratch buffers (x32, sq, gamma32, tmp,
    // acc), i.e. 3*sizeof(T) + 20 bytes, plus two fixed 64-float reduction buffers
    // (256 B each). The 512-byte slack covers those two plus alignment. The 4096
    // cap keeps the per-row loop count low without making a tail tile wasteful.
    const uint64_t bytesPerTiledColumn = 3 * (dtype == ge::DT_FLOAT ? 4 : 2) + 20;
    uint64_t maxTile = (ub_size - RESERVED_UB_BYTES - 512) / bytesPerTiledColumn;
    maxTile = maxTile / B16_PER_BLOCK * B16_PER_BLOCK;
    // The accumulator is reduced with ReduceSumCustom, which works on 64-lane
    // repeats; keep the tile at least one full repeat.
    if (maxTile < 64) {
        maxTile = 64;
    }
    const uint32_t tileLength = useTiled
        ? static_cast<uint32_t>(std::min<uint64_t>(
              std::min<uint64_t>(num_col_aligned, maxTile), 4096))
        : num_col_aligned;
    tiling.set_tile_length(tileLength);
    // use_tiled mirrors the tiling-key decision for host-side introspection;
    // the kernel dispatches on the tiling key and never reads this field.
    tiling.set_use_tiled(useTiled ? 1 : 0);
    tiling.set_write_fp32(static_cast<int32_t>(*writeFp32));
    tiling.set_compute_fp32(static_cast<int32_t>(*computeFp32));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(RmsNormCast).Tiling(Tiling4RmsNormCast);
}  // namespace optiling
