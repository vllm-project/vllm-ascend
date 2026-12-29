// SPDX-License-Identifier: Apache-2.0
/*!
 * \file ln_matmul_tiling.h
 * \brief LNMatmul TilingData 定义
 *
 * 向量侧逐行计算 LayerNorm 并写入用户 workspace [M, K] (xType),
 * cube 侧以该 workspace 为 A 操作数做 matmul -> y [M, N]。
 */
#ifndef OPS_OP_HOST_LN_MATMUL_TILING_H_
#define OPS_OP_HOST_LN_MATMUL_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(LNMatmulTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, hasBias);       // 是否带 bias
    TILING_DATA_FIELD_DEF(uint32_t, chunks);        // M 方向分块数(LN/MM 流水线)
    TILING_DATA_FIELD_DEF(uint32_t, chunkRows);     // 每 chunk 行数
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTiling);  // [M, N, K] 的 cube tiling
    TILING_DATA_FIELD_DEF(float, invK);             // 1/K, kernel 内做均值用(避免整数->float 强转)
    // 注: m/k/n 直接从 mmTiling 派生(m=mmTiling.M, k=mmTiling.Ka, n=mmTiling.N);
    //     transpose_weight 经 TilingKey 传递(不占 TilingData), kernel 侧作编译期模板参数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LNMatmul, LNMatmulTilingData)

struct LNMatmulCompileInfo {
    int64_t coreNum = 0;
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
};

}  // namespace optiling
#endif  // OPS_OP_HOST_LN_MATMUL_TILING_H_
