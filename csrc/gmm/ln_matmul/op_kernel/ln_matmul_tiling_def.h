// SPDX-License-Identifier: Apache-2.0
/*!
 * \file ln_matmul_tiling_def.h
 * \brief LNMatmul kernel 侧 TilingData 结构镜像(与 host 侧 ln_matmul_tiling.h 字段一致)
 */
#ifndef OPS_OP_KERNEL_LN_MATMUL_TILING_DEF_H_
#define OPS_OP_KERNEL_LN_MATMUL_TILING_DEF_H_
#include "kernel_tiling/kernel_tiling.h"

namespace optiling {

struct LNMatmulTilingData {
    uint32_t hasBias;
    uint32_t chunks;
    uint32_t chunkRows;
    uint32_t pad0;  // host TILING_DATA_FIELD_DEF_STRUCT 将 mmTiling 按 8 字节对齐
    TCubeTiling mmTiling;
    float invK;
};

}  // namespace optiling
#endif  // OPS_OP_KERNEL_LN_MATMUL_TILING_DEF_H_
