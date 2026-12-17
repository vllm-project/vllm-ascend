// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu_tiling.h
 * \brief Tiling for the fused Matmul(gate_up) + SwiGLU op (Ascend 950 / dav-3510).
 *
 * Plain POD shared by host (op_host ..._tiling.cpp) and device (op_kernel).
 * The kernel hardcodes the base-tile geometry (BASE_M=BASE_N=256, BASE_K=64,
 * STEP_K=2, HALF=128) and derives all loop bounds / GM offsets from M,K,N and
 * the per-core slices at runtime. The host only emits M,K,N,singleCore* and a
 * blockDim matching the kernel's (mIter x nIter) grid partition.
 */

#ifndef MATMUL_SWIGLU_TILING_H_
#define MATMUL_SWIGLU_TILING_H_

#include <stdint.h>

struct MatmulSwigluTilingData {
    uint32_t M;
    uint32_t K;
    uint32_t N;            // weight row count (gate;up interleaved) = 2 * Y.width
    uint32_t singleCoreM;  // per-AIC M slice
    uint32_t singleCoreK;  // per-AIC K (== full K, K is not split)
    uint32_t singleCoreN;  // per-AIC N slice (multiple of 2*HALF=256)
};

static_assert(sizeof(MatmulSwigluTilingData) == 24, "MatmulSwiglu tiling must remain 24 bytes");

#endif  // MATMUL_SWIGLU_TILING_H_
