// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "arch35/mxfp4_fwht_qkv_cube_cache_kernel_arch35.h"
#include "mxfp4_fwht_qkv_cube_cache_template_tiling_key.h"

template <int TILE_SIZE, int CACHE_MODE, bool WRITE_V_SCALE>
__global__ __aicore__ void mxfp4_fwht_qkv_cube_cache(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR qk_rotation_t,
                                                     GM_ADDR reciprocal, GM_ADDR v_scales, GM_ADDR slots,
                                                     GM_ADDR v_rotation_t,
                                                     GM_ADDR q_packed, GM_ADDR q_scales, GM_ADDR k_cache,
                                                     GM_ADDR v_cache, GM_ADDR k_scale_cache, GM_ADDR v_scale_cache,
                                                     GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(Mxfp4FwhtQkvCubeCacheTilingData);
  InitSocState();
  constexpr uint32_t rows = TILE_SIZE == MXFP4_TILE_32 ? TINY_TILE_ROWS : SMALL_TILE_ROWS << TILE_SIZE;
  GET_TILING_DATA_PTR_WITH_STRUCT(Mxfp4FwhtQkvCubeCacheTilingData, data, tiling);
  Mxfp4QkvPrepareKernel kernel;
  kernel.Init(
      {q, k, v, reciprocal, v_scales, slots, q_packed, q_scales, k_cache, v_cache, k_scale_cache, v_scale_cache},
      data->tokens, data->q_heads, data->kv_heads, data->page_stride_bytes, data->slot_capacity, data->flags,
      data->core_split, data->sparse_core_split);
  constexpr auto kind = static_cast<CacheLayout>(CACHE_MODE);
  kernel.Process<rows, kind, WRITE_V_SCALE>(qk_rotation_t, v_rotation_t, (data->flags & V_ROTATION_FLAG) != 0);
}
