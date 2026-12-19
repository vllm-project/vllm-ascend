// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ascend_moonep/kernels/types.h"
#include "moonep_combine_reduce.h"

__aicore__ inline void moonep_combine_weighted_kernel(
    GM_ADDR hidden, GM_ADDR weights, GM_ADDR dst, GM_ADDR output,
    const ascend_moonep::MoonEPCombineTilingData& tiling) {
    using namespace AscendC;
    constexpr uint32_t kUbBytes = 192 * 1024;
    const uint32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
    const uint32_t cores = get_block_num() * get_subblockdim();
    const uint32_t tokens = tiling.num_valid_tokens ? tiling.num_valid_tokens : tiling.num_tokens;
    const uint32_t per_core = (tokens + cores - 1) / cores;
    const uint32_t begin = core * per_core;
    const uint32_t end = begin + per_core < tokens ? begin + per_core : tokens;

    // Idle AIVs participate as well: all expert output shards must be published
    // before any reader issues a remote gather.
    PipeBarrier<PIPE_ALL>();
    aclshmemx_sync_vec_all();
    if (begin >= end) {
        return;
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kUbBytes);
    ascend_moonep::combine::WeightedReduction<false> reduction(
        storage.Get<uint8_t>(), kUbBytes, reinterpret_cast<__gm__ bfloat16_t*>(hidden), nullptr,
        reinterpret_cast<__gm__ int32_t*>(dst), reinterpret_cast<__gm__ float*>(weights),
        reinterpret_cast<__gm__ bfloat16_t*>(output), tiling.hidden, tiling.num_topk,
        tiling.rank, tiling.world_size, tiling.num_tokens * tiling.num_topk);
    reduction.Run(begin, end);
}
