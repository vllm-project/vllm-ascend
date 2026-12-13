/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "types.h"

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

#include "lora_shrink_common.h"

#ifdef __DAV_C220_CUBE__
#define BGMV_SHRINK_CUBE_BODY(TYPE)                                                                                   \
    AscendC::TPipe pipe;                                                                                              \
    vllm_ascend::lora_shrink::LoRAShrinkCube<TYPE, false> op(&pipe);                                                  \
    op.Init(x, weight, indices, indicesSize, nullptr, 0u, y, batchSize, inputHiddenDim, maxLoRARank, numAdapters,     \
            nTile);                                                                                                   \
    op.Process();

#define SGMV_SHRINK_CUBE_BODY(TYPE)                                                                                   \
    AscendC::TPipe pipe;                                                                                              \
    vllm_ascend::lora_shrink::LoRAShrinkCube<TYPE, true> op(&pipe);                                                   \
    op.Init(x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, inputHiddenDim, maxLoRARank,   \
            numAdapters, nTile);                                                                                      \
    op.Process();
#else
#define BGMV_SHRINK_CUBE_BODY(TYPE)
#define SGMV_SHRINK_CUBE_BODY(TYPE)
#endif

#define BGMV_SHRINK_CUBE_DECLARE(TYPE)                                                                                \
    extern "C" __global__ __aicore__ void bgmv_shrink_cube_##TYPE(                                                    \
        __gm__ void* x, __gm__ void* weight, __gm__ void* indices, uint32_t indicesSize, __gm__ void* y,              \
        uint32_t batchSize, uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, uint32_t nTile)       \
    {                                                                                                                 \
        BGMV_SHRINK_CUBE_BODY(TYPE)                                                                                   \
    }

#define SGMV_SHRINK_CUBE_DECLARE(TYPE)                                                                                \
    extern "C" __global__ __aicore__ void sgmv_shrink_cube_##TYPE(                                                    \
        __gm__ void* x, __gm__ void* weight, __gm__ void* loraIndices, uint32_t loraIndicesSize,                      \
        __gm__ void* seqLen, uint32_t seqLenSize, __gm__ void* y,                                                     \
        uint32_t batchSize, uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, uint32_t nTile)       \
    {                                                                                                                 \
        SGMV_SHRINK_CUBE_BODY(TYPE)                                                                                   \
    }

BGMV_SHRINK_CUBE_DECLARE(half)
BGMV_SHRINK_CUBE_DECLARE(bfloat16_t)
SGMV_SHRINK_CUBE_DECLARE(half)
SGMV_SHRINK_CUBE_DECLARE(bfloat16_t)

namespace vllm_ascend {
namespace lora_shrink {

void launch_bgmv_shrink_cube(
    AscendType type, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize,
    void* y, uint32_t batchSize, uint32_t aicNum, uint32_t inputHiddenDim, uint32_t maxLoRARank,
    int64_t numAdapters, uint32_t nTile)
{
    if (type == AscendType::FP16) {
        bgmv_shrink_cube_half<<<aicNum, nullptr, stream>>>(
            x, weight, indices, indicesSize, y, batchSize, inputHiddenDim, maxLoRARank, numAdapters, nTile);
    } else if (type == AscendType::BF16) {
        bgmv_shrink_cube_bfloat16_t<<<aicNum, nullptr, stream>>>(
            x, weight, indices, indicesSize, y, batchSize, inputHiddenDim, maxLoRARank, numAdapters, nTile);
    }
}

void launch_sgmv_shrink_cube(
    AscendType type, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize,
    void* seqLen, uint32_t seqLenSize, void* y, uint32_t batchSize, uint32_t aicNum,
    uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, uint32_t nTile)
{
    if (type == AscendType::FP16) {
        sgmv_shrink_cube_half<<<aicNum, nullptr, stream>>>(
            x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, inputHiddenDim,
            maxLoRARank, numAdapters, nTile);
    } else if (type == AscendType::BF16) {
        sgmv_shrink_cube_bfloat16_t<<<aicNum, nullptr, stream>>>(
            x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, inputHiddenDim,
            maxLoRARank, numAdapters, nTile);
    }
}

}  // namespace lora_shrink
}  // namespace vllm_ascend

#endif
