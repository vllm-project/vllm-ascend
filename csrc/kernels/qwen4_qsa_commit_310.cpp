// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_qsa_commit_310(
    GM_ADDR position, GM_ADDR slot, GM_ADDR group_slot, GM_ADDR compressed,
    GM_ADDR key, GM_ADDR value, GM_ADDR groups, GM_ADDR key_cache, GM_ADDR value_cache,
    uint32_t cache_rows, uint32_t group_rows)
{
    const uint32_t row = GetBlockIdx();
    const bool is_group = row == 2;
    if (is_group && ((*reinterpret_cast<__gm__ int64_t*>(position)) & 3) != 3) {
        return;
    }
    const int64_t dst = *reinterpret_cast<__gm__ int64_t*>(is_group ? group_slot : slot);
    if (dst < 0 || dst >= (is_group ? group_rows : cache_rows)) {
        return;
    }
    const uint32_t width = is_group ? 128 : 256;
    auto src = is_group ? compressed : (row == 0 ? key : value);
    auto cache = is_group ? groups : (row == 0 ? key_cache : value_cache);
    GlobalTensor<half> x, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src), width);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cache) + dst * width, width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 256 * sizeof(half));
    auto local = buffer.Get<half>();
    DataCopy(local, x, width);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopy(y, local, width);
}

namespace vllm_ascend {
void launch_qwen4_qsa_commit_310(
    void* stream, void* position, void* slot, void* group_slot, void* compressed,
    void* key, void* value, void* groups, void* key_cache, void* value_cache,
    uint32_t cache_rows, uint32_t group_rows)
{
    qwen4_qsa_commit_310<<<3, nullptr, stream>>>(
        position, slot, group_slot, compressed, key, value, groups, key_cache, value_cache, cache_rows, group_rows);
}
}
