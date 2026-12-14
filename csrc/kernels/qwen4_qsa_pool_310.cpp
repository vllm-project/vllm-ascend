// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_qsa_pool_310(GM_ADDR history, GM_ADDR key, GM_ADDR output)
{
    constexpr uint32_t WIDTH = 128;
    GlobalTensor<half> h, k, y;
    h.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(history), 3 * WIDTH);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(key), WIDTH);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), WIDTH);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 4 * WIDTH * (sizeof(half) + sizeof(float)));
    auto values = buffer.Get<half>();
    auto acc = values[4 * WIDTH].ReinterpretCast<float>();
    DataCopy(values, h, 3 * WIDTH);
    DataCopy(values[3 * WIDTH], k, WIDTH);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(acc, values, RoundMode::CAST_NONE, 4 * WIDTH);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 1; row < 4; ++row) {
        Add(acc, acc, acc[row * WIDTH], WIDTH);
        PipeBarrier<PIPE_V>();
    }
    Muls(acc, acc, 0.25f, WIDTH);
    PipeBarrier<PIPE_V>();
    Cast(values, acc, RoundMode::CAST_NONE, WIDTH);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y, values, WIDTH);
}

namespace vllm_ascend {
void launch_qwen4_qsa_pool_310(void* stream, void* history, void* key, void* output)
{
    qwen4_qsa_pool_310<<<1, nullptr, stream>>>(history, key, output);
}
}
