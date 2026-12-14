// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_qsa_rope_310(
    GM_ADDR input, GM_ADDR cos, GM_ADDR sin, GM_ADDR output, uint32_t width, uint32_t heads)
{
    constexpr uint32_t ROTARY_HALF = 32;
    const uint32_t row = GetBlockIdx();
    const uint32_t token = row / heads;
    GlobalTensor<half> x, c, s, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(input) + row * width, width);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cos) + token * ROTARY_HALF, ROTARY_HALF);
    s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sin) + token * ROTARY_HALF, ROTARY_HALF);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output) + row * width, width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, (256 + 6 * ROTARY_HALF) * sizeof(half));
    auto h = buffer.Get<half>();
    DataCopy(h, x, width);
    DataCopy(h[256], c, ROTARY_HALF);
    DataCopy(h[288], s, ROTARY_HALF);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(h[320], h, h[256], ROTARY_HALF);
    Mul(h[352], h[32], h[288], ROTARY_HALF);
    Mul(h[384], h[32], h[256], ROTARY_HALF);
    Mul(h[416], h, h[288], ROTARY_HALF);
    PipeBarrier<PIPE_V>();
    Sub(h, h[320], h[352], ROTARY_HALF);
    Add(h[32], h[384], h[416], ROTARY_HALF);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y, h, width);
}

namespace vllm_ascend {
void launch_qwen4_qsa_rope_310(
    uint32_t blocks, void* stream, void* input, void* cos, void* sin, void* output, uint32_t width, uint32_t heads)
{
    qwen4_qsa_rope_310<<<blocks, nullptr, stream>>>(input, cos, sin, output, width, heads);
}
}
