// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_hc_combine_310(
    GM_ADDR residual, GM_ADDR block, GM_ADDR injection, GM_ADDR output)
{
    constexpr uint32_t WIDTH = 2048;
    constexpr uint32_t STREAMS = 4;
    const uint32_t row = GetBlockIdx();
    GlobalTensor<half> r, b, g, y;
    r.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual) + row * WIDTH, WIDTH);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(block) + (row / STREAMS) * WIDTH, WIDTH);
    g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(injection) + (row / STREAMS) * STREAMS, STREAMS);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output) + row * WIDTH, WIDTH);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 6 * WIDTH * sizeof(half));
    auto h = buffer.Get<half>();
    auto r32 = h[2 * WIDTH].ReinterpretCast<float>();
    auto b32 = h[4 * WIDTH].ReinterpretCast<float>();
    DataCopy(h, r, WIDTH);
    DataCopy(h[WIDTH], b, WIDTH);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const float gate = static_cast<float>(g.GetValue(row % STREAMS));
    PipeBarrier<PIPE_ALL>();
    Cast(r32, h, RoundMode::CAST_NONE, WIDTH);
    Cast(b32, h[WIDTH], RoundMode::CAST_NONE, WIDTH);
    PipeBarrier<PIPE_V>();
    Muls(b32, b32, gate, WIDTH);
    PipeBarrier<PIPE_V>();
    Add(r32, r32, b32, WIDTH);
    PipeBarrier<PIPE_V>();
    Cast(h, r32, RoundMode::CAST_NONE, WIDTH);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
    DataCopy(y, h, WIDTH);
}

namespace vllm_ascend {
void launch_qwen4_hc_combine_310(
    uint32_t blocks, void* stream, void* residual, void* block, void* injection, void* output)
{
    qwen4_hc_combine_310<<<blocks, nullptr, stream>>>(residual, block, injection, output);
}
}
