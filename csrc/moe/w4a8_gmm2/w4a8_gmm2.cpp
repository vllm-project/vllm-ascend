// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "kernel_operator.h"
#include "w4a8_gmm2.h"

using namespace AscendC;
using namespace vllm_ascend::w4a8;
namespace {
constexpr uint32_t TASK_ROWS = 8;  // 16 cube rows after high/low splitting.
constexpr uint32_t ROW_COUNT = ROW_MAP - 1;
template <HardEvent e>
__aicore__ inline void Fence() {
  SetFlag<e>(EVENT_ID0);
  WaitFlag<e>(EVENT_ID0);
}
template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR addr) {
  GlobalTensor<T> t;
  t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr));
  return t;
}

// One vector core writes a stable task list. The activation is already expert-major.
// [23:16] row count, [15:8] first row, [7:0] local expert. Empty experts have no tasks.
__aicore__ inline void Plan(GM_ADDR counts, GM_ADDR table, TPipe& pipe, uint32_t experts, uint32_t capacity) {
  TBuf<TPosition::VECCALC> block;
  constexpr uint32_t offset = MAX_EXPERTS * sizeof(int64_t);
  pipe.InitBuffer(block, offset + TABLE_WORDS * sizeof(uint32_t));
  auto hist = block.Get<int64_t>();
  auto jobs = block.GetWithOffset<uint32_t>(TABLE_WORDS, offset);
  DataCopy(hist, Global<int64_t>(counts), experts);
  Duplicate(jobs, static_cast<uint32_t>(0), TABLE_WORDS);
  Fence<HardEvent::V_S>();
  Fence<HardEvent::MTE2_S>();
  uint32_t tasks = 0, start = 0;
  for (uint32_t expert = 0; expert < experts; expert++) {
    int64_t count = hist.GetValue(expert);
    // Counts come from dispatch. Never let malformed counts index outside a buffer.
    if (count < 0 || count > capacity - start) {
      tasks = 0;
      start = 0;
      break;
    }
    while (count > 0) {
      uint32_t rows = count > TASK_ROWS ? TASK_ROWS : static_cast<uint32_t>(count);
      jobs.SetValue(1 + tasks++, expert | (start << 8) | (rows << 16));
      for (uint32_t j = 0; j < rows; j++) jobs.SetValue(ROW_MAP + start + j, expert);
      start += rows;
      count -= rows;
    }
  }
  jobs.SetValue(0, tasks);
  jobs.SetValue(ROW_COUNT, start);
  Fence<HardEvent::S_MTE3>();
  DataCopy(Global<uint32_t>(table), jobs, TABLE_WORDS);
}

// MSD decomposition: x = 16 * high + low + 8. The bias compensates for the 8.
__aicore__ inline void Split(GM_ADDR x, GM_ADDR packed, TPipe& p, uint32_t row, uint32_t k) {
  TBuf<TPosition::VECCALC> temp;
  p.InitBuffer(temp, 6 * k);
  auto a = temp.Get<int8_t>();
  auto v = temp.GetWithOffset<half>(k, k);
  auto low = temp.GetWithOffset<int8_t>(k, 3 * k);
  auto mask = temp.GetWithOffset<int16_t>(k / 2, 4 * k);
  auto out = temp.GetWithOffset<int8_t>(k, 5 * k);
  auto values = out.ReinterpretCast<int4b_t>();
  DataCopy(a, Global<int8_t>(x)[row * k], k);
  Duplicate(mask, static_cast<int16_t>(0x0f0f), k / 2);
  Fence<HardEvent::MTE2_V>();
  Cast(v, a, RoundMode::CAST_NONE, k);
  PipeBarrier<PIPE_V>();
  Muls(v, v, static_cast<half>(0.0625f), k);
  And(low.ReinterpretCast<int16_t>(), a.ReinterpretCast<int16_t>(), mask, k / 2);
  PipeBarrier<PIPE_V>();
  Cast(values, v, RoundMode::CAST_FLOOR, k);
  PipeBarrier<PIPE_V>();
  Cast(v, low, RoundMode::CAST_NONE, k);
  PipeBarrier<PIPE_V>();
  Adds(v, v, static_cast<half>(-8), k);
  PipeBarrier<PIPE_V>();
  Cast(values[k], v, RoundMode::CAST_NONE, k);
  Fence<HardEvent::V_MTE3>();
  DataCopy(Global<int8_t>(packed)[row * k], out, k);
}
}  // namespace

extern "C" __global__ __aicore__ void w4a8_gmm2_prepare(GM_ADDR counts, GM_ADDR table, GM_ADDR x, GM_ADDR packed,
                                                        uint32_t rows, uint32_t experts, uint32_t k) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  if (GetBlockIdx() == rows)
    Plan(counts, table, pipe, experts, rows);
  else
    Split(x, packed, pipe, GetBlockIdx(), k);
}

// Preserve the two FP16 dequantization roundings before the FP32 bias and token scale.
extern "C" __global__ __aicore__ void w4a8_gmm2_finish(GM_ADDR table, GM_ADDR partial, GM_ADDR bias, GM_ADDR sx,
                                                       GM_ADDR result, uint32_t n) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  auto jobs = Global<uint32_t>(table);
  uint32_t row = GetBlockIdx();
  TBuf<TPosition::VECCALC> temp;
  pipe.InitBuffer(temp, 4 * n * sizeof(float));
  auto pair = temp.Get<half>();
  auto out = pair.ReinterpretCast<bfloat16_t>();
  if (row >= jobs.GetValue(ROW_COUNT)) {
    Duplicate(pair, static_cast<half>(0), n);
    Fence<HardEvent::V_MTE3>();
    DataCopy(Global<bfloat16_t>(result)[row * n], out, n);
    return;
  }
  uint32_t expert = jobs.GetValue(ROW_MAP + row);
  float sc = Global<float>(sx).GetValue(row);
  auto v = temp.GetWithOffset<float>(2 * n, n * sizeof(float));
  auto b = temp.GetWithOffset<float>(n, 3 * n * sizeof(float));
  DataCopy(pair, Global<half>(partial)[2 * row * n], 2 * n);
  DataCopy(b, Global<float>(bias)[expert * n], n);
  Fence<HardEvent::MTE2_V>();
  Cast(v, pair, RoundMode::CAST_NONE, 2 * n);
  PipeBarrier<PIPE_V>();
  Muls(v, v, 16.0f, n);
  PipeBarrier<PIPE_V>();
  Add(v, v, v[n], n);
  PipeBarrier<PIPE_V>();
  Add(v, v, b, n);
  PipeBarrier<PIPE_V>();
  Muls(v, v, sc, n);
  PipeBarrier<PIPE_V>();
  Cast(out, v, RoundMode::CAST_RINT, n);
  Fence<HardEvent::V_MTE3>();
  DataCopy(Global<bfloat16_t>(result)[row * n], out, n);
}

namespace vllm_ascend::w4a8 {
void Launch(void* stream, uint8_t* x, uint8_t* weight, uint8_t* scale, uint8_t* bias, uint8_t* perToken,
            uint8_t* counts, uint8_t* table, uint8_t* packed, uint8_t* partial, uint8_t* output, uint32_t rows,
            uint32_t experts, uint32_t k, uint32_t n, uint32_t cubeCores) {
  w4a8_gmm2_prepare<<<rows + 1, nullptr, stream>>>(counts, table, x, packed, rows, experts, k);
  LaunchCube(stream, table, packed, weight, scale, partial, k, n, cubeCores);
  w4a8_gmm2_finish<<<rows, nullptr, stream>>>(table, partial, bias, perToken, output, n);
}
}  // namespace vllm_ascend::w4a8
