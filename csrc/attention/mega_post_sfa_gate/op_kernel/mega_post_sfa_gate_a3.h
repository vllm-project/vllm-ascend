// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace DsaMegaPostGate {
using namespace AscendC;

// Arch22 uses UB vector instructions instead of the A5 register-resident VF.
// The DMA/packing pipeline is shared; only the arithmetic needs FP32 scratch.
class MegaPostSfaGateA3Compute {
 public:
  __aicore__ inline void Init(TPipe& pipe, uint32_t tileElements) {
    pipe.InitBuffer(scratchBuf, 3U * tileElements * sizeof(float));
    auto scratch = scratchBuf.Get<float>();
    attn = scratch;
    gate = scratch[tileElements];
    ones = scratch[2U * tileElements];
  }

  __aicore__ inline void Compute(LocalTensor<bfloat16_t> attnIn, LocalTensor<bfloat16_t> gateIn,
                                 LocalTensor<bfloat16_t> output, uint32_t count) {
    Cast(gate, gateIn, RoundMode::CAST_NONE, count);
    Duplicate(ones, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(gate, gate, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(gate, gate, count);
    PipeBarrier<PIPE_V>();
    Adds(gate, gate, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(gate, ones, gate, count);
    PipeBarrier<PIPE_V>();

    // Match flash_attention_gate: round sigmoid to BF16 before multiplying.
    Cast(output, gate, RoundMode::CAST_RINT, count);
    Cast(attn, attnIn, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Cast(gate, output, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Mul(attn, attn, gate, count);
    PipeBarrier<PIPE_V>();
    Cast(output, attn, RoundMode::CAST_RINT, count);
    // Scratch is shared by both DMA slots; finish reads before the next row.
    PipeBarrier<PIPE_V>();
  }

 private:
  TBuf<TPosition::VECCALC> scratchBuf;
  LocalTensor<float> attn, gate, ones;
};
}  // namespace DsaMegaPostGate
