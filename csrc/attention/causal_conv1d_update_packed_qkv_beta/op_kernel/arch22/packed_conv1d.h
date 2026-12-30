// SPDX-License-Identifier: Apache-2.0
#pragma once

constexpr uint32_t UB_BYTES_CONV = 160u * 1024u;
constexpr int32_t kFloatScratch = 36 * 1024;  // BF16 element offset (72 KiB)
constexpr int32_t kBetaUbBase = 72 * 1024;    // 144 KiB

__aicore__ inline void ComputeConv1dSilu(
    LocalTensor<bfloat16_t> seq,
    LocalTensor<bfloat16_t> weight,
    LocalTensor<bfloat16_t> output,
    LocalTensor<float> scratch,
    int32_t width,
    int32_t len)
{
    LocalTensor<float> seqFp32 = scratch[CONV_WIDTH * width];
    LocalTensor<float> acc = seqFp32[(HIST_LEN + len) * width];
    LocalTensor<float> temp = acc[width];
    Cast(scratch, weight, RoundMode::CAST_NONE, CONV_WIDTH * width);
    Cast(seqFp32, seq, RoundMode::CAST_NONE, (HIST_LEN + len) * width);
    PipeBarrier<PIPE_V>();
    for (int32_t t = 0; t < len; ++t) {
        Mul(acc, seqFp32[t * width], scratch, width);
        PipeBarrier<PIPE_V>();
        for (int32_t tap = 1; tap < CONV_WIDTH; ++tap) {
            MulAddDst(acc, seqFp32[(t + tap) * width], scratch[tap * width], width);
            PipeBarrier<PIPE_V>();
        }
        Muls(temp, acc, -1.0f, width);
        PipeBarrier<PIPE_V>();
        Exp(temp, temp, width);
        PipeBarrier<PIPE_V>();
        Adds(temp, temp, 1.0f, width);
        PipeBarrier<PIPE_V>();
        Div(acc, acc, temp, width);
        PipeBarrier<PIPE_V>();
        Cast(output[t * width], acc, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
    }
}
