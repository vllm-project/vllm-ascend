// SPDX-License-Identifier: Apache-2.0
// Packed Huginn-0125 QKV projection for C220 proposal and verifier graphs.

#include "loopmax_streamed_projection.h"

namespace {
constexpr int kOutput = 15840;
constexpr int kTile = 880;
}  // namespace

extern "C" __global__ __aicore__ void huginn_loopmax_qkv_16_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    huginn::streamed_projection<16, kOutput, kTile>(x, weight, out);
}

extern "C" __global__ __aicore__ void huginn_loopmax_qkv_32_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    huginn::streamed_projection<32, kOutput, kTile>(x, weight, out);
}
