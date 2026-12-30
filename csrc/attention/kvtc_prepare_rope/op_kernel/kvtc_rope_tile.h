// SPDX-License-Identifier: Apache-2.0
#ifndef KVTC_ROPE_TILE_H
#define KVTC_ROPE_TILE_H

#include "kernel_operator.h"

namespace kvtc {
using namespace AscendC;

// Coefficients are [cos | signed sin]. Prepare supplies -sin, restore +sin.
// Repeat over the longer dimension when the row stride fits the 8-bit
// Ascend 910B repeat descriptor. Wide rows use head repeats with broadcast.
template <typename Tiling>
__aicore__ inline void RotateTile(
    const Tiling& t,
    LocalTensor<bfloat16_t> input,
    LocalTensor<bfloat16_t> output,
    LocalTensor<float> rope,
    LocalTensor<float> x,
    LocalTensor<float> y,
    LocalTensor<float> tmp)
{
    const uint32_t halfDim = t.headSize / 2U;
    const bool acrossRows = t.rowsPerTile > t.numKvHeads && t.layerSize / 8U <= 255U;
    const uint32_t groups = acrossRows ? t.numKvHeads : t.rowsPerTile;
    const uint32_t step = acrossRows ? t.headSize : t.layerSize;
    const uint8_t repeat = static_cast<uint8_t>(acrossRows ? t.rowsPerTile : t.numKvHeads);
    // Vector strides count 32-byte blocks, or eight floats.
    const uint8_t stride = static_cast<uint8_t>((acrossRows ? t.layerSize : t.headSize) / 8U);
    const uint8_t coeff = static_cast<uint8_t>(acrossRows ? t.headSize / 8U : 0U);
    const uint8_t packed = static_cast<uint8_t>(stride / 2U);
    const BinaryRepeatParams cosine{1U, 1U, 1U, stride, stride, coeff};
    const BinaryRepeatParams sine{1U, 1U, 1U, packed, stride, coeff};
    const BinaryRepeatParams combine{1U, 1U, 1U, stride, stride, packed};

    Cast(x, input, RoundMode::CAST_NONE, t.tileElements);
    PipeBarrier<PIPE_V>();
    for (uint32_t group = 0; group < groups; ++group) {
        const uint32_t a = group * step;
        const uint32_t b = a + halfDim;
        const uint32_t c = acrossRows ? 0U : group * t.headSize;
        const uint32_t s = c + halfDim;
        const uint64_t mask = halfDim;
        Mul(y[a], x[a], rope[c], mask, repeat, cosine);
        Mul(y[b], x[b], rope[c], mask, repeat, cosine);
        Mul(tmp, x[b], rope[s], mask, repeat, sine);
        PipeBarrier<PIPE_V>();
        Sub(y[a], y[a], tmp, mask, repeat, combine);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x[a], rope[s], mask, repeat, sine);
        PipeBarrier<PIPE_V>();
        Add(y[b], y[b], tmp, mask, repeat, combine);
        PipeBarrier<PIPE_V>();
    }
    Cast(output, y, RoundMode::CAST_RINT, t.tileElements);
    PipeBarrier<PIPE_V>();
}
} // namespace kvtc

#endif
