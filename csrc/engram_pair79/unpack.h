// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "kernel_operator.h"

namespace engram_pair79 {
using namespace AscendC;

// A pair index addresses a 32-bit word containing two adjacent FP16 codes.
// Round 79 * 79 up to a full 32-byte DMA block. A 13-bit offset never
// exceeds the local allocation, even for lanes discarded at store time.
constexpr int kLutWords = 6248;
constexpr int kLutCapacity = 8192;

template <int C>
__aicore__ inline void Init(TBuf<TPosition::VECCALC>& scratch, TBuf<TPosition::VECCALC>& dictionary, GM_ADDR src) {
  GlobalTensor<uint32_t> table;
  table.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src));
  DataCopy(dictionary.Get<uint32_t>(), table, kLutWords);
  auto constants = scratch.Get<int16_t>()[6 * C];
  Duplicate(constants, (int16_t)4095, 128);
  Duplicate(constants[128], (int16_t)4096, 128);
  Duplicate(constants[256], (int16_t)0, 128);
  if constexpr (C > 256) {
    Duplicate(constants[384].ReinterpretCast<uint32_t>(), 0x0f0f0f0fu, 8);
    Duplicate(constants[400].ReinterpretCast<uint32_t>(), 0xf0f0f0f0u, 8);
  }
}

// One input DMA per valid row. All vector repeats operate on independent
// rows, with 256-byte UB stride despite the 224-byte stride in host memory.
template <int C>
__aicore__ inline void Unpack(const LocalTensor<int8_t>& tile, const LocalTensor<bfloat16_t>& out,
                              TBuf<TPosition::VECCALC>& scratch, TBuf<TPosition::VECCALC>& dictionary, int n) {
  // C is the maximum number of codes in this tile. In units of 16-bit
  // elements, [0, 2C) holds the bit planes, [2C, 4C) holds gather
  // offsets and later FP32 products, and [4C, 6C) holds codes and factors.
  // The constants and compacted metadata follow in the same scratch buffer.
  const int pairs = n * 128;
  auto src = tile.ReinterpretCast<uint16_t>();
  auto index = scratch.Get<uint16_t>();
  auto bytes = scratch.Get<half>()[C / 2];
  auto middle = scratch.Get<int16_t>()[C];
  auto top = scratch.Get<half>()[C * 3 / 2];
  auto floats = scratch.Get<float>()[C];
  auto offsets = scratch.Get<int32_t>()[C * 3 / 2];
  auto values = scratch.Get<half>()[4 * C];
  auto factors = scratch.Get<half>()[5 * C];
  auto constants = scratch.Get<uint16_t>()[6 * C];
  const UnaryRepeatParams same(1, 1, 8, 8);
  Cast(bytes, tile.ReinterpretCast<uint8_t>()[128], RoundMode::CAST_NONE, (uint64_t)64, (uint8_t)n, same);
  And(index, src, constants, (uint64_t)64, (uint8_t)n, BinaryRepeatParams(1, 1, 1, 8, 8, 0));
  ShiftRight(index[64], src, (uint16_t)12, (uint64_t)64, (uint8_t)n, same);
  if constexpr (C == 256) {
    auto meta = tile.ReinterpretCast<uint8_t>()[192];
    Select(top, meta, constants[128].ReinterpretCast<half>(), constants[256].ReinterpretCast<half>(),
           SELMODE::VSEL_CMPMASK_SPR, 128);
    Brcb(factors, meta.ReinterpretCast<half>(), 2, BrcbRepeatParams(1, 8));
  } else {
    // Extract the two halves of each 32-byte metadata block across the tile.
    auto meta = tile.ReinterpretCast<uint32_t>()[48];
    auto masks = scratch.Get<uint32_t>()[C * 7 / 2];
    auto scales = masks[C / 32];
    uint64_t count = 0;
    GatherMaskParams g(8, 1, 64, 0);
    GatherMask(masks, meta, constants[384].ReinterpretCast<uint32_t>(), true, n * 8, g, count);
    GatherMask(scales, meta, constants[400].ReinterpretCast<uint32_t>(), true, n * 8, g, count);
    PipeBarrier<PIPE_V>();
    Select(top, masks, constants[128].ReinterpretCast<half>(), constants[256].ReinterpretCast<half>(),
           SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint64_t)128, (uint8_t)n, BinaryRepeatParams(1, 1, 1, 8, 0, 0));
    Brcb(factors, scales.ReinterpretCast<half>(), (uint8_t)n, BrcbRepeatParams(1, 8));
  }
  PipeBarrier<PIPE_V>();
  Cast(middle, bytes, RoundMode::CAST_RINT, (uint64_t)64, (uint8_t)n, same);
  PipeBarrier<PIPE_V>();
  ShiftLeft(middle, middle, (int16_t)4, (uint64_t)64, (uint8_t)n, same);
  PipeBarrier<PIPE_V>();
  Or(index[64], index[64], middle.ReinterpretCast<uint16_t>(), (uint64_t)64, (uint8_t)n,
     BinaryRepeatParams(1, 1, 1, 8, 8, 8));
  PipeBarrier<PIPE_V>();
  Or(index, index, top.ReinterpretCast<uint16_t>(), pairs);
  PipeBarrier<PIPE_V>();
  ShiftLeft(index, index, (uint16_t)2, pairs);
  PipeBarrier<PIPE_V>();
  // dav-2201 lacks an INT16 -> INT32 vector cast. All offsets are exact in FP32.
  Cast(floats, index.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, pairs);
  PipeBarrier<PIPE_V>();
  Cast(offsets, floats, RoundMode::CAST_RINT, pairs);
  PipeBarrier<PIPE_V>();
  Gather(values.ReinterpretCast<uint32_t>(), dictionary.Get<uint32_t>(), offsets.ReinterpretCast<uint32_t>(), 0, pairs);
  PipeBarrier<PIPE_V>();
  const BinaryRepeatParams mul(2, 2, 1, 16, 16, 8);
  for (int j = 0; j < 2; ++j) {
    Mul(values[j * 16], values[j * 16], factors[C == 256 ? 128 : 0], (uint64_t)128, (uint8_t)n, mul);
  }
  PipeBarrier<PIPE_V>();
  Cast(floats, values, RoundMode::CAST_NONE, pairs * 2);
  PipeBarrier<PIPE_V>();
  Cast(out, floats, RoundMode::CAST_RINT, pairs * 2);
}
}  // namespace engram_pair79
