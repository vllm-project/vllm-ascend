// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "unpack.h"

namespace engram_pair79 {
using namespace AscendC;

constexpr int kWidth = 256;
constexpr int kRowBytes = 224;
constexpr int kChunkShift = 22;  // Same as CHUNK_ROWS, checked by the binding.
constexpr int kShortTile = 4;
constexpr int kLongTile = 8;

// Copy seven DMA blocks per valid host row into eight-block UB slots.
// The extra block is local padding for the vector repeat stride.
template <int R>
class LookupTile {
  static_assert(R == 1 || R == kShortTile || R == kLongTile);
  static constexpr int C = R * kWidth;
  TQue<QuePosition::VECIN, 2> inQ;
  TQue<QuePosition::VECOUT, 2> outQ;
  TBuf<TPosition::VECCALC> scratch;
  TBuf<TPosition::VECCALC> dictionary;
  GlobalTensor<bfloat16_t> result;
  __gm__ uint64_t* chunks;
  GM_ADDR ids;
  int64_t start, end;
  int stride, first, heads, idBytes;
  bool flat;

  __aicore__ inline uint32_t Load(int base, int n) {
    auto tile = inQ.AllocTensor<int8_t>();
    uint32_t invalid = 0;
    for (int i = 0; i < n; ++i) {
      const int row = base + i;
      const int at = flat ? row : (row / heads) * stride + first + row % heads;
      const int64_t id = idBytes == 8 ? reinterpret_cast<__gm__ int64_t*>(ids)[at]
                                      : static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(ids)[at]);
      if (id < start || id >= end) {
        invalid |= 1u << i;
        continue;
      }
      const uint64_t pos = static_cast<uint64_t>(id - start);
      const uint64_t sub = pos & ((1ULL << kChunkShift) - 1);
      GlobalTensor<int8_t> src;
      src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(chunks[pos >> kChunkShift]) + sub * kRowBytes);
      DataCopy(tile[i * kWidth], src, kRowBytes);
    }
    inQ.EnQue(tile);
    return invalid;
  }

  __aicore__ inline void Compute(int n, uint32_t invalid) {
    auto tile = inQ.DeQue<int8_t>();
    auto out = outQ.AllocTensor<bfloat16_t>();
    // Never use uninitialized lanes as gather offsets. An all-zero encoding
    // has a zero scale but may produce negative zero, so clear its output too.
    if (invalid) {
      for (int i = 0; i < n; ++i) {
        if (invalid & (1u << i)) Duplicate(tile[i * kWidth].template ReinterpretCast<int16_t>(), int16_t{0}, 128);
      }
      PipeBarrier<PIPE_V>();
    }
    Unpack<C>(tile, out, scratch, dictionary, n);
    if (invalid) {
      PipeBarrier<PIPE_V>();
      for (int i = 0; i < n; ++i) {
        if (invalid & (1u << i)) Duplicate(out[i * kWidth].template ReinterpretCast<int16_t>(), int16_t{0}, kWidth);
      }
    }
    inQ.FreeTensor(tile);
    outQ.EnQue(out);
  }

 public:
  __aicore__ inline void Run(TPipe& pipe, GM_ADDR cp, GM_ADDR lut, GM_ADDR indices, GM_ADDR output, int count,
                             int64_t lo, int64_t hi, int st, int f, int h, int iw) {
    chunks = reinterpret_cast<__gm__ uint64_t*>(cp);
    ids = indices;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    start = lo;
    end = hi;
    stride = st;
    first = f;
    heads = h;
    idBytes = iw;
    flat = st == h && f == 0;
    pipe.InitBuffer(inQ, 2, C);
    pipe.InitBuffer(outQ, 2, C * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, C * 16);
    pipe.InitBuffer(dictionary, kLutCapacity * sizeof(uint32_t));
    Init<C>(scratch, dictionary, lut);
    PipeBarrier<PIPE_V>();
    int base = static_cast<int>(GetBlockIdx()) * R;
    const int step = static_cast<int>(GetBlockNum()) * R;
    if (base >= count) return;
    int n = count - base < R ? count - base : R;
    uint32_t invalid = Load(base, n);
    while (true) {
      // Queue the next tile before decoding this one. Test the remaining
      // distance before advancing to keep signed indices in range.
      const int remaining = count - base - step;
      const int m = remaining < R ? remaining : R;
      const uint32_t next = m > 0 ? Load(base + step, m) : 0;
      Compute(n, invalid);
      auto decoded = outQ.DeQue<bfloat16_t>();
      DataCopy(result[static_cast<int64_t>(base) * kWidth], decoded, n * kWidth);
      outQ.FreeTensor(decoded);
      if (m <= 0) break;
      base += step;
      n = m;
      invalid = next;
    }
  }
};

}  // namespace engram_pair79

// CANN generates global wrappers for these entry points.
#define PAIR79_ARGS                                                                                                   \
  GM_ADDR cp, GM_ADDR lut, GM_ADDR ids, GM_ADDR output, int count, int64_t start, int64_t end, int stride, int first, \
      int heads, int idBytes
#define PAIR79_VALUES cp, lut, ids, output, count, start, end, stride, first, heads, idBytes
#define PAIR79_KERNEL(name, rows)                           \
  extern "C" __global__ __aicore__ void name(PAIR79_ARGS) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);         \
    AscendC::TPipe pipe;                                    \
    engram_pair79::LookupTile<rows> op;                     \
    op.Run(pipe, PAIR79_VALUES);                            \
  }

PAIR79_KERNEL(engram_pair79_decode, 1)
PAIR79_KERNEL(engram_pair79_short, engram_pair79::kShortTile)
PAIR79_KERNEL(engram_pair79_long, engram_pair79::kLongTile)

namespace engram_pair79 {
// TP4 decode has six local hash heads. For longer batches amortize
// dictionary setup over four or eight rows per core.
void Launch(void* stream, PAIR79_ARGS, int cores) {
  if (count <= 6) {
    engram_pair79_decode<<<count, nullptr, stream>>>(PAIR79_VALUES);
  } else if (count <= 24) {
    const int blocks = 1 + (count - 1) / kShortTile;
    engram_pair79_short<<<blocks, nullptr, stream>>>(PAIR79_VALUES);
  } else {
    const int tiles = 1 + (count - 1) / kLongTile;
    const int blocks = tiles < cores ? tiles : cores;
    engram_pair79_long<<<blocks, nullptr, stream>>>(PAIR79_VALUES);
  }
}
}  // namespace engram_pair79
